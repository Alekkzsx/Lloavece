"""Auto-Aperfeiçoamento do MoE + Destilação do Debate Multi-Agente com GPU no Máximo.

Pipeline dedicado à Lloavece-Koder MoE (616,8M totais / 277M ativos), 100% do zero:
1. Detecta automaticamente a GPU (A100 80GB / A100 40GB / L4 / T4) para saturar compute & VRAM sem OOM.
2. Gera rollouts em multi-prompt batch na GPU (`chat_prompts_batch`) e valida em Sandbox paralelo.
3. Nos desafios difíceis em que `K` tentativas diretas falharam, aciona `MultiAgentDebate`
   (Propositores -> Sandbox -> Crítico + Traceback -> Refinador) e destila as vitórias do Debate
   de volta para o Single-Shot (`RFT`) + pares de preferência (`DPO`).
4. Mistura 1:1 com Replay bilíngue 100% limpo (`sft_bilingual_clean.jsonl`).
5. Treina RFT + DPO (com pré-computação de logprobs de referência e offload do modelo de referência).
6. Avalia Single-Shot em batch (`Lloavece-Eval` + `MBPP-Sanitized`) por rodada e Debate no placar final,
   promovendo `best.pt` e `Lloavece-Koder-fp16` somente pelo Gate de Não-Regressão.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import torch

from lloavece.eval_code import evaluate_model, evaluate_model_debate, extract_python_code
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.runtime.engine import LloaveceEngine
from lloavece.self_improve.challenges import (
    CodingChallenge,
    extract_task_forbidden_names,
    load_curriculum_challenges,
    load_humaneval_tasks,
    load_mbpp_eval_tasks,
)
from lloavece.self_improve.sandbox import (
    evaluate_candidates_parallel,
    has_valid_python_blocks,
    is_clean_sft_replay_example,
)
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import SFTDataset
from lloavece.train.dpo import DPOConfig, DPOPairDataset, train_dpo
from lloavece.train.export import export_model
from lloavece.train.hardware import detect_gpu_profile
from lloavece.train.trainer import (
    TrainConfig,
    find_latest_checkpoint,
    load_model_from_checkpoint,
    train_model,
)


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_rollout_messages(ch: CodingChallenge, require_thought: bool = False) -> list[dict[str, str]]:
    if require_thought:
        instr = (
            "Solve the following Python programming task. "
            "Briefly plan inputs and edge cases inside <|thought|>...<|/thought|> and return clean Python code inside ```python ... ```.\n\n"
        )
    else:
        instr = (
            "Complete or solve the following Python programming task. "
            "Return ONLY valid Python code inside ```python ... ```.\n\n"
        )
    return [
        {"role": "system", "content": CHAT_SYSTEM_PROMPT},
        {"role": "user", "content": instr + ch.prompt},
    ]


def _format_code_block(code: str) -> str:
    stripped = code.strip()
    if "```python" in stripped:
        return stripped
    return f"```python\n{stripped}\n```"


def _sample_clean_replay(sources: list[Path], target_count: int, seed: int = 42) -> list[dict]:
    if target_count <= 0:
        return []
    clean: list[dict] = []
    for src in sources:
        if not src.exists():
            continue
        with src.open("r", encoding="utf-8", errors="ignore", newline="\n") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if is_clean_sft_replay_example(obj):
                    clean.append(obj)
        if clean:
            break
    rng = random.Random(seed)
    if len(clean) > target_count:
        return rng.sample(clean, target_count)
    return clean


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-Aperfeiçoamento MoE + Destilação do Debate")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument("--base-ckpt", default=None, help="Checkpoint MoE inicial (padrão: moe_upcycle/phase3_sft/final.pt)")
    parser.add_argument(
        "--baseline-dense-ckpt",
        default=None,
        help="Checkpoint denso anterior opcional para comparação final lado a lado",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--challenges-per-round", type=int, default=180)
    parser.add_argument("--k", type=int, default=8, help="Amostras Single-Shot paralelas por desafio")
    parser.add_argument("--max-debate-rescue", type=int, default=60, help="Máximo de falhas enviadas ao Debate por rodada")
    parser.add_argument("--debate-rounds", type=int, default=2)
    parser.add_argument("--rft-steps", type=int, default=300)
    parser.add_argument("--dpo-steps", type=int, default=150)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--mbpp-limit", type=int, default=20, help="Tarefas MBPP no gate por rodada")
    parser.add_argument("--final-mbpp-limit", type=int, default=50, help="Tarefas MBPP no placar final")
    parser.add_argument("--humaneval-limit", type=int, default=164, help="Tarefas HumanEval para descontaminação e placar final")
    parser.add_argument("--work-subdir", default="self_improve", help="Subpasta de trabalho em checkpoints/moe_upcycle")
    parser.add_argument("--require-thought", action="store_true", help="Incentiva planejamento em <|thought|> antes do código")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--gpu-profile", default="auto", choices=["auto", "a100_80", "a100_40", "tpu_v6e", "l4", "t4", "cpu"])
    parser.add_argument("--no-acecode", action="store_true", help="Desativa TIGER-Lab/AceCode-87K nos desafios")
    parser.add_argument("--force-grad-ckpt", action="store_true")
    args = parser.parse_args()

    profile = detect_gpu_profile(args.gpu_profile)
    use_grad_ckpt = True if args.force_grad_ckpt else profile.gradient_checkpointing
    use_dpo_grad_ckpt = True if args.force_grad_ckpt else profile.dpo_gradient_checkpointing
    print(
        f"[Hardware] GPU={profile.device_name} ({profile.vram_gb:.1f} GB) -> perfil '{profile.name}' | "
        f"rollout={profile.rollout_prompt_batch}x{args.k}={profile.rollout_prompt_batch * args.k} seqs | "
        f"rft_batch={profile.rft_batch_size}x{profile.rft_grad_accum} (grad_ckpt={use_grad_ckpt}) | "
        f"dpo_batch={profile.dpo_batch_size}x{profile.dpo_grad_accum} (grad_ckpt={use_dpo_grad_ckpt}) | "
        f"eval_batch={profile.eval_prompt_batch}",
        flush=True,
    )

    drive = Path(args.drive_dir)
    tok_path = drive / "tokenizer.json"
    moe_root = drive / "checkpoints" / "moe_upcycle"
    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else moe_root / "phase3_sft" / "final.pt"
    if not base_ckpt.exists():
        base_ckpt = moe_root / "best.pt"
    dense_ref_ckpt = (
        Path(args.baseline_dense_ckpt)
        if args.baseline_dense_ckpt
        else drive / "checkpoints" / "self_improve" / "best.pt"
    )
    replay_sources = [moe_root / "sft_bilingual_clean.jsonl", drive / "data" / "sft_v2.jsonl"]

    for req, label in [(tok_path, "tokenizer.json"), (base_ckpt, "base_ckpt")]:
        if not req.exists():
            raise FileNotFoundError(f"{label} não encontrado em {req}")

    tok = CodeTokenizer.load(tok_path)
    si_dir = moe_root / args.work_subdir
    si_dir.mkdir(parents=True, exist_ok=True)
    tmp_eval_dir = Path("/content/lloavece_moe_si_eval") if Path("/content").exists() else si_dir / "tmp_eval"
    best_ckpt = si_dir / "best.pt"
    best_meta_path = si_dir / "best_meta.json"

    forbidden_heldout: set[str] = set()
    try:
        mbpp_gate_tasks = load_mbpp_eval_tasks(limit=args.mbpp_limit)
        mbpp_final_tasks = (
            load_mbpp_eval_tasks(limit=args.final_mbpp_limit)
            if args.final_mbpp_limit > args.mbpp_limit
            else mbpp_gate_tasks
        )
        forbidden_heldout.update(extract_task_forbidden_names(mbpp_final_tasks))
        print(f"[Init] MBPP-Sanitized carregado: gate={len(mbpp_gate_tasks)} | final={len(mbpp_final_tasks)}", flush=True)
    except Exception as exc:
        print(f"[Init] Aviso ao carregar MBPP-Sanitized ({exc}); seguindo só com Lloavece-Eval.", flush=True)
        mbpp_gate_tasks = []
        mbpp_final_tasks = []

    he_final_tasks = []
    if args.humaneval_limit > 0:
        try:
            he_final_tasks = load_humaneval_tasks(limit=args.humaneval_limit)
            forbidden_heldout.update(extract_task_forbidden_names(he_final_tasks))
            print(f"[Init] HumanEval descontaminado e carregado: final={len(he_final_tasks)}", flush=True)
        except Exception as exc:
            print(f"[Init] Aviso ao carregar HumanEval ({exc}).", flush=True)

    if best_meta_path.exists() and best_ckpt.exists():
        meta = json.loads(best_meta_path.read_text(encoding="utf-8"))
        best_score = float(meta["best_score"])
        best_mbpp = float(meta["best_mbpp"])
        best_total_passed = int(meta["best_total_passed"])
        current_ckpt = best_ckpt
        print(
            f"[Retomada] Reutilizando best.pt anterior: Eval={best_score:.2%} | "
            f"MBPP={best_mbpp:.2%} | total={best_total_passed}",
            flush=True,
        )
    else:
        current_ckpt = base_ckpt
        shutil.copy2(current_ckpt, best_ckpt)
        export_model(current_ckpt, tok_path, tmp_eval_dir, precision="fp16")
        base_eng = LloaveceEngine(tmp_eval_dir, device="auto")
        base_llv = evaluate_model(base_eng, batch_size=min(profile.eval_prompt_batch, 10))
        base_mbpp = (
            evaluate_model(base_eng, tasks=mbpp_gate_tasks, batch_size=profile.eval_prompt_batch)
            if mbpp_gate_tasks
            else {"passed": 0, "total": 0, "pass_at_1": 0.0}
        )
        del base_eng
        _clear_cuda_cache()
        best_score = float(base_llv["pass_at_1"])
        best_mbpp = float(base_mbpp["pass_at_1"])
        best_total_passed = int(base_llv["passed"]) + int(base_mbpp["passed"])
        _atomic_write_json(
            best_meta_path,
            {
                "best_score": best_score,
                "best_mbpp": best_mbpp,
                "best_total_passed": best_total_passed,
            },
        )
        print(
            f"[Baseline MoE Inicial] Lloavece-Eval={best_score:.2%} ({base_llv['passed']}/{base_llv['total']}) "
            f"| MBPP={best_mbpp:.2%} ({base_mbpp['passed']}/{base_mbpp['total']}) | total={best_total_passed}",
            flush=True,
        )

    for r in range(1, args.rounds + 1):
        round_dir = si_dir / f"round_{r}"
        round_dir.mkdir(parents=True, exist_ok=True)
        done_marker = round_dir / "done.json"
        if done_marker.exists():
            info = json.loads(done_marker.read_text(encoding="utf-8"))
            print(f"[Rodada {r}] Já concluída ({info}); pulando.", flush=True)
            if best_ckpt.exists():
                current_ckpt = best_ckpt
            continue

        print(f"\n==================== RODADA {r}/{args.rounds} (MoE AUTO-APERFEIÇOAMENTO) ====================", flush=True)
        challenges = load_curriculum_challenges(
            round_idx=r,
            limit=args.challenges_per_round,
            extra_forbidden=forbidden_heldout,
            include_acecode=not args.no_acecode,
        )
        print(f"[Rodada {r}] Desafios carregados: {len(challenges)}", flush=True)
        if not challenges:
            break

        rft_jsonl = round_dir / "rft.jsonl"
        dpo_jsonl = round_dir / "dpo.jsonl"

        if not rft_jsonl.exists():
            export_model(current_ckpt, tok_path, tmp_eval_dir, precision="fp16")
            engine = LloaveceEngine(tmp_eval_dir, device="auto")

            rollout_state_path = round_dir / "rollout_progress.json"
            if rollout_state_path.exists():
                saved = json.loads(rollout_state_path.read_text(encoding="utf-8"))
                start_idx = int(saved.get("completed", 0))
                rft_examples: list[dict] = list(saved.get("rft_examples", []))
                dpo_pairs: list[dict] = list(saved.get("dpo_pairs", []))
                solved_direct = int(saved.get("solved_direct", 0))
                solved_debate = int(saved.get("solved_debate", 0))
                debate_attempted = int(saved.get("debate_attempted", 0))
                print(
                    f"[Rodada {r}] Retomando rollouts de {start_idx}/{len(challenges)} "
                    f"(diretos={solved_direct}, debate={solved_debate})...",
                    flush=True,
                )
            else:
                start_idx = 0
                rft_examples = []
                dpo_pairs = []
                solved_direct = 0
                solved_debate = 0
                debate_attempted = 0

            from lloavece.agent.debate import MultiAgentDebate

            debate_runner = MultiAgentDebate(
                engine=engine,
                max_rounds=args.debate_rounds,
                max_new_tokens=384,
                timeout=4,
                refine_samples=2,
            )

            p_batch = max(1, profile.rollout_prompt_batch)
            t_roll = time.monotonic()
            for chunk_start in range(start_idx, len(challenges), p_batch):
                chunk = challenges[chunk_start : chunk_start + p_batch]
                msgs_list = [_build_rollout_messages(ch, require_thought=args.require_thought) for ch in chunk]
                grouped_raw = engine.chat_prompts_batch(
                    msgs_list,
                    samples_per_prompt=args.k,
                    max_new_tokens=384,
                    temperature=0.65,
                    repetition_penalty=1.12,
                )

                for ch, prompt_msgs, raw_candidates in zip(chunk, msgs_list, grouped_raw):
                    codes = [extract_python_code(c, prompt="") for c in raw_candidates]
                    results = evaluate_candidates_parallel(
                        codes, ch.tests, timeout=3, max_workers=min(8, args.k)
                    )
                    wins = [
                        (raw_candidates[i], codes[i])
                        for i, res in enumerate(results)
                        if res.passed and has_valid_python_blocks(_format_code_block(codes[i]))
                    ]
                    losses = [
                        (raw_candidates[i], codes[i], results[i])
                        for i, res in enumerate(results)
                        if not res.passed and codes[i].strip()
                    ]

                    if wins:
                        solved_direct += 1
                        seen_win: set[str] = set()
                        for raw_w, code_w in wins:
                            norm = code_w.strip()
                            if norm in seen_win:
                                continue
                            seen_win.add(norm)
                            reply = raw_w if has_valid_python_blocks(raw_w) else _format_code_block(code_w)
                            rft_examples.append({"messages": prompt_msgs + [{"role": "assistant", "content": reply}]})
                            if len(seen_win) >= 2:
                                break
                        if losses:
                            compilable_loss = next((x for x in losses if not x[2].syntax_error), losses[0])
                            dpo_pairs.append(
                                {
                                    "prompt": prompt_msgs,
                                    "chosen": _format_code_block(wins[0][1]),
                                    "rejected": _format_code_block(compilable_loss[1]),
                                }
                            )
                    elif debate_attempted < args.max_debate_rescue:
                        debate_attempted += 1
                        d_res = debate_runner.solve(task_prompt=ch.prompt, tests=ch.tests, code_prefix="")
                        if d_res.passed and has_valid_python_blocks(_format_code_block(d_res.code)):
                            solved_debate += 1
                            # Destilação Debate -> Single-Shot (ensina a acertar de primeira)
                            win_block = _format_code_block(d_res.code)
                            rft_examples.append({"messages": prompt_msgs + [{"role": "assistant", "content": win_block}]})
                            if d_res.dpo_pair is not None:
                                dpo_pairs.append(
                                    {
                                        "prompt": prompt_msgs,
                                        "chosen": win_block,
                                        "rejected": _format_code_block(d_res.dpo_pair["rejected"]),
                                    }
                                )
                            elif losses:
                                compilable_loss = next((x for x in losses if not x[2].syntax_error), losses[0])
                                dpo_pairs.append(
                                    {
                                        "prompt": prompt_msgs,
                                        "chosen": win_block,
                                        "rejected": _format_code_block(compilable_loss[1]),
                                    }
                                )

                completed = chunk_start + len(chunk)
                _atomic_write_json(
                    rollout_state_path,
                    {
                        "completed": completed,
                        "rft_examples": rft_examples,
                        "dpo_pairs": dpo_pairs,
                        "solved_direct": solved_direct,
                        "solved_debate": solved_debate,
                        "debate_attempted": debate_attempted,
                    },
                )
                elapsed = time.monotonic() - t_roll
                print(
                    f"  [Rollout {completed}/{len(challenges)} | {elapsed:.0f}s] "
                    f"diretos={solved_direct} | debate_resgates={solved_debate}/{debate_attempted} "
                    f"| rft={len(rft_examples)} | dpo_pares={len(dpo_pairs)}",
                    flush=True,
                )

            del engine, debate_runner
            _clear_cuda_cache()

            if not rft_examples:
                print(f"[Rodada {r}] Nenhuma solução aprovada no sandbox; encerrando.")
                break

            replay_items = _sample_clean_replay(replay_sources, target_count=max(1, len(rft_examples)), seed=42 + r)
            all_rft = rft_examples + replay_items
            random.Random(42 + r).shuffle(all_rft)
            rft_tmp = rft_jsonl.with_suffix(".jsonl.tmp")
            rft_tmp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_rft) + "\n", encoding="utf-8")
            os.replace(rft_tmp, rft_jsonl)

            if dpo_pairs:
                dpo_tmp = dpo_jsonl.with_suffix(".jsonl.tmp")
                dpo_tmp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_pairs) + "\n", encoding="utf-8")
                os.replace(dpo_tmp, dpo_jsonl)
        else:
            n_lines = sum(1 for _ in rft_jsonl.open("r", encoding="utf-8"))
            all_rft_len = n_lines
            print(f"[Rodada {r}] Reutilizando rft.jsonl ({all_rft_len} exemplos) já montado.", flush=True)

        # 5A. RFT no MoE
        rft_dir = round_dir / "rft_ckpt"
        rft_final = rft_dir / "final.pt"
        if not rft_final.exists():
            rft_count = sum(1 for _ in rft_jsonl.open("r", encoding="utf-8"))
            eff_rft_batch = profile.rft_batch_size * profile.rft_grad_accum
            rft_epochs_cap = max(8, 2 * math.ceil(rft_count / max(1, eff_rft_batch)))
            actual_rft_steps = min(args.rft_steps, rft_epochs_cap)
            print(
                f"[Rodada {r}] Treinando RFT MoE ({rft_count} exemplos, {actual_rft_steps} passos, "
                f"batch={profile.rft_batch_size}x{profile.rft_grad_accum})...",
                flush=True,
            )
            rft_model = load_model_from_checkpoint(current_ckpt)
            ds_rft = SFTDataset(rft_jsonl, tok, seq_len=min(args.seq_len, rft_model.config.max_seq_len))
            rft_final = train_model(
                rft_model,
                ds_rft,
                TrainConfig(
                    output_dir=str(rft_dir),
                    batch_size=profile.rft_batch_size,
                    grad_accum_steps=profile.rft_grad_accum,
                    learning_rate=1.2e-5,
                    min_lr=3e-6,
                    warmup_steps=max(2, actual_rft_steps // 4),
                    max_steps=actual_rft_steps,
                    save_every=args.save_every,
                    log_every=max(1, min(10, actual_rft_steps // 3)),
                    lr_schedule="cosine",
                    gradient_checkpointing=use_grad_ckpt,
                    num_workers=profile.num_workers,
                ),
                resume_from=find_latest_checkpoint(rft_dir),
            )
            del rft_model, ds_rft
            _clear_cuda_cache()
        else:
            print(f"[Rodada {r}] RFT já concluído em {rft_final}", flush=True)

        next_ckpt = rft_final

        # 5B. DPO no MoE (com pré-computação de ref_logprobs + offload da referência)
        dpo_dir = round_dir / "dpo_ckpt"
        dpo_final = dpo_dir / "final.pt"
        if dpo_final.exists():
            print(f"[Rodada {r}] DPO já concluído em {dpo_final}", flush=True)
            next_ckpt = dpo_final
        elif dpo_jsonl.exists():
            cfg_model = load_model_from_checkpoint(rft_final)
            ds_dpo = DPOPairDataset(dpo_jsonl, tok, seq_len=min(args.seq_len, cfg_model.config.max_seq_len))
            del cfg_model
            _clear_cuda_cache()
            if len(ds_dpo) >= 12:
                eff_dpo_batch = profile.dpo_batch_size * profile.dpo_grad_accum
                dpo_epochs_cap = max(4, 2 * math.ceil(len(ds_dpo) / max(1, eff_dpo_batch)))
                actual_dpo_steps = min(args.dpo_steps, dpo_epochs_cap)
                print(
                    f"[Rodada {r}] Treinando DPO MoE ({len(ds_dpo)} pares, {actual_dpo_steps} passos, "
                    f"batch={profile.dpo_batch_size}x{profile.dpo_grad_accum}, precompute_ref=True)...",
                    flush=True,
                )
                policy = load_model_from_checkpoint(rft_final)
                ref = load_model_from_checkpoint(current_ckpt)
                next_ckpt = train_dpo(
                    policy,
                    ref,
                    ds_dpo,
                    DPOConfig(
                        output_dir=str(dpo_dir),
                        beta=0.1,
                        batch_size=profile.dpo_batch_size,
                        grad_accum_steps=profile.dpo_grad_accum,
                        learning_rate=5e-6,
                        min_lr=1e-6,
                        warmup_steps=max(1, actual_dpo_steps // 4),
                        max_steps=actual_dpo_steps,
                        save_every=args.save_every,
                        log_every=max(1, min(10, actual_dpo_steps // 3)),
                        gradient_checkpointing=use_dpo_grad_ckpt,
                        precompute_ref_logprobs=True,
                    ),
                    resume_from=find_latest_checkpoint(dpo_dir),
                )
                del policy, ref, ds_dpo
                _clear_cuda_cache()

        # 6. Gate rápido em Single-Shot (batched na GPU)
        export_model(next_ckpt, tok_path, tmp_eval_dir, precision="fp16")
        eval_eng = LloaveceEngine(tmp_eval_dir, device="auto")
        llv_res = evaluate_model(eval_eng, batch_size=min(profile.eval_prompt_batch, 10))
        llv_score = float(llv_res["pass_at_1"])
        mbpp_res = (
            evaluate_model(eval_eng, tasks=mbpp_gate_tasks, batch_size=profile.eval_prompt_batch)
            if mbpp_gate_tasks
            else {"passed": 0, "total": 0, "pass_at_1": 0.0}
        )
        mbpp_score = float(mbpp_res["pass_at_1"])
        total_passed = int(llv_res["passed"]) + int(mbpp_res["passed"])
        del eval_eng
        _clear_cuda_cache()

        print(
            f"[Rodada {r} Placar Single-Shot] Lloavece-Eval={llv_score:.2%} ({llv_res['passed']}/{llv_res['total']}) "
            f"| MBPP={mbpp_score:.2%} ({mbpp_res['passed']}/{mbpp_res['total']}) | total={total_passed}",
            flush=True,
        )

        if total_passed >= best_total_passed and llv_score >= best_score * 0.5:
            best_score = max(best_score, llv_score)
            best_mbpp = max(best_mbpp, mbpp_score)
            best_total_passed = total_passed
            current_ckpt = next_ckpt
            shutil.copy2(next_ckpt, best_ckpt)
            _atomic_write_json(
                best_meta_path,
                {
                    "best_score": best_score,
                    "best_mbpp": best_mbpp,
                    "best_total_passed": best_total_passed,
                },
            )
            print(f"[Rodada {r}] Promovido para {best_ckpt} (total={best_total_passed})!", flush=True)
        else:
            print(f"[Rodada {r}] Sem melhora no gate; mantendo best.pt anterior (total={best_total_passed}).", flush=True)
            current_ckpt = best_ckpt

        _atomic_write_json(
            done_marker,
            {
                "llv_score": llv_score,
                "mbpp_score": mbpp_score,
                "total_passed": total_passed,
            },
        )

    # ------------------------------------------------------------------
    # Placar Final Completo (Single-Shot vs Multi-Agent Debate + PT-BR + Gate Oficial)
    # ------------------------------------------------------------------
    print("\n================ PLACAR FINAL (MoE PÓS AUTO-APERFEIÇOAMENTO) ================", flush=True)
    dense_total = 0
    if dense_ref_ckpt.exists():
        dense_dir = tmp_eval_dir.parent / "dense_baseline_fp16"
        export_model(dense_ref_ckpt, tok_path, dense_dir, precision="fp16")
        d_eng = LloaveceEngine(dense_dir, device="auto")
        d_eval = evaluate_model(d_eng, batch_size=min(profile.eval_prompt_batch, 10))
        d_mbpp = (
            evaluate_model(d_eng, tasks=mbpp_final_tasks, batch_size=profile.eval_prompt_batch)
            if mbpp_final_tasks
            else {"passed": 0, "total": 0, "pass_at_1": 0.0}
        )
        dense_total = int(d_eval["passed"]) + int(d_mbpp["passed"])
        del d_eng
        _clear_cuda_cache()
        print(
            f"Baseline Denso (163.6M) Single-Shot : Lloavece-Eval={d_eval['pass_at_1']:.2%} ({d_eval['passed']}/{d_eval['total']}) "
            f"| MBPP={d_mbpp['pass_at_1']:.2%} ({d_mbpp['passed']}/{d_mbpp['total']}) | total={dense_total}",
            flush=True,
        )

    final_fp16_tmp = tmp_eval_dir.parent / "moe_champion_fp16"
    export_model(best_ckpt, tok_path, final_fp16_tmp, precision="fp16")
    m_eng = LloaveceEngine(final_fp16_tmp, device="auto")
    m_eval = evaluate_model(m_eng, batch_size=min(profile.eval_prompt_batch, 10))
    m_mbpp = (
        evaluate_model(m_eng, tasks=mbpp_final_tasks, batch_size=profile.eval_prompt_batch)
        if mbpp_final_tasks
        else {"passed": 0, "total": 0, "pass_at_1": 0.0}
    )
    m_he = (
        evaluate_model(m_eng, tasks=he_final_tasks, batch_size=profile.eval_prompt_batch)
        if he_final_tasks
        else {"passed": 0, "total": 0, "pass_at_1": 0.0}
    )
    moe_total = int(m_eval["passed"]) + int(m_mbpp["passed"])
    deb_eval = evaluate_model_debate(m_eng, max_rounds=args.debate_rounds, refine_samples=2)
    deb_mbpp = (
        evaluate_model_debate(m_eng, tasks=mbpp_final_tasks, max_rounds=args.debate_rounds, refine_samples=2)
        if mbpp_final_tasks
        else {"passed": 0, "total": 0, "pass_at_1": 0.0, "avg_rounds": 0.0}
    )
    ptbr_reply = m_eng.chat(
        [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Explique brevemente em português e escreva a função Python `def sum_even(nums):` que retorna a soma dos números pares."},
        ],
        max_new_tokens=200,
        temperature=0.0,
    )
    del m_eng
    _clear_cuda_cache()

    he_txt = (
        f" | HumanEval={m_he['pass_at_1']:.2%} ({m_he['passed']}/{m_he['total']})"
        if he_final_tasks
        else ""
    )
    print(
        f"Lloavece-Koder MoE (616.8M) Single  : Lloavece-Eval={m_eval['pass_at_1']:.2%} ({m_eval['passed']}/{m_eval['total']}) "
        f"| MBPP={m_mbpp['pass_at_1']:.2%} ({m_mbpp['passed']}/{m_mbpp['total']}){he_txt} | total={moe_total}",
        flush=True,
    )
    print(
        f"Lloavece-Koder MoE + Multi-Debate   : Lloavece-Eval={deb_eval['pass_at_1']:.2%} ({deb_eval['passed']}/{deb_eval['total']}) "
        f"| MBPP={deb_mbpp['pass_at_1']:.2%} ({deb_mbpp['passed']}/{deb_mbpp['total']})",
        flush=True,
    )
    print(f"\n=== Teste Chat PT-BR ===\n{ptbr_reply}\n", flush=True)

    official_best = moe_root / "best.pt"
    if not dense_ref_ckpt.exists() or moe_total >= dense_total:
        shutil.copy2(best_ckpt, official_best)
        export_dir = drive / "exported" / "Lloavece-Koder-fp16"
        export_model(official_best, tok_path, export_dir, precision="fp16")
        print(f"[Gate OFICIAL APROVADO] Novo campeão MoE promovido para {official_best} e exportado em {export_dir}!", flush=True)
    else:
        print(
            f"[Gate CONSERVADOR] Single-Shot MoE ({moe_total}) < Baseline Denso ({dense_total}). "
            f"Campeão MoE RFT+DPO salvo em {best_ckpt} sem sobrescrever exported/Lloavece-Koder-fp16.",
            flush=True,
        )


if __name__ == "__main__":
    main()
