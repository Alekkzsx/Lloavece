"""Auto-Aperfeiçoamento Extremo da Lloavece-Koder (Batched Rollouts + Auto-Debug + RFT + DPO + Replay).

Fluxo por rodada:
1. Carrega desafios em escada (descontaminados contra Lloavece-Eval e MBPP-Sanitized).
2. Gera `K` tentativas em paralelo na GPU (`chat_batch`) e executa testes reais no sandbox paralelo.
3. Executa 1 turno de Auto-Debug nos casos que falharam com Traceback real.
4. Monta `round_r_rft.jsonl` (soluções aprovadas + auto-debugs aprovados + 30% Replay limpo)
   e `round_r_dpo.jsonl` (pares `y_win` vs `y_lose` reais).
5. Treina RFT -> DPO (com modelo pré-rodada como âncora KL) e avalia em `Lloavece-Eval` + `MBPP-Sanitized`.
6. Promove `best.pt` e re-exporta `Lloavece-Koder-fp16` somente se melhorar ou mantiver sem regressão.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil

from lloavece.eval_code import evaluate_model, extract_python_code
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.runtime.engine import LloaveceEngine
from lloavece.self_improve.challenges import load_curriculum_challenges, load_mbpp_eval_tasks
from lloavece.self_improve.sandbox import evaluate_candidates_parallel, is_clean_sft_replay_example
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import SFTDataset
from lloavece.train.dpo import DPOConfig, DPOPairDataset, train_dpo
from lloavece.train.export import export_model
from lloavece.train.trainer import TrainConfig, load_model_from_checkpoint, train_model


def _sample_clean_replay(sft_path: Path, target_count: int, seed: int = 42) -> list[dict]:
    if not sft_path.exists() or target_count <= 0:
        return []
    clean: list[dict] = []
    with sft_path.open("r", encoding="utf-8", errors="ignore", newline="\n") as f:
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
    rng = random.Random(seed)
    if len(clean) > target_count:
        return rng.sample(clean, target_count)
    return clean


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-Aperfeiçoamento Guiado por Execução (RFT + Auto-Debug + DPO)")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument("--base-ckpt", default=None, help="Checkpoint inicial (padrão: <drive>/checkpoints/v2_sft/final.pt)")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--challenges-per-round", type=int, default=160)
    parser.add_argument("--k", type=int, default=8, help="Tentativas paralelas por desafio")
    parser.add_argument("--rft-steps", type=int, default=300)
    parser.add_argument("--dpo-steps", type=int, default=150)
    parser.add_argument("--mbpp-limit", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--auto-debug", action="store_true", help="Ativa turno extra de auto-debug por traceback")
    parser.add_argument("--no-grad-ckpt", action="store_true")
    args = parser.parse_args()

    drive = Path(args.drive_dir)
    tok_path = drive / "tokenizer.json"
    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else drive / "checkpoints" / "v2_sft" / "final.pt"
    replay_src = drive / "data" / "sft_v2.jsonl"

    if not tok_path.exists() or not base_ckpt.exists():
        raise FileNotFoundError(f"Verifique tokenizer ({tok_path}) e checkpoint ({base_ckpt}).")

    tok = CodeTokenizer.load(tok_path)
    si_dir = drive / "checkpoints" / "self_improve"
    si_dir.mkdir(parents=True, exist_ok=True)

    # Carrega benchmark held-out oficial (MBPP-Sanitized) para descontaminação e medição honesta
    try:
        mbpp_tasks = load_mbpp_eval_tasks(limit=args.mbpp_limit)
        forbidden_mbpp = {t.prompt.splitlines()[0].split("(")[0].replace("def ", "").strip().lower() for t in mbpp_tasks}
        print(f"[Init] MBPP-Sanitized held-out carregado: {len(mbpp_tasks)} tarefas")
    except Exception as exc:
        print(f"[Init] Aviso ao carregar MBPP-Sanitized ({exc}); seguindo só com Lloavece-Eval.")
        mbpp_tasks = []
        forbidden_mbpp = set()

    current_ckpt = base_ckpt
    best_ckpt = si_dir / "best.pt"
    shutil.copy2(current_ckpt, best_ckpt)

    # Baseline inicial
    tmp_eval_dir = Path("/content/lloavece_si_eval") if Path("/content").exists() else si_dir / "tmp_eval"
    export_model(current_ckpt, tok_path, tmp_eval_dir, precision="fp16")
    base_engine = LloaveceEngine(tmp_eval_dir, device="auto")
    base_llv = evaluate_model(base_engine)
    best_score = float(base_llv["pass_at_1"])
    base_mbpp_res = evaluate_model(base_engine, tasks=mbpp_tasks) if mbpp_tasks else {"passed": 0, "total": 0, "pass_at_1": 0.0}
    best_mbpp = float(base_mbpp_res["pass_at_1"])
    best_total_passed = int(base_llv["passed"]) + int(base_mbpp_res["passed"])
    print(
        f"[Baseline] Lloavece-Eval={best_score:.2%} ({base_llv['passed']}/{base_llv['total']}) "
        f"| MBPP={best_mbpp:.2%} ({base_mbpp_res['passed']}/{base_mbpp_res['total']})",
        flush=True,
    )

    for r in range(1, args.rounds + 1):
        round_dir = si_dir / f"round_{r}"
        round_dir.mkdir(parents=True, exist_ok=True)
        done_marker = round_dir / "done.json"
        if done_marker.exists():
            info = json.loads(done_marker.read_text(encoding="utf-8"))
            print(f"[Rodada {r}] Já concluída anteriormente ({info}); pulando.", flush=True)
            if best_ckpt.exists():
                current_ckpt = best_ckpt
            continue

        print(f"\n==================== RODADA {r}/{args.rounds} ====================", flush=True)
        challenges = load_curriculum_challenges(
            round_idx=r,
            limit=args.challenges_per_round,
            extra_forbidden=forbidden_mbpp,
        )
        print(f"[Rodada {r}] Desafios carregados: {len(challenges)}", flush=True)
        if not challenges:
            break

        export_model(current_ckpt, tok_path, tmp_eval_dir, precision="fp16")
        engine = LloaveceEngine(tmp_eval_dir, device="auto")

        rollout_state_path = round_dir / "rollout_progress.json"
        if rollout_state_path.exists():
            saved = json.loads(rollout_state_path.read_text(encoding="utf-8"))
            start_idx = int(saved.get("completed", 0))
            rft_examples: list[dict] = list(saved.get("rft_examples", []))
            dpo_pairs: list[dict] = list(saved.get("dpo_pairs", []))
            solved_direct = int(saved.get("solved_direct", 0))
            solved_debug = int(saved.get("solved_debug", 0))
            print(f"[Rodada {r}] Retomando rollouts do desafio {start_idx}/{len(challenges)}...", flush=True)
        else:
            start_idx = 0
            rft_examples = []
            dpo_pairs = []
            solved_direct = 0
            solved_debug = 0

        for idx, ch in enumerate(challenges[start_idx:], start=start_idx + 1):
            prompt_msgs = [
                {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Solve the following Python programming task. "
                        "Think step by step inside <|thought|>...<|/thought|> and provide clean Python code inside ```python ... ```.\n\n"
                        f"{ch.prompt}"
                    ),
                },
            ]
            raw_candidates = engine.chat_batch(
                prompt_msgs,
                num_samples=args.k,
                max_new_tokens=384,
                temperature=0.6,
                repetition_penalty=1.12,
            )
            codes = [extract_python_code(c, prompt="") for c in raw_candidates]
            results = evaluate_candidates_parallel(codes, ch.tests, timeout=3, max_workers=min(8, args.k))

            wins = [raw_candidates[i] for i, res in enumerate(results) if res.passed]
            losses = [raw_candidates[i] for i, res in enumerate(results) if not res.passed]

            if wins:
                solved_direct += 1
                for w in wins[:2]:
                    rft_examples.append(
                        {"messages": prompt_msgs + [{"role": "assistant", "content": w}]}
                    )
                if losses:
                    dpo_pairs.append({"prompt": prompt_msgs, "chosen": wins[0], "rejected": losses[0]})
            elif args.auto_debug:
                debug_idx = next((i for i, res in enumerate(results) if not res.syntax_error), 0)
                failed_reply = raw_candidates[debug_idx]
                tb = results[debug_idx].feedback
                debug_msgs = prompt_msgs + [
                    {"role": "assistant", "content": failed_reply},
                    {
                        "role": "user",
                        "content": (
                            f"Your code failed the unit tests with the following error:\n```\n{tb}\n```\n"
                            "Analyze the bug inside <|thought|>...<|/thought|> and output the corrected Python code inside ```python ... ```."
                        ),
                    },
                ]
                repaired = engine.chat(debug_msgs, max_new_tokens=384, temperature=0.3, repetition_penalty=1.12)
                rep_code = extract_python_code(repaired, prompt="")
                rep_res = evaluate_candidates_parallel([rep_code], ch.tests, timeout=3, max_workers=1)[0]
                if rep_res.passed:
                    solved_debug += 1
                    rft_examples.append(
                        {"messages": debug_msgs + [{"role": "assistant", "content": repaired}]}
                    )
                    dpo_pairs.append({"prompt": debug_msgs, "chosen": repaired, "rejected": failed_reply})

            if idx % 20 == 0 or idx == len(challenges):
                rollout_state_path.write_text(
                    json.dumps(
                        {
                            "completed": idx,
                            "rft_examples": rft_examples,
                            "dpo_pairs": dpo_pairs,
                            "solved_direct": solved_direct,
                            "solved_debug": solved_debug,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                print(
                    f"  [Rollout {idx}/{len(challenges)}] diretos={solved_direct} | auto_debug={solved_debug} | dpo_pairs={len(dpo_pairs)}",
                    flush=True,
                )

        if not rft_examples:
            print(f"[Rodada {r}] Nenhuma solução aprovada no sandbox; encerrando.")
            break

        # Mistura com 50% Experience Replay limpo (1:1 contra esquecimento)
        replay_target = max(1, len(rft_examples))
        replay_items = _sample_clean_replay(replay_src, replay_target, seed=42 + r)
        all_rft = rft_examples + replay_items
        random.Random(42 + r).shuffle(all_rft)

        round_dir = si_dir / f"round_{r}"
        round_dir.mkdir(parents=True, exist_ok=True)
        rft_jsonl = round_dir / "rft.jsonl"
        rft_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_rft) + "\n", encoding="utf-8")

        # 5A. RFT (teto automático de 2 épocas com LR suave para evitar memorização)
        eff_rft_batch = 32
        rft_epochs_cap = max(6, 2 * math.ceil(len(all_rft) / eff_rft_batch))
        actual_rft_steps = min(args.rft_steps, rft_epochs_cap)
        print(f"[Rodada {r}] Treinando RFT ({len(all_rft)} exemplos, {actual_rft_steps} passos)...", flush=True)
        rft_model = load_model_from_checkpoint(current_ckpt)
        ds_rft = SFTDataset(rft_jsonl, tok, seq_len=min(2048, rft_model.config.max_seq_len))
        rft_ckpt = train_model(
            rft_model,
            ds_rft,
            TrainConfig(
                output_dir=str(round_dir / "rft_ckpt"),
                batch_size=4,
                grad_accum_steps=8,
                learning_rate=1.2e-5,
                min_lr=3e-6,
                warmup_steps=max(2, actual_rft_steps // 4),
                max_steps=actual_rft_steps,
                save_every=args.save_every,
                log_every=max(1, min(5, actual_rft_steps // 3)),
                lr_schedule="cosine",
                gradient_checkpointing=not args.no_grad_ckpt,
            ),
        )

        next_ckpt = rft_ckpt
        # 5B. DPO (teto automático de 2 épocas com âncora KL no modelo pré-rodada)
        if len(dpo_pairs) >= 16:
            dpo_jsonl = round_dir / "dpo.jsonl"
            dpo_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_pairs) + "\n", encoding="utf-8")
            ds_dpo = DPOPairDataset(dpo_jsonl, tok, seq_len=min(2048, rft_model.config.max_seq_len))
            if len(ds_dpo) >= 8:
                eff_dpo_batch = 16
                dpo_epochs_cap = max(4, 2 * math.ceil(len(ds_dpo) / eff_dpo_batch))
                actual_dpo_steps = min(args.dpo_steps, dpo_epochs_cap)
                print(f"[Rodada {r}] Treinando DPO ({len(ds_dpo)} pares, {actual_dpo_steps} passos)...", flush=True)
                policy = load_model_from_checkpoint(rft_ckpt)
                ref = load_model_from_checkpoint(current_ckpt)
                next_ckpt = train_dpo(
                    policy,
                    ref,
                    ds_dpo,
                    DPOConfig(
                        output_dir=str(round_dir / "dpo_ckpt"),
                        beta=0.1,
                        batch_size=2,
                        grad_accum_steps=8,
                        learning_rate=5e-6,
                        min_lr=1e-6,
                        warmup_steps=max(1, actual_dpo_steps // 4),
                        max_steps=actual_dpo_steps,
                        save_every=args.save_every,
                        log_every=max(1, min(5, actual_dpo_steps // 3)),
                        gradient_checkpointing=not args.no_grad_ckpt,
                    ),
                )

        # 6. Gate de Avaliação Honesta (total de acertos combinados Lloavece-Eval + MBPP)
        export_model(next_ckpt, tok_path, tmp_eval_dir, precision="fp16")
        eval_eng = LloaveceEngine(tmp_eval_dir, device="auto")
        llv_res = evaluate_model(eval_eng)
        llv_score = float(llv_res["pass_at_1"])
        mbpp_res = evaluate_model(eval_eng, tasks=mbpp_tasks) if mbpp_tasks else {"passed": 0, "total": 0, "pass_at_1": 0.0}
        mbpp_score = float(mbpp_res["pass_at_1"])
        total_passed = int(llv_res["passed"]) + int(mbpp_res["passed"])
        print(
            f"[Rodada {r} Placar] Lloavece-Eval={llv_score:.2%} ({llv_res['passed']}/{llv_res['total']}) "
            f"| MBPP={mbpp_score:.2%} ({mbpp_res['passed']}/{mbpp_res['total']}) | total={total_passed}",
            flush=True,
        )

        if total_passed >= best_total_passed and llv_score >= best_score * 0.5:
            best_score = max(best_score, llv_score)
            best_mbpp = max(best_mbpp, mbpp_score)
            best_total_passed = total_passed
            current_ckpt = next_ckpt
            shutil.copy2(next_ckpt, best_ckpt)
            export_dir = drive / "exported" / "Lloavece-Koder-fp16"
            export_model(best_ckpt, tok_path, export_dir, precision="fp16")
            print(f"[Rodada {r}] Promovido para best.pt e exportado em {export_dir}!", flush=True)
        else:
            print(f"[Rodada {r}] Sem melhora no gate; mantendo best.pt anterior para próxima rodada.", flush=True)
            current_ckpt = best_ckpt

        done_marker.write_text(
            json.dumps({"llv_score": llv_score, "mbpp_score": mbpp_score}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
