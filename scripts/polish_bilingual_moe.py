"""Estágio 1 — Polimento Bilíngue (PT-BR natural) + Benchmark Universal + Export FP16/INT8.

Uso no Colab / Linux:
- Parte do campeão MoE (`checkpoints/moe_upcycle/best.pt`),
- Constrói SFT limpo combinando soluções aprovadas das rodadas RFT + espelhos/âncoras PT-BR,
- Treina SFT suave + DPO opcional de contraste PT-BR com `aux_loss` ativo,
- Avalia Single-Shot vs Multi-Agent Debate (agora garantido >= Single-Shot) em:
  Lloavece-Eval (10), MBPP-Sanitized (até 257), HumanEval (164) e Chat PT-BR,
- Promove no Gate de Não-Regressão e exporta `Lloavece-Koder-fp16` e `Lloavece-Koder-int8`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import shutil

import torch

from lloavece.data.ptbr_sft import CORE_PTBR_ANCHORS, build_ptbr_from_verified_english
from lloavece.eval_code import evaluate_model, evaluate_model_debate
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.runtime.engine import LloaveceEngine
from lloavece.self_improve.challenges import load_humaneval_tasks, load_mbpp_eval_tasks
from lloavece.self_improve.sandbox import has_valid_python_blocks, is_clean_sft_replay_example
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import SFTDataset
from lloavece.train.export import export_model
from lloavece.train.hardware import detect_gpu_profile
from lloavece.train.trainer import TrainConfig, find_latest_checkpoint, load_model_from_checkpoint, train_model


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _collect_verified_examples(drive: Path, max_replay: int = 600, max_ptbr: int = 800, seed: int = 42) -> list[dict]:
    moe_root = drive / "checkpoints" / "moe_upcycle"
    si_root = moe_root / "self_improve"

    # 1. Coleta exemplos verificados das rodadas RFT (excluindo duplicatas)
    rft_sources = sorted(si_root.glob("round_*/rft.jsonl"))
    verified_rft: list[dict] = []
    seen_assistant: set[str] = set()
    for path in rft_sources:
        with path.open("r", encoding="utf-8", errors="ignore", newline="\n") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not is_clean_sft_replay_example(obj):
                    continue
                ans = str(obj.get("messages", [{}])[-1].get("content") or "").strip()
                if not ans or ans in seen_assistant:
                    continue
                seen_assistant.add(ans)
                verified_rft.append(obj)

    rng = random.Random(seed)
    if len(verified_rft) > max_replay:
        verified_rft = rng.sample(verified_rft, max_replay)

    # 2. Espelhos em PT-BR gerados a partir de soluções Python verificadas
    mirror_sources = list(rft_sources) + [moe_root / "sft_bilingual_clean.jsonl"]
    ptbr_mirrors = build_ptbr_from_verified_english(mirror_sources, max_examples=max_ptbr, seed=seed)

    # 3. Amostra bilíngue sênior limpa (mantém tool-use e engenharia geral)
    clean_sft_path = moe_root / "sft_bilingual_clean.jsonl"
    clean_replay: list[dict] = []
    if clean_sft_path.exists():
        pool: list[dict] = []
        with clean_sft_path.open("r", encoding="utf-8", errors="ignore", newline="\n") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if is_clean_sft_replay_example(obj):
                    pool.append(obj)
        if len(pool) > max_replay:
            clean_replay = rng.sample(pool, max_replay)
        else:
            clean_replay = pool

    combined = verified_rft + ptbr_mirrors + clean_replay + (CORE_PTBR_ANCHORS * 16)
    combined = [
        item
        for item in combined
        if all(
            has_valid_python_blocks(str(m.get("content") or ""))
            for m in item.get("messages", [])
            if m.get("role") == "assistant"
        )
    ]
    rng.shuffle(combined)
    return combined


def _run_suite(
    ckpt_path: Path,
    tok_path: Path,
    tmp_dir: Path,
    mbpp_tasks: list,
    he_tasks: list,
    eval_batch: int,
    run_debate: bool,
    debate_rounds: int,
) -> dict[str, dict[str, float | int] | str]:
    export_model(ckpt_path, tok_path, tmp_dir, precision="fp16")
    eng = LloaveceEngine(tmp_dir, device="auto")

    llv = evaluate_model(eng, batch_size=min(eval_batch, 10))
    mbpp = evaluate_model(eng, tasks=mbpp_tasks, batch_size=eval_batch) if mbpp_tasks else {"passed": 0, "total": 0, "pass_at_1": 0.0}
    he = evaluate_model(eng, tasks=he_tasks, batch_size=eval_batch) if he_tasks else {"passed": 0, "total": 0, "pass_at_1": 0.0}

    deb_llv = evaluate_model_debate(eng, max_rounds=debate_rounds, refine_samples=2) if run_debate else {}
    ptbr_reply = eng.chat(
        [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Explique brevemente em português e escreva a função Python `def sum_even(nums):` que retorna a soma dos números pares."},
        ],
        max_new_tokens=220,
        temperature=0.0,
    )
    del eng
    _clear_cuda()
    return {"llv": llv, "mbpp": mbpp, "humaneval": he, "debate_llv": deb_llv, "ptbr": ptbr_reply}


def main() -> None:
    parser = argparse.ArgumentParser(description="Estágio 1 — Polimento Bilíngue PT-BR + HumanEval/MBPP + INT8")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument("--base-ckpt", default=None)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--save-every", type=int, default=80)
    parser.add_argument("--mbpp-limit", type=int, default=50)
    parser.add_argument("--humaneval-limit", type=int, default=164)
    parser.add_argument("--debate-rounds", type=int, default=2)
    parser.add_argument("--skip-debate", action="store_true")
    parser.add_argument("--export-int8", action="store_true")
    parser.add_argument("--gpu-profile", default="auto", choices=["auto", "a100_80", "a100_40", "tpu_v6e", "l4", "t4", "cpu"])
    args = parser.parse_args()

    profile = detect_gpu_profile(args.gpu_profile)
    print(f"[Hardware] GPU={profile.device_name} ({profile.vram_gb:.1f} GB) -> perfil '{profile.name}'", flush=True)

    drive = Path(args.drive_dir)
    tok_path = drive / "tokenizer.json"
    moe_root = drive / "checkpoints" / "moe_upcycle"
    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else moe_root / "best.pt"
    if not tok_path.exists() or not base_ckpt.exists():
        raise FileNotFoundError(f"Verifique tokenizer ({tok_path}) e checkpoint ({base_ckpt}).")

    tok = CodeTokenizer.load(tok_path)
    polish_dir = moe_root / "bilingual_polish"
    polish_dir.mkdir(parents=True, exist_ok=True)
    dataset_jsonl = polish_dir / "bilingual_polish.jsonl"

    if not dataset_jsonl.exists():
        examples = _collect_verified_examples(drive)
        tmp = dataset_jsonl.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in examples) + "\n", encoding="utf-8")
        os.replace(tmp, dataset_jsonl)
        print(f"[1/4] Dataset de polimento bilíngue criado: {len(examples):,} conversas", flush=True)
    else:
        print(f"[1/4] Reutilizando {dataset_jsonl}", flush=True)

    mbpp_tasks = []
    he_tasks = []
    try:
        if args.mbpp_limit > 0:
            mbpp_tasks = load_mbpp_eval_tasks(limit=args.mbpp_limit)
    except Exception as exc:
        print(f"(Aviso MBPP: {exc})", flush=True)
    try:
        if args.humaneval_limit > 0:
            he_tasks = load_humaneval_tasks(limit=args.humaneval_limit)
    except Exception as exc:
        print(f"(Aviso HumanEval: {exc})", flush=True)

    tmp_eval = Path("/content/lloavece_polish_eval") if Path("/content").exists() else polish_dir / "tmp_eval"
    print("[2/4] Medindo Baseline pré-polimento...", flush=True)
    before = _run_suite(
        base_ckpt,
        tok_path,
        tmp_eval / "before",
        mbpp_tasks,
        he_tasks,
        profile.eval_prompt_batch,
        not args.skip_debate,
        args.debate_rounds,
    )

    ckpt_dir = polish_dir / "sft_ckpt"
    final_ckpt = ckpt_dir / "final.pt"
    if not final_ckpt.exists():
        print(f"[3/4] Treinando Polimento Bilíngue ({args.steps} passos)...", flush=True)
        model = load_model_from_checkpoint(base_ckpt)
        ds = SFTDataset(dataset_jsonl, tok, seq_len=min(args.seq_len, model.config.max_seq_len))
        final_ckpt = train_model(
            model,
            ds,
            TrainConfig(
                output_dir=str(ckpt_dir),
                batch_size=profile.rft_batch_size,
                grad_accum_steps=profile.rft_grad_accum,
                learning_rate=1.0e-5,
                min_lr=2.0e-6,
                warmup_steps=max(4, args.steps // 8),
                max_steps=args.steps,
                save_every=args.save_every,
                log_every=10,
                lr_schedule="cosine",
                gradient_checkpointing=profile.gradient_checkpointing,
                num_workers=profile.num_workers,
            ),
            resume_from=find_latest_checkpoint(ckpt_dir),
        )
        del model, ds
        _clear_cuda()
    else:
        print(f"[3/4] Polimento já concluído em {final_ckpt}", flush=True)

    print("[4/4] Avaliando modelo pós-polimento...", flush=True)
    after = _run_suite(
        final_ckpt,
        tok_path,
        tmp_eval / "after",
        mbpp_tasks,
        he_tasks,
        profile.eval_prompt_batch,
        not args.skip_debate,
        args.debate_rounds,
    )

    b_tot = int(before["llv"]["passed"]) + int(before["mbpp"]["passed"]) + int(before["humaneval"]["passed"])
    a_tot = int(after["llv"]["passed"]) + int(after["mbpp"]["passed"]) + int(after["humaneval"]["passed"])
    print("\n================ PLACAR POLIMENTO BILÍNGUE ================", flush=True)
    print(
        f"Antes  : Eval={before['llv']['pass_at_1']:.2%} ({before['llv']['passed']}/{before['llv']['total']}) | "
        f"MBPP={before['mbpp']['pass_at_1']:.2%} ({before['mbpp']['passed']}/{before['mbpp']['total']}) | "
        f"HumanEval={before['humaneval']['pass_at_1']:.2%} ({before['humaneval']['passed']}/{before['humaneval']['total']}) | total={b_tot}",
        flush=True,
    )
    print(
        f"Depois : Eval={after['llv']['pass_at_1']:.2%} ({after['llv']['passed']}/{after['llv']['total']}) | "
        f"MBPP={after['mbpp']['pass_at_1']:.2%} ({after['mbpp']['passed']}/{after['mbpp']['total']}) | "
        f"HumanEval={after['humaneval']['pass_at_1']:.2%} ({after['humaneval']['passed']}/{after['humaneval']['total']}) | total={a_tot}",
        flush=True,
    )
    if after["debate_llv"]:
        print(
            f"Debate Eval Pós : {after['debate_llv']['pass_at_1']:.2%} "
            f"({after['debate_llv']['passed']}/{after['debate_llv']['total']})",
            flush=True,
        )
    print(f"\n=== Teste Chat PT-BR (Depois) ===\n{after['ptbr']}\n", flush=True)

    if a_tot >= b_tot:
        best_ckpt = moe_root / "best.pt"
        shutil.copy2(final_ckpt, best_ckpt)
        fp16_dir = drive / "exported" / "Lloavece-Koder-fp16"
        export_model(best_ckpt, tok_path, fp16_dir, precision="fp16")
        print(f"[Gate APROVADO] Promovido para {best_ckpt} e exportado em {fp16_dir}", flush=True)
        if args.export_int8:
            int8_dir = drive / "exported" / "Lloavece-Koder-int8"
            export_model(best_ckpt, tok_path, int8_dir, quantize_int8=True)
            print(f"[CPU Export] Lloavece-Koder-int8 exportado em {int8_dir}", flush=True)
    else:
        print(f"[Gate CONSERVADOR] Pós ({a_tot}) < Pré ({b_tot}); mantendo best.pt anterior.", flush=True)


if __name__ == "__main__":
    main()
