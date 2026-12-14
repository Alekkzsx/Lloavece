"""Estágio 2 — Expansão de Contexto 2048 -> 8192 (RoPE ABF) + Trajetórias SWE Multi-Turno.

Etapas:
1. Expande `max_seq_len` para `8192` e `rope_theta` para `500000.0` sem perda de pesos (`init_8k.pt`).
2. Executa Continual Pretraining longo em `pretrain_v2.bin` (`seq_len=8192`, com gradient checkpointing).
3. Executa SFT Multi-Turno focado em Engenharia de Software (`sft_senior.jsonl` + `sft_bilingual_clean.jsonl`
   filtrados) até `4096`–`8192` tokens e valida não-regressão antes de promover.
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

from lloavece.eval_code import evaluate_model
from lloavece.model.moe_upcycle import expand_context_window
from lloavece.runtime.engine import LloaveceEngine
from lloavece.self_improve.challenges import load_mbpp_eval_tasks
from lloavece.self_improve.sandbox import has_valid_python_blocks, is_clean_sft_replay_example
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import BinaryTokenDataset, SFTDataset
from lloavece.train.export import export_model
from lloavece.train.hardware import detect_gpu_profile
from lloavece.train.trainer import TrainConfig, find_latest_checkpoint, load_model_from_checkpoint, train_model


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_swe_long_sft(drive: Path, out_jsonl: Path, seed: int = 42) -> int:
    sources = [
        drive / "checkpoints" / "moe_upcycle" / "bilingual_polish" / "bilingual_polish.jsonl",
        drive / "checkpoints" / "moe_upcycle" / "sft_bilingual_clean.jsonl",
        drive / "data" / "sft_senior.jsonl",
    ]
    items: list[dict] = []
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
                    msgs = obj.get("messages", [])
                    if all(
                        has_valid_python_blocks(str(m.get("content") or ""))
                        for m in msgs
                        if m.get("role") == "assistant"
                    ):
                        items.append(obj)
    random.Random(seed).shuffle(items)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    os.replace(tmp, out_jsonl)
    return len(items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estágio 2 — Expansão RoPE 2048->8192 + CPT/SFT SWE")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument("--base-ckpt", default=None)
    parser.add_argument("--target-seq-len", type=int, default=8192)
    parser.add_argument("--rope-theta", type=float, default=500000.0)
    parser.add_argument("--cpt-steps", type=int, default=600)
    parser.add_argument("--sft-steps", type=int, default=400)
    parser.add_argument("--sft-seq-len", type=int, default=4096)
    parser.add_argument("--save-every", type=int, default=150)
    parser.add_argument("--mbpp-limit", type=int, default=20)
    parser.add_argument("--gpu-profile", default="auto", choices=["auto", "a100_80", "a100_40", "tpu_v6e", "l4", "t4", "cpu"])
    args = parser.parse_args()

    profile = detect_gpu_profile(args.gpu_profile)
    # Em seq_len=8192, mantemos microbatch reduzido e gradient_checkpointing=True para zero risco de OOM
    long_bs = 4 if profile.name == "tpu_v6e" else (2 if profile.name == "a100_80" else 1)
    long_accum = max(1, 32 // long_bs)
    print(
        f"[Hardware 8K] GPU={profile.device_name} -> cpt_batch={long_bs}x{long_accum} (seq={args.target_seq_len})",
        flush=True,
    )

    drive = Path(args.drive_dir)
    tok_path = drive / "tokenizer.json"
    pretrain_bin = drive / "pretrain_v2.bin"
    moe_root = drive / "checkpoints" / "moe_upcycle"
    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else moe_root / "best.pt"

    for req, label in [(tok_path, "tokenizer.json"), (pretrain_bin, "pretrain_v2.bin"), (base_ckpt, "base_ckpt")]:
        if not req.exists():
            raise FileNotFoundError(f"{label} não encontrado em {req}")

    tok = CodeTokenizer.load(tok_path)
    ctx_root = moe_root / f"context_{args.target_seq_len}"
    ctx_root.mkdir(parents=True, exist_ok=True)

    init_8k = ctx_root / "init_8k.pt"
    if not init_8k.exists():
        print(f"[1/4] Expandindo RoPE {args.target_seq_len} (theta={args.rope_theta:g})...", flush=True)
        expand_context_window(base_ckpt, init_8k, new_max_seq_len=args.target_seq_len, new_rope_theta=args.rope_theta)
    else:
        print(f"[1/4] Reutilizando {init_8k}", flush=True)

    cpt_dir = ctx_root / "cpt_8k"
    cpt_final = cpt_dir / "final.pt"
    if not cpt_final.exists():
        print(f"[2/4] CPT Longo ({args.cpt_steps} passos, seq_len={args.target_seq_len})...", flush=True)
        model = load_model_from_checkpoint(init_8k)
        ds_pre = BinaryTokenDataset(pretrain_bin, seq_len=args.target_seq_len, vocab_size=tok.vocab_size)
        cpt_final = train_model(
            model,
            ds_pre,
            TrainConfig(
                output_dir=str(cpt_dir),
                batch_size=long_bs,
                grad_accum_steps=long_accum,
                learning_rate=3.0e-5,
                min_lr=5.0e-6,
                warmup_steps=max(10, args.cpt_steps // 10),
                max_steps=args.cpt_steps,
                save_every=args.save_every,
                log_every=10,
                lr_schedule="cosine",
                gradient_checkpointing=(profile.name != "tpu_v6e" or args.sft_seq_len >= 8192),
                num_workers=profile.num_workers,
            ),
            resume_from=find_latest_checkpoint(cpt_dir),
        )
        del model, ds_pre
        _clear_cuda()
    else:
        print(f"[2/4] CPT 8K já concluído em {cpt_final}", flush=True)

    swe_jsonl = ctx_root / "sft_swe_long.jsonl"
    if not swe_jsonl.exists():
        n_sft = _build_swe_long_sft(drive, swe_jsonl)
        print(f"[3/4] Dataset SFT SWE montado: {n_sft:,} conversas", flush=True)
    else:
        print(f"[3/4] Reutilizando {swe_jsonl}", flush=True)

    sft_dir = ctx_root / "sft_8k"
    sft_final = sft_dir / "final.pt"
    if not sft_final.exists():
        print(f"[3/4] Treinando SFT SWE ({args.sft_steps} passos, seq_len={args.sft_seq_len})...", flush=True)
        model = load_model_from_checkpoint(cpt_final)
        ds_sft = SFTDataset(swe_jsonl, tok, seq_len=min(args.sft_seq_len, model.config.max_seq_len))
        sft_final = train_model(
            model,
            ds_sft,
            TrainConfig(
                output_dir=str(sft_dir),
                batch_size=long_bs,
                grad_accum_steps=long_accum,
                learning_rate=1.5e-5,
                min_lr=3.0e-6,
                warmup_steps=max(10, args.sft_steps // 12),
                max_steps=args.sft_steps,
                save_every=args.save_every,
                log_every=10,
                lr_schedule="cosine",
                gradient_checkpointing=(profile.name != "tpu_v6e" or args.sft_seq_len >= 8192),
                num_workers=profile.num_workers,
            ),
            resume_from=find_latest_checkpoint(sft_dir),
        )
        del model, ds_sft
        _clear_cuda()
    else:
        print(f"[3/4] SFT SWE já concluído em {sft_final}", flush=True)

    # Gate de não-regressão antes de promover 8K
    mbpp_tasks = []
    try:
        mbpp_tasks = load_mbpp_eval_tasks(limit=args.mbpp_limit)
    except Exception as exc:
        print(f"(Aviso MBPP: {exc})", flush=True)

    tmp_eval = Path("/content/lloavece_8k_eval") if Path("/content").exists() else ctx_root / "tmp_eval"
    export_model(base_ckpt, tok_path, tmp_eval / "base", precision="fp16")
    b_eng = LloaveceEngine(tmp_eval / "base", device="auto")
    b_llv = evaluate_model(b_eng, batch_size=min(profile.eval_prompt_batch, 10))
    b_mbpp = evaluate_model(b_eng, tasks=mbpp_tasks, batch_size=profile.eval_prompt_batch) if mbpp_tasks else {"passed": 0, "total": 0}
    del b_eng
    _clear_cuda()

    export_model(sft_final, tok_path, tmp_eval / "cand", precision="fp16")
    c_eng = LloaveceEngine(tmp_eval / "cand", device="auto")
    c_llv = evaluate_model(c_eng, batch_size=min(profile.eval_prompt_batch, 10))
    c_mbpp = evaluate_model(c_eng, tasks=mbpp_tasks, batch_size=profile.eval_prompt_batch) if mbpp_tasks else {"passed": 0, "total": 0}
    del c_eng
    _clear_cuda()

    b_tot = int(b_llv["passed"]) + int(b_mbpp["passed"])
    c_tot = int(c_llv["passed"]) + int(c_mbpp["passed"])
    print(f"\n[4/4] Placar 8K: Baseline={b_tot} | Novo 8K={c_tot} (Eval={c_llv['passed']}/{c_llv['total']}, MBPP={c_mbpp['passed']}/{c_mbpp['total']})", flush=True)

    if c_tot >= b_tot:
        best_ckpt = moe_root / "best.pt"
        shutil.copy2(sft_final, best_ckpt)
        fp16_dir = drive / "exported" / "Lloavece-Koder-fp16"
        export_model(best_ckpt, tok_path, fp16_dir, precision="fp16")
        print(f"[Gate APROVADO] Modelo 8K promovido para {best_ckpt} e exportado em {fp16_dir}", flush=True)
    else:
        print(f"[Gate CONSERVADOR] 8K ({c_tot}) < Baseline ({b_tot}); salvo em {sft_final} sem sobrescrever best.pt.", flush=True)


if __name__ == "__main__":
    main()
