"""Ajuste fino cirúrgico para corrigir PT-BR mantendo 100% dos acertos de código (SFT limpo + DPO).

Estratégia:
1. Descarta HF PT-BR ruidoso por padrão (`--ptbr-hf-samples 0`).
2. Usa APENAS espelhos PT-BR de código Python 100% verificado + âncoras PT-BR + 50% Replay limpo (~2 épocas).
3. Gera pares DPO contrastivos diretamente contra o vício `se ...` (`chosen=Python real`, `rejected=saída com 'se'`).
4. Valida no Gate (`Lloavece-Eval + MBPP-Sanitized`) antes de promover para `best.pt` e `Lloavece-Koder-fp16`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil

from lloavece.data.ptbr_sft import CORE_PTBR_ANCHORS, build_ptbr_from_verified_english
from lloavece.data.v2_sources import export_ptbr_coding_sft
from lloavece.eval_code import evaluate_model
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.runtime.engine import LloaveceEngine
from lloavece.self_improve.challenges import load_mbpp_eval_tasks
from lloavece.self_improve.sandbox import has_valid_python_blocks, is_clean_sft_replay_example
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import SFTDataset
from lloavece.train.dpo import DPOConfig, DPOPairDataset, train_dpo
from lloavece.train.export import export_model
from lloavece.train.trainer import TrainConfig, load_model_from_checkpoint, train_model


def _collect_clean_examples(paths: list[Path], limit: int, seed: int = 42) -> list[dict]:
    items: list[dict] = []
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="ignore", newline="\n") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if is_clean_sft_replay_example(obj):
                    items.append(obj)
    rng = random.Random(seed)
    if len(items) > limit:
        return rng.sample(items, limit)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Correção cirúrgica de PT-BR (Espelhos verificados + DPO)")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument("--base-ckpt", default=None, help="Padrão: <drive>/checkpoints/self_improve/best.pt")
    parser.add_argument("--ptbr-hf-samples", type=int, default=0, help="0 = pula HF PT-BR ruidoso")
    parser.add_argument("--ptbr-mirror-samples", type=int, default=1200)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--dpo-steps", type=int, default=12)
    parser.add_argument("--mbpp-limit", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    args = parser.parse_args()

    drive = Path(args.drive_dir)
    tok_path = drive / "tokenizer.json"
    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else drive / "checkpoints" / "self_improve" / "best.pt"
    if not base_ckpt.exists():
        base_ckpt = drive / "checkpoints" / "v2_sft" / "final.pt"

    tok = CodeTokenizer.load(tok_path)
    fix_dir = drive / "checkpoints" / "ptbr_fix_v2"
    fix_dir.mkdir(parents=True, exist_ok=True)

    # 1. Montar dataset PT-BR limpo (sem HF ruidoso por padrão)
    sft_ptbr_jsonl = fix_dir / "sft_ptbr_clean.jsonl"
    hf_items: list[dict] = []
    if args.ptbr_hf_samples > 0:
        raw_hf_ptbr = fix_dir / "hf_ptbr_filtered.jsonl"
        if not raw_hf_ptbr.exists():
            export_ptbr_coding_sft(raw_hf_ptbr, max_samples=args.ptbr_hf_samples)
        hf_items = _collect_clean_examples([raw_hf_ptbr], limit=args.ptbr_hf_samples)

    rft_sources = [
        drive / "checkpoints" / "self_improve" / f"round_{r}" / "rft.jsonl"
        for r in (1, 2, 3)
    ] + [drive / "data" / "sft_v2.jsonl"]

    mirror_items = build_ptbr_from_verified_english(rft_sources, max_examples=args.ptbr_mirror_samples)
    ptbr_total = (CORE_PTBR_ANCHORS * 8) + mirror_items + hf_items
    replay_items = _collect_clean_examples(rft_sources, limit=max(300, len(ptbr_total)))
    combined = ptbr_total + replay_items
    combined = [
        x
        for x in combined
        if all(
            has_valid_python_blocks(str(m.get("content") or ""))
            for m in x.get("messages", [])
            if m.get("role") == "assistant"
        )
    ]
    random.Random(42).shuffle(combined)
    sft_ptbr_jsonl.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in combined) + "\n",
        encoding="utf-8",
    )
    print(f"[1/4] Dataset PT-BR limpo: {len(combined)} exemplos ({len(ptbr_total)} PT-BR + {len(replay_items)} Replay)")

    # 2. Baseline + coleta de pares DPO contrastivos contra 'se'
    tmp_eval = Path("/content/lloavece_ptbr_eval") if Path("/content").exists() else fix_dir / "tmp_eval"
    try:
        mbpp_tasks = load_mbpp_eval_tasks(limit=args.mbpp_limit)
    except Exception:
        mbpp_tasks = []

    export_model(base_ckpt, tok_path, tmp_eval, precision="fp16")
    base_eng = LloaveceEngine(tmp_eval, device="auto")
    base_llv = evaluate_model(base_eng)
    base_mbpp = evaluate_model(base_eng, tasks=mbpp_tasks) if mbpp_tasks else {"passed": 0, "total": 0, "pass_at_1": 0.0}
    base_total = int(base_llv["passed"]) + int(base_mbpp["passed"])
    print(
        f"[2/4 Baseline] Lloavece-Eval={base_llv['pass_at_1']:.2%} ({base_llv['passed']}/{base_llv['total']}) "
        f"| MBPP={base_mbpp['pass_at_1']:.2%} ({base_mbpp['passed']}/{base_mbpp['total']})",
        flush=True,
    )

    dpo_pairs: list[dict] = []
    probe_pool = CORE_PTBR_ANCHORS + mirror_items[:36]
    for ex in probe_pool:
        msgs = ex["messages"][:-1]
        chosen = ex["messages"][-1]["content"]
        pred = base_eng.chat(msgs, max_new_tokens=200, temperature=0.0, repetition_penalty=1.12)
        if pred.strip() != chosen.strip() and not has_valid_python_blocks(pred):
            dpo_pairs.append({"prompt": msgs, "chosen": chosen, "rejected": pred})
        elif "se " in pred and "if " in chosen:
            dpo_pairs.append({"prompt": msgs, "chosen": chosen, "rejected": pred})
    print(f"[2/4] Pares DPO contrastivos contra pseudocódigo 'se': {len(dpo_pairs)}", flush=True)

    # 3. SFT limpo (~2 épocas) + DPO contra 'se'
    model = load_model_from_checkpoint(base_ckpt)
    ds = SFTDataset(sft_ptbr_jsonl, tok, seq_len=min(2048, model.config.max_seq_len))
    eff_batch = 32
    steps = min(args.max_steps, max(20, 2 * math.ceil(len(ds) / eff_batch)))
    print(f"[3/4] Rodando SFT PT-BR ({len(ds)} exemplos, {steps} passos)...", flush=True)
    sft_ckpt = train_model(
        model,
        ds,
        TrainConfig(
            output_dir=str(fix_dir / "sft_ckpt"),
            batch_size=4,
            grad_accum_steps=8,
            learning_rate=1.5e-5,
            min_lr=2e-6,
            warmup_steps=max(4, steps // 5),
            max_steps=steps,
            save_every=args.save_every,
            log_every=max(1, min(10, steps // 5)),
            lr_schedule="cosine",
            gradient_checkpointing=not args.no_grad_ckpt,
        ),
    )

    final_ckpt = sft_ckpt
    if len(dpo_pairs) >= 8 and args.dpo_steps > 0:
        dpo_jsonl = fix_dir / "dpo_ptbr.jsonl"
        dpo_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_pairs) + "\n", encoding="utf-8")
        ds_dpo = DPOPairDataset(dpo_jsonl, tok, seq_len=min(2048, model.config.max_seq_len))
        if len(ds_dpo) >= 4:
            print(f"[3/4] Rodando DPO contra 'se' ({len(ds_dpo)} pares, {args.dpo_steps} passos)...", flush=True)
            policy = load_model_from_checkpoint(sft_ckpt)
            ref = load_model_from_checkpoint(base_ckpt)
            final_ckpt = train_dpo(
                policy,
                ref,
                ds_dpo,
                DPOConfig(
                    output_dir=str(fix_dir / "dpo_ckpt"),
                    beta=0.1,
                    batch_size=2,
                    grad_accum_steps=4,
                    learning_rate=6e-6,
                    min_lr=1e-6,
                    warmup_steps=2,
                    max_steps=args.dpo_steps,
                    save_every=args.save_every,
                    log_every=3,
                    gradient_checkpointing=not args.no_grad_ckpt,
                ),
            )

    # 4. Validação final + Gate
    export_model(final_ckpt, tok_path, tmp_eval, precision="fp16")
    new_eng = LloaveceEngine(tmp_eval, device="auto")
    new_llv = evaluate_model(new_eng)
    new_mbpp = evaluate_model(new_eng, tasks=mbpp_tasks) if mbpp_tasks else {"passed": 0, "total": 0, "pass_at_1": 0.0}
    new_total = int(new_llv["passed"]) + int(new_mbpp["passed"])

    print("\n=== Teste Chat PT-BR (pós-ajuste) ===")
    pt_ans = new_eng.chat(
        [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Escreva uma função Python sum_even(nums) que retorna a soma dos números pares."},
        ],
        max_new_tokens=200,
        temperature=0.0,
    )
    print(pt_ans)
    print(
        f"\n[4/4 Placar] Lloavece-Eval={new_llv['pass_at_1']:.2%} ({new_llv['passed']}/{new_llv['total']}) "
        f"| MBPP={new_mbpp['pass_at_1']:.2%} ({new_mbpp['passed']}/{new_mbpp['total']})",
        flush=True,
    )

    if new_total >= base_total and float(new_llv["pass_at_1"]) >= float(base_llv["pass_at_1"]) * 0.75:
        export_dir = drive / "exported" / "Lloavece-Koder-fp16"
        export_model(final_ckpt, tok_path, export_dir, precision="fp16")
        shutil.copy2(final_ckpt, drive / "checkpoints" / "self_improve" / "best.pt")
        print(f"Promovido e exportado para {export_dir}!", flush=True)
    else:
        print("Gate preservou o modelo anterior (sem regressão).", flush=True)


if __name__ == "__main__":
    main()
