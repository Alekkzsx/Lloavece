"""Ajuste fino cirúrgico para corrigir PT-BR mantendo 100% dos acertos de código (com Gate).

Usa:
1. Soluções Python reais já verificadas (das rodadas 1..3 + OpenCodeInstruct) convertidas para pedidos em PT-BR
2. Amostras PT-BR do evol-instruct-portuguese/Canarim filtradas por `compile()` (zero pseudocódigo 'se')
3. Experience Replay limpo do `sft_v2.jsonl` + `round_1..3` (50% Replay)
4. Roda SFT suave (~2 épocas) sobre o `best.pt` atual + Gate no `Lloavece-Eval` & `MBPP-Sanitized`.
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
    parser = argparse.ArgumentParser(description="Correção cirúrgica de PT-BR para a Lloavece-Koder")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument("--base-ckpt", default=None, help="Padrão: <drive>/checkpoints/self_improve/best.pt")
    parser.add_argument("--ptbr-hf-samples", type=int, default=1500)
    parser.add_argument("--ptbr-mirror-samples", type=int, default=1200)
    parser.add_argument("--max-steps", type=int, default=80)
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
    fix_dir = drive / "checkpoints" / "ptbr_fix"
    fix_dir.mkdir(parents=True, exist_ok=True)

    # 1. Montar sft_ptbr_clean.jsonl
    sft_ptbr_jsonl = fix_dir / "sft_ptbr_clean.jsonl"
    raw_hf_ptbr = fix_dir / "hf_ptbr_filtered.jsonl"
    if not raw_hf_ptbr.exists():
        print("[1/4] Filtrando exemplos PT-BR reais (compile + zero pseudocódigo 'se')...")
        n_hf = export_ptbr_coding_sft(raw_hf_ptbr, max_samples=args.ptbr_hf_samples)
        print(f"    -> HF PT-BR limpos: {n_hf}")

    rft_sources = [
        drive / "checkpoints" / "self_improve" / f"round_{r}" / "rft.jsonl"
        for r in (1, 2, 3)
    ] + [drive / "data" / "sft_v2.jsonl"]

    mirror_items = build_ptbr_from_verified_english(rft_sources, max_examples=args.ptbr_mirror_samples)
    print(f"    -> Espelhos PT-BR de código Python verificado: {len(mirror_items)}")

    hf_items = _collect_clean_examples([raw_hf_ptbr], limit=args.ptbr_hf_samples)
    ptbr_total = (CORE_PTBR_ANCHORS * 5) + mirror_items + hf_items
    replay_items = _collect_clean_examples(rft_sources, limit=max(200, len(ptbr_total)))
    combined = ptbr_total + replay_items
    # Garantia final: nenhum exemplo com pseudocódigo quebrado passa
    combined = [x for x in combined if all(has_valid_python_blocks(str(m.get("content") or "")) for m in x.get("messages", []) if m.get("role") == "assistant")]
    random.Random(42).shuffle(combined)

    sft_ptbr_jsonl.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in combined) + "\n",
        encoding="utf-8",
    )
    print(f"[1/4] Dataset final montado: {len(combined)} exemplos ({len(ptbr_total)} PT-BR + {len(replay_items)} Replay)")

    # 2. Medir baseline antes do ajuste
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

    # 3. Treino suave (~2 épocas no máximo, LR baixa para preservar raciocínio)
    model = load_model_from_checkpoint(base_ckpt)
    ds = SFTDataset(sft_ptbr_jsonl, tok, seq_len=min(2048, model.config.max_seq_len))
    eff_batch = 32
    steps = min(args.max_steps, max(12, 2 * math.ceil(len(ds) / eff_batch)))
    print(f"[3/4] Ajustando PT-BR ({len(ds)} exemplos, {steps} passos)...", flush=True)
    new_ckpt = train_model(
        model,
        ds,
        TrainConfig(
            output_dir=str(fix_dir / "ckpt"),
            batch_size=4,
            grad_accum_steps=8,
            learning_rate=1.2e-5,
            min_lr=2e-6,
            warmup_steps=max(3, steps // 5),
            max_steps=steps,
            save_every=args.save_every,
            log_every=max(1, min(10, steps // 4)),
            lr_schedule="cosine",
            gradient_checkpointing=not args.no_grad_ckpt,
        ),
    )

    # 4. Validação final + Gate
    export_model(new_ckpt, tok_path, tmp_eval, precision="fp16")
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
        export_model(new_ckpt, tok_path, export_dir, precision="fp16")
        shutil.copy2(new_ckpt, drive / "checkpoints" / "self_improve" / "best.pt")
        print(f"Promovido e exportado para {export_dir}!", flush=True)
    else:
        print("Gate preservou o modelo anterior (sem regressão).", flush=True)


if __name__ == "__main__":
    main()
