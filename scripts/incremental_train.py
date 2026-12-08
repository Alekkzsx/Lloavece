"""Treinamento incremental Sênior da Lloavece-Koder diretamente em cima do `latest.pt`.

Fluxo:
0. Carrega `latest.pt` (passo 1500, 12 camadas) + mesmo `tokenizer.json`.
1. (Opcional, padrão 24 camadas) Block Expansion (Depth Upscaling) preservando 100% dos logits.
2. Fase A — Warmup de Expansão (camadas originais congeladas, treinando só as camadas novas).
3. Fase B — CPT & Annealing Sênior (todas as camadas descongeladas, Replay 25%, LR decay).
4. Fase C — SFT Sênior Bilíngue (OpenCodeReasoning + OpenCoder Stage 2 + OpenCodeInstruct + SWE-smith + Ferramentas).
5. Exportação INT8 (`Lloavece-Koder-int8`) + Benchmark `Lloavece-Eval` (10 tarefas).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

from lloavece.eval_code import evaluate_model
from lloavece.model.upscale import upscale_checkpoint_depth
from lloavece.runtime.engine import LloaveceEngine
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import BinaryTokenDataset, SFTDataset, build_pretrain_bin
from lloavece.train.export import export_model
from lloavece.train.trainer import TrainConfig, load_model_from_checkpoint, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementação Sênior da Lloavece-Koder sobre o latest.pt")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument(
        "--base-ckpt",
        default=None,
        help="Checkpoint inicial (padrão: <drive>/checkpoints/pretrain_base/latest.pt)",
    )
    parser.add_argument("--target-layers", type=int, default=24, help="Camadas finais via Block Expansion (12, 18 ou 24)")
    parser.add_argument("--warmup-expand-steps", type=int, default=300, help="Passos da Fase A com camadas originais congeladas")
    parser.add_argument("--cpt-steps", type=int, default=1500, help="Passos da Fase B (CPT & Annealing com todas camadas)")
    parser.add_argument("--sft-steps", type=int, default=1500, help="Passos da Fase C (SFT Sênior Bilíngue)")
    parser.add_argument("--seq-len", type=int, default=2048, help="Use 2048 na T4 ou 4096 na A100/L4")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=10)
    args = parser.parse_args()

    drive = Path(args.drive_dir)
    tok_path = drive / "tokenizer.json"
    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else drive / "checkpoints" / "pretrain_base" / "latest.pt"
    senior_jsonl = drive / "data" / "pretrain_senior.jsonl"
    sft_jsonl = drive / "data" / "sft_senior.jsonl"

    if not tok_path.exists():
        raise FileNotFoundError(f"tokenizer.json não encontrado em {tok_path}")
    if not base_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint base não encontrado em {base_ckpt}")
    if not senior_jsonl.exists():
        raise FileNotFoundError(f"pretrain_senior.jsonl não encontrado. Rode scripts/prepare_senior_datasets.py antes.")

    tok = CodeTokenizer.load(tok_path)

    # 1. Tokenização em streaming para pretrain_senior.bin
    senior_bin = drive / "pretrain_senior.bin"
    if not senior_bin.exists():
        print("[1/5] Gerando pretrain_senior.bin em streaming com FIM...")
        total = build_pretrain_bin(senior_jsonl, tok, senior_bin, fim_rate=0.35, filter_quality=False)
        print(f"    -> Total senior+replay: {total:,} tokens")
    else:
        print(f"[1/5] Reutilizando {senior_bin}")

    # 2. Expansão de profundidade (12 -> target_layers) preservando 100% dos logits
    expanded_ckpt = drive / "checkpoints" / f"expanded_{args.target_layers}L" / "init.pt"
    if not expanded_ckpt.exists():
        print(f"[2/5] Aplicando Block Expansion ({base_ckpt.name} -> {args.target_layers} camadas)...")
        _, orig_indices = upscale_checkpoint_depth(base_ckpt, expanded_ckpt, target_layers=args.target_layers)
    else:
        print(f"[2/5] Reutilizando checkpoint expandido em {expanded_ckpt}")
        meta = torch.load(expanded_ckpt, map_location="cpu", weights_only=False)
        orig_indices = list(meta.get("original_layer_indices", []))

    current_ckpt = expanded_ckpt
    model = load_model_from_checkpoint(current_ckpt)
    print(f"    -> {model.config.model_name} ({model.config.n_layers} camadas): {model.count_parameters():,} parâmetros")

    ds_senior = BinaryTokenDataset(
        senior_bin,
        seq_len=min(args.seq_len, model.config.max_seq_len),
        vocab_size=tok.vocab_size,
    )

    # 3. Fase A — Warmup com camadas originais congeladas
    if args.target_layers > len(orig_indices) and args.warmup_expand_steps > 0:
        print(f"[3/5] Fase A (Warmup de Expansão): treinando camadas novas por {args.warmup_expand_steps} passos...")
        phase_a_dir = drive / "checkpoints" / "senior_phase_a_warmup"
        latest_a = phase_a_dir / "latest.pt"
        current_ckpt = train_model(
            model,
            ds_senior,
            TrainConfig(
                output_dir=str(phase_a_dir),
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                learning_rate=2e-4,
                min_lr=1e-4,
                warmup_steps=30,
                max_steps=args.warmup_expand_steps,
                save_every=args.save_every,
                log_every=10,
                lr_schedule="wsd",
                freeze_layer_indices=tuple(orig_indices),
                freeze_embeddings=True,
            ),
            resume_from=latest_a if latest_a.exists() else None,
        )

    # 4. Fase B — CPT & Annealing Sênior com todas as camadas descongeladas
    if args.cpt_steps > 0:
        print(f"[4/5] Fase B (CPT & Annealing Sênior): todas as camadas livres por {args.cpt_steps} passos...")
        model_b = load_model_from_checkpoint(current_ckpt)
        phase_b_dir = drive / "checkpoints" / "senior_phase_b_cpt"
        latest_b = phase_b_dir / "latest.pt"
        current_ckpt = train_model(
            model_b,
            ds_senior,
            TrainConfig(
                output_dir=str(phase_b_dir),
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                learning_rate=1.2e-4,
                min_lr=1e-5,
                warmup_steps=50,
                max_steps=args.cpt_steps,
                save_every=args.save_every,
                log_every=10,
                lr_schedule="cosine",
            ),
            resume_from=latest_b if latest_b.exists() else None,
        )

    # 5. Fase C — SFT Sênior Bilíngue (Raciocínio + Debug + Segurança + Ferramentas)
    if sft_jsonl.exists() and args.sft_steps > 0:
        print(f"[5/5] Fase C (SFT Sênior Bilíngue): {args.sft_steps} passos...")
        model_c = load_model_from_checkpoint(current_ckpt)
        ds_sft = SFTDataset(sft_jsonl, tok, seq_len=min(args.seq_len, model_c.config.max_seq_len))
        phase_c_dir = drive / "checkpoints" / "senior_phase_c_sft"
        latest_c = phase_c_dir / "latest.pt"
        current_ckpt = train_model(
            model_c,
            ds_sft,
            TrainConfig(
                output_dir=str(phase_c_dir),
                batch_size=max(1, args.batch_size),
                grad_accum_steps=max(4, args.grad_accum // 2),
                learning_rate=5e-5,
                min_lr=5e-6,
                warmup_steps=40,
                max_steps=args.sft_steps,
                save_every=args.save_every,
                log_every=10,
                lr_schedule="cosine",
            ),
            resume_from=latest_c if latest_c.exists() else None,
        )

    export_dir = drive / "exported" / "Lloavece-Koder-int8"
    export_model(current_ckpt, tok_path, export_dir, quantize_int8=True)
    print(f"\nPronto! Lloavece-Koder exportado para {export_dir}")

    metrics = evaluate_model(LloaveceEngine(export_dir, device="cpu"))
    print(
        f"Lloavece-Eval (10 tarefas): pass@1={metrics['pass_at_1']:.2%} "
        f"({metrics['passed']}/{metrics['total']}) | syntax_errors={metrics['syntax_errors']}"
    )


if __name__ == "__main__":
    main()
