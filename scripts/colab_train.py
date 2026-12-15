"""Treinamento completo em 3 estágios da Lloavece-Koder no Google Colab (T4/A100) + Google Drive.

Estágios:
1. Tokenizador Byte-Level BPE + binários memmap (pretrain_base.bin + pretrain_gold.bin)
2. Pré-treino Base (WSD Stable)
3. Annealing em Código-Ouro (Projetos Elite + CommitPackFT, LR decay)
4. SFT Agêntico Bilíngue (OpenCodeInstruct verificado + Magicoder + SWE-smith + Ferramentas PT-BR/EN)
5. Exportação INT8 + Benchmark Lloavece-Eval (pass@1)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lloavece.eval_code import evaluate_model
from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel
from lloavece.runtime.engine import LloaveceEngine
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import BinaryTokenDataset, SFTDataset, build_pretrain_bin, iter_code_texts
from lloavece.train.export import export_model
from lloavece.train.hardware import detect_gpu_profile
from lloavece.train.trainer import TrainConfig, load_model_from_checkpoint, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Treino em 3 estágios da Lloavece-Koder no Colab + Drive")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument("--code-source", default=None, help="Pasta ou .jsonl de pré-treino base (padrão: <drive>/data/pretrain_base.jsonl)")
    parser.add_argument("--gold-source", default=None, help="Opcional: .jsonl de annealing Código-Ouro (padrão: <drive>/data/pretrain_gold.jsonl)")
    parser.add_argument("--sft-data", default=None, help="Opcional: .jsonl de SFT (padrão: <drive>/data/sft_master.jsonl)")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--pretrain-steps", type=int, default=5000)
    parser.add_argument("--anneal-steps", type=int, default=1500)
    parser.add_argument("--sft-steps", type=int, default=1500)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--anneal-seq-len", type=int, default=2048, help="Use 4096 em A100 para estender contexto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=10)
    args = parser.parse_args()
    hardware = detect_gpu_profile()
    print(
        f"[Hardware] {hardware.device_name} | perfil={hardware.name} | "
        f"DataLoader workers={hardware.num_workers} | batch={args.batch_size} x acumulação={args.grad_accum}",
        flush=True,
    )

    drive = Path(args.drive_dir)
    drive.mkdir(parents=True, exist_ok=True)

    code_source = Path(args.code_source) if args.code_source else drive / "data" / "pretrain_base.jsonl"
    gold_source = Path(args.gold_source) if args.gold_source else drive / "data" / "pretrain_gold.jsonl"
    sft_source = Path(args.sft_data) if args.sft_data else drive / "data" / "sft_master.jsonl"

    if not code_source.exists():
        raise FileNotFoundError(
            f"Arquivo de pré-treino não encontrado: {code_source}. Rode scripts/prepare_datasets.py antes."
        )

    # 1. Tokenizador
    tok_path = drive / "tokenizer.json"
    if not tok_path.exists():
        print("[1/5] Treinando tokenizador Byte-Level BPE em código...")
        tok = CodeTokenizer.train(iter_code_texts(code_source), vocab_size=args.vocab_size)
        tok.save(tok_path)
    else:
        print(f"[1/5] Tokenizador existente carregado de {tok_path}")
        tok = CodeTokenizer.load(tok_path)

    # 2. Binários memmap (streaming)
    base_bin = drive / "pretrain_base.bin"
    if not base_bin.exists():
        print("[2/5] Gerando pretrain_base.bin em streaming com FIM...")
        total = build_pretrain_bin(code_source, tok, base_bin, fim_rate=0.35)
        print(f"    -> Total base: {total:,} tokens")

    gold_bin = drive / "pretrain_gold.bin"
    if gold_source.exists() and not gold_bin.exists():
        print("[2/5] Gerando pretrain_gold.bin (Projetos Elite + CommitPackFT)...")
        total_gold = build_pretrain_bin(gold_source, tok, gold_bin, fim_rate=0.40)
        print(f"    -> Total gold: {total_gold:,} tokens")

    # 3. Estágio 1 — Pré-treino Base (WSD)
    print("[3/5] Estágio 1: Pré-treinando Lloavece-Koder (Base)...")
    cfg = LloaveceConfig(vocab_size=tok.vocab_size)
    model = LloaveceModel(cfg)
    print(f"    -> Parâmetros ({cfg.model_name}): {model.count_parameters():,}")

    base_ds = BinaryTokenDataset(base_bin, seq_len=min(args.seq_len, cfg.max_seq_len), vocab_size=tok.vocab_size)
    pre_dir = drive / "checkpoints" / "pretrain_base"
    latest_pre = pre_dir / "latest.pt"
    current_ckpt = train_model(
        model,
        base_ds,
        TrainConfig(
            output_dir=str(pre_dir),
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            max_steps=args.pretrain_steps,
            save_every=args.save_every,
            log_every=10,
            lr_schedule="wsd",
            num_workers=hardware.num_workers,
        ),
        resume_from=latest_pre if latest_pre.exists() else None,
    )

    # 4. Estágio 2 — Annealing em Código-Ouro (Projetos de Elite + Diffs)
    if gold_bin.exists() and args.anneal_steps > 0:
        print("[4/5] Estágio 2: Annealing Código-Ouro (CPython, FastAPI, React, Tokio, Redis + Commits)...")
        anneal_model = load_model_from_checkpoint(current_ckpt)
        gold_ds = BinaryTokenDataset(
            gold_bin,
            seq_len=min(args.anneal_seq_len, cfg.max_seq_len),
            vocab_size=tok.vocab_size,
        )
        anneal_dir = drive / "checkpoints" / "anneal_gold"
        latest_anneal = anneal_dir / "latest.pt"
        current_ckpt = train_model(
            anneal_model,
            gold_ds,
            TrainConfig(
                output_dir=str(anneal_dir),
                batch_size=max(2, args.batch_size // 2),
                grad_accum_steps=args.grad_accum * 2,
                learning_rate=1.2e-4,
                min_lr=1e-5,
                warmup_steps=50,
                max_steps=args.anneal_steps,
                save_every=args.save_every,
                log_every=10,
                lr_schedule="cosine",
                num_workers=hardware.num_workers,
            ),
            resume_from=latest_anneal if latest_anneal.exists() else None,
        )

    # 5. Estágio 3 — SFT Agêntico + Bilíngue PT-BR/EN
    if sft_source.exists() and args.sft_steps > 0:
        print("[5/5] Estágio 3: SFT Verificado + Trajetórias Agênticas (PT-BR & EN)...")
        sft_model = load_model_from_checkpoint(current_ckpt)
        sft_ds = SFTDataset(sft_source, tok, seq_len=min(args.anneal_seq_len, cfg.max_seq_len))
        sft_dir = drive / "checkpoints" / "sft"
        latest_sft = sft_dir / "latest.pt"
        current_ckpt = train_model(
            sft_model,
            sft_ds,
            TrainConfig(
                output_dir=str(sft_dir),
                batch_size=max(2, args.batch_size // 2),
                grad_accum_steps=2,
                learning_rate=5e-5,
                min_lr=5e-6,
                max_steps=args.sft_steps,
                warmup_steps=50,
                save_every=args.save_every,
                log_every=10,
                lr_schedule="cosine",
                num_workers=hardware.num_workers,
            ),
            resume_from=latest_sft if latest_sft.exists() else None,
        )

    export_dir = drive / "exported" / "Lloavece-Koder-int8"
    export_model(current_ckpt, tok_path, export_dir, quantize_int8=True)
    print(f"\nPronto! Modelo exportado para {export_dir}")

    metrics = evaluate_model(LloaveceEngine(export_dir, device="cpu"))
    print(
        f"Lloavece-Eval: pass@1={metrics['pass_at_1']:.2%} "
        f"({metrics['passed']}/{metrics['total']}) | syntax_errors={metrics['syntax_errors']}"
    )


if __name__ == "__main__":
    main()
