"""Pipeline v2 (Salto Real em Lógica & PT-BR) para Lloavece-Koder na A100 80GB.

Parte do checkpoint de 24 camadas pré-SFT (`senior_phase_b_cpt/final.pt`) para evitar
qualquer vício de `<|tool_call|>` em PT-BR e lava resquícios de XML com corpus algorítmico limpo:
1. Prepara `pretrain_v2.bin` em streaming atômico (`opc-annealing-corpus` + `codeparrot-clean` + 12 repos + docs).
2. Prepara `sft_v2.jsonl` separando CHAT_SYSTEM_PROMPT (PT-BR real + código) de AGENT_SYSTEM_PROMPT.
3. Roda CPT Algorítmico (WSD/Cosine) -> SFT Bilíngue Limpo (checkpoints a cada 10 passos).
4. Exporta `Lloavece-Koder-fp16` (~327 MB sem perda de quantização) e roda `Lloavece-Eval`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from lloavece.data.hf_loaders import (
    export_magicoder_sft,
    export_opencodeinstruct_sft,
    export_swesmith_agent_sft,
)
from lloavece.data.repos import ELITE_REPOS, clone_elite_repos
from lloavece.data.senior_sources import (
    clone_senior_knowledge_repos,
    export_opencode_reasoning_sft,
    export_opencoder_stage2_sft,
)
from lloavece.data.synthetic_sft import generate_local_tool_trajectories
from lloavece.data.v2_sources import (
    build_v2_pretrain_bin,
    export_ptbr_coding_sft,
    stream_v2_pretrain_texts,
)
from lloavece.eval_code import evaluate_model
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.runtime.engine import LloaveceEngine
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import BinaryTokenDataset, SFTDataset
from lloavece.train.export import export_model
from lloavece.train.trainer import TrainConfig, load_model_from_checkpoint, train_model


def _shuffle_jsonl(path: Path, seed: int = 42) -> int:
    if not path.exists():
        return 0
    lines = [ln for ln in path.read_text(encoding="utf-8").split("\n") if ln.strip()]
    rng = random.Random(seed)
    rng.shuffle(lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Treino v2 da Lloavece-Koder (Lógica Algorítmica + PT-BR Real)")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument("--work-dir", default=None, help="SSD local rápido (padrão: /content/lloavece_work)")
    parser.add_argument(
        "--base-ckpt",
        default=None,
        help="Checkpoint 24L pré-SFT (padrão: <drive>/checkpoints/senior_phase_b_cpt/final.pt)",
    )
    parser.add_argument("--opc-per-subset", type=int, default=80_000)
    parser.add_argument("--codeparrot-limit", type=int, default=80_000)
    parser.add_argument("--max-pretrain-tokens", type=int, default=420_000_000)
    parser.add_argument("--cpt-steps", type=int, default=3000)
    parser.add_argument("--sft-steps", type=int, default=2000)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Desativa gradient checkpointing (mais rápido na A100 80GB)")
    parser.add_argument("--save-every", type=int, default=10)
    args = parser.parse_args()

    drive = Path(args.drive_dir)
    work_root = Path(args.work_dir) if args.work_dir else (Path("/content/lloavece_work") if Path("/content").exists() else drive)
    repos_dir = work_root / "elite_repos"
    docs_dir = work_root / "senior_docs"

    tok_path = drive / "tokenizer.json"
    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else drive / "checkpoints" / "senior_phase_b_cpt" / "final.pt"
    if not tok_path.exists():
        raise FileNotFoundError(f"tokenizer.json não encontrado em {tok_path}")
    if not base_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint pré-SFT não encontrado em {base_ckpt}")

    tok = CodeTokenizer.load(tok_path)

    # 1. Preparar repositórios locais rápidos (sparse-checkout) se ainda não estiverem no SSD local
    if not repos_dir.exists():
        print("[1/5] Clonando 12 repositórios de elite no SSD local...")
        clone_elite_repos(repos_dir, repos=ELITE_REPOS, depth=1)
    if not docs_dir.exists():
        print("[1/5] Clonando repositórios de engenharia/OWASP/PEPs no SSD local...")
        clone_senior_knowledge_repos(docs_dir, depth=1)

    # 2. Gerar pretrain_v2.bin em streaming atômico
    v2_bin = drive / "pretrain_v2.bin"
    if not v2_bin.exists():
        print("[2/5] Gerando pretrain_v2.bin (opc-annealing-corpus + codeparrot-clean + 12 repos + docs)...")
        texts = stream_v2_pretrain_texts(
            repos_dir=repos_dir,
            senior_docs_dir=docs_dir,
            opc_per_subset=args.opc_per_subset,
            codeparrot_limit=args.codeparrot_limit,
        )
        total = build_v2_pretrain_bin(texts, tok, v2_bin, fim_rate=0.35, max_tokens=args.max_pretrain_tokens)
        print(f"    -> pretrain_v2.bin pronto: {total:,} tokens")
    else:
        print(f"[2/5] Reutilizando {v2_bin}")

    # 3. Gerar sft_v2.jsonl com CHAT_SYSTEM_PROMPT separado de AGENT_SYSTEM_PROMPT + PT-BR real
    sft_v2 = drive / "data" / "sft_v2.jsonl"
    if not sft_v2.exists():
        print("[3/5] Gerando sft_v2.jsonl (Chat código + PT-BR real + Agente isolado)...")
        sft_v2.parent.mkdir(parents=True, exist_ok=True)
        counts: dict[str, int] = {}
        for key, fn, kwargs in [
            ("opencode_reasoning", export_opencode_reasoning_sft, {"max_samples": 6_000}),
            ("opencoder_stage2", export_opencoder_stage2_sft, {"max_per_subset": 3_000}),
            ("opencodeinstruct_verified", export_opencodeinstruct_sft, {"max_samples": 10_000, "min_test_score": 1.0}),
            ("magicoder_oss", export_magicoder_sft, {"max_samples": 4_000}),
            ("ptbr_real_coding", export_ptbr_coding_sft, {"max_samples": 6_000}),
            ("swesmith_agent", export_swesmith_agent_sft, {"max_samples": 1_500}),
        ]:
            try:
                counts[key] = fn(sft_v2, **kwargs)
                print(f"    -> {key}: {counts[key]:,}")
            except Exception as exc:
                print(f"    -> Aviso em {key}: {exc}")
                counts[key] = 0

        if repos_dir.exists():
            # Limite menor de templates de ferramentas para não viciar o modelo
            counts["native_agent_tools"] = generate_local_tool_trajectories(repos_dir, sft_v2, max_examples=1_500)

        total_sft = _shuffle_jsonl(sft_v2)
        print(f"    -> sft_v2.jsonl pronto: {total_sft:,} conversas | {counts}")
    else:
        print(f"[3/5] Reutilizando {sft_v2}")

    use_grad_ckpt = not args.no_grad_ckpt

    # 4. CPT Algorítmico em cima do senior_phase_b_cpt/final.pt
    cpt_dir = drive / "checkpoints" / "v2_cpt"
    latest_cpt = cpt_dir / "latest.pt"
    model_cpt = load_model_from_checkpoint(base_ckpt)
    print(f"[4/5] Rodando CPT v2 ({args.cpt_steps} passos, seq={args.seq_len}, grad_ckpt={use_grad_ckpt})...")
    ds_cpt = BinaryTokenDataset(v2_bin, seq_len=min(args.seq_len, model_cpt.config.max_seq_len), vocab_size=tok.vocab_size)
    cpt_ckpt = train_model(
        model_cpt,
        ds_cpt,
        TrainConfig(
            output_dir=str(cpt_dir),
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            learning_rate=1.5e-4,
            min_lr=1.5e-5,
            warmup_steps=100,
            max_steps=args.cpt_steps,
            save_every=args.save_every,
            log_every=10,
            lr_schedule="wsd",
            gradient_checkpointing=use_grad_ckpt,
        ),
        resume_from=latest_cpt if latest_cpt.exists() else None,
    )

    # 5. SFT v2 Bilíngue (Chat vs Agente separados)
    sft_dir = drive / "checkpoints" / "v2_sft"
    latest_sft = sft_dir / "latest.pt"
    model_sft = load_model_from_checkpoint(cpt_ckpt)
    print(f"[5/5] Rodando SFT v2 ({args.sft_steps} passos)...")
    ds_sft = SFTDataset(sft_v2, tok, seq_len=min(args.seq_len, model_sft.config.max_seq_len))
    sft_ckpt = train_model(
        model_sft,
        ds_sft,
        TrainConfig(
            output_dir=str(sft_dir),
            batch_size=max(2, args.batch_size // 2),
            grad_accum_steps=max(2, args.grad_accum),
            learning_rate=5e-5,
            min_lr=5e-6,
            warmup_steps=50,
            max_steps=args.sft_steps,
            save_every=args.save_every,
            log_every=10,
            lr_schedule="cosine",
            gradient_checkpointing=use_grad_ckpt,
        ),
        resume_from=latest_sft if latest_sft.exists() else None,
    )

    export_dir = drive / "exported" / "Lloavece-Koder-fp16"
    export_model(sft_ckpt, tok_path, export_dir, precision="fp16")
    print(f"\nPronto! Modelo FP16 exportado para {export_dir}")

    engine = LloaveceEngine(export_dir, device="auto")
    print("\n=== Teste Chat PT-BR (v2) ===")
    print(
        engine.chat(
            [
                {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                {"role": "user", "content": "Escreva uma função Python sum_even(nums) que retorna a soma dos números pares."},
            ],
            max_new_tokens=256,
            temperature=0.0,
        )
    )
    metrics = evaluate_model(engine)
    print(
        f"\nLloavece-Eval v2 (10 tarefas): pass@1={metrics['pass_at_1']:.2%} "
        f"({metrics['passed']}/{metrics['total']}) | syntax_errors={metrics['syntax_errors']}"
    )


if __name__ == "__main__":
    main()
