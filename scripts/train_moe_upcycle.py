"""Pipeline completo de MoE Sparse Upcycling + Multi-Agent Debate da Lloavece-Koder.

100% do zero (sem forks), reaproveitando o campeão denso atual (`best.pt` 24L / 163,6M):
1. Converte o campeão denso 24L em MoE (1 Shared Expert 2048 + 8 Routed Experts 1024, top-2
   = 616,8M parâmetros totais / 277M ativos por token) com identidade matemática exata no passo 0.
2. Fase 1 — Router & Experts Warmup (`freeze_non_moe=True`) sobre `pretrain_v2.bin` (346M tokens).
3. Fase 2 — Full MoE CPT / Annealing (todos os 616,8M descongelados com LR suave).
4. Fase 3 — SFT Bilíngue Limpo (EN + PT-BR filtrado contra pseudocódigo) + Gate de Não-Regressão.
5. Exporta `Lloavece-Koder-fp16` (~1,23 GB) e mede 4 placares reais:
   - Lloavece-Eval: Single-Shot vs Multi-Agent Debate
   - MBPP-Sanitized (50 inéditas): Single-Shot vs Multi-Agent Debate
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil

from lloavece.data.ptbr_sft import CORE_PTBR_ANCHORS, build_ptbr_from_verified_english
from lloavece.eval_code import evaluate_model, evaluate_model_debate
from lloavece.model.moe_upcycle import upcycle_checkpoint_to_moe
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.runtime.engine import LloaveceEngine
from lloavece.self_improve.challenges import load_mbpp_eval_tasks
from lloavece.self_improve.sandbox import has_valid_python_blocks, is_clean_sft_replay_example
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import BinaryTokenDataset, SFTDataset
from lloavece.train.export import export_model
from lloavece.train.trainer import (
    TrainConfig,
    find_latest_checkpoint,
    load_model_from_checkpoint,
    train_model,
)


def _build_clean_bilingual_sft(
    drive: Path,
    out_jsonl: Path,
    ptbr_mirror_limit: int = 2000,
    seed: int = 42,
) -> int:
    """Filtra `sft_v2.jsonl` + rodadas RFT + espelhos PT-BR limpos removendo pseudocódigo."""
    sources = [
        drive / "data" / "sft_v2.jsonl",
        drive / "checkpoints" / "self_improve" / "round_1" / "rft.jsonl",
        drive / "checkpoints" / "self_improve" / "round_2" / "rft.jsonl",
        drive / "checkpoints" / "self_improve" / "round_3" / "rft.jsonl",
    ]

    clean_items: list[dict] = []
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
                    clean_items.append(obj)

    mirrors = build_ptbr_from_verified_english(sources, max_examples=ptbr_mirror_limit)
    combined = clean_items + mirrors + (CORE_PTBR_ANCHORS * 6)
    combined = [
        item
        for item in combined
        if all(
            has_valid_python_blocks(str(m.get("content") or ""))
            for m in item.get("messages", [])
            if m.get("role") == "assistant"
        )
    ]

    random.Random(seed).shuffle(combined)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for item in combined:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(tmp, out_jsonl)
    return len(combined)


def main() -> None:
    parser = argparse.ArgumentParser(description="Treino MoE Sparse Upcycling da Lloavece-Koder (616.8M / 277M ativos)")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument(
        "--base-ckpt",
        default=None,
        help="Checkpoint denso campeão (padrão: <drive>/checkpoints/self_improve/best.pt)",
    )
    parser.add_argument("--n-experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--expert-hidden", type=int, default=1024)
    parser.add_argument("--aux-loss-coef", type=float, default=0.01)

    parser.add_argument("--warmup-steps", type=int, default=1500, help="Fase 1: Router & Experts Warmup (freeze_non_moe)")
    parser.add_argument("--cpt-steps", type=int, default=1500, help="Fase 2: Full MoE CPT/Annealing")
    parser.add_argument("--sft-steps", type=int, default=1200, help="Fase 3: SFT Bilíngue Limpo")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--mbpp-limit", type=int, default=50)
    parser.add_argument("--debate-rounds", type=int, default=2)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    args = parser.parse_args()

    drive = Path(args.drive_dir)
    tok_path = drive / "tokenizer.json"
    pretrain_bin = drive / "pretrain_v2.bin"
    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else drive / "checkpoints" / "self_improve" / "best.pt"
    if not base_ckpt.exists():
        base_ckpt = drive / "checkpoints" / "v2_sft" / "final.pt"

    for req_path, label in [(tok_path, "tokenizer.json"), (pretrain_bin, "pretrain_v2.bin"), (base_ckpt, "base_ckpt")]:
        if not req_path.exists():
            raise FileNotFoundError(f"{label} não encontrado em {req_path}")

    tok = CodeTokenizer.load(tok_path)
    moe_root = drive / "checkpoints" / "moe_upcycle"
    moe_root.mkdir(parents=True, exist_ok=True)
    use_grad_ckpt = not args.no_grad_ckpt

    # ------------------------------------------------------------------
    # Etapa 1: Sparse Upcycling sem perda (163.6M Denso -> 616.8M MoE)
    # ------------------------------------------------------------------
    init_moe_ckpt = moe_root / "init_moe.pt"
    if not init_moe_ckpt.exists():
        print(f"\n[1/5] Aplicando Sparse Upcycling sem perda em {base_ckpt}...", flush=True)
        _, stats = upcycle_checkpoint_to_moe(
            ckpt_path=base_ckpt,
            out_ckpt_path=init_moe_ckpt,
            n_routed_experts=args.n_experts,
            n_experts_per_tok=args.top_k,
            expert_hidden_dim=args.expert_hidden,
            aux_loss_coef=args.aux_loss_coef,
        )
        print(
            f"    -> Denso: {stats['dense_params']:,} params | MoE Total: {stats['moe_total_params']:,} "
            f"| MoE Ativos/token: {stats['moe_active_params']:,} "
            f"| diff passo 0: {stats['step0_max_logit_diff']:.2e}",
            flush=True,
        )
    else:
        print(f"\n[1/5] Reutilizando checkpoint MoE inicial em {init_moe_ckpt}", flush=True)

    # ------------------------------------------------------------------
    # Etapa 2: Fase 1 — Router & Experts Warmup (freeze_non_moe=True)
    # ------------------------------------------------------------------
    p1_dir = moe_root / "phase1_router_warmup"
    p1_final = p1_dir / "final.pt"
    if not p1_final.exists():
        print(
            f"\n[2/5] Fase 1 — Router & Experts Warmup ({args.warmup_steps} passos, freeze_non_moe=True)...",
            flush=True,
        )
        model = load_model_from_checkpoint(init_moe_ckpt)
        ds_pre = BinaryTokenDataset(pretrain_bin, seq_len=min(args.seq_len, model.config.max_seq_len), vocab_size=tok.vocab_size)
        p1_resume = find_latest_checkpoint(p1_dir)
        p1_final = train_model(
            model,
            ds_pre,
            TrainConfig(
                output_dir=str(p1_dir),
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                learning_rate=2e-4,
                min_lr=3e-5,
                warmup_steps=min(100, max(10, args.warmup_steps // 10)),
                max_steps=args.warmup_steps,
                save_every=args.save_every,
                log_every=10,
                lr_schedule="cosine",
                gradient_checkpointing=use_grad_ckpt,
                freeze_non_moe=True,
            ),
            resume_from=p1_resume,
        )
    else:
        print(f"\n[2/5] Fase 1 já concluída em {p1_final}", flush=True)

    # ------------------------------------------------------------------
    # Etapa 3: Fase 2 — Full MoE CPT / Annealing (todos descongelados)
    # ------------------------------------------------------------------
    p2_dir = moe_root / "phase2_full_cpt"
    p2_final = p2_dir / "final.pt"
    if not p2_final.exists():
        print(
            f"\n[3/5] Fase 2 — Full MoE CPT/Annealing ({args.cpt_steps} passos, todos os 616.8M descongelados)...",
            flush=True,
        )
        model = load_model_from_checkpoint(p1_final)
        ds_pre = BinaryTokenDataset(pretrain_bin, seq_len=min(args.seq_len, model.config.max_seq_len), vocab_size=tok.vocab_size)
        p2_resume = find_latest_checkpoint(p2_dir)
        p2_final = train_model(
            model,
            ds_pre,
            TrainConfig(
                output_dir=str(p2_dir),
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                learning_rate=6e-5,
                min_lr=1e-5,
                warmup_steps=min(80, max(10, args.cpt_steps // 15)),
                max_steps=args.cpt_steps,
                save_every=args.save_every,
                log_every=10,
                lr_schedule="cosine",
                gradient_checkpointing=use_grad_ckpt,
                freeze_non_moe=False,
            ),
            resume_from=p2_resume,
        )
    else:
        print(f"\n[3/5] Fase 2 já concluída em {p2_final}", flush=True)

    # ------------------------------------------------------------------
    # Etapa 4: Fase 3 — SFT Bilíngue Limpo (EN + PT-BR filtrado)
    # ------------------------------------------------------------------
    clean_sft_jsonl = moe_root / "sft_bilingual_clean.jsonl"
    if not clean_sft_jsonl.exists():
        n_sft = _build_clean_bilingual_sft(drive, clean_sft_jsonl)
        print(f"\n[4/5] Dataset SFT Bilíngue Limpo montado: {n_sft:,} conversas", flush=True)
    else:
        print(f"\n[4/5] Reutilizando {clean_sft_jsonl}", flush=True)

    p3_dir = moe_root / "phase3_sft"
    p3_final = p3_dir / "final.pt"
    if not p3_final.exists():
        print(f"[4/5] Fase 3 — SFT Bilíngue Limpo ({args.sft_steps} passos)...", flush=True)
        model = load_model_from_checkpoint(p2_final)
        ds_sft = SFTDataset(clean_sft_jsonl, tok, seq_len=min(args.seq_len, model.config.max_seq_len))
        p3_resume = find_latest_checkpoint(p3_dir)
        p3_final = train_model(
            model,
            ds_sft,
            TrainConfig(
                output_dir=str(p3_dir),
                batch_size=max(2, args.batch_size // 2),
                grad_accum_steps=args.grad_accum * 2,
                learning_rate=3e-5,
                min_lr=5e-6,
                warmup_steps=min(60, max(10, args.sft_steps // 15)),
                max_steps=args.sft_steps,
                save_every=args.save_every,
                log_every=10,
                lr_schedule="cosine",
                gradient_checkpointing=use_grad_ckpt,
                freeze_non_moe=False,
            ),
            resume_from=p3_resume,
        )
    else:
        print(f"[4/5] Fase 3 já concluída em {p3_final}", flush=True)

    # ------------------------------------------------------------------
    # Etapa 5: Exportação FP16 + Benchmark Duplo (Single-Shot vs Debate) + Gate
    # ------------------------------------------------------------------
    print("\n[5/5] Exportando candidato MoE em FP16 e rodando Benchmarks (Single-Shot vs Debate)...", flush=True)
    eval_work = Path("/content/lloavece_moe_eval") if Path("/content").exists() else moe_root / "eval_work"
    base_eval_dir = eval_work / "baseline_fp16"
    cand_eval_dir = eval_work / "candidate_fp16"

    export_model(base_ckpt, tok_path, base_eval_dir, precision="fp16")
    export_model(p3_final, tok_path, cand_eval_dir, precision="fp16")

    try:
        mbpp_tasks = load_mbpp_eval_tasks(limit=args.mbpp_limit)
    except Exception as exc:
        print(f"    (Aviso: MBPP indisponível: {exc})", flush=True)
        mbpp_tasks = []

    # Baseline (Denso 163.6M)
    print("    -> Avaliando Baseline Denso (163.6M)...", flush=True)
    base_eng = LloaveceEngine(base_eval_dir, device="auto")
    base_eval = evaluate_model(base_eng)
    base_mbpp = evaluate_model(base_eng, tasks=mbpp_tasks) if mbpp_tasks else {"passed": 0, "total": 0, "pass_at_1": 0.0}
    base_total = int(base_eval["passed"]) + int(base_mbpp["passed"])
    del base_eng

    # Candidato MoE (616.8M / 277M ativos)
    print("    -> Avaliando Lloavece-Koder MoE Single-Shot...", flush=True)
    cand_eng = LloaveceEngine(cand_eval_dir, device="auto")
    cand_eval = evaluate_model(cand_eng)
    cand_mbpp = evaluate_model(cand_eng, tasks=mbpp_tasks) if mbpp_tasks else {"passed": 0, "total": 0, "pass_at_1": 0.0}
    cand_total = int(cand_eval["passed"]) + int(cand_mbpp["passed"])

    # Multi-Agent Debate no MoE
    print(f"    -> Avaliando Lloavece-Koder MoE + Multi-Agent Debate ({args.debate_rounds} rodadas)...", flush=True)
    deb_eval = evaluate_model_debate(cand_eng, max_rounds=args.debate_rounds, refine_samples=2)
    deb_mbpp = (
        evaluate_model_debate(cand_eng, tasks=mbpp_tasks, max_rounds=args.debate_rounds, refine_samples=2)
        if mbpp_tasks
        else {"passed": 0, "total": 0, "pass_at_1": 0.0, "avg_rounds": 0.0}
    )

    # Teste rápido de Chat PT-BR
    ptbr_reply = cand_eng.chat(
        [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Explique brevemente em português e escreva a função Python `def sum_even(nums):` que retorna a soma dos números pares."},
        ],
        max_new_tokens=200,
        temperature=0.0,
    )

    print("\n================ PLACAR FINAL (MoE + DEBATE) ================", flush=True)
    print(
        f"Baseline Denso (163.6M) Single-Shot : "
        f"Lloavece-Eval={base_eval['pass_at_1']:.2%} ({base_eval['passed']}/{base_eval['total']}) | "
        f"MBPP={base_mbpp['pass_at_1']:.2%} ({base_mbpp['passed']}/{base_mbpp['total']}) | total={base_total}",
        flush=True,
    )
    print(
        f"Lloavece-Koder MoE (616.8M) Single  : "
        f"Lloavece-Eval={cand_eval['pass_at_1']:.2%} ({cand_eval['passed']}/{cand_eval['total']}) | "
        f"MBPP={cand_mbpp['pass_at_1']:.2%} ({cand_mbpp['passed']}/{cand_mbpp['total']}) | total={cand_total}",
        flush=True,
    )
    print(
        f"Lloavece-Koder MoE + Multi-Debate   : "
        f"Lloavece-Eval={deb_eval['pass_at_1']:.2%} ({deb_eval['passed']}/{deb_eval['total']}) | "
        f"MBPP={deb_mbpp['pass_at_1']:.2%} ({deb_mbpp['passed']}/{deb_mbpp['total']})",
        flush=True,
    )
    print(f"\n=== Teste Chat PT-BR ===\n{ptbr_reply}\n", flush=True)

    # Gate de não-regressão: promove para produção oficial quando igualar/superar baseline
    best_moe_ckpt = moe_root / "best.pt"
    if cand_total >= base_total:
        shutil.copy2(p3_final, best_moe_ckpt)
        export_dir = drive / "exported" / "Lloavece-Koder-fp16"
        export_model(best_moe_ckpt, tok_path, export_dir, precision="fp16")
        print(f"[Gate APROVADO] Novo campeão MoE promovido para {best_moe_ckpt} e exportado em {export_dir}!", flush=True)
    else:
        print(
            f"[Gate CONSERVADOR] Single-Shot MoE ({cand_total}) < Baseline ({base_total}). "
            f"Checkpoint salvo em {p3_final} para análise sem sobrescrever o campeão atual.",
            flush=True,
        )


if __name__ == "__main__":
    main()
