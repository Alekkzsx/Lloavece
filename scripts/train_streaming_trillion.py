"""Orquestrador Contínuo Multi-Bilhão / Trilhão: Engenharia Poliglota Extrema + 11 Idiomas.

Executa pré-treinamento contínuo infinito e retomável da Lloavece-Koder MoE (616.8M · 8K) com:
- 6 pilares verificados (32+ linguagens de código + SWE real/PRs/trajetórias/StackExchange/SQL
  + Matemática formal + Ciência/Educação EN + PT-BR + 9 principais idiomas globais).
- Double-buffering assíncrono em System RAM (`/dev/shm`) via `AsyncChunkPrefetcher`.
- Upload assíncrono DriveFS-safe de checkpoints sem pausar a GPU/TPU.
- Preservação contínua do estado do otimizador (`AdamW`) e cursores O(1) em `stream_state.json`.
- A cada marco (padrão 500M tokens): snapshot leve, Micro-Refresh SFT Poliglota/Multilíngue
  em ramo separado (sem poluir o pré-treino), Gate (`Lloavece-Eval` + `MBPP` + `HumanEval`)
  + Smoke Test em Rust/TS/Go/SQL e 11 idiomas humanos + promoção automática de `best.pt`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any

import torch

from lloavece.data.ptbr_sft import (
    CORE_PTBR_ANCHORS,
    POLYGLOT_MULTILINGUAL_ANCHORS,
    POLYGLOT_MULTILINGUAL_SMOKE_PROMPTS,
)
from lloavece.data.streaming_corpus import (
    AsyncChunkPrefetcher,
    ChunkBuildStats,
    PolyglotEngineeringStreamMixer,
    build_default_polyglot_sources,
    pick_fast_chunk_dir,
)
from lloavece.eval_code import evaluate_model
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.runtime.engine import LloaveceEngine
from lloavece.self_improve.challenges import (
    extract_task_forbidden_names,
    load_humaneval_tasks,
    load_mbpp_eval_tasks,
)
from lloavece.self_improve.sandbox import has_valid_python_blocks, is_clean_sft_replay_example
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import BinaryTokenDataset, SFTDataset
from lloavece.train.export import export_model
from lloavece.train.hardware import HardwareProfile, detect_gpu_profile
from lloavece.train.trainer import (
    TrainConfig,
    find_latest_checkpoint,
    load_model_from_checkpoint,
    save_checkpoint,
    train_model,
)


def _clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_json_safe(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="lloavece_state_", suffix=".json")
    os.close(fd)
    local_tmp = Path(tmp_name)
    try:
        local_tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if str(path).startswith("/content/drive"):
            shutil.copyfile(local_tmp, path)
        else:
            dest_tmp = path.with_suffix(".json.tmp")
            shutil.copyfile(local_tmp, dest_tmp)
            os.replace(dest_tmp, path)
    finally:
        local_tmp.unlink(missing_ok=True)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _build_polyglot_refresh_sft(
    drive: Path,
    out_jsonl: Path,
    *,
    max_replay_examples: int = 3_500,
    seed: int = 42,
) -> int:
    """Monta SFT enxuto e limpo misturando replay de código/SWE + âncoras poliglotas e 11 idiomas."""
    sources = [
        drive / "checkpoints" / "moe_upcycle" / "bilingual_polish" / "bilingual_polish.jsonl",
        drive / "checkpoints" / "moe_upcycle" / "sft_bilingual_clean.jsonl",
        drive / "data" / "sft_senior.jsonl",
    ]
    replay_items: list[dict[str, Any]] = []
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
                if not is_clean_sft_replay_example(obj):
                    continue
                msgs = obj.get("messages", [])
                if all(
                    has_valid_python_blocks(str(m.get("content") or ""))
                    for m in msgs
                    if m.get("role") == "assistant"
                ):
                    replay_items.append(obj)

    rng = random.Random(seed)
    rng.shuffle(replay_items)
    selected = replay_items[:max_replay_examples]

    # Reforça âncoras PT-BR + Poliglotas (Rust/TS/Go/C++/Java/SQL/DevOps/System Design) + 11 idiomas
    anchors: list[dict[str, Any]] = []
    for _ in range(12):
        anchors.extend(CORE_PTBR_ANCHORS)
    for _ in range(18):
        anchors.extend(POLYGLOT_MULTILINGUAL_ANCHORS)

    combined = selected + anchors
    rng.shuffle(combined)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in combined) + "\n", encoding="utf-8")
    os.replace(tmp, out_jsonl)
    return len(combined)


def _prune_milestones(milestones_dir: Path, keep_last: int, protected_path: Path | None) -> None:
    if not milestones_dir.exists():
        return
    files = sorted(
        [p for p in milestones_dir.glob("milestone_*M.pt") if p.is_file()],
        key=lambda p: p.name,
        reverse=True,
    )
    for old in files[max(1, keep_last) :]:
        if protected_path is not None and old.resolve() == protected_path.resolve():
            continue
        old.unlink(missing_ok=True)


def _run_full_eval_and_smoke(
    ckpt_path: Path,
    tok_path: Path,
    tmp_eval_dir: Path,
    profile: HardwareProfile,
    mbpp_tasks: list[Any],
    humaneval_tasks: list[Any],
    *,
    run_smoke: bool = True,
) -> dict[str, Any]:
    export_dir = tmp_eval_dir / "model_fp16"
    if export_dir.exists():
        shutil.rmtree(export_dir, ignore_errors=True)
    export_model(ckpt_path, tok_path, export_dir, precision="fp16")

    eng = LloaveceEngine(export_dir, device="auto")
    try:
        ev = evaluate_model(eng, batch_size=min(profile.eval_prompt_batch, 10))
        mbpp = (
            evaluate_model(eng, tasks=mbpp_tasks, batch_size=profile.eval_prompt_batch)
            if mbpp_tasks
            else {"passed": 0, "total": 0}
        )
        he = (
            evaluate_model(eng, tasks=humaneval_tasks, batch_size=profile.eval_prompt_batch)
            if humaneval_tasks
            else {"passed": 0, "total": 0}
        )

        smoke_outputs: dict[str, str] = {}
        if run_smoke:
            prompts = [
                [
                    {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                    {"role": "user", "content": p},
                ]
                for _, p in POLYGLOT_MULTILINGUAL_SMOKE_PROMPTS
            ]
            smoke_bs = max(1, min(profile.eval_prompt_batch, 8))
            replies: list[str] = []
            for start in range(0, len(prompts), smoke_bs):
                grouped = eng.chat_prompts_batch(
                    prompts[start : start + smoke_bs],
                    samples_per_prompt=1,
                    max_new_tokens=128,
                    temperature=0.0,
                )
                replies.extend((grp[0] if grp else "") for grp in grouped)
            for (tag, _), rep in zip(POLYGLOT_MULTILINGUAL_SMOKE_PROMPTS, replies):
                smoke_outputs[tag] = rep.strip()[:350]
    finally:
        del eng
        _clear_memory()

    total_passed = int(ev["passed"]) + int(mbpp["passed"]) + int(he["passed"])
    return {
        "eval_passed": int(ev["passed"]),
        "eval_total": int(ev["total"]),
        "mbpp_passed": int(mbpp["passed"]),
        "mbpp_total": int(mbpp["total"]),
        "humaneval_passed": int(he["passed"]),
        "humaneval_total": int(he["total"]),
        "total_passed": total_passed,
        "smoke": smoke_outputs,
    }


def _resolve_chunk_batch_and_seq(
    profile: HardwareProfile,
    base_seq_len: int,
    model_max_seq_len: int,
    chunk_index: int,
    long_ctx_every: int,
) -> tuple[int, int, int, bool]:
    """Define (seq_len, batch_size, grad_accum, grad_ckpt) calibrados para o chunk atual."""
    is_long = (
        long_ctx_every > 0
        and model_max_seq_len >= 8192
        and ((chunk_index + 1) % long_ctx_every == 0)
    )
    if is_long:
        seq_len = min(8192, model_max_seq_len)
        bs = 4 if profile.name == "tpu_v6e" else (2 if profile.name == "a100_80" else 1)
        accum = max(1, 32 // bs)
        grad_ckpt = profile.name != "tpu_v6e"
        return seq_len, bs, accum, grad_ckpt

    seq_len = min(base_seq_len, model_max_seq_len)
    bs = profile.pretrain_batch_size
    accum = profile.pretrain_grad_accum
    grad_ckpt = profile.pretrain_grad_ckpt
    # Se usuário forçou seq_len > pretrain_seq_len padrão do perfil, ajusta microbatch proporcionalmente
    if seq_len > profile.pretrain_seq_len:
        scale = max(1, seq_len // max(1, profile.pretrain_seq_len))
        bs = max(1, bs // scale)
        accum = accum * scale
        grad_ckpt = True
    return seq_len, bs, accum, grad_ckpt


def _load_eval_suites_and_decontam(mbpp_limit: int, humaneval_limit: int) -> tuple[list[Any], list[Any], set[str]]:
    mbpp_tasks: list[Any] = []
    he_tasks: list[Any] = []
    forbidden: set[str] = set()

    if mbpp_limit > 0:
        try:
            mbpp_tasks = load_mbpp_eval_tasks(limit=mbpp_limit)
            forbidden.update(extract_task_forbidden_names(mbpp_tasks))
        except Exception as exc:
            print(f"[Eval] Aviso ao carregar MBPP: {exc}", flush=True)

    if humaneval_limit > 0:
        try:
            he_tasks = load_humaneval_tasks(limit=humaneval_limit)
            forbidden.update(extract_task_forbidden_names(he_tasks))
        except Exception as exc:
            print(f"[Eval] Aviso ao carregar HumanEval: {exc}", flush=True)

    # Garante descontaminação completa de todo o HumanEval (164 tarefas) mesmo se --humaneval-limit < 164
    if humaneval_limit < 164:
        try:
            all_he = load_humaneval_tasks(limit=None)
            forbidden.update(extract_task_forbidden_names(all_he))
        except Exception:
            pass

    return mbpp_tasks, he_tasks, forbidden


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Lloavece-Koder — Motor Contínuo Multi-Bilhão/Trilhão (Engenharia Poliglota + 11 Idiomas)",
    )
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument("--base-ckpt", default=None)
    parser.add_argument("--work-subdir", default="streaming_trillion")
    parser.add_argument("--preset", default="balanced", choices=["balanced", "swe_extreme", "multilingual_heavy"])
    parser.add_argument("--target-tokens", type=int, default=10_000_000_000)
    parser.add_argument("--chunk-tokens", type=int, default=25_000_000)
    parser.add_argument("--eval-every-tokens", type=int, default=500_000_000)
    parser.add_argument("--max-open-streams", type=int, default=18)
    parser.add_argument("--max-doc-tokens", type=int, default=8192, help="Teto de tokens por documento individual")
    parser.add_argument("--seq-len", type=int, default=0, help="0 = automático pelo perfil de hardware")
    parser.add_argument("--long-ctx-every", type=int, default=5, help="1 a cada N chunks treina em 8192 (0 desativa)")
    parser.add_argument("--lr", type=float, default=8.0e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--save-every-steps", type=int, default=100)
    parser.add_argument("--sft-refresh-steps", type=int, default=150)
    parser.add_argument("--sft-seq-len", type=int, default=2048)
    parser.add_argument("--mbpp-limit", type=int, default=50)
    parser.add_argument("--humaneval-limit", type=int, default=50)
    parser.add_argument("--keep-milestones", type=int, default=3)
    parser.add_argument("--prefetch-ahead", type=int, default=1)
    parser.add_argument("--chunk-dir", default=None, help="Diretório temporário dos chunks (padrão: /dev/shm ou /tmp)")
    parser.add_argument("--no-async-ckpt", action="store_true", help="Desativa upload assíncrono de checkpoints")
    parser.add_argument("--compile", action="store_true", help="Ativa torch.compile em CUDA")
    parser.add_argument("--skip-baseline-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--gpu-profile",
        default="auto",
        choices=["auto", "a100_80", "a100_40", "tpu_v6e", "l4", "t4", "cpu"],
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    profile = detect_gpu_profile(args.gpu_profile)
    base_seq_len = args.seq_len if args.seq_len > 0 else profile.pretrain_seq_len

    drive = Path(args.drive_dir)
    tok_path = drive / "tokenizer.json"
    moe_root = drive / "checkpoints" / "moe_upcycle"
    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else moe_root / "best.pt"

    for req, label in [(tok_path, "tokenizer.json"), (base_ckpt, "base_ckpt")]:
        if not req.exists():
            raise FileNotFoundError(f"{label} não encontrado em {req}")

    work_dir = moe_root / args.work_subdir
    pretrain_ckpt_dir = work_dir / "pretrain_ckpt"
    milestones_dir = work_dir / "milestones"
    state_path = work_dir / "stream_state.json"
    metrics_path = work_dir / "metrics_history.jsonl"
    refresh_sft_jsonl = work_dir / "polyglot_refresh_sft.jsonl"
    tmp_eval_dir = (
        Path("/content/lloavece_stream_eval") if Path("/content").exists() else work_dir / "tmp_eval"
    )
    for d in (work_dir, pretrain_ckpt_dir, milestones_dir):
        d.mkdir(parents=True, exist_ok=True)

    chunk_dir = pick_fast_chunk_dir(args.chunk_dir)
    tok = CodeTokenizer.load(tok_path)

    print(
        f"================ LLOAVECE CONTINUOUS POLYGLOT ENGINE ================\n"
        f"Hardware : {profile.device_name} (perfil={profile.name}, workers={profile.num_workers})\n"
        f"Preset   : {args.preset} | max_open_streams={args.max_open_streams} | seq_base={base_seq_len} | max_doc_tokens={args.max_doc_tokens}\n"
        f"Meta     : {args.target_tokens:,} tokens | chunk={args.chunk_tokens:,} | marco={args.eval_every_tokens:,}\n"
        f"RAM Dir  : {chunk_dir} (prefetch_ahead={args.prefetch_ahead}, async_ckpt={not args.no_async_ckpt})\n"
        f"=====================================================================",
        flush=True,
    )

    # Carrega suítes held-out + conjunto completo de descontaminação
    mbpp_tasks, he_tasks, forbidden_names = _load_eval_suites_and_decontam(
        mbpp_limit=args.mbpp_limit,
        humaneval_limit=args.humaneval_limit,
    )
    print(
        f"[Descontaminação] {len(forbidden_names)} marcadores bloqueados | "
        f"Eval=10, MBPP={len(mbpp_tasks)}, HumanEval={len(he_tasks)}",
        flush=True,
    )

    # Carrega ou inicializa estado persistente no Drive
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        print(
            f"[Retomada] Estado encontrado em {state_path}: "
            f"tokens={state.get('total_tokens_trained', 0):,} | "
            f"chunks={state.get('chunks_trained', 0)} | "
            f"best_gate={state.get('best_gate_score', -1)}",
            flush=True,
        )
    else:
        state = {
            "total_tokens_trained": 0,
            "next_eval_tokens": int(args.eval_every_tokens),
            "best_gate_score": -1,
            "best_milestone_ckpt": None,
            "chunks_trained": 0,
            "preset": args.preset,
            "mixer_state": None,
        }

    # Avalia baseline inicial apenas na primeira vez (se ainda não há best_gate_score)
    if int(state.get("best_gate_score", -1)) < 0:
        if args.skip_baseline_eval:
            state["best_gate_score"] = 0
        else:
            print("[Baseline] Avaliando campeão atual antes de iniciar o pré-treino contínuo...", flush=True)
            base_res = _run_full_eval_and_smoke(
                base_ckpt,
                tok_path,
                tmp_eval_dir,
                profile,
                mbpp_tasks,
                he_tasks,
                run_smoke=False,
            )
            state["best_gate_score"] = int(base_res["total_passed"])
            print(
                f"[Baseline] Eval={base_res['eval_passed']}/{base_res['eval_total']} | "
                f"MBPP={base_res['mbpp_passed']}/{base_res['mbpp_total']} | "
                f"HumanEval={base_res['humaneval_passed']}/{base_res['humaneval_total']} | "
                f"total={base_res['total_passed']}",
                flush=True,
            )
            _append_jsonl(metrics_path, {"event": "baseline", "ts": time.time(), **base_res})
        _save_json_safe(state_path, state)

    if int(state["total_tokens_trained"]) >= int(args.target_tokens):
        print(
            f"[Concluído] Meta já atingida: {state['total_tokens_trained']:,} >= {args.target_tokens:,} tokens.",
            flush=True,
        )
        return

    # Inicializa mixer poliglota e restaura cursores O(1)
    sources = build_default_polyglot_sources(args.preset)
    mixer = PolyglotEngineeringStreamMixer(
        sources,
        max_open_streams=args.max_open_streams,
        seed=args.seed,
        extra_forbidden_names=forbidden_names,
        max_doc_tokens=args.max_doc_tokens,
    )
    if state.get("mixer_state"):
        mixer.restore_state(state["mixer_state"])

    # Descobre max_seq_len real do modelo
    probe_ckpt = find_latest_checkpoint(pretrain_ckpt_dir) or base_ckpt
    model_meta = load_model_from_checkpoint(probe_ckpt)
    model_max_seq_len = int(model_meta.config.max_seq_len)
    del model_meta
    _clear_memory()

    def _chunk_size_fn(_c_idx: int) -> int:
        return int(args.chunk_tokens)

    prefetcher = AsyncChunkPrefetcher(
        mixer,
        tok,
        chunk_dir,
        chunk_tokens_fn=_chunk_size_fn,
        max_chunks=None,
        prefetch_ahead=args.prefetch_ahead,
    )

    try:
        while int(state["total_tokens_trained"]) < int(args.target_tokens):
            stats: ChunkBuildStats | None = prefetcher.next_chunk()
            if stats is None:
                break

            try:
                c_seq, c_bs, c_accum, c_gckpt = _resolve_chunk_batch_and_seq(
                    profile,
                    base_seq_len,
                    model_max_seq_len,
                    stats.chunk_index,
                    args.long_ctx_every,
                )
                pillar_summary = ", ".join(
                    f"{k}={v / max(1, stats.total_tokens) * 100:.1f}%"
                    for k, v in sorted(stats.tokens_by_pillar.items())
                )
                print(
                    f"\n--- [Chunk #{stats.chunk_index}] {stats.total_tokens:,} tokens "
                    f"({stats.docs_accepted:,} docs | filt={stats.docs_filtered} | dup={stats.docs_duplicate} | "
                    f"contam={stats.docs_contaminated} | build={stats.elapsed_sec:.1f}s) ---\n"
                    f"    Pilares: {pillar_summary}\n"
                    f"    Treino : seq={c_seq} | batch={c_bs}x{c_accum} | grad_ckpt={c_gckpt} | "
                    f"fontes_ativas={len(stats.active_sources)}",
                    flush=True,
                )

                ds_chunk = BinaryTokenDataset(stats.bin_path, seq_len=c_seq, vocab_size=tok.vocab_size)
                eff_batch = max(1, c_bs * c_accum)
                chunk_steps = max(1, len(ds_chunk) // eff_batch)

                resume_ckpt = find_latest_checkpoint(pretrain_ckpt_dir)
                init_from = None if resume_ckpt is not None else base_ckpt
                model = load_model_from_checkpoint(resume_ckpt if resume_ckpt is not None else base_ckpt)

                t_tr = time.monotonic()
                train_model(
                    model,
                    ds_chunk,
                    TrainConfig(
                        output_dir=str(pretrain_ckpt_dir),
                        batch_size=c_bs,
                        grad_accum_steps=c_accum,
                        learning_rate=args.lr,
                        min_lr=args.lr * 0.1,
                        warmup_steps=args.warmup_steps,
                        max_steps=chunk_steps,
                        extra_steps=chunk_steps,
                        save_every=max(1, min(args.save_every_steps, chunk_steps)),
                        log_every=max(1, min(20, chunk_steps)),
                        lr_schedule="constant_warmup",
                        gradient_checkpointing=c_gckpt,
                        # BinaryTokenDataset já está em /dev/shm (RAM): num_workers=0 evita deadlock de fork() com threads
                        num_workers=0,
                        use_compile=args.compile,
                        async_checkpoint=(not args.no_async_ckpt),
                        keep_optimizer_in_final=True,
                    ),
                    resume_from=resume_ckpt,
                    init_weights_from=init_from,
                )
                train_dt = time.monotonic() - t_tr
                del model, ds_chunk
                _clear_memory()

                tokens_trained_chunk = chunk_steps * eff_batch * c_seq
                state["total_tokens_trained"] = int(state["total_tokens_trained"]) + tokens_trained_chunk
                state["chunks_trained"] = int(state["chunks_trained"]) + 1
                state["mixer_state"] = stats.stream_state
                _save_json_safe(state_path, state)

                _append_jsonl(
                    metrics_path,
                    {
                        "event": "chunk",
                        "ts": time.time(),
                        "chunk_index": stats.chunk_index,
                        "chunk_tokens_built": stats.total_tokens,
                        "chunk_tokens_trained": tokens_trained_chunk,
                        "total_tokens_trained": state["total_tokens_trained"],
                        "seq_len": c_seq,
                        "steps": chunk_steps,
                        "train_sec": round(train_dt, 2),
                        "tok_per_sec": round(tokens_trained_chunk / max(1e-6, train_dt), 1),
                        "tokens_by_pillar": stats.tokens_by_pillar,
                        "active_sources": stats.active_sources,
                    },
                )
                print(
                    f"[Progresso] Acumulado: {state['total_tokens_trained']:,} / {args.target_tokens:,} tokens "
                    f"({state['total_tokens_trained'] / 1e9:.3f}B) | "
                    f"velocidade={tokens_trained_chunk / max(1e-6, train_dt):,.0f} tok/s",
                    flush=True,
                )
            finally:
                # Limpa imediatamente o .bin da System RAM / /tmp (0 GB de dataset acumulado!)
                stats.bin_path.unlink(missing_ok=True)

            # =================================================================
            # MARCO AUTOMÁTICO (a cada 500M tokens): Snapshot + Micro-Refresh SFT + Gate
            # =================================================================
            if int(state["total_tokens_trained"]) >= int(state["next_eval_tokens"]):
                mil_m = int(state["total_tokens_trained"] // 1_000_000)
                print(
                    f"\n==================== MARCO {mil_m:,}M TOKENS ====================",
                    flush=True,
                )
                latest_pre = find_latest_checkpoint(pretrain_ckpt_dir)
                if latest_pre is None:
                    raise RuntimeError("Checkpoint latest.pt ausente ao atingir marco.")

                # 1. Salva snapshot leve (sem otimizador, ~2.3 GB)
                milestone_ckpt = milestones_dir / f"milestone_{mil_m:06d}M.pt"
                m_snap = load_model_from_checkpoint(latest_pre)
                dummy_opt = torch.optim.SGD(m_snap.parameters(), lr=0.0)
                save_checkpoint(milestone_ckpt, m_snap, dummy_opt, step=mil_m, loss=0.0, include_optimizer=False)
                del m_snap, dummy_opt
                _clear_memory()

                protected = Path(state["best_milestone_ckpt"]) if state.get("best_milestone_ckpt") else None
                _prune_milestones(milestones_dir, keep_last=args.keep_milestones, protected_path=protected)

                # 2. Micro-Refresh SFT Poliglota & Multilíngue em ramo separado (não polui pretrain_ckpt!)
                eval_ckpt = milestone_ckpt
                if args.sft_refresh_steps > 0:
                    if not refresh_sft_jsonl.exists():
                        n_sft = _build_polyglot_refresh_sft(drive, refresh_sft_jsonl, seed=args.seed)
                        print(f"[Marco] Dataset SFT Poliglota/Multilíngue montado: {n_sft:,} conversas", flush=True)
                    sft_branch_dir = work_dir / f"sft_refresh_{mil_m:06d}M"
                    sft_model = load_model_from_checkpoint(milestone_ckpt)
                    ds_sft = SFTDataset(
                        refresh_sft_jsonl,
                        tok,
                        seq_len=min(args.sft_seq_len, sft_model.config.max_seq_len),
                    )
                    print(f"[Marco] Rodando Micro-Refresh SFT ({args.sft_refresh_steps} passos)...", flush=True)
                    eval_ckpt = train_model(
                        sft_model,
                        ds_sft,
                        TrainConfig(
                            output_dir=str(sft_branch_dir),
                            batch_size=profile.rft_batch_size,
                            grad_accum_steps=profile.rft_grad_accum,
                            learning_rate=1.5e-5,
                            min_lr=3.0e-6,
                            warmup_steps=max(5, args.sft_refresh_steps // 10),
                            max_steps=args.sft_refresh_steps,
                            save_every=max(1, args.sft_refresh_steps),
                            log_every=max(1, args.sft_refresh_steps // 5),
                            lr_schedule="cosine",
                            gradient_checkpointing=profile.gradient_checkpointing,
                            num_workers=profile.num_workers,
                        ),
                    )
                    del sft_model, ds_sft
                    _clear_memory()

                # 3. Benchmark Oficial + Smoke Poliglota e 11 Idiomas
                res = _run_full_eval_and_smoke(
                    eval_ckpt,
                    tok_path,
                    tmp_eval_dir,
                    profile,
                    mbpp_tasks,
                    he_tasks,
                    run_smoke=True,
                )
                print(
                    f"[Marco {mil_m:,}M] Eval={res['eval_passed']}/{res['eval_total']} | "
                    f"MBPP={res['mbpp_passed']}/{res['mbpp_total']} | "
                    f"HumanEval={res['humaneval_passed']}/{res['humaneval_total']} | "
                    f"TOTAL={res['total_passed']} (campeão={state['best_gate_score']})",
                    flush=True,
                )
                print("--- Smoke Test Poliglota & 11 Idiomas ---", flush=True)
                for tag, txt in res["smoke"].items():
                    snippet = txt.replace("\n", " ")[:140]
                    print(f"  [{tag:7s}] {snippet}", flush=True)

                promoted = False
                if int(res["total_passed"]) >= int(state["best_gate_score"]):
                    promoted = True
                    state["best_gate_score"] = int(res["total_passed"])
                    best_refreshed = milestones_dir / "best_refreshed.pt"
                    shutil.copy2(eval_ckpt, best_refreshed)
                    state["best_milestone_ckpt"] = str(milestone_ckpt)
                    official_best = moe_root / "best.pt"
                    shutil.copy2(eval_ckpt, official_best)
                    fp16_dir = drive / "exported" / "Lloavece-Koder-fp16"
                    export_model(official_best, tok_path, fp16_dir, precision="fp16")
                    print(
                        f"[Gate APROVADO] Novo campeão promovido para {official_best} e exportado em {fp16_dir}!",
                        flush=True,
                    )
                else:
                    print(
                        f"[Gate CONSERVADOR] Candidato ({res['total_passed']}) < Campeão ({state['best_gate_score']}); "
                        f"best.pt preservado enquanto pré-treino contínuo avança.",
                        flush=True,
                    )

                # Limpa diretório temporário do ramo SFT após avaliação/promoção
                if eval_ckpt != milestone_ckpt and eval_ckpt.parent.exists():
                    shutil.rmtree(eval_ckpt.parent, ignore_errors=True)

                _append_jsonl(
                    metrics_path,
                    {
                        "event": "milestone",
                        "ts": time.time(),
                        "milestone_m": mil_m,
                        "total_tokens_trained": state["total_tokens_trained"],
                        "promoted": promoted,
                        **res,
                    },
                )

                while int(state["next_eval_tokens"]) <= int(state["total_tokens_trained"]):
                    state["next_eval_tokens"] = int(state["next_eval_tokens"]) + int(args.eval_every_tokens)
                _save_json_safe(state_path, state)
    finally:
        prefetcher.close()
        _clear_memory()


if __name__ == "__main__":
    main()
