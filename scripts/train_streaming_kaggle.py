"""Orquestrador Unificado Kaggle (2x T4 DDP + rclone Drive) compatível com o Google Colab.

Características principais:
- Revezamento perfeito Colab <-> Kaggle na MESMA pasta `MyDrive/Lloavece/checkpoints/moe_upcycle/streaming_trillion/`:
  * Lê e grava `step_XXXXXX.pt` + `latest.pt` (espelho server-side no Drive, 0 banda extra),
    `stream_state.json` (cursores O(1) de todas as 157 fontes HF) e `best.pt`.
  * Zero repetição de dataset: o próximo ambiente sempre retoma do próximo chunk/cursor exato.
  * Batch efetivo global IDÊNTICO entre `1x L4` (Colab) e `2x T4` DDP (Kaggle).
- Trava anti-conflito: checa atividade recente no Drive (protege contra Colab ativo sem tocar no
  código do Colab) e gerencia `.kaggle_lock.json` contra sessões Kaggle duplicadas.
- Disco enxuto: mantém apenas `latest.pt` localmente em `/tmp/lloavece_work` (~6.94 GB), limpando
  chunks `.bin` imediatamente após cada passo.
- Parada graciosa (`--max-runtime-hours 11.0`): encerra antes do corte de 12h do Kaggle com sync
  completo no Drive e código de saída 0.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any, Callable, Iterator
import uuid

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from lloavece.data.ptbr_sft import (
    CORE_PTBR_ANCHORS,
    POLYGLOT_MULTILINGUAL_ANCHORS,
    POLYGLOT_MULTILINGUAL_SMOKE_PROMPTS,
)
from lloavece.data.streaming_corpus import (
    AsyncChunkPrefetcher,
    ChunkBuildStats,
    PolyglotEngineeringStreamMixer,
    StreamSource,
    build_default_polyglot_sources,
    pick_fast_chunk_dir,
)
from lloavece.eval_code import evaluate_model
from lloavece.model.transformer import LloaveceModel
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
from lloavece.train.rclone_sync import RcloneSyncer, write_rclone_config_from_env
from lloavece.train.trainer import (
    TrainConfig,
    _compute_lr,
    _resolve_device_and_dtype,
    _to_cpu_tree,
    find_latest_checkpoint,
    load_model_from_checkpoint,
    save_checkpoint,
    train_model,
)


def _clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="lloavece_kstate_", suffix=".json", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _save_compact_latest_checkpoint(
    latest_path: Path,
    model: LloaveceModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    loss: float,
) -> None:
    """Grava atomicamente apenas `latest.pt` no disco local (sem duplicar `step_*.pt` no Kaggle)."""
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "step": int(step),
        "loss": float(loss),
        "model_config": model.config.to_dict(),
        "model_state": _to_cpu_tree(model.state_dict()),
        "optimizer_state": _to_cpu_tree(optimizer.state_dict()),
    }
    tmp = latest_path.with_name(latest_path.name + ".tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, latest_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    # Garante que nenhum step_*.pt antigo fique duplicado ocupando disco local
    for entry in latest_path.parent.glob("step_*.pt"):
        entry.unlink(missing_ok=True)


def resolve_chunk_batch_and_seq(
    profile: HardwareProfile,
    base_seq_len: int,
    model_max_seq_len: int,
    chunk_index: int,
    long_ctx_every: int,
    *,
    world_size: int = 1,
) -> tuple[int, int, int, bool]:
    """Calcula `(seq_len, micro_bs, per_rank_accum, grad_ckpt)` mantendo o batch GLOBAL igual ao Colab.

    Exemplos:
    - `seq=2048` (`t4`, batch global 64): `world_size=1` -> `2x32=64` | `world_size=2` -> `2x16x2=64`.
    - `seq=8192` (batch global 32):       `world_size=1` -> `1x32=32` | `world_size=2` -> `1x16x2=32`.
    """
    ws = max(1, int(world_size))
    is_long = (
        long_ctx_every > 0
        and model_max_seq_len >= 8192
        and ((chunk_index + 1) % long_ctx_every == 0)
    )
    if is_long:
        seq_len = min(8192, model_max_seq_len)
        bs = 4 if profile.name == "tpu_v6e" else (2 if profile.name == "a100_80" else 1)
        global_accum = max(1, 32 // bs)
        per_rank_accum = max(1, global_accum // ws)
        grad_ckpt = profile.name != "tpu_v6e"
        return seq_len, bs, per_rank_accum, grad_ckpt

    seq_len = min(base_seq_len, model_max_seq_len)
    bs = profile.pretrain_batch_size
    global_accum = profile.pretrain_grad_accum
    grad_ckpt = profile.pretrain_grad_ckpt
    if seq_len > profile.pretrain_seq_len:
        scale = max(1, seq_len // max(1, profile.pretrain_seq_len))
        bs = max(1, bs // scale)
        global_accum = global_accum * scale
        grad_ckpt = True
    per_rank_accum = max(1, global_accum // ws)
    return seq_len, bs, per_rank_accum, grad_ckpt


def _build_polyglot_refresh_sft(
    work_root: Path,
    out_jsonl: Path,
    *,
    max_replay_examples: int = 3_500,
    seed: int = 42,
) -> int:
    sources = [
        work_root / "checkpoints" / "moe_upcycle" / "bilingual_polish" / "bilingual_polish.jsonl",
        work_root / "checkpoints" / "moe_upcycle" / "sft_bilingual_clean.jsonl",
        work_root / "data" / "sft_senior.jsonl",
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


def _prune_local_milestones(milestones_dir: Path, keep_last: int, protected_path: Path | None) -> None:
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

    if humaneval_limit < 164:
        try:
            all_he = load_humaneval_tasks(limit=None)
            forbidden.update(extract_task_forbidden_names(all_he))
        except Exception:
            pass

    return mbpp_tasks, he_tasks, forbidden


def _train_chunk_step_loop(
    *,
    dataset: BinaryTokenDataset,
    ckpt_dir: Path,
    base_ckpt: Path,
    batch_size: int,
    grad_accum_steps: int,
    chunk_steps: int,
    learning_rate: float,
    warmup_steps: int,
    save_every_steps: int,
    grad_ckpt: bool,
    dtype_pref: str,
    seed: int,
    rank: int,
    local_rank: int,
    world_size: int,
    is_ddp: bool,
    use_compile: bool = False,
) -> tuple[Path, int, float]:
    """Treina 1 chunk com suporte unificado a single-GPU/CPU e DDP (`2x T4`).

    Mantém o `state_dict()` do modelo e do `AdamW` 100% compatíveis com o Google Colab.
    """
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        if dtype_pref == "bf16" or (dtype_pref == "auto" and torch.cuda.is_bf16_supported()):
            amp_dtype = torch.bfloat16
        elif dtype_pref in ("fp16", "auto"):
            amp_dtype = torch.float16
        else:
            amp_dtype = torch.float32
    else:
        device, amp_dtype = _resolve_device_and_dtype(dtype_pref)

    resume_path = find_latest_checkpoint(ckpt_dir)
    src_path = resume_path if resume_path is not None else base_ckpt

    ckpt_cpu = torch.load(src_path, map_location="cpu", weights_only=False)
    from lloavece.model.config import LloaveceConfig

    model_cfg = LloaveceConfig(**ckpt_cpu["model_config"])
    raw_model = LloaveceModel(model_cfg)
    raw_model.load_state_dict(ckpt_cpu["model_state"])
    raw_model = raw_model.to(device)
    if grad_ckpt and device.type == "cuda":
        raw_model.gradient_checkpointing = True

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    if device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=learning_rate,
                betas=(0.9, 0.95),
                weight_decay=0.1,
                fused=True,
            )
        except Exception:
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=learning_rate,
                betas=(0.9, 0.95),
                weight_decay=0.1,
            )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=learning_rate,
            betas=(0.9, 0.95),
            weight_decay=0.1,
        )

    start_step = 0
    if resume_path is not None:
        if "optimizer_state" in ckpt_cpu:
            optimizer.load_state_dict(ckpt_cpu["optimizer_state"])
        start_step = int(ckpt_cpu.get("step", 0))
        if rank == 0:
            print(f"[Kaggle] Retomando de {resume_path.name} (step={start_step})", flush=True)
    del ckpt_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_module: Any = raw_model
    if use_compile and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            train_module = torch.compile(train_module)
            if rank == 0:
                print("[Kaggle] torch.compile ativado em CUDA.", flush=True)
        except Exception as exc:
            if rank == 0:
                print(f"[Kaggle] Aviso: torch.compile indisponível ({exc}); seguindo em eager.", flush=True)
            train_module = raw_model

    if is_ddp:
        train_module = DDP(
            train_module,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=bool(raw_model.config.use_moe),
        )

    target_max_steps = start_step + int(chunk_steps)
    tcfg = TrainConfig(
        output_dir=str(ckpt_dir),
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        learning_rate=learning_rate,
        min_lr=learning_rate * 0.1,
        warmup_steps=warmup_steps,
        max_steps=target_max_steps,
        lr_schedule="constant_warmup",
        grad_clip=1.0,
    )

    sampler: DistributedSampler | None = None
    if is_ddp:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=len(dataset) >= batch_size * world_size,
            seed=seed,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=len(dataset) >= batch_size,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
    if len(loader) == 0:
        raise ValueError("Dataset do chunk está vazio para o batch configurado.")

    use_amp = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    raw_model.train()

    epoch = 0
    if sampler is not None:
        sampler.set_epoch(epoch)
    data_iter = iter(loader)
    running_loss = 0.0
    step_loss = 0.0
    log_every = max(1, min(20, chunk_steps))
    log_t0 = time.monotonic()
    log_tokens = 0
    latest_path = ckpt_dir / "latest.pt"

    for step in range(start_step, target_max_steps):
        lr = _compute_lr(step, tcfg, total_steps=target_max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum_steps):
            try:
                x, y = next(data_iter)
            except StopIteration:
                epoch += 1
                if sampler is not None:
                    sampler.set_epoch(epoch)
                data_iter = iter(loader)
                x, y = next(data_iter)

            log_tokens += int(x.numel()) * world_size
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _, loss, _ = train_module(x, targets=y)
                assert loss is not None
                scaled_loss = loss / grad_accum_steps

            scaler.scale(scaled_loss).backward()
            step_loss += float(loss.item()) / grad_accum_steps

        if tcfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, tcfg.grad_clip)

        scaler.step(optimizer)
        scaler.update()

        running_loss += step_loss
        if rank == 0 and ((step + 1) % log_every == 0 or step == start_step):
            avg = running_loss / (1 if step == start_step else log_every)
            dt = max(1e-6, time.monotonic() - log_t0)
            tok_s = log_tokens / dt
            if step != start_step:
                running_loss = 0.0
                log_t0 = time.monotonic()
                log_tokens = 0
            aux_info = f" | aux={raw_model.last_aux_loss:.3f}" if raw_model.config.use_moe else ""
            print(
                f"[Kaggle] step {step + 1}/{target_max_steps} | loss={avg:.4f}{aux_info} | "
                f"lr={lr:.2e} | {tok_s:,.0f} tok/s (global, {world_size} GPU)",
                flush=True,
            )

        if save_every_steps > 0 and (step + 1) % save_every_steps == 0 and (step + 1) < target_max_steps:
            if rank == 0:
                t_s = time.monotonic()
                _save_compact_latest_checkpoint(latest_path, raw_model, optimizer, step + 1, step_loss)
                sz = latest_path.stat().st_size / (1024**3)
                print(
                    f"[Kaggle] Checkpoint local compacto salvo: latest.pt (step={step + 1}, {sz:.2f} GB em {time.monotonic() - t_s:.1f}s)",
                    flush=True,
                )
            if is_ddp:
                dist.barrier()

    # Garante checkpoint final exatamente no fim do chunk (mesmo step que será gravado em stream_state.json)
    if rank == 0:
        t_s = time.monotonic()
        _save_compact_latest_checkpoint(latest_path, raw_model, optimizer, target_max_steps, step_loss)
        sz = latest_path.stat().st_size / (1024**3)
        print(
            f"[Kaggle] Checkpoint fim-de-chunk salvo: latest.pt (step={target_max_steps}, {sz:.2f} GB em {time.monotonic() - t_s:.1f}s)",
            flush=True,
        )
    if is_ddp:
        dist.barrier()

    del train_module, raw_model, optimizer, loader, scaler
    _clear_memory()
    return latest_path, target_max_steps, step_loss


def _init_distributed() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 0, 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    return True, rank, local_rank, world_size


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Lloavece-Koder — Runner Unificado Kaggle (2x T4 DDP + rclone Drive, compatível com Colab)",
    )
    parser.add_argument("--drive-dir", default="/tmp/lloavece_work", help="Diretório local de trabalho no Kaggle")
    parser.add_argument("--rclone-remote", default="", help="Remote do Drive (ex.: gdrive:Lloavece). Vazio desativa sync.")
    parser.add_argument("--rclone-config", default="", help="Caminho opcional de rclone.conf")
    parser.add_argument("--rclone-secret-env", default="RCLONE_CONF", help="Variável de ambiente com rclone.conf")
    parser.add_argument("--work-subdir", default="streaming_trillion", help="Subpasta compartilhada com o Colab")
    parser.add_argument("--preset", default="balanced", choices=["balanced", "swe_extreme", "multilingual_heavy"])
    parser.add_argument("--target-tokens", type=int, default=19_000_000_000)
    parser.add_argument("--chunk-tokens", type=int, default=25_000_000)
    parser.add_argument("--eval-every-tokens", type=int, default=500_000_000)
    parser.add_argument("--max-open-streams", type=int, default=18)
    parser.add_argument("--max-doc-tokens", type=int, default=8192)
    parser.add_argument("--seq-len", type=int, default=0, help="0 = automático pelo perfil de hardware")
    parser.add_argument("--long-ctx-every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=8.0e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--save-every-steps", type=int, default=100)
    parser.add_argument("--sft-refresh-steps", type=int, default=150)
    parser.add_argument("--sft-seq-len", type=int, default=2048)
    parser.add_argument("--mbpp-limit", type=int, default=50)
    parser.add_argument("--humaneval-limit", type=int, default=50)
    parser.add_argument("--keep-remote-steps", type=int, default=2)
    parser.add_argument("--keep-milestones", type=int, default=3)
    parser.add_argument("--prefetch-ahead", type=int, default=1)
    parser.add_argument("--chunk-dir", default=None)
    parser.add_argument("--max-runtime-hours", type=float, default=11.0, help="Parada segura (0 = ilimitado)")
    parser.add_argument("--active-guard-minutes", type=float, default=20.0, help="Bloqueia se Drive mudou recentemente")
    parser.add_argument("--force-takeover", action="store_true", help="Ignora trava de atividade recente/lock")
    parser.add_argument("--skip-export-push", action="store_true", help="No marco, sobe best.pt mas pula pasta fp16")
    parser.add_argument("--skip-baseline-eval", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--gpu-profile",
        default="auto",
        choices=["auto", "a100_80", "a100_40", "tpu_v6e", "l4", "t4", "cpu"],
    )
    return parser


def run_kaggle_engine(
    args: argparse.Namespace,
    *,
    sources_override: list[StreamSource] | None = None,
    stream_factory: Callable[[StreamSource, dict[str, Any] | None], tuple[Any, Iterator[dict[str, Any]]]] | None = None,
    syncer_override: RcloneSyncer | None = None,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Executa o loop contínuo unificado (facilmente testável em CPU sem rede)."""
    is_ddp, rank, local_rank, world_size = _init_distributed()
    t_session_start = clock_fn()
    profile = detect_gpu_profile(args.gpu_profile)
    base_seq_len = args.seq_len if args.seq_len > 0 else profile.pretrain_seq_len

    work_root = Path(args.drive_dir)
    tok_path = work_root / "tokenizer.json"
    moe_root = work_root / "checkpoints" / "moe_upcycle"
    base_ckpt = moe_root / "best.pt"
    work_dir = moe_root / args.work_subdir
    pretrain_ckpt_dir = work_dir / "pretrain_ckpt"
    milestones_dir = work_dir / "milestones"
    state_path = work_dir / "stream_state.json"
    metrics_path = work_dir / "metrics_history.jsonl"
    refresh_sft_jsonl = work_dir / "polyglot_refresh_sft.jsonl"
    tmp_eval_dir = work_root / "tmp_eval"
    session_id = f"kaggle-{uuid.uuid4().hex[:10]}"

    syncer: RcloneSyncer | None = syncer_override
    lock_acquired = False
    chunks_run_this_session = 0
    stopped_due_to_time_limit = False

    try:
        if rank == 0:
            for d in (work_dir, pretrain_ckpt_dir, milestones_dir):
                d.mkdir(parents=True, exist_ok=True)
            chunk_dir = pick_fast_chunk_dir(args.chunk_dir)
            free_work_gb = shutil.disk_usage(work_root).free / (1024**3)
            free_chunk_gb = shutil.disk_usage(chunk_dir).free / (1024**3)
            print(
                f"================ LLOAVECE KAGGLE RELAY ENGINE ================\n"
                f"Hardware : {profile.device_name} (perfil={profile.name}, world_size={world_size} GPU)\n"
                f"Work Dir : {work_root} ({free_work_gb:.1f} GB livres) | Chunk Dir: {chunk_dir} ({free_chunk_gb:.1f} GB livres)\n"
                f"Remote   : {args.rclone_remote or 'desativado (local)'} | subdir={args.work_subdir}\n"
                f"Meta     : {args.target_tokens:,} tokens | chunk={args.chunk_tokens:,} | limite={args.max_runtime_hours:.1f}h\n"
                f"==============================================================",
                flush=True,
            )

            if syncer is None and args.rclone_remote.strip():
                cfg_path: Path | None = Path(args.rclone_config) if args.rclone_config.strip() else None
                if cfg_path is None:
                    default_cfg = Path.home() / ".config" / "rclone" / "rclone.conf"
                    if default_cfg.exists():
                        cfg_path = default_cfg
                    elif os.environ.get(args.rclone_secret_env, "").strip():
                        cfg_path = write_rclone_config_from_env(args.rclone_secret_env)
                syncer = RcloneSyncer(args.rclone_remote, work_root, config_path=cfg_path)

            if syncer is not None:
                # 1. Protege contra Colab ainda ativo (sem editar o código do Colab!)
                if not args.force_takeover:
                    busy, reason = syncer.check_recent_remote_activity(
                        args.work_subdir,
                        guard_minutes=args.active_guard_minutes,
                    )
                    if busy:
                        raise RuntimeError(
                            f"[Anti-Conflito] {reason} "
                            "Pare o Colab antes de iniciar no Kaggle ou passe --force-takeover."
                        )
                # 2. Protege contra duas sessões Kaggle simultâneas
                syncer.acquire_lock(args.work_subdir, session_id, force=args.force_takeover)
                lock_acquired = True
                # 3. Baixa estado mais recente compartilhado com o Colab
                boot = syncer.bootstrap_shared_workspace(args.work_subdir)
                print(
                    f"[Sync] Bootstrap concluído | ckpt={boot['pulled_ckpt_name'] or 'best.pt (novo)'} | "
                    f"stream_state={boot['has_stream_state']} | refresh_sft={boot['has_refresh_sft']}",
                    flush=True,
                )

            for req, label in [(tok_path, "tokenizer.json"), (base_ckpt, "best.pt")]:
                if not req.exists():
                    raise FileNotFoundError(f"{label} não encontrado em {req}")

        if is_ddp:
            dist.barrier()

        tok = CodeTokenizer.load(tok_path)

        state: dict[str, Any] = {}
        model_max_seq_len = 8192
        mbpp_tasks: list[Any] = []
        he_tasks: list[Any] = []
        forbidden_names: set[str] = set()
        prefetcher: AsyncChunkPrefetcher | None = None

        if rank == 0:
            mbpp_tasks, he_tasks, forbidden_names = _load_eval_suites_and_decontam(
                mbpp_limit=args.mbpp_limit,
                humaneval_limit=args.humaneval_limit,
            )
            print(
                f"[Descontaminação] {len(forbidden_names)} marcadores bloqueados | "
                f"Eval=10, MBPP={len(mbpp_tasks)}, HumanEval={len(he_tasks)}",
                flush=True,
            )

            if state_path.exists():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                print(
                    f"[Retomada] Estado carregado: tokens={state.get('total_tokens_trained', 0):,} | "
                    f"chunks={state.get('chunks_trained', 0)} | best_gate={state.get('best_gate_score', -1)}",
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

            if int(state.get("best_gate_score", -1)) < 0:
                if args.skip_baseline_eval:
                    state["best_gate_score"] = 0
                else:
                    print("[Baseline] Avaliando campeão atual...", flush=True)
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
                    _append_jsonl(metrics_path, {"event": "baseline", "ts": time.time(), **base_res})
                _save_json_atomic(state_path, state)

            probe_ckpt = find_latest_checkpoint(pretrain_ckpt_dir) or base_ckpt
            model_meta = load_model_from_checkpoint(probe_ckpt)
            model_max_seq_len = int(model_meta.config.max_seq_len)
            del model_meta
            _clear_memory()

        if is_ddp:
            meta_box = [model_max_seq_len]
            dist.broadcast_object_list(meta_box, src=0)
            model_max_seq_len = int(meta_box[0])

        try:
            if rank == 0 and int(state["total_tokens_trained"]) < int(args.target_tokens):
                sources = sources_override if sources_override is not None else build_default_polyglot_sources(args.preset)
                mixer = PolyglotEngineeringStreamMixer(
                    sources,
                    max_open_streams=args.max_open_streams,
                    seed=args.seed,
                    extra_forbidden_names=forbidden_names,
                    max_doc_tokens=args.max_doc_tokens,
                    stream_factory=stream_factory,
                )
                if state.get("mixer_state"):
                    mixer.restore_state(state["mixer_state"])

                chunk_dir = pick_fast_chunk_dir(args.chunk_dir)
                prefetcher = AsyncChunkPrefetcher(
                    mixer,
                    tok,
                    chunk_dir,
                    chunk_tokens_fn=lambda _idx: int(args.chunk_tokens),
                    max_chunks=None,
                    prefetch_ahead=args.prefetch_ahead,
                )

            while True:
                # Decisão centralizada no Rank 0 e transmitida para todos os ranks
                dispatch_msg: list[Any] = [False, "", 0, 0, 0, 0, False]
                stats: ChunkBuildStats | None = None

                if rank == 0:
                    if int(state["total_tokens_trained"]) < int(args.target_tokens) and prefetcher is not None:
                        stats = prefetcher.next_chunk()
                        if stats is not None:
                            c_seq, c_bs, c_accum, c_gckpt = resolve_chunk_batch_and_seq(
                                profile,
                                base_seq_len,
                                model_max_seq_len,
                                stats.chunk_index,
                                args.long_ctx_every,
                                world_size=world_size,
                            )
                            dispatch_msg = [True, str(stats.bin_path), stats.chunk_index, c_seq, c_bs, c_accum, c_gckpt]
                            pillar_summary = ", ".join(
                                f"{k}={v / max(1, stats.total_tokens) * 100:.1f}%"
                                for k, v in sorted(stats.tokens_by_pillar.items())
                            )
                            print(
                                f"\n--- [Chunk #{stats.chunk_index}] {stats.total_tokens:,} tokens "
                                f"({stats.docs_accepted:,} docs | filt={stats.docs_filtered} | dup={stats.docs_duplicate} | "
                                f"contam={stats.docs_contaminated} | build={stats.elapsed_sec:.1f}s) ---\n"
                                f"    Pilares: {pillar_summary}\n"
                                f"    Treino : seq={c_seq} | batch={c_bs}x{c_accum}x{world_size}GPU (global={c_bs * c_accum * world_size}) | "
                                f"grad_ckpt={c_gckpt} | fontes_ativas={len(stats.active_sources)}",
                                flush=True,
                            )

                if is_ddp:
                    dist.broadcast_object_list(dispatch_msg, src=0)

                should_run, bin_path_str, c_idx, c_seq, c_bs, c_accum, c_gckpt = dispatch_msg
                if not should_run:
                    break

                bin_path = Path(bin_path_str)
                ds_chunk = BinaryTokenDataset(bin_path, seq_len=int(c_seq), vocab_size=tok.vocab_size)
                eff_global_batch = max(1, int(c_bs) * int(c_accum) * world_size)
                chunk_steps = max(1, len(ds_chunk) // eff_global_batch)

                t_tr = time.monotonic()
                latest_ckpt_path, end_step, _last_loss = _train_chunk_step_loop(
                    dataset=ds_chunk,
                    ckpt_dir=pretrain_ckpt_dir,
                    base_ckpt=base_ckpt,
                    batch_size=int(c_bs),
                    grad_accum_steps=int(c_accum),
                    chunk_steps=chunk_steps,
                    learning_rate=args.lr,
                    warmup_steps=args.warmup_steps,
                    save_every_steps=args.save_every_steps,
                    grad_ckpt=bool(c_gckpt),
                    dtype_pref=args.dtype,
                    seed=args.seed + int(c_idx),
                    rank=rank,
                    local_rank=local_rank,
                    world_size=world_size,
                    is_ddp=is_ddp,
                    use_compile=args.compile,
                )
                train_dt = time.monotonic() - t_tr
                del ds_chunk

                # Garante que Rank 1 fechou o memmap antes do Rank 0 apagar o `.bin`
                if is_ddp:
                    dist.barrier()

                stop_after_chunk = False
                if rank == 0:
                    assert stats is not None
                    bin_path.unlink(missing_ok=True)
                    chunks_run_this_session += 1

                    tokens_trained_chunk = chunk_steps * eff_global_batch * int(c_seq)
                    state["total_tokens_trained"] = int(state["total_tokens_trained"]) + tokens_trained_chunk
                    state["chunks_trained"] = int(state["chunks_trained"]) + 1
                    state["mixer_state"] = stats.stream_state
                    _save_json_atomic(state_path, state)

                    _append_jsonl(
                        metrics_path,
                        {
                            "event": "chunk",
                            "ts": time.time(),
                            "runner": "kaggle",
                            "world_size": world_size,
                            "chunk_index": stats.chunk_index,
                            "step": end_step,
                            "chunk_tokens_built": stats.total_tokens,
                            "chunk_tokens_trained": tokens_trained_chunk,
                            "total_tokens_trained": state["total_tokens_trained"],
                            "seq_len": int(c_seq),
                            "steps": chunk_steps,
                            "train_sec": round(train_dt, 2),
                            "tok_per_sec": round(tokens_trained_chunk / max(1e-6, train_dt), 1),
                            "tokens_by_pillar": stats.tokens_by_pillar,
                            "active_sources": stats.active_sources,
                        },
                    )
                    print(
                        f"[Progresso] step={end_step} | Acumulado: {state['total_tokens_trained']:,} / {args.target_tokens:,} "
                        f"({state['total_tokens_trained'] / 1e9:.3f}B) | velocidade={tokens_trained_chunk / max(1e-6, train_dt):,.0f} tok/s",
                        flush=True,
                    )

                    # Sync imediato para o Drive (step_XXXXXX.pt -> server-side latest.pt -> metrics -> stream_state.json)
                    if syncer is not None:
                        t_up = time.monotonic()
                        pushed_name = syncer.sync_chunk_to_drive(
                            args.work_subdir,
                            global_step=end_step,
                            local_ckpt=latest_ckpt_path,
                            keep_remote_steps=args.keep_remote_steps,
                        )
                        syncer.heartbeat_lock(args.work_subdir, session_id, step=end_step)
                        print(f"[Sync] Chunk salvo no Drive: {pushed_name} + latest.pt + stream_state.json ({time.monotonic() - t_up:.1f}s)", flush=True)

                    # Marco automático (500M tokens) — executado apenas no Rank 0
                    if int(state["total_tokens_trained"]) >= int(state["next_eval_tokens"]):
                        mil_m = int(state["total_tokens_trained"] // 1_000_000)
                        print(f"\n==================== MARCO {mil_m:,}M TOKENS ====================", flush=True)
                        milestone_ckpt = milestones_dir / f"milestone_{mil_m:06d}M.pt"
                        m_snap = load_model_from_checkpoint(latest_ckpt_path)
                        dummy_opt = torch.optim.SGD(m_snap.parameters(), lr=0.0)
                        save_checkpoint(milestone_ckpt, m_snap, dummy_opt, step=mil_m, loss=0.0, include_optimizer=False)
                        del m_snap, dummy_opt
                        _clear_memory()

                        protected = Path(state["best_milestone_ckpt"]) if state.get("best_milestone_ckpt") else None
                        _prune_local_milestones(milestones_dir, keep_last=args.keep_milestones, protected_path=protected)

                        eval_ckpt = milestone_ckpt
                        if args.sft_refresh_steps > 0:
                            if not refresh_sft_jsonl.exists():
                                n_sft = _build_polyglot_refresh_sft(work_root, refresh_sft_jsonl, seed=args.seed)
                                print(f"[Marco] Dataset SFT Poliglota/Multilíngue montado: {n_sft:,} conversas", flush=True)
                            sft_branch_dir = work_dir / f"sft_refresh_{mil_m:06d}M"
                            sft_model = load_model_from_checkpoint(milestone_ckpt)
                            ds_sft = SFTDataset(
                                refresh_sft_jsonl,
                                tok,
                                seq_len=min(args.sft_seq_len, sft_model.config.max_seq_len),
                            )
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
                                    num_workers=0,
                                ),
                            )
                            del sft_model, ds_sft
                            _clear_memory()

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
                        for tag, txt in res["smoke"].items():
                            print(f"  [{tag:7s}] {txt.replace(chr(10), ' ')[:140]}", flush=True)

                        promoted = False
                        best_refreshed = milestones_dir / "best_refreshed.pt"
                        fp16_dir = work_root / "exported" / "Lloavece-Koder-fp16"
                        if int(res["total_passed"]) >= int(state["best_gate_score"]):
                            promoted = True
                            state["best_gate_score"] = int(res["total_passed"])
                            shutil.copy2(eval_ckpt, best_refreshed)
                            state["best_milestone_ckpt"] = str(milestone_ckpt)
                            shutil.copy2(eval_ckpt, base_ckpt)
                            export_model(base_ckpt, tok_path, fp16_dir, precision="fp16")
                            print(f"[Gate APROVADO] Novo campeão oficial promovido em best.pt!", flush=True)
                        else:
                            print(
                                f"[Gate CONSERVADOR] Candidato ({res['total_passed']}) < Campeão ({state['best_gate_score']}); best.pt preservado.",
                                flush=True,
                            )

                        if eval_ckpt != milestone_ckpt and eval_ckpt.parent.exists():
                            shutil.rmtree(eval_ckpt.parent, ignore_errors=True)

                        _append_jsonl(
                            metrics_path,
                            {
                                "event": "milestone",
                                "ts": time.time(),
                                "runner": "kaggle",
                                "milestone_m": mil_m,
                                "total_tokens_trained": state["total_tokens_trained"],
                                "promoted": promoted,
                                **res,
                            },
                        )
                        while int(state["next_eval_tokens"]) <= int(state["total_tokens_trained"]):
                            state["next_eval_tokens"] = int(state["next_eval_tokens"]) + int(args.eval_every_tokens)
                        _save_json_atomic(state_path, state)

                        if syncer is not None:
                            syncer.sync_milestone_to_drive(
                                args.work_subdir,
                                promoted=promoted,
                                milestone_ckpt=milestone_ckpt,
                                best_refreshed_ckpt=best_refreshed if promoted else None,
                                export_dir=fp16_dir if promoted else None,
                                keep_remote_milestones=args.keep_milestones,
                                skip_export_push=args.skip_export_push,
                            )
                            # Reenvia metrics e stream_state atualizados com next_eval_tokens
                            syncer.push_file(metrics_path, remote_rel_path=f"checkpoints/moe_upcycle/{args.work_subdir}/metrics_history.jsonl")
                            syncer.push_file(state_path, remote_rel_path=f"checkpoints/moe_upcycle/{args.work_subdir}/stream_state.json")

                        if tmp_eval_dir.exists():
                            shutil.rmtree(tmp_eval_dir, ignore_errors=True)

                    # Checa limite seguro de tempo do Kaggle (11.0h)
                    if args.max_runtime_hours > 0:
                        elapsed_h = (clock_fn() - t_session_start) / 3600.0
                        if elapsed_h >= float(args.max_runtime_hours):
                            stopped_due_to_time_limit = True
                            stop_after_chunk = True
                            print(
                                f"[Kaggle] Limite seguro atingido ({elapsed_h:.2f}h >= {args.max_runtime_hours:.2f}h). "
                                "Tudo salvo no Google Drive — encerrando graciosamente!",
                                flush=True,
                            )

                if is_ddp:
                    stop_box = [stop_after_chunk]
                    dist.broadcast_object_list(stop_box, src=0)
                    stop_after_chunk = bool(stop_box[0])
                if stop_after_chunk:
                    break

            return {
                "chunks_run": chunks_run_this_session,
                "stopped_due_to_time_limit": stopped_due_to_time_limit,
                "total_tokens_trained": int(state.get("total_tokens_trained", 0)) if rank == 0 else 0,
            }
        finally:
            if prefetcher is not None:
                prefetcher.close()
    finally:
        if rank == 0 and syncer is not None and lock_acquired:
            try:
                syncer.release_lock(args.work_subdir)
            except Exception as exc:
                print(f"[Sync] Aviso ao liberar lock: {exc}", flush=True)
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()
        _clear_memory()


def main() -> None:
    args = _build_arg_parser().parse_args()
    run_kaggle_engine(args)


if __name__ == "__main__":
    main()
