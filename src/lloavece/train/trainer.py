"""Loop de treinamento da Lloavece (CPU local ou CUDA T4/A100 no Colab)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

import torch
from torch.utils.data import DataLoader, Dataset

from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel, MoEFeedForward
from lloavece.train.hardware import get_xla_device, is_xla_device, xla_mark_step


@dataclass
class TrainConfig:
    output_dir: str = "checkpoints/lloavece"
    batch_size: int = 8
    grad_accum_steps: int = 4
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 100
    max_steps: int = 1000
    save_every: int = 250
    log_every: int = 20
    grad_clip: float = 1.0
    dtype: str = "auto"  # "auto", "bf16", "fp16", "fp32"
    lr_schedule: str = "wsd"  # "wsd" (Warmup-Stable-Decay) ou "cosine"
    z_loss_weight: float = 0.0
    gradient_checkpointing: bool = True
    freeze_layer_indices: tuple[int, ...] = ()
    freeze_embeddings: bool = False
    freeze_non_moe: bool = False
    num_workers: int = 0


def _resolve_device_and_dtype(dtype_pref: str) -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if dtype_pref == "bf16" or (dtype_pref == "auto" and torch.cuda.is_bf16_supported()):
            return device, torch.bfloat16
        if dtype_pref in ("fp16", "auto"):
            return device, torch.float16
        return device, torch.float32
    xla_dev = get_xla_device()
    if xla_dev is not None:
        return xla_dev, torch.bfloat16
    return torch.device("cpu"), torch.float32


def _compute_lr(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.min_lr

    if cfg.lr_schedule == "wsd":
        decay_steps = max(1, int(0.15 * cfg.max_steps))
        stable_end = max(cfg.warmup_steps, cfg.max_steps - decay_steps)
        if step < stable_end:
            return cfg.learning_rate
        progress = (step - stable_end) / max(1, cfg.max_steps - stable_end)
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)

    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")


def _is_fuse_mount(path: Path) -> bool:
    return str(path).startswith("/content/drive")


def _to_cpu_tree(obj: object) -> object:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_tree(v) for v in obj)
    return obj


def save_checkpoint(
    path: Path,
    model: LloaveceModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    loss: float,
    *,
    include_optimizer: bool = True,
) -> None:
    """Salva checkpoint via disco local (/tmp) antes de copiar para evitar travamentos no DriveFS."""
    xla_mark_step()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "step": step,
        "loss": loss,
        "model_config": model.config.to_dict(),
        "model_state": _to_cpu_tree(model.state_dict()),
    }
    if include_optimizer:
        payload["optimizer_state"] = _to_cpu_tree(optimizer.state_dict())

    fd, tmp_name = tempfile.mkstemp(prefix="lloavece_ckpt_", suffix=".pt")
    os.close(fd)
    local_tmp = Path(tmp_name)
    try:
        torch.save(payload, local_tmp)
        if _is_fuse_mount(path):
            shutil.copyfile(local_tmp, path)
        else:
            dest_tmp = path.with_suffix(".pt.tmp")
            shutil.copyfile(local_tmp, dest_tmp)
            os.replace(dest_tmp, path)
    finally:
        local_tmp.unlink(missing_ok=True)


def find_latest_checkpoint(ckpt_dir: Path) -> Path | None:
    """Retorna o checkpoint mais recente (step_XXXXXX.pt ou latest.pt) em um diretório."""
    if not ckpt_dir.exists():
        return None
    step_files: list[tuple[int, Path]] = []
    for entry in ckpt_dir.iterdir():
        m = _STEP_CKPT_RE.match(entry.name)
        if m and entry.is_file() and entry.stat().st_size > 0:
            step_files.append((int(m.group(1)), entry))
    step_files.sort(key=lambda item: item[0], reverse=True)
    if step_files:
        return step_files[0][1]
    latest = ckpt_dir / "latest.pt"
    if latest.exists() and latest.stat().st_size > 0:
        return latest
    return None


def _save_periodic_checkpoints(
    out_dir: Path,
    model: LloaveceModel,
    optimizer: torch.optim.Optimizer,
    step_num: int,
    loss: float,
    keep_last: int = 2,
) -> None:
    t0 = time.monotonic()
    step_path = out_dir / f"step_{step_num:06d}.pt"
    save_checkpoint(step_path, model, optimizer, step_num, loss, include_optimizer=True)
    latest_path = out_dir / "latest.pt"
    shutil.copyfile(step_path, latest_path)

    step_files: list[tuple[int, Path]] = []
    for entry in out_dir.iterdir():
        m = _STEP_CKPT_RE.match(entry.name)
        if m and entry.is_file():
            step_files.append((int(m.group(1)), entry))
    step_files.sort(key=lambda item: item[0], reverse=True)
    for _, old_path in step_files[keep_last:]:
        old_path.unlink(missing_ok=True)

    size_gb = step_path.stat().st_size / (1024**3)
    dt = time.monotonic() - t0
    print(f"[Lloavece] Checkpoint salvo: {step_path.name} ({size_gb:.2f} GB em {dt:.1f}s)", flush=True)


def _load_best_resume_checkpoint(
    resume_from: Path,
    out_dir: Path,
    device: torch.device,
) -> tuple[dict[str, object], Path] | None:
    step_files: list[tuple[int, Path]] = []
    if out_dir.exists():
        for entry in out_dir.iterdir():
            m = _STEP_CKPT_RE.match(entry.name)
            if m and entry.is_file() and entry.stat().st_size > 0:
                step_files.append((int(m.group(1)), entry))
    step_files.sort(key=lambda item: item[0], reverse=True)

    best_ckpt: dict[str, object] | None = None
    best_path: Path | None = None
    best_step = -1

    # Testa o step_XXXXXX.pt mais recente (e só cai para anteriores se estiver corrompido)
    for _, cand in step_files:
        try:
            ckpt = torch.load(cand, map_location=device, weights_only=False)
            best_ckpt = ckpt
            best_path = cand
            best_step = int(ckpt.get("step", 0))
            break
        except Exception as exc:
            print(f"[Lloavece] Aviso: falha ao ler {cand.name} ({exc}); tentando anterior...", flush=True)

    if resume_from.exists() and resume_from != best_path and resume_from.stat().st_size > 0:
        try:
            latest_ckpt = torch.load(resume_from, map_location=device, weights_only=False)
            latest_step = int(latest_ckpt.get("step", 0))
            if latest_step > best_step:
                best_ckpt = latest_ckpt
                best_path = resume_from
        except Exception as exc:
            print(f"[Lloavece] Aviso: falha ao ler {resume_from.name} ({exc}); mantendo melhor válido.", flush=True)

    if best_ckpt is None or best_path is None:
        return None
    return best_ckpt, best_path


def train_model(
    model: LloaveceModel,
    dataset: Dataset,
    train_cfg: TrainConfig,
    resume_from: str | Path | None = None,
    init_weights_from: str | Path | None = None,
) -> Path:
    """Treina o modelo Lloavece com suporte a retomada automática e congelamento seletivo."""
    device, amp_dtype = _resolve_device_and_dtype(train_cfg.dtype)
    is_tpu = is_xla_device(device)
    if is_tpu:
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device)
    if train_cfg.gradient_checkpointing and (device.type == "cuda" or is_tpu):
        model.gradient_checkpointing = True

    if init_weights_from is not None and Path(init_weights_from).exists():
        init_ckpt = torch.load(init_weights_from, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state"])

    # Congelamento seletivo: preserva base original intacta (Block Expansion ou MoE Router/Experts Warmup)
    if train_cfg.freeze_non_moe:
        for p in model.parameters():
            p.requires_grad = False
        for layer in model.layers:
            if isinstance(layer.ffn, MoEFeedForward):
                for p in layer.ffn.router.parameters():
                    p.requires_grad = True
                for p in layer.ffn.experts.parameters():
                    p.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = True
        if train_cfg.freeze_embeddings:
            for p in model.embed_tokens.parameters():
                p.requires_grad = False
            if not model.config.tie_word_embeddings:
                for p in model.lm_head.parameters():
                    p.requires_grad = False
        for idx in train_cfg.freeze_layer_indices:
            if 0 <= idx < len(model.layers):
                for p in model.layers[idx].parameters():
                    p.requires_grad = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("Nenhum parâmetro treinável disponível após congelamento.")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=train_cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=train_cfg.weight_decay,
    )

    start_step = 0
    out_dir = Path(train_cfg.output_dir)
    if resume_from is not None:
        loaded = _load_best_resume_checkpoint(Path(resume_from), out_dir, device)
        if loaded is not None:
            ckpt, loaded_path = loaded
            model.load_state_dict(ckpt["model_state"])
            if "optimizer_state" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            start_step = int(ckpt.get("step", 0))
            print(f"[Lloavece] Retomando de {loaded_path.name} (step={start_step})", flush=True)

    use_amp = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    loader = DataLoader(
        dataset,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        drop_last=len(dataset) >= train_cfg.batch_size,
        num_workers=train_cfg.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=train_cfg.num_workers > 0,
        prefetch_factor=4 if train_cfg.num_workers > 0 else None,
    )
    if len(loader) == 0:
        raise ValueError("Dataset vazio para treinamento.")

    out_dir = Path(train_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.train()

    data_iter = iter(loader)
    running_loss = 0.0
    last_ckpt = out_dir / "latest.pt"

    for step in range(start_step, train_cfg.max_steps):
        lr = _compute_lr(step, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(train_cfg.grad_accum_steps):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x, y = next(data_iter)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits, loss, _ = model(x, targets=y)
                assert loss is not None
                if train_cfg.z_loss_weight > 0:
                    z_loss = train_cfg.z_loss_weight * torch.logsumexp(logits.float(), dim=-1).pow(2).mean()
                    loss = loss + z_loss
                scaled_loss = loss / train_cfg.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            if is_tpu:
                xla_mark_step()
            step_loss += float(loss.item()) / train_cfg.grad_accum_steps

        if train_cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, train_cfg.grad_clip)

        scaler.step(optimizer)
        scaler.update()
        if is_tpu:
            xla_mark_step()

        running_loss += step_loss
        if (step + 1) % train_cfg.log_every == 0 or step == start_step:
            avg = running_loss / (1 if step == start_step else train_cfg.log_every)
            if step != start_step:
                running_loss = 0.0
            aux_info = f" | aux={model.last_aux_loss:.3f}" if model.config.use_moe else ""
            print(
                f"[Lloavece] step {step + 1}/{train_cfg.max_steps} | loss={avg:.4f}{aux_info} | lr={lr:.2e}",
                flush=True,
            )

        if (step + 1) % train_cfg.save_every == 0:
            _save_periodic_checkpoints(out_dir, model, optimizer, step + 1, step_loss)

    final_ckpt = out_dir / "final.pt"
    last_loss = step_loss if start_step < train_cfg.max_steps else 0.0
    save_checkpoint(final_ckpt, model, optimizer, train_cfg.max_steps, last_loss, include_optimizer=False)
    for entry in out_dir.iterdir():
        if entry.name == "latest.pt" or _STEP_CKPT_RE.match(entry.name):
            entry.unlink(missing_ok=True)
    return final_ckpt


def load_model_from_checkpoint(ckpt_path: str | Path, device: str = "cpu") -> LloaveceModel:
    """Carrega um LloaveceModel a partir de um checkpoint .pt."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = LloaveceConfig(**ckpt["model_config"])
    model = LloaveceModel(cfg)
    model.load_state_dict(ckpt["model_state"])
    return model
