"""Detecção automática de GPU e calibração máxima de VRAM/Compute para a Lloavece."""

from __future__ import annotations

from dataclasses import dataclass
import os
import torch


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    device_name: str
    vram_gb: float
    rft_batch_size: int
    rft_grad_accum: int
    dpo_batch_size: int
    dpo_grad_accum: int
    gradient_checkpointing: bool
    dpo_gradient_checkpointing: bool
    rollout_prompt_batch: int
    eval_prompt_batch: int
    num_workers: int
    pretrain_seq_len: int = 2048
    pretrain_batch_size: int = 4
    pretrain_grad_accum: int = 16
    pretrain_grad_ckpt: bool = True


_PROFILES: dict[str, tuple[int, int, int, int, bool, bool, int, int, int, int, int, int, bool]] = {
    # (rft_b, rft_acc, dpo_b, dpo_acc, grad_ckpt, dpo_grad_ckpt, rollout_p_b, eval_p_b, num_workers,
    #  pre_seq, pre_b, pre_acc, pre_grad_ckpt)
    "a100_80": (8, 4, 4, 4, False, False, 8, 20, 4, 4096, 8, 8, False),
    "a100_40": (4, 8, 4, 4, False, True, 4, 10, 4, 4096, 4, 16, True),
    "tpu_v6e": (12, 3, 8, 4, False, True, 16, 20, 4, 4096, 8, 8, False),
    "l4": (4, 8, 2, 8, True, True, 2, 5, 4, 2048, 4, 16, True),
    "t4": (2, 16, 2, 8, True, True, 1, 2, 2, 2048, 2, 32, True),
    "cpu": (2, 8, 1, 8, False, False, 1, 1, 0, 512, 2, 4, False),
}


def get_xla_device() -> torch.device | None:
    """Retorna o device TPU/XLA caso `torch_xla` ou backend PrivateUse1 `tpu` esteja ativo."""
    try:
        import torch_xla  # type: ignore[import-not-found]

        dev = torch_xla.device()
        if dev is not None:
            return dev
    except Exception:
        pass

    try:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        dev = xm.xla_device()
        if dev is not None:
            return dev
    except Exception:
        pass

    # Suporte ao backend nativo PrivateUse1 renomeado para 'tpu' (Colab TPU v6e PyTorch 2.9+)
    try:
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None:
            is_avail = getattr(tpu_mod, "is_available", None)
            if callable(is_avail) and is_avail():
                return torch.device("tpu")
            if os.environ.get("PJRT_DEVICE", "").upper() == "TPU" or os.environ.get("COLAB_TPU_ADDR"):
                dev = torch.device("tpu")
                _ = torch.empty(1, device=dev)
                return dev
    except Exception:
        pass

    return None


def is_xla_device(device: torch.device) -> bool:
    return device.type in ("xla", "tpu")


def xla_mark_step() -> None:
    """Dispara a execução do grafo compilado na TPU (XLA ou PrivateUse1)."""
    try:
        import torch_xla  # type: ignore[import-not-found]

        torch_xla.sync()
        return
    except Exception:
        pass
    try:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        xm.mark_step()
        return
    except Exception:
        pass
    try:
        tpu_mod = getattr(torch, "tpu", None)
        sync = getattr(tpu_mod, "synchronize", None)
        if callable(sync):
            sync()
    except Exception:
        pass


def detect_gpu_profile(
    profile_override: str = "auto",
    *,
    vram_gb_override: float | None = None,
    device_name_override: str | None = None,
) -> HardwareProfile:
    """Detecta a GPU ou TPU ativa e retorna o perfil que extrai máxima velocidade sem OOM."""
    xla_dev: torch.device | None = None
    if vram_gb_override is not None:
        vram_gb = float(vram_gb_override)
        device_name = device_name_override or f"MockGPU-{vram_gb:.0f}GB"
    elif torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        device_name = props.name
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    elif (xla_dev := get_xla_device()) is not None:
        vram_gb = 32.0
        device_name = f"Google Cloud TPU ({xla_dev})"
    else:
        vram_gb = 0.0
        device_name = "CPU"

    key = profile_override.strip().lower()
    if key == "auto":
        if xla_dev is not None:
            key = "tpu_v6e"
        elif vram_gb >= 70.0:
            key = "a100_80"
        elif vram_gb >= 36.0:
            key = "a100_40"
        elif vram_gb >= 20.0:
            key = "l4"
        elif vram_gb >= 12.0:
            key = "t4"
        else:
            key = "cpu"
    elif key not in _PROFILES:
        raise ValueError(f"Perfil de GPU desconhecido: {profile_override!r}. Opções: auto, {', '.join(_PROFILES)}")

    (
        rft_b,
        rft_acc,
        dpo_b,
        dpo_acc,
        g_ckpt,
        dpo_g_ckpt,
        ro_b,
        ev_b,
        n_work,
        pre_seq,
        pre_b,
        pre_acc,
        pre_g_ckpt,
    ) = _PROFILES[key]
    return HardwareProfile(
        name=key,
        device_name=device_name,
        vram_gb=vram_gb,
        rft_batch_size=rft_b,
        rft_grad_accum=rft_acc,
        dpo_batch_size=dpo_b,
        dpo_grad_accum=dpo_acc,
        gradient_checkpointing=g_ckpt,
        dpo_gradient_checkpointing=dpo_g_ckpt,
        rollout_prompt_batch=ro_b,
        eval_prompt_batch=ev_b,
        num_workers=n_work,
        pretrain_seq_len=pre_seq,
        pretrain_batch_size=pre_b,
        pretrain_grad_accum=pre_acc,
        pretrain_grad_ckpt=pre_g_ckpt,
    )
