"""Detecção automática de GPU e calibração máxima de VRAM/Compute para a Lloavece."""

from __future__ import annotations

from dataclasses import dataclass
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


_PROFILES: dict[str, tuple[int, int, int, int, bool, bool, int, int, int]] = {
    # (rft_b, rft_acc, dpo_b, dpo_acc, grad_ckpt, dpo_grad_ckpt, rollout_p_b, eval_p_b, num_workers)
    "a100_80": (16, 2, 16, 1, False, False, 8, 20, 2),
    "a100_40": (8, 4, 8, 2, False, True, 4, 10, 2),
    "l4": (4, 8, 4, 4, True, True, 2, 5, 0),
    "t4": (2, 16, 2, 8, True, True, 1, 2, 0),
    "cpu": (2, 8, 1, 8, False, False, 1, 1, 0),
}


def detect_gpu_profile(
    profile_override: str = "auto",
    *,
    vram_gb_override: float | None = None,
    device_name_override: str | None = None,
) -> HardwareProfile:
    """Detecta a GPU ativa e retorna o perfil que extrai máxima velocidade sem OOM."""
    if vram_gb_override is not None:
        vram_gb = float(vram_gb_override)
        device_name = device_name_override or f"MockGPU-{vram_gb:.0f}GB"
    elif torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        device_name = props.name
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        vram_gb = 0.0
        device_name = "CPU"

    key = profile_override.strip().lower()
    if key == "auto":
        if vram_gb >= 70.0:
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

    rft_b, rft_acc, dpo_b, dpo_acc, g_ckpt, dpo_g_ckpt, ro_b, ev_b, n_work = _PROFILES[key]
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
    )
