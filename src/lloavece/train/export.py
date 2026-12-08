"""Exportador de modelo Lloavece-Koder (FP32, FP16 sem perda ou INT8 para CPU)."""

from __future__ import annotations

from pathlib import Path
import shutil
import torch

from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel


def export_model(
    ckpt_path: str | Path,
    tokenizer_path: str | Path,
    export_dir: str | Path,
    quantize_int8: bool = False,
    precision: str = "fp32",
) -> Path:
    """Exporta checkpoint + tokenizador para pasta pronta para inferência local.

    `precision`: "fp32", "fp16" (recomendado: metade do tamanho sem perda de quantização) ou "int8".
    """
    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = LloaveceConfig(**ckpt["model_config"])
    cfg.save(out / "config.json")

    model = LloaveceModel(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    shutil.copy2(tokenizer_path, out / "tokenizer.json")

    mode = "int8" if quantize_int8 else precision.lower()
    if mode == "int8":
        q_model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        torch.save(q_model, out / "model_int8.pt")
    elif mode == "fp16":
        half_state = {
            k: (v.half() if v.is_floating_point() else v)
            for k, v in model.state_dict().items()
        }
        torch.save(half_state, out / "weights_fp16.pt")
    else:
        torch.save(model.state_dict(), out / "weights.pt")

    return out
