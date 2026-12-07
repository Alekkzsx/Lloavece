"""Exportador de modelo Lloavece para pacote local leve (com opção INT8 para CPU)."""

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
) -> Path:
    """Exporta checkpoint + tokenizador para uma pasta pronta para inferência local."""
    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = LloaveceConfig(**ckpt["model_config"])
    cfg.save(out / "config.json")

    model = LloaveceModel(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    shutil.copy2(tokenizer_path, out / "tokenizer.json")

    if quantize_int8:
        q_model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        torch.save(q_model, out / "model_int8.pt")
    else:
        torch.save(model.state_dict(), out / "weights.pt")

    return out
