"""Block Expansion (Depth Upscaling) com preservação exata de logits para a Lloavece-Koder.

Expande um checkpoint Lloavece-Koder existente (ex: 12 -> 24 camadas) mantendo 100%
do comportamento original no passo 0 ao zerar `attn.wo` e `ffn.w_down` nos blocos novos.
"""

from __future__ import annotations

import copy
from pathlib import Path
import torch

from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel


def expand_model_depth(
    src_model: LloaveceModel,
    target_layers: int = 24,
) -> tuple[LloaveceModel, list[int]]:
    """Expande `src_model` para `target_layers` camadas preservando exatamente os logits.

    Retorna `(expanded_model, original_layer_indices)`.
    """
    src_cfg = src_model.config
    orig_n = src_cfg.n_layers
    if target_layers < orig_n:
        raise ValueError(f"target_layers ({target_layers}) deve ser >= n_layers atual ({orig_n})")
    if target_layers == orig_n:
        return copy.deepcopy(src_model), list(range(orig_n))

    new_cfg_dict = src_cfg.to_dict()
    new_cfg_dict["n_layers"] = target_layers
    new_cfg = LloaveceConfig(**new_cfg_dict)
    dst_model = LloaveceModel(new_cfg)

    with torch.no_grad():
        dst_model.embed_tokens.weight.copy_(src_model.embed_tokens.weight)
        dst_model.norm.weight.copy_(src_model.norm.weight)
        if not new_cfg.tie_word_embeddings:
            dst_model.lm_head.weight.copy_(src_model.lm_head.weight)

        extra = target_layers - orig_n
        # Distribui camadas novas uniformemente após cada camada original
        base_extra = extra // orig_n
        remainder = extra % orig_n

        dst_idx = 0
        original_indices: list[int] = []
        for src_idx in range(orig_n):
            src_block = src_model.layers[src_idx]
            dst_model.layers[dst_idx].load_state_dict(src_block.state_dict())
            original_indices.append(dst_idx)
            dst_idx += 1

            n_insert = base_extra + (1 if src_idx < remainder else 0)
            for _ in range(n_insert):
                new_block = dst_model.layers[dst_idx]
                new_block.load_state_dict(src_block.state_dict())
                # Identidade exata na inicialização: Block(x) = x + 0 = x
                new_block.attn.wo.weight.zero_()
                new_block.ffn.w_down.weight.zero_()
                dst_idx += 1

    return dst_model, original_indices


def upscale_checkpoint_depth(
    ckpt_path: str | Path,
    out_ckpt_path: str | Path,
    target_layers: int = 24,
) -> tuple[Path, list[int]]:
    """Carrega um checkpoint `.pt`, aplica Block Expansion (Depth Upscaling) e salva novo checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_cfg = LloaveceConfig(**ckpt["model_config"])
    src_model = LloaveceModel(src_cfg)
    src_model.load_state_dict(ckpt["model_state"])
    src_model.eval()

    dst_model, original_indices = expand_model_depth(src_model, target_layers=target_layers)

    out = Path(out_ckpt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": 0,
            "loss": float(ckpt.get("loss", 0.0)),
            "source_step": int(ckpt.get("step", 0)),
            "original_layer_indices": original_indices,
            "model_config": dst_model.config.to_dict(),
            "model_state": dst_model.state_dict(),
        },
        out,
    )
    return out, original_indices
