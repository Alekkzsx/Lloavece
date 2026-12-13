"""Sparse Upcycling sem perda: converte Lloavece-Koder Denso em MoE (100% do zero).

Reutiliza 100% dos pesos treinados do modelo denso dentro do `shared_expert` de cada
camada, inicializa os `N` especialistas roteados com fatias diversas dos detectores
SwiGLU treinados e zera `w_down` dos especialistas roteados para garantir preservação
matemática exata dos logits no passo 0 (`MoE(x) == Dense(x)`).
"""

from __future__ import annotations

import os
from pathlib import Path
import torch

from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel, MoEFeedForward, SwiGLU


def upcycle_dense_to_moe(
    src_model: LloaveceModel,
    n_routed_experts: int = 8,
    n_experts_per_tok: int = 2,
    expert_hidden_dim: int = 1024,
    aux_loss_coef: float = 0.01,
    symmetry_noise_std: float = 1e-3,
    seed: int = 42,
) -> LloaveceModel:
    """Converte um `LloaveceModel` denso em MoE com Shared Expert preservando logits no passo 0."""
    src_cfg = src_model.config
    if src_cfg.use_moe:
        raise ValueError("O modelo de origem já é MoE (`use_moe=True`).")

    dst_cfg_dict = src_cfg.to_dict()
    dst_cfg_dict.update(
        {
            "use_moe": True,
            "n_routed_experts": n_routed_experts,
            "n_experts_per_tok": n_experts_per_tok,
            "expert_hidden_dim": expert_hidden_dim,
            "use_shared_expert": True,
            "aux_loss_coef": aux_loss_coef,
        }
    )
    dst_cfg = LloaveceConfig(**dst_cfg_dict)
    dst_model = LloaveceModel(dst_cfg)

    gen = torch.Generator(device="cpu").manual_seed(seed)

    with torch.no_grad():
        dst_model.embed_tokens.weight.copy_(src_model.embed_tokens.weight)
        dst_model.norm.weight.copy_(src_model.norm.weight)
        if not dst_cfg.tie_word_embeddings:
            dst_model.lm_head.weight.copy_(src_model.lm_head.weight)

        for layer_idx in range(src_cfg.n_layers):
            src_block = src_model.layers[layer_idx]
            dst_block = dst_model.layers[layer_idx]

            dst_block.attn_norm.load_state_dict(src_block.attn_norm.state_dict())
            dst_block.attn.load_state_dict(src_block.attn.state_dict())
            dst_block.ffn_norm.load_state_dict(src_block.ffn_norm.state_dict())

            src_ffn = src_block.ffn
            dst_ffn = dst_block.ffn
            assert isinstance(src_ffn, SwiGLU)
            assert isinstance(dst_ffn, MoEFeedForward)
            assert dst_ffn.shared_expert is not None

            # 1. Shared Expert: cópia exata do FFN denso campeão
            dst_ffn.shared_expert.load_state_dict(src_ffn.state_dict())

            # 2. Router inicializado de forma determinística para distribuir tokens desde o passo 1
            router_init = torch.empty_like(dst_ffn.router.weight, device="cpu").normal_(
                mean=0.0, std=0.02, generator=gen
            )
            dst_ffn.router.weight.copy_(router_init.to(dst_ffn.router.weight.device))

            # 3. Routed Experts: fatias diversas de w_gate/w_up treinados + ruído mínimo de quebra de simetria
            #    e w_down = 0 -> garante identidade exata no passo 0 e gradiente não-nulo imediato no passo 1.
            src_h = src_ffn.w_gate.weight.shape[0]
            step = max(1, src_h // n_routed_experts)
            for e_idx, expert in enumerate(dst_ffn.experts):
                assert isinstance(expert, SwiGLU)
                start = (e_idx * step) % src_h
                row_idx = torch.tensor(
                    [(start + j) % src_h for j in range(expert_hidden_dim)],
                    dtype=torch.long,
                    device=src_ffn.w_gate.weight.device,
                )

                gate_slice = src_ffn.w_gate.weight.index_select(0, row_idx).clone()
                up_slice = src_ffn.w_up.weight.index_select(0, row_idx).clone()

                if symmetry_noise_std > 0:
                    noise_g = torch.empty_like(gate_slice, device="cpu").normal_(
                        mean=0.0, std=symmetry_noise_std, generator=gen
                    )
                    noise_u = torch.empty_like(up_slice, device="cpu").normal_(
                        mean=0.0, std=symmetry_noise_std, generator=gen
                    )
                    gate_slice = gate_slice + noise_g.to(gate_slice.device)
                    up_slice = up_slice + noise_u.to(up_slice.device)

                expert.w_gate.weight.copy_(gate_slice)
                expert.w_up.weight.copy_(up_slice)
                expert.w_down.weight.zero_()

    return dst_model


def verify_upcycle_identity(dense_model: LloaveceModel, moe_model: LloaveceModel, seq_len: int = 16) -> float:
    """Mede a diferença máxima absoluta entre os logits do Denso e do MoE no passo 0."""
    dense_model.eval()
    moe_model.eval()
    probe = torch.randint(0, dense_model.config.vocab_size, (1, min(seq_len, dense_model.config.max_seq_len)))
    with torch.inference_mode():
        dense_logits, _, _ = dense_model(probe)
        moe_logits, _, _ = moe_model(probe)
    return float((dense_logits - moe_logits).abs().max().item())


def upcycle_checkpoint_to_moe(
    ckpt_path: str | Path,
    out_ckpt_path: str | Path,
    n_routed_experts: int = 8,
    n_experts_per_tok: int = 2,
    expert_hidden_dim: int = 1024,
    aux_loss_coef: float = 0.01,
    seed: int = 42,
) -> tuple[Path, dict[str, int | float]]:
    """Carrega checkpoint denso `.pt`, aplica Sparse Upcycling e salva novo checkpoint atomicamente."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_cfg = LloaveceConfig(**ckpt["model_config"])
    src_model = LloaveceModel(src_cfg)
    src_model.load_state_dict(ckpt["model_state"])
    src_model.eval()

    moe_model = upcycle_dense_to_moe(
        src_model,
        n_routed_experts=n_routed_experts,
        n_experts_per_tok=n_experts_per_tok,
        expert_hidden_dim=expert_hidden_dim,
        aux_loss_coef=aux_loss_coef,
        seed=seed,
    )
    max_diff = verify_upcycle_identity(src_model, moe_model)

    stats: dict[str, int | float] = {
        "dense_params": src_model.count_parameters(),
        "moe_total_params": moe_model.count_parameters(),
        "moe_active_params": moe_model.count_active_parameters(),
        "step0_max_logit_diff": max_diff,
    }

    out = Path(out_ckpt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": 0,
            "loss": float(ckpt.get("loss", 0.0)),
            "source_step": int(ckpt.get("step", 0)),
            "upcycle_stats": stats,
            "model_config": moe_model.config.to_dict(),
            "model_state": moe_model.state_dict(),
        },
        tmp_path,
    )
    os.replace(tmp_path, out)
    return out, stats


def expand_context_window(
    ckpt_path: str | Path,
    out_ckpt_path: str | Path,
    new_max_seq_len: int = 8192,
    new_rope_theta: float = 500000.0,
) -> Path:
    """Expande a janela de contexto (ex.: 2048 -> 8192) ajustando RoPE theta sem perder pesos."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["model_config"])
    cfg_dict["max_seq_len"] = int(new_max_seq_len)
    cfg_dict["rope_theta"] = float(new_rope_theta)
    new_cfg = LloaveceConfig(**cfg_dict)

    model = LloaveceModel(new_cfg)
    model.load_state_dict(ckpt["model_state"])

    out = Path(out_ckpt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": 0,
            "loss": float(ckpt.get("loss", 0.0)),
            "source_step": int(ckpt.get("step", 0)),
            "model_config": new_cfg.to_dict(),
            "model_state": model.state_dict(),
        },
        tmp_path,
    )
    os.replace(tmp_path, out)
    return out
