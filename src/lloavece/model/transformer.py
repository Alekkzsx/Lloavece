"""Implementação do zero da rede neural Transformer Decoder-Only da Lloavece.

Componentes:
- RMSNorm
- RoPE (Rotary Positional Embeddings)
- Grouped-Query Attention (GQA) com KV-Cache e scaled_dot_product_attention
- SwiGLU Feed-Forward Network
"""

from __future__ import annotations

from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lloavece.model.config import LloaveceConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True)
        out = x.float() * torch.rsqrt(norm + self.eps)
        return (out * self.weight.float()).type_as(x)


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pré-computa cossenos e senos para Rotary Positional Embeddings."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)  # [seq_len, head_dim // 2]
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aplica RoPE em Q e K com shape [B, n_heads, T, head_dim]."""
    if cos.dim() == 2:
        # [T, head_dim // 2] -> [1, 1, T, head_dim // 2]
        cos = cos.unsqueeze(0).unsqueeze(0).to(q.dtype)
        sin = sin.unsqueeze(0).unsqueeze(0).to(q.dtype)
    elif cos.dim() == 3:
        # [B, T, head_dim // 2] -> [B, 1, T, head_dim // 2]
        cos = cos.unsqueeze(1).to(q.dtype)
        sin = sin.unsqueeze(1).to(q.dtype)
    else:
        raise ValueError(f"Shape inválido para RoPE cos/sin: {tuple(cos.shape)}")

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    return _rotate(q), _rotate(k)


class GroupedQueryAttention(nn.Module):
    """Atenção Multi-Query / Grouped-Query com suporte a KV-Cache."""

    def __init__(self, config: LloaveceConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = config.dropout

        self.wq = nn.Linear(config.dim, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, config.dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.use_qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.use_qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape

        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn = k
            v_attn = v

        if attn_mask is not None:
            attn_out = F.scaled_dot_product_attention(
                q,
                k_attn,
                v_attn,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
        else:
            is_causal = kv_cache is None and seq_len > 1
            attn_out = F.scaled_dot_product_attention(
                q,
                k_attn,
                v_attn,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=is_causal,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.wo(attn_out), new_cache


class SwiGLU(nn.Module):
    """MLP com ativação SwiGLU."""

    def __init__(self, config: LloaveceConfig, hidden_dim: int | None = None) -> None:
        super().__init__()
        h_dim = hidden_dim if hidden_dim is not None else config.hidden_dim
        self.w_gate = nn.Linear(config.dim, h_dim, bias=False)
        self.w_up = nn.Linear(config.dim, h_dim, bias=False)
        self.w_down = nn.Linear(h_dim, config.dim, bias=False)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class MoEFeedForward(nn.Module):
    """Fine-Grained Mixture-of-Experts com Shared Expert e Load-Balancing Loss (100% do zero)."""

    def __init__(self, config: LloaveceConfig) -> None:
        super().__init__()
        self.dim = config.dim
        self.n_experts = config.n_routed_experts
        self.top_k = config.n_experts_per_tok
        self.use_shared_expert = config.use_shared_expert

        self.shared_expert: SwiGLU | None = (
            SwiGLU(config, hidden_dim=config.hidden_dim) if config.use_shared_expert else None
        )
        self.router = nn.Linear(config.dim, config.n_routed_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLU(config, hidden_dim=config.expert_hidden_dim) for _ in range(config.n_routed_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        x_flat = x.reshape(-1, dim)
        n_tokens = x_flat.shape[0]

        router_logits = self.router(x_flat)
        router_probs = F.softmax(router_logits.float(), dim=-1)
        top_vals, top_idx = torch.topk(router_probs, k=self.top_k, dim=-1)
        top_weights = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x_flat.dtype)

        # Switch-style auxiliary load-balancing loss: N * sum_i(f_i * P_i) (~1.0 em carga uniforme)
        expert_counts = F.one_hot(top_idx, num_classes=self.n_experts).sum(dim=1).float()
        f_i = expert_counts.sum(dim=0) / max(1, n_tokens * self.top_k)
        p_i = router_probs.mean(dim=0)
        aux_loss = self.n_experts * torch.sum(f_i * p_i)

        # Despacho estático para TPU/XLA (evita recompilação por shapes dinâmicos) ou ordenado em CUDA/CPU
        routed_out = torch.zeros_like(x_flat)
        if n_tokens > 0 and x_flat.device.type in ("xla", "tpu"):
            dispatch_weights = torch.zeros(n_tokens, self.n_experts, device=x_flat.device, dtype=x_flat.dtype)
            dispatch_weights.scatter_add_(1, top_idx, top_weights)
            for expert_idx, expert in enumerate(self.experts):
                w = dispatch_weights[:, expert_idx : expert_idx + 1]
                routed_out = routed_out + expert(x_flat) * w
        elif n_tokens > 0:
            flat_idx = top_idx.reshape(-1)
            flat_w = top_weights.reshape(-1, 1)
            token_ids = torch.arange(n_tokens, device=x_flat.device).repeat_interleave(self.top_k)
            counts = torch.bincount(flat_idx, minlength=self.n_experts).tolist()
            order = torch.argsort(flat_idx, stable=True)
            sorted_tok = token_ids.index_select(0, order)
            sorted_w = flat_w.index_select(0, order)
            sorted_in = x_flat.index_select(0, sorted_tok)
            chunks_in = sorted_in.split(counts, dim=0)
            chunks_tok = sorted_tok.split(counts, dim=0)
            chunks_w = sorted_w.split(counts, dim=0)
            for expert_idx, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                expert_out = self.experts[expert_idx](chunks_in[expert_idx])
                weighted = (expert_out * chunks_w[expert_idx]).to(routed_out.dtype)
                routed_out.index_add_(0, chunks_tok[expert_idx], weighted)

        if self.shared_expert is not None:
            out = self.shared_expert(x_flat) + routed_out
        else:
            out = routed_out

        return out.view(bsz, seq_len, dim), aux_loss


class TransformerBlock(nn.Module):
    """Um bloco Transformer pré-normalizado (RMSNorm + GQA + SwiGLU ou MoEFeedForward)."""

    def __init__(self, config: LloaveceConfig) -> None:
        super().__init__()
        self.use_moe = config.use_moe
        self.attn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn: nn.Module = MoEFeedForward(config) if config.use_moe else SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        h, new_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache=kv_cache, attn_mask=attn_mask)
        x = x + h
        ffn_in = self.ffn_norm(x)
        if self.use_moe:
            ffn_out, aux_loss = self.ffn(ffn_in)
        else:
            ffn_out = self.ffn(ffn_in)
            aux_loss = None
        x = x + ffn_out
        return x, new_cache, aux_loss


class LloaveceModel(nn.Module):
    """Modelo de Linguagem Lloavece construído do zero."""

    def __init__(self, config: LloaveceConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        cos, sin = precompute_rope_freqs(config.head_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.gradient_checkpointing = False
        self.last_aux_loss: float = 0.0

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def count_active_parameters(self) -> int:
        """Retorna parâmetros ativos por token (idêntico ao total em modelos densos)."""
        total = self.count_parameters()
        if not self.config.use_moe:
            return total
        inactive = 0
        for layer in self.layers:
            if isinstance(layer.ffn, MoEFeedForward) and layer.ffn.experts:
                per_expert = sum(p.numel() for p in layer.ffn.experts[0].parameters())
                inactive += (layer.ffn.n_experts - layer.ffn.top_k) * per_expert
        return total - inactive

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int = 0,
        use_cache: bool | None = None,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]]]:
        _, seq_len = input_ids.shape
        if position_ids is None:
            if start_pos + seq_len > self.config.max_seq_len:
                raise ValueError(
                    f"Sequência ({start_pos + seq_len}) excede max_seq_len ({self.config.max_seq_len})"
                )
            cos = self.rope_cos[start_pos : start_pos + seq_len]
            sin = self.rope_sin[start_pos : start_pos + seq_len]
        else:
            safe_pos = position_ids.clamp(0, self.config.max_seq_len - 1)
            cos = self.rope_cos[safe_pos]
            sin = self.rope_sin[safe_pos]

        if use_cache is None:
            use_cache = targets is None

        x = self.embed_tokens(input_ids)

        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        aux_losses: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            layer_cache = kv_caches[idx] if kv_caches is not None else None
            if (
                self.gradient_checkpointing
                and self.training
                and layer_cache is None
                and attn_mask is None
                and (x.requires_grad or any(p.requires_grad for p in layer.parameters()))
            ):
                if layer.use_moe:
                    def _moe_layer_fn(
                        hidden: torch.Tensor, _layer: TransformerBlock = layer
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        out, _, layer_aux = _layer(hidden, cos, sin, kv_cache=None)
                        assert layer_aux is not None
                        return out, layer_aux

                    x, layer_aux = checkpoint(_moe_layer_fn, x, use_reentrant=False)
                    aux_losses.append(layer_aux)
                else:
                    def _dense_layer_fn(hidden: torch.Tensor, _layer: TransformerBlock = layer) -> torch.Tensor:
                        out, _, _ = _layer(hidden, cos, sin, kv_cache=None)
                        return out

                    x = checkpoint(_dense_layer_fn, x, use_reentrant=False)
            else:
                x, updated_cache, layer_aux = layer(
                    x, cos, sin, kv_cache=layer_cache, attn_mask=attn_mask
                )
                if layer_aux is not None:
                    aux_losses.append(layer_aux)
                if use_cache:
                    new_caches.append(updated_cache)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
            if aux_losses:
                mean_aux = torch.stack(aux_losses).mean()
                self.last_aux_loss = float(mean_aux.detach().item())
                if self.config.aux_loss_coef > 0:
                    loss = loss + self.config.aux_loss_coef * mean_aux.to(loss.dtype)
            else:
                self.last_aux_loss = 0.0

        return logits, loss, new_caches

    @torch.inference_mode()
    def stream_generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.12,
        stop_token_ids: set[int] | None = None,
    ) -> Iterator[int]:
        """Gera tokens autoregressivamente com KV-Cache."""
        self.eval()
        device = next(self.parameters()).device
        stop_ids = stop_token_ids or set()

        max_prompt = self.config.max_seq_len - 1
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]

        tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logits, _, kv_caches = self.forward(tokens, start_pos=0)
        pos = len(prompt_ids)
        history_ids: list[int] = list(prompt_ids[-128:])

        for _ in range(max_new_tokens):
            if pos >= self.config.max_seq_len:
                break

            next_logits = logits[:, -1, :]
            next_id = _sample_next_token(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                recent_ids=history_ids,
            )

            if next_id in stop_ids:
                break
            yield next_id
            history_ids.append(next_id)
            if len(history_ids) > 128:
                history_ids.pop(0)

            next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, _, kv_caches = self.forward(next_tensor, kv_caches=kv_caches, start_pos=pos)
            pos += 1

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.12,
        stop_token_ids: set[int] | None = None,
    ) -> list[int]:
        return list(
            self.stream_generate(
                prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop_token_ids=stop_token_ids,
            )
        )

    @torch.inference_mode()
    def generate_batch(
        self,
        prompt_ids: list[int],
        num_samples: int = 8,
        max_new_tokens: int = 384,
        temperature: float = 0.6,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.12,
        stop_token_ids: set[int] | None = None,
    ) -> list[list[int]]:
        """Gera `num_samples` sequências em paralelo compartilhando o prefill do prompt."""
        if num_samples <= 0:
            return []
        self.eval()
        device = next(self.parameters()).device
        stop_ids = stop_token_ids or set()

        max_prompt = self.config.max_seq_len - 1
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]

        tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logits, _, base_caches = self.forward(tokens, start_pos=0, use_cache=True)
        pos = len(prompt_ids)

        # Expande prefill para K amostras simultâneas
        next_logits = logits[:, -1, :].expand(num_samples, -1).contiguous()
        kv_caches = [
            (k.expand(num_samples, -1, -1, -1).contiguous(), v.expand(num_samples, -1, -1, -1).contiguous())
            for k, v in base_caches
        ]

        histories: list[list[int]] = [list(prompt_ids[-128:]) for _ in range(num_samples)]
        outputs: list[list[int]] = [[] for _ in range(num_samples)]
        finished = [False] * num_samples

        for _ in range(max_new_tokens):
            if pos >= self.config.max_seq_len or all(finished):
                break

            next_ids = _sample_next_token_batch(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                histories=histories,
            )

            for i, tid in enumerate(next_ids):
                if finished[i]:
                    continue
                if tid in stop_ids:
                    finished[i] = True
                else:
                    outputs[i].append(tid)
                    histories[i].append(tid)
                    if len(histories[i]) > 128:
                        histories[i].pop(0)

            if all(finished):
                break

            next_tensor = torch.tensor(next_ids, dtype=torch.long, device=device).unsqueeze(1)
            step_logits, _, kv_caches = self.forward(
                next_tensor, kv_caches=kv_caches, start_pos=pos, use_cache=True
            )
            next_logits = step_logits[:, -1, :]
            pos += 1

        return outputs

    @torch.inference_mode()
    def generate_prompts_batch(
        self,
        prompts_ids: list[list[int]],
        samples_per_prompt: int = 1,
        max_new_tokens: int = 384,
        temperature: float = 0.6,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.12,
        stop_token_ids: set[int] | None = None,
        pad_token_id: int = 0,
    ) -> list[list[list[int]]]:
        """Gera `samples_per_prompt` respostas para MÚLTIPLOS prompts em paralelo na GPU (left-padding)."""
        if not prompts_ids or samples_per_prompt <= 0:
            return [[] for _ in prompts_ids]
        if len(prompts_ids) == 1:
            return [
                self.generate_batch(
                    prompt_ids=prompts_ids[0],
                    num_samples=samples_per_prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    stop_token_ids=stop_token_ids,
                )
            ]

        self.eval()
        device = next(self.parameters()).device
        stop_ids = stop_token_ids or set()
        max_prompt = self.config.max_seq_len - 1
        trimmed = [p[-max_prompt:] if len(p) > max_prompt else list(p) for p in prompts_ids]
        n_prompts = len(trimmed)
        max_len = max(len(p) for p in trimmed)

        padded_ids = torch.full((n_prompts, max_len), pad_token_id, dtype=torch.long, device=device)
        valid_mask = torch.zeros((n_prompts, max_len), dtype=torch.bool, device=device)
        pos_ids = torch.zeros((n_prompts, max_len), dtype=torch.long, device=device)
        lengths: list[int] = []
        for idx, p in enumerate(trimmed):
            seq_l = len(p)
            lengths.append(seq_l)
            pad_l = max_len - seq_l
            if seq_l > 0:
                padded_ids[idx, pad_l:] = torch.tensor(p, dtype=torch.long, device=device)
                valid_mask[idx, pad_l:] = True
                pos_ids[idx, pad_l:] = torch.arange(seq_l, dtype=torch.long, device=device)

        # Prefill mask: causal tril AND valid keys; diagonal fallback evita NaN em linhas de pad
        causal = torch.tril(torch.ones((max_len, max_len), dtype=torch.bool, device=device))
        prefill_mask = causal.unsqueeze(0).unsqueeze(0) & valid_mask[:, None, None, :]
        pad_q = ~valid_mask[:, None, :, None]
        diag = torch.eye(max_len, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(0)
        prefill_mask = prefill_mask | (pad_q & diag)

        logits, _, base_caches = self.forward(
            padded_ids,
            position_ids=pos_ids,
            attn_mask=prefill_mask,
            use_cache=True,
        )

        # Expande prefill para [n_prompts * samples_per_prompt]
        total_seq = n_prompts * samples_per_prompt
        next_logits = logits[:, -1, :].repeat_interleave(samples_per_prompt, dim=0)
        kv_caches = [
            (
                k.repeat_interleave(samples_per_prompt, dim=0).contiguous(),
                v.repeat_interleave(samples_per_prompt, dim=0).contiguous(),
            )
            for k, v in base_caches
        ]
        decode_key_mask = valid_mask.repeat_interleave(samples_per_prompt, dim=0)
        cur_positions = torch.tensor(lengths, dtype=torch.long, device=device).repeat_interleave(
            samples_per_prompt
        )

        histories: list[list[int]] = []
        for p in trimmed:
            hist = list(p[-128:])
            for _ in range(samples_per_prompt):
                histories.append(list(hist))

        outputs: list[list[int]] = [[] for _ in range(total_seq)]
        finished = [pos >= self.config.max_seq_len for pos in cur_positions.tolist()]

        for _ in range(max_new_tokens):
            if all(finished):
                break

            next_ids = _sample_next_token_batch(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                histories=histories,
            )

            for i, tid in enumerate(next_ids):
                if finished[i]:
                    continue
                if int(cur_positions[i].item()) >= self.config.max_seq_len:
                    finished[i] = True
                    continue
                if tid in stop_ids:
                    finished[i] = True
                else:
                    outputs[i].append(tid)
                    histories[i].append(tid)
                    if len(histories[i]) > 128:
                        histories[i].pop(0)

            if all(finished):
                break

            next_tensor = torch.tensor(next_ids, dtype=torch.long, device=device).unsqueeze(1)
            new_col = torch.ones((total_seq, 1), dtype=torch.bool, device=device)
            decode_key_mask = torch.cat([decode_key_mask, new_col], dim=1)
            step_mask = decode_key_mask[:, None, None, :]
            step_pos = cur_positions.unsqueeze(1)

            step_logits, _, kv_caches = self.forward(
                next_tensor,
                kv_caches=kv_caches,
                position_ids=step_pos,
                attn_mask=step_mask,
                use_cache=True,
            )
            next_logits = step_logits[:, -1, :]
            cur_positions = cur_positions + 1

        grouped: list[list[list[int]]] = []
        for p_idx in range(n_prompts):
            start = p_idx * samples_per_prompt
            grouped.append(outputs[start : start + samples_per_prompt])
        return grouped


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.2,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    recent_ids: list[int] | None = None,
) -> int:
    if repetition_penalty > 1.0 and recent_ids:
        logits = logits.clone()
        vocab = logits.size(-1)
        tids = [tid for tid in set(recent_ids) if 0 <= tid < vocab]
        if tids:
            c_idx = torch.tensor(tids, dtype=torch.long, device=logits.device)
            vals = logits[0, c_idx]
            logits[0, c_idx] = torch.where(
                vals > 0, vals / repetition_penalty, vals * repetition_penalty
            )

    if temperature <= 0.0:
        return int(torch.argmax(logits, dim=-1).item())

    logits = logits / temperature
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        values, _ = torch.topk(logits, k)
        logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove_mask = cumulative > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        sampled_idx = torch.multinomial(probs, num_samples=1)
        return int(sorted_indices.gather(-1, sampled_idx).item())

    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def _sample_next_token_batch(
    logits: torch.Tensor,
    temperature: float = 0.6,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    histories: list[list[int]] | None = None,
) -> list[int]:
    """Amostragem vetorizada para batch [K, V]."""
    if repetition_penalty > 1.0 and histories is not None:
        logits = logits.clone()
        vocab = logits.size(-1)
        rows: list[int] = []
        cols: list[int] = []
        for row_idx, hist in enumerate(histories):
            for tid in set(hist):
                if 0 <= tid < vocab:
                    rows.append(row_idx)
                    cols.append(tid)
        if rows:
            r_idx = torch.tensor(rows, dtype=torch.long, device=logits.device)
            c_idx = torch.tensor(cols, dtype=torch.long, device=logits.device)
            vals = logits[r_idx, c_idx]
            logits[r_idx, c_idx] = torch.where(
                vals > 0, vals / repetition_penalty, vals * repetition_penalty
            )

    if temperature <= 0.0:
        return [int(x) for x in torch.argmax(logits, dim=-1).tolist()]

    logits = logits / temperature
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        values, _ = torch.topk(logits, k, dim=-1)
        logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove_mask = cumulative > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        sampled_idx = torch.multinomial(probs, num_samples=1)
        chosen = sorted_indices.gather(-1, sampled_idx).squeeze(-1)
        return [int(x) for x in chosen.tolist()]

    probs = F.softmax(logits, dim=-1)
    chosen = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return [int(x) for x in chosen.tolist()]
