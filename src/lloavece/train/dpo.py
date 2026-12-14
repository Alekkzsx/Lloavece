"""Direct Preference Optimization (DPO) com âncora KL para alinhar Certo vs Errado."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lloavece.model.transformer import LloaveceModel
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import format_chat_messages
from lloavece.train.hardware import is_xla_device, xla_mark_step
from lloavece.train.trainer import (
    _STEP_CKPT_RE,
    _load_best_resume_checkpoint,
    _resolve_device_and_dtype,
    _save_periodic_checkpoints,
    save_checkpoint,
)


@dataclass
class DPOConfig:
    output_dir: str = "checkpoints/dpo"
    beta: float = 0.1
    batch_size: int = 2
    grad_accum_steps: int = 8
    learning_rate: float = 8e-6
    min_lr: float = 1e-6
    weight_decay: float = 0.05
    warmup_steps: int = 15
    max_steps: int = 200
    save_every: int = 10
    log_every: int = 10
    grad_clip: float = 1.0
    dtype: str = "auto"
    gradient_checkpointing: bool = True
    precompute_ref_logprobs: bool = True


class DPOPairDataset(Dataset):
    """Dataset JSONL de pares (prompt, chosen_y_win, rejected_y_lose)."""

    def __init__(self, jsonl_path: str | Path, tokenizer: CodeTokenizer, seq_len: int) -> None:
        self.seq_len = seq_len
        self.pad_id = tokenizer.pad_token_id
        eos = tokenizer.eos_token_id
        self.pairs: list[tuple[list[int], list[int], list[int], list[int]]] = []

        with Path(jsonl_path).open("r", encoding="utf-8", errors="ignore", newline="\n") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                prompt_msgs = obj.get("prompt")
                chosen = str(obj.get("chosen") or "")
                rejected = str(obj.get("rejected") or "")
                if not isinstance(prompt_msgs, list) or not chosen or not rejected:
                    continue

                prompt_ids, _ = format_chat_messages(prompt_msgs, tokenizer, add_generation_prompt=True)
                chosen_ids = tokenizer.encode(chosen, allow_special=True) + [eos]
                rejected_ids = tokenizer.encode(rejected, allow_special=True) + [eos]

                cx, cy = _build_xy(prompt_ids, chosen_ids, seq_len)
                rx, ry = _build_xy(prompt_ids, rejected_ids, seq_len)
                if len(cx) >= 2 and len(rx) >= 2:
                    self.pairs.append((cx, cy, rx, ry))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cx, cy, rx, ry = self.pairs[idx]
        return (
            _pad_tensor(cx, self.seq_len, self.pad_id),
            _pad_tensor(cy, self.seq_len, -100),
            _pad_tensor(rx, self.seq_len, self.pad_id),
            _pad_tensor(ry, self.seq_len, -100),
        )


def _build_xy(prompt_ids: list[int], resp_ids: list[int], seq_len: int) -> tuple[list[int], list[int]]:
    full_ids = prompt_ids + resp_ids
    full_labels = ([-100] * len(prompt_ids)) + resp_ids
    return full_ids[:-1][:seq_len], full_labels[1:][:seq_len]


def _pad_tensor(seq: list[int], seq_len: int, pad_val: int) -> torch.Tensor:
    if len(seq) < seq_len:
        seq = seq + [pad_val] * (seq_len - len(seq))
    return torch.tensor(seq[:seq_len], dtype=torch.long)


def _sequence_logprobs(model: LloaveceModel, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits, _, _ = model(x, use_cache=False)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = y != -100
    safe_y = y.masked_fill(~mask, 0)
    token_lp = log_probs.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
    return (token_lp * mask.float()).sum(dim=-1)


def _dpo_lr(step: int, cfg: DPOConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


class _IndexedDPODataset(Dataset):
    """Envolve DPOPairDataset retornando também o índice para lookup de logprobs pré-computados."""

    def __init__(self, base: DPOPairDataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cx, cy, rx, ry = self.base[idx]
        return idx, cx, cy, rx, ry


def _precompute_reference_logprobs(
    ref_model: LloaveceModel,
    dataset: DPOPairDataset,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcula `ref_w` e `ref_l` em passagem única antes do DPO para liberar VRAM da GPU."""
    is_tpu = is_xla_device(device)
    if is_tpu:
        ref_model = ref_model.to(device=device, dtype=torch.bfloat16)
    else:
        ref_model = ref_model.to(device)
    ref_model.eval()
    loader = DataLoader(dataset, batch_size=max(2, batch_size), shuffle=False)
    ref_w_chunks: list[torch.Tensor] = []
    ref_l_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for cx, cy, rx, ry in loader:
            cx, cy = cx.to(device, non_blocking=True), cy.to(device, non_blocking=True)
            rx, ry = rx.to(device, non_blocking=True), ry.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                ref_w_chunks.append(_sequence_logprobs(ref_model, cx, cy).detach().cpu())
                ref_l_chunks.append(_sequence_logprobs(ref_model, rx, ry).detach().cpu())
            if is_tpu:
                xla_mark_step()
    return torch.cat(ref_w_chunks, dim=0), torch.cat(ref_l_chunks, dim=0)


def train_dpo(
    policy_model: LloaveceModel,
    ref_model: LloaveceModel,
    dataset: DPOPairDataset,
    cfg: DPOConfig,
    resume_from: str | Path | None = None,
) -> Path:
    """Alinha `policy_model` com pares DPO mantendo `ref_model` congelado como âncora KL."""
    device, amp_dtype = _resolve_device_and_dtype(cfg.dtype)
    is_tpu = is_xla_device(device)
    use_amp = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)

    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    ref_w_table: torch.Tensor | None = None
    ref_l_table: torch.Tensor | None = None
    if cfg.precompute_ref_logprobs and len(dataset) > 0:
        ref_w_table, ref_l_table = _precompute_reference_logprobs(
            ref_model=ref_model,
            dataset=dataset,
            batch_size=max(cfg.batch_size, 8),
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        # Libera ref_model da VRAM para permitir batch maior em policy_model
        ref_model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif is_tpu:
            xla_mark_step()
    else:
        ref_model = ref_model.to(device=device, dtype=torch.bfloat16) if is_tpu else ref_model.to(device)

    policy_model = policy_model.to(device=device, dtype=torch.bfloat16) if is_tpu else policy_model.to(device)
    if cfg.gradient_checkpointing and (device.type == "cuda" or is_tpu):
        policy_model.gradient_checkpointing = True

    optimizer = torch.optim.AdamW(
        policy_model.parameters(),
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    if resume_from is not None:
        loaded = _load_best_resume_checkpoint(Path(resume_from), out_dir, device)
        if loaded is not None:
            ckpt, loaded_path = loaded
            policy_model.load_state_dict(ckpt["model_state"])
            if "optimizer_state" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            start_step = int(ckpt.get("step", 0))
            print(f"[Lloavece-DPO] Retomando de {loaded_path.name} (step={start_step})", flush=True)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    indexed_ds = _IndexedDPODataset(dataset)
    loader = DataLoader(
        indexed_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=len(dataset) >= cfg.batch_size,
    )
    if len(loader) == 0:
        raise ValueError("Dataset DPO vazio.")

    policy_model.train()

    data_iter = iter(loader)
    running_loss = 0.0
    step_loss = 0.0

    for step in range(start_step, cfg.max_steps):
        lr = _dpo_lr(step, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(cfg.grad_accum_steps):
            try:
                idxs, cx, cy, rx, ry = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                idxs, cx, cy, rx, ry = next(data_iter)

            cx, cy = cx.to(device, non_blocking=True), cy.to(device, non_blocking=True)
            rx, ry = rx.to(device, non_blocking=True), ry.to(device, non_blocking=True)

            if ref_w_table is not None and ref_l_table is not None:
                ref_w = ref_w_table[idxs].to(device, non_blocking=True)
                ref_l = ref_l_table[idxs].to(device, non_blocking=True)
            else:
                with torch.no_grad():
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                        ref_w = _sequence_logprobs(ref_model, cx, cy)
                        ref_l = _sequence_logprobs(ref_model, rx, ry)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                pi_w = _sequence_logprobs(policy_model, cx, cy)
                pi_l = _sequence_logprobs(policy_model, rx, ry)
                logits_diff = (pi_w - ref_w) - (pi_l - ref_l)
                loss = -F.logsigmoid(cfg.beta * logits_diff).mean()
                scaled = loss / cfg.grad_accum_steps

            scaler.scale(scaled).backward()
            if is_tpu:
                xla_mark_step()
            step_loss += float(loss.item()) / cfg.grad_accum_steps

        if cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), cfg.grad_clip)

        scaler.step(optimizer)
        scaler.update()
        if is_tpu:
            xla_mark_step()

        running_loss += step_loss
        if (step + 1) % cfg.log_every == 0 or step == start_step:
            avg = running_loss / (1 if step == start_step else cfg.log_every)
            if step != start_step:
                running_loss = 0.0
            aux_info = (
                f" | aux={policy_model.last_aux_loss:.3f}"
                if (policy_model.config.use_moe and policy_model.last_aux_loss > 0)
                else ""
            )
            print(
                f"[Lloavece-DPO] step {step + 1}/{cfg.max_steps} | loss={avg:.4f}{aux_info} | lr={lr:.2e}",
                flush=True,
            )

        if (step + 1) % cfg.save_every == 0:
            _save_periodic_checkpoints(out_dir, policy_model, optimizer, step + 1, step_loss)

    final_ckpt = out_dir / "final.pt"
    last_loss = step_loss if start_step < cfg.max_steps else 0.0
    save_checkpoint(final_ckpt, policy_model, optimizer, cfg.max_steps, last_loss, include_optimizer=False)
    for entry in out_dir.iterdir():
        if entry.name == "latest.pt" or _STEP_CKPT_RE.match(entry.name):
            entry.unlink(missing_ok=True)
    return final_ckpt
