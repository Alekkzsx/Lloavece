"""Datasets de pré-treinamento (memmap .bin + FIM) e SFT (chat + tool-use) da Lloavece."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from lloavece.tokenizer.bpe import CodeTokenizer

CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".c", ".h",
    ".cpp", ".hpp", ".java", ".sh", ".sql", ".json", ".toml", ".md",
}


def is_high_quality_code(text: str, min_chars: int = 20, max_avg_line: int = 160) -> bool:
    """Filtra código minificado, XML de tradução Qt (.ts), gerado automaticamente ou sem densidade útil."""
    if len(text) < min_chars:
        return False
    head = text[:500]
    if "<!DOCTYPE TS>" in head or ("<TS " in head and "<translation" in text[:2000]):
        return False
    if "<message>" in head and "<source>" in text[:2000] and "<translation" in text[:2000]:
        return False
    lines = text.splitlines()
    if not lines:
        return False
    avg_len = len(text) / len(lines)
    if avg_len > max_avg_line:
        return False
    if max(len(line) for line in lines) > 2000:
        return False
    alnum = sum(1 for ch in text if ch.isalnum())
    return (alnum / len(text)) >= 0.25


def apply_fim_transform(text: str, rng: random.Random, fim_rate: float = 0.5) -> str:
    """Converte parte dos arquivos em formato Fill-in-the-Middle (alternando PSM e SPM)."""
    if len(text) < 40 or rng.random() > fim_rate:
        return text
    split1 = rng.randint(1, len(text) // 2)
    split2 = rng.randint(split1 + 1, len(text) - 1)
    prefix = text[:split1]
    middle = text[split1:split2]
    suffix = text[split2:]
    if rng.random() < 0.5:
        return f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}"
    return f"<|fim_suffix|>{suffix}<|fim_prefix|>{prefix}<|fim_middle|>{middle}"


def iter_code_texts(source_dir: str | Path) -> Iterable[str]:
    """Itera sobre arquivos de código ou .jsonl em um diretório."""
    root = Path(source_dir)
    if root.is_file():
        if root.suffix == ".jsonl":
            with root.open("r", encoding="utf-8", errors="ignore", newline="\n") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = obj.get("text") or obj.get("code") or obj.get("content") or ""
                    if text:
                        yield text
        else:
            yield root.read_text(encoding="utf-8", errors="ignore")
        return

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part.startswith(".") or part in {"node_modules", "__pycache__", "target", ".venv"} for part in path.parts):
            continue
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="ignore", newline="\n") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = obj.get("text") or obj.get("code") or obj.get("content") or ""
                    if text:
                        yield text
        elif path.suffix in CODE_EXTENSIONS:
            yield path.read_text(encoding="utf-8", errors="ignore")


def build_pretrain_bin(
    source_dir: str | Path,
    tokenizer: CodeTokenizer,
    out_bin: str | Path,
    fim_rate: float = 0.35,
    seed: int = 42,
    chunk_tokens: int = 500_000,
    filter_quality: bool = True,
) -> int:
    """Tokeniza um corpus de código em streaming para arquivo binário memmap (sem estourar RAM)."""
    rng = random.Random(seed)
    dtype = np.uint16 if tokenizer.vocab_size < 65535 else np.uint32
    eos = tokenizer.eos_token_id

    out_path = Path(out_bin)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    buffer: list[int] = []
    total_tokens = 0

    with tmp_path.open("wb") as f:
        for text in iter_code_texts(source_dir):
            if not text.strip():
                continue
            if filter_quality and not is_high_quality_code(text):
                continue
            transformed = apply_fim_transform(text, rng, fim_rate=fim_rate)
            ids = tokenizer.encode(transformed, allow_special=True)
            ids.append(eos)
            buffer.extend(ids)

            if len(buffer) >= chunk_tokens:
                np.array(buffer, dtype=dtype).tofile(f)
                total_tokens += len(buffer)
                buffer.clear()

        if buffer:
            np.array(buffer, dtype=dtype).tofile(f)
            total_tokens += len(buffer)
            buffer.clear()

    os.replace(tmp_path, out_path)
    return total_tokens


class BinaryTokenDataset(Dataset):
    """Dataset memmap para pré-treinamento rápido mesmo com bilhões de tokens."""

    def __init__(self, bin_path: str | Path, seq_len: int, vocab_size: int = 8192) -> None:
        self.bin_path = Path(bin_path)
        self.seq_len = seq_len
        self.dtype = np.uint16 if vocab_size < 65535 else np.uint32
        self.data = np.memmap(self.bin_path, dtype=self.dtype, mode="r")
        self.n_samples = max(0, (len(self.data) - 1) // seq_len)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


def format_chat_messages(
    messages: list[dict[str, str]],
    tokenizer: CodeTokenizer,
    add_generation_prompt: bool = False,
) -> tuple[list[int], list[int]]:
    """Formata mensagens para tokens + rótulos (com -100 fora dos turnos do assistente)."""
    input_ids: list[int] = []
    labels: list[int] = []

    role_tags = {
        "system": "<|system|>",
        "user": "<|user|>",
        "assistant": "<|assistant|>",
        "tool": "<|tool_result|>",
    }

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        tag = role_tags.get(role, "<|user|>")

        prefix_ids = tokenizer.encode(tag + "\n", allow_special=True)
        content_ids = tokenizer.encode(content, allow_special=True)
        end_ids = [tokenizer.eos_token_id]

        if role == "assistant":
            # Treina apenas na resposta do assistente (inclui <|thought|> e <|tool_call|>)
            input_ids.extend(prefix_ids + content_ids + end_ids)
            labels.extend([-100] * len(prefix_ids) + content_ids + end_ids)
        else:
            turn_ids = prefix_ids + content_ids + end_ids
            input_ids.extend(turn_ids)
            labels.extend([-100] * len(turn_ids))

    if add_generation_prompt:
        gen_prefix = tokenizer.encode("<|assistant|>\n", allow_special=True)
        input_ids.extend(gen_prefix)
        labels.extend([-100] * len(gen_prefix))

    return input_ids, labels


class SFTDataset(Dataset):
    """Dataset JSONL para Supervised Fine-Tuning (chat e uso de ferramentas)."""

    def __init__(self, jsonl_path: str | Path, tokenizer: CodeTokenizer, seq_len: int) -> None:
        self.seq_len = seq_len
        self.pad_id = tokenizer.pad_token_id
        self.samples: list[tuple[list[int], list[int]]] = []

        with Path(jsonl_path).open("r", encoding="utf-8", errors="ignore", newline="\n") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                messages = obj.get("messages", [])
                if not messages:
                    continue
                ids, labels = format_chat_messages(messages, tokenizer, add_generation_prompt=False)
                if len(ids) < 2:
                    continue
                # Shift causal: input[:-1] prevê labels[1:]
                x = ids[:-1][:seq_len]
                y = labels[1:][:seq_len]
                self.samples.append((x, y))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.samples[idx]
        pad_len = self.seq_len - len(x)
        if pad_len > 0:
            x = x + [self.pad_id] * pad_len
            y = y + [-100] * pad_len
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
