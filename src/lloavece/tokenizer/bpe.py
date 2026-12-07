"""Byte-Level BPE Tokenizer feito do zero para código-fonte e uso agêntico.

Características:
- Base de 256 bytes UTF-8: nunca gera tokens desconhecidos (<unk>) em nenhum código ou idioma.
- Pré-tokenização pensada para código: preserva indentação, símbolos, números e identificadores.
- Tokens especiais nativos para FIM (Fill-in-the-Middle), Chat e Chamada de Ferramentas.
- Serialização limpa em JSON próprio.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
import heapq
from pathlib import Path
from typing import Iterable


SPECIAL_TOKENS: list[str] = [
    "<|endoftext|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|thought|>",
    "<|/thought|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_result|>",
    "<|/tool_result|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
]

# Padrão de pré-tokenização para código:
# - Quebras de linha e espaços de indentação agrupados
# - Palavras/identificadores (com espaço inicial opcional)
# - Dígitos separados (melhora aritmética e números em código)
# - Pontuação/operadores
CODE_SPLIT_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z_]+| ?[0-9]| ?[^\sA-Za-z0-9_]+|[ \t]+(?=\S)|\s+"""
)


def _bytes_to_unicode() -> dict[int, str]:
    """Mapeia cada byte (0..255) para um caractere Unicode imprimível único."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _get_pair_stats(word_freqs: dict[tuple[int, ...], int]) -> Counter[tuple[int, int]]:
    stats: Counter[tuple[int, int]] = Counter()
    for word, freq in word_freqs.items():
        if len(word) < 2:
            continue
        for i in range(len(word) - 1):
            stats[(word[i], word[i + 1])] += freq
    return stats


def _merge_pair(
    word_freqs: dict[tuple[int, ...], int],
    pair: tuple[int, int],
    new_id: int,
) -> dict[tuple[int, ...], int]:
    a, b = pair
    updated: dict[tuple[int, ...], int] = {}
    for word, freq in word_freqs.items():
        if len(word) < 2:
            updated[word] = freq
            continue
        new_word: list[int] = []
        i = 0
        n = len(word)
        while i < n:
            if i < n - 1 and word[i] == a and word[i + 1] == b:
                new_word.append(new_id)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        updated[tuple(new_word)] = freq
    return updated


class CodeTokenizer:
    """Tokenizador Byte-Level BPE próprio da Lloavece."""

    def __init__(
        self,
        merges: dict[tuple[int, int], int] | None = None,
        special_tokens: list[str] | None = None,
    ) -> None:
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.merges: dict[tuple[int, int], int] = merges or {}
        self.special_tokens_list = special_tokens if special_tokens is not None else list(SPECIAL_TOKENS)

        # Vocabulário base: 0..255 são bytes crus
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in sorted(self.merges.items(), key=lambda x: x[1]):
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

        # Tokens especiais vão ao final do vocabulário
        base_special_id = 256 + len(self.merges)
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for offset, tok in enumerate(self.special_tokens_list):
            tid = base_special_id + offset
            self.special_to_id[tok] = tid
            self.id_to_special[tid] = tok

        if self.special_tokens_list:
            escaped = [re.escape(t) for t in sorted(self.special_tokens_list, key=len, reverse=True)]
            self._special_pattern = re.compile("(" + "|".join(escaped) + ")")
        else:
            self._special_pattern = None

        self._bpe_cache: dict[bytes, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens_list)

    @property
    def eos_token_id(self) -> int:
        return self.special_to_id["<|endoftext|>"]

    @property
    def pad_token_id(self) -> int:
        return self.special_to_id["<|pad|>"]

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8192,
        special_tokens: list[str] | None = None,
        min_frequency: int = 2,
        max_chars: int = 8_000_000,
    ) -> "CodeTokenizer":
        """Treina um tokenizador Byte-Level BPE rápido (índice invertido + heap) sobre código."""
        specials = special_tokens if special_tokens is not None else list(SPECIAL_TOKENS)
        target_merges = vocab_size - 256 - len(specials)
        if target_merges < 0:
            raise ValueError(
                f"vocab_size ({vocab_size}) precisa ser >= {256 + len(specials)}"
            )

        word_freqs: dict[tuple[int, ...], int] = {}
        seen_chars = 0
        for text in texts:
            if max_chars > 0 and seen_chars >= max_chars:
                break
            if max_chars > 0 and seen_chars + len(text) > max_chars:
                text = text[: max_chars - seen_chars]
            seen_chars += len(text)
            for chunk in CODE_SPLIT_PATTERN.findall(text):
                raw = tuple(chunk.encode("utf-8"))
                word_freqs[raw] = word_freqs.get(raw, 0) + 1

        # Estruturas incrementais: evita reescanear o vocabulário inteiro a cada merge
        words: list[list[int]] = []
        freqs: list[int] = []
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for idx, (w_tup, freq) in enumerate(word_freqs.items()):
            w = list(w_tup)
            words.append(w)
            freqs.append(freq)
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                pair_counts[p] += freq
                pair_to_words[p].add(idx)

        heap: list[tuple[int, tuple[int, int]]] = [(-cnt, p) for p, cnt in pair_counts.items() if cnt >= min_frequency]
        heapq.heapify(heap)

        merges: dict[tuple[int, int], int] = {}
        for step in range(target_merges):
            best_pair = None
            while heap:
                neg_cnt, cand = heapq.heappop(heap)
                cur = pair_counts.get(cand, 0)
                if cur < min_frequency:
                    continue
                if -neg_cnt != cur:
                    continue
                best_pair = cand
                break

            if best_pair is None:
                break

            a, b = best_pair
            new_id = 256 + step
            merges[best_pair] = new_id

            affected = list(pair_to_words.pop(best_pair, ()))
            pair_counts[best_pair] = 0
            dirty_pairs: set[tuple[int, int]] = set()

            for w_idx in affected:
                w = words[w_idx]
                if len(w) < 2:
                    continue
                freq = freqs[w_idx]

                # Remove contagem antiga apenas desta palavra
                for i in range(len(w) - 1):
                    p = (w[i], w[i + 1])
                    pair_counts[p] -= freq
                    dirty_pairs.add(p)

                # Aplica o merge na palavra
                new_w: list[int] = []
                i = 0
                n = len(w)
                while i < n:
                    if i < n - 1 and w[i] == a and w[i + 1] == b:
                        new_w.append(new_id)
                        i += 2
                    else:
                        new_w.append(w[i])
                        i += 1
                words[w_idx] = new_w

                # Adiciona contagem nova apenas desta palavra
                for i in range(len(new_w) - 1):
                    p = (new_w[i], new_w[i + 1])
                    pair_counts[p] += freq
                    pair_to_words[p].add(w_idx)
                    dirty_pairs.add(p)

            for p in dirty_pairs:
                cnt = pair_counts.get(p, 0)
                if cnt >= min_frequency:
                    heapq.heappush(heap, (-cnt, p))

        return cls(merges=merges, special_tokens=specials)

    def _encode_chunk(self, chunk_bytes: bytes) -> tuple[int, ...]:
        cached = self._bpe_cache.get(chunk_bytes)
        if cached is not None:
            return cached

        ids = list(chunk_bytes)
        while len(ids) >= 2:
            best_pair = None
            best_rank = float("inf")
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merges.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            new_id = self.merges[best_pair]
            merged: list[int] = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged

        res = tuple(ids)
        if len(self._bpe_cache) < 50_000:
            self._bpe_cache[chunk_bytes] = res
        return res

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in CODE_SPLIT_PATTERN.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Codifica uma string para lista de token IDs."""
        if not text:
            return []
        if not allow_special or self._special_pattern is None:
            return self._encode_ordinary(text)

        ids: list[int] = []
        for part in self._special_pattern.split(text):
            if not part:
                continue
            if part in self.special_to_id:
                ids.append(self.special_to_id[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        """Decodifica token IDs de volta para texto UTF-8."""
        byte_parts: list[bytes] = []
        for tid in ids:
            if tid in self.id_to_special:
                if not skip_special_tokens:
                    byte_parts.append(self.id_to_special[tid].encode("utf-8"))
            elif tid in self.vocab:
                byte_parts.append(self.vocab[tid])
        return b"".join(byte_parts).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        """Salva o tokenizador em formato JSON próprio."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0",
            "special_tokens": self.special_tokens_list,
            "merges": [[a, b, nid] for (a, b), nid in sorted(self.merges.items(), key=lambda x: x[1])],
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CodeTokenizer":
        """Carrega um tokenizador salvo em JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = {(int(a), int(b)): int(nid) for a, b, nid in data["merges"]}
        return cls(merges=merges, special_tokens=data["special_tokens"])
