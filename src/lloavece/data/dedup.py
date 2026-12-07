"""Deduplicação exata por hash SHA-256 normalizado para corpora de código."""

from __future__ import annotations

import hashlib


def normalize_code(text: str) -> str:
    """Normaliza quebras de linha e espaços no fim das linhas sem alterar indentação."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip()


class ExactDeduplicator:
    """Rastreia hashes SHA-256 de trechos normalizados para eliminar duplicatas."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self.total_checked = 0
        self.duplicates_skipped = 0

    def is_unique(self, text: str) -> bool:
        self.total_checked += 1
        norm = normalize_code(text)
        if not norm:
            self.duplicates_skipped += 1
            return False
        digest = hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()
        if digest in self._seen:
            self.duplicates_skipped += 1
            return False
        self._seen.add(digest)
        return True

    @property
    def unique_count(self) -> int:
        return len(self._seen)
