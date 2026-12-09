"""Fontes v2 de escala algorítmica (Parquet nativo) e SFT real de código em PT-BR."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import re
from typing import Any, Iterable

import numpy as np

from lloavece.data.repos import ELITE_REPOS, iter_elite_repo_code
from lloavece.data.senior_sources import (
    _load_streaming_first_split,
    extract_git_commits_from_repo,
    format_commit_for_pretrain,
    iter_senior_docs,
)
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.self_improve.sandbox import has_valid_python_blocks
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import apply_fim_transform, is_high_quality_code


_PTBR_CODE_RE = re.compile(
    r"(```|\bdef\s+\w+\s*\(|\bfunction\s+\w+\s*\(|\bclass\s+\w+|\bimport\s+\w+|\bselect\s+.+\bfrom\b|"
    r"\bpython\b|\bjavascript\b|\btypescript\b|\brust\b|\bsql\b|\bhtml\b|\bcss\b|"
    r"\balgoritm|\bfunção\b|\bcódigo\b|\bprogramação\b|\brecurs|\bbinary\s+search|"
    r"\bcomplexidade\b|\bestrutura\s+de\s+dados|\bbanco\s+de\s+dados|\bapi\s+rest|\bregex\b)",
    re.IGNORECASE,
)


def is_ptbr_coding_or_logic(prompt: str, answer: str) -> bool:
    """Aceita apenas amostras PT-BR ligadas a código real (sem pseudocódigo 'se/senão')."""
    combined = f"{prompt}\n{answer}"
    if len(prompt.strip()) < 10 or len(answer.strip()) < 20:
        return False
    if not _PTBR_CODE_RE.search(combined):
        return False
    if "```python" in answer or "def " in answer:
        return has_valid_python_blocks(answer)
    return True


def convert_evol_pt_to_sft(row: dict[str, Any]) -> dict[str, Any] | None:
    """Converte FreedomIntelligence/evol-instruct-portuguese filtrando para código/lógica."""
    convs = row.get("conversations")
    if not isinstance(convs, list) or len(convs) < 2:
        return None
    messages: list[dict[str, str]] = [{"role": "system", "content": CHAT_SYSTEM_PROMPT}]
    user_text = ""
    assistant_text = ""
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        speaker = str(turn.get("from") or turn.get("role") or "").lower()
        val = str(turn.get("value") or turn.get("content") or "").strip()
        if not val:
            continue
        if speaker in {"human", "user"}:
            messages.append({"role": "user", "content": val})
            user_text += "\n" + val
        elif speaker in {"gpt", "assistant"}:
            messages.append({"role": "assistant", "content": val})
            assistant_text += "\n" + val

    if len(messages) < 3 or not is_ptbr_coding_or_logic(user_text, assistant_text):
        return None
    return {"messages": messages}


def convert_canarim_pt_to_sft(row: dict[str, Any]) -> dict[str, Any] | None:
    """Converte dominguesm/Canarim-Instruct-PTBR-Dataset filtrando para código/lógica."""
    inst = str(row.get("instruction") or "").strip()
    ctx = str(row.get("input") or "").strip()
    out = str(row.get("output") or "").strip()
    if not inst or not out:
        return None
    prompt = f"{inst}\n\n{ctx}" if ctx else inst
    if not is_ptbr_coding_or_logic(prompt, out):
        return None
    return {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": out},
        ]
    }


def export_ptbr_coding_sft(
    out_jsonl: str | Path,
    max_samples: int = 8_000,
) -> int:
    """Exporta amostras reais de programação/lógica em PT-BR de datasets Parquet."""
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with out.open("a", encoding="utf-8") as f:
        # 1. FreedomIntelligence/evol-instruct-portuguese
        try:
            ds_evol = _load_streaming_first_split("FreedomIntelligence/evol-instruct-portuguese")
            for row in ds_evol:
                item = convert_evol_pt_to_sft(row)
                if item is None:
                    continue
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                written += 1
                if written >= max_samples // 2:
                    break
        except Exception as exc:
            print(f"    -> Aviso ao baixar evol-instruct-portuguese: {exc}")

        # 2. dominguesm/Canarim-Instruct-PTBR-Dataset
        try:
            ds_can = _load_streaming_first_split("dominguesm/Canarim-Instruct-PTBR-Dataset")
            for row in ds_can:
                item = convert_canarim_pt_to_sft(row)
                if item is None:
                    continue
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                written += 1
                if written >= max_samples:
                    break
        except Exception as exc:
            print(f"    -> Aviso ao baixar Canarim-Instruct-PTBR-Dataset: {exc}")

    return written


def extract_opc_annealing_text(row: dict[str, Any]) -> str:
    """Extrai texto útil de OpenCoder-LLM/opc-annealing-corpus."""
    for key in ("text", "content", "code", "output"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def stream_v2_pretrain_texts(
    repos_dir: str | Path | None = None,
    senior_docs_dir: str | Path | None = None,
    opc_per_subset: int = 80_000,
    codeparrot_limit: int = 80_000,
    commits_per_repo: int = 100,
    use_hf: bool = True,
) -> Iterable[str]:
    """Faz streaming de corpus algorítmico + Python limpo + 12 repos de elite + docs."""
    # 1. Repositórios locais de elite + docs de engenharia + commits reais
    if repos_dir is not None and Path(repos_dir).exists():
        for item in iter_elite_repo_code(repos_dir, repos=ELITE_REPOS):
            yield item["text"]
        for spec in ELITE_REPOS:
            rp = Path(repos_dir) / spec.name
            if not rp.exists():
                continue
            for cm in extract_git_commits_from_repo(rp, max_commits=commits_per_repo):
                yield format_commit_for_pretrain(cm)

    if senior_docs_dir is not None and Path(senior_docs_dir).exists():
        for doc in iter_senior_docs(senior_docs_dir):
            yield doc["text"]

    if not use_hf:
        return

    # 2. OpenCoder-LLM/opc-annealing-corpus (algoritmos + synthetic code + QA)
    for subset in ("algorithmic_corpus", "synthetic_code_snippet", "synthetic_qa"):
        if opc_per_subset <= 0:
            continue
        try:
            ds = _load_streaming_first_split("OpenCoder-LLM/opc-annealing-corpus", subset)
            cnt = 0
            for row in ds:
                text = extract_opc_annealing_text(row)
                if not is_high_quality_code(text):
                    continue
                yield text
                cnt += 1
                if cnt >= opc_per_subset:
                    break
            print(f"    -> opc-annealing-corpus/{subset}: {cnt:,} docs")
        except Exception as exc:
            print(f"    -> Aviso opc-annealing-corpus/{subset}: {exc}")

    # 3. codeparrot/codeparrot-clean (Python deduplicado e limpo)
    if codeparrot_limit > 0:
        try:
            ds_cp = _load_streaming_first_split("codeparrot/codeparrot-clean")
            cnt = 0
            for row in ds_cp:
                if row.get("autogenerated"):
                    continue
                text = str(row.get("content") or "")
                if not is_high_quality_code(text):
                    continue
                yield text
                cnt += 1
                if cnt >= codeparrot_limit:
                    break
            print(f"    -> codeparrot-clean: {cnt:,} arquivos Python")
        except Exception as exc:
            print(f"    -> Aviso codeparrot-clean: {exc}")


def build_v2_pretrain_bin(
    texts: Iterable[str],
    tokenizer: CodeTokenizer,
    out_bin: str | Path,
    fim_rate: float = 0.35,
    seed: int = 42,
    chunk_tokens: int = 500_000,
    max_tokens: int = 450_000_000,
) -> int:
    """Grava streaming de textos tokenizados direto em `.bin` de forma atômica (.tmp -> .bin)."""
    rng = random.Random(seed)
    dtype = np.uint16 if tokenizer.vocab_size < 65535 else np.uint32
    eos = tokenizer.eos_token_id

    out_path = Path(out_bin)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    buffer: list[int] = []
    total_tokens = 0

    with tmp_path.open("wb") as f:
        for text in texts:
            if not text.strip():
                continue
            transformed = apply_fim_transform(text, rng, fim_rate=fim_rate)
            ids = tokenizer.encode(transformed, allow_special=True)
            ids.append(eos)
            buffer.extend(ids)

            if len(buffer) >= chunk_tokens:
                np.array(buffer, dtype=dtype).tofile(f)
                total_tokens += len(buffer)
                buffer.clear()
                if total_tokens % 10_000_000 < chunk_tokens:
                    print(f"    -> Streaming .bin: {total_tokens:,} tokens gravados...", flush=True)
                if max_tokens > 0 and total_tokens >= max_tokens:
                    break

        if buffer:
            np.array(buffer, dtype=dtype).tofile(f)
            total_tokens += len(buffer)
            buffer.clear()

    os.replace(tmp_path, out_path)
    return total_tokens
