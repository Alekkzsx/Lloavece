"""Adaptadores em streaming para datasets abertos de referência mundial no Hugging Face."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from lloavece.agent.loop import DEFAULT_SYSTEM_PROMPT
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.train.dataset import is_high_quality_code


# Distribuição otimizada para máximo nível de código em modelos compactos/médios:
# foco principal em Python + TypeScript/JS, complementado por Rust, C/C++, Shell e SQL.
DEFAULT_STACK_LANGUAGES: dict[str, float] = {
    "python": 0.45,
    "typescript": 0.20,
    "javascript": 0.15,
    "rust": 0.08,
    "c": 0.05,
    "c++": 0.04,
    "shell": 0.03,
}


def _require_datasets():
    try:
        from datasets import load_dataset
        return load_dataset
    except ImportError as exc:
        raise ImportError(
            "Pacote 'datasets' não instalado. Rode: pip install -e '.[data]'"
        ) from exc


def stream_the_stack_smol_xl(
    languages: dict[str, int],
    dataset_name: str = "bigcode/the-stack-smol-xl",
) -> Iterable[str]:
    """Faz streaming de código por linguagem a partir do BigCode The Stack Smol XL."""
    load_dataset = _require_datasets()
    for lang, limit in languages.items():
        if limit <= 0:
            continue
        try:
            ds = load_dataset(dataset_name, data_dir=f"data/{lang}", split="train", streaming=True)
            count = 0
            for row in ds:
                text = row.get("content") or ""
                if not is_high_quality_code(text):
                    continue
                yield text
                count += 1
                if count >= limit:
                    break
        except Exception as exc:
            print(f"    -> Aviso: pulando linguagem '{lang}' em {dataset_name}: {exc}")
            continue


def convert_commitpack_to_pretrain_text(row: dict[str, Any]) -> str | None:
    """Converte um commit real do CommitPackFT em texto estruturado de edição."""
    subject = str(row.get("subject") or row.get("message") or "").strip()
    old_code = str(row.get("old_contents") or "")
    new_code = str(row.get("new_contents") or "")
    if not subject or not old_code.strip() or not new_code.strip() or old_code == new_code:
        return None
    if len(old_code) > 12_000 or len(new_code) > 12_000:
        return None
    return (
        f"# Commit: {subject}\n"
        f"# BEFORE\n{old_code}\n"
        f"# AFTER\n{new_code}\n"
    )


def convert_commitpack_to_sft(row: dict[str, Any]) -> dict[str, Any] | None:
    """Converte um commit real do CommitPackFT em exemplo SFT de refatoração/correção."""
    subject = str(row.get("subject") or row.get("message") or "").strip()
    old_code = str(row.get("old_contents") or "")
    new_code = str(row.get("new_contents") or "")
    lang = str(row.get("lang") or "code")
    if not subject or not old_code.strip() or not new_code.strip() or old_code == new_code:
        return None
    if len(old_code) > 6_000 or len(new_code) > 6_000:
        return None
    return {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Aplique a seguinte mudança no código ({lang}): {subject}\n\n```{lang}\n{old_code}\n```",
            },
            {
                "role": "assistant",
                "content": f"<|thought|>Vou atualizar o código aplicando a alteração solicitada: {subject}.<|/thought|>\n```{lang}\n{new_code}\n```",
            },
        ]
    }


def stream_commitpack_diffs(
    languages: list[str],
    max_per_lang: int = 2000,
) -> Iterable[dict[str, Any]]:
    """Faz streaming de commits reais curados do bigcode/commitpackft."""
    load_dataset = _require_datasets()
    for lang in languages:
        ds = load_dataset("bigcode/commitpackft", lang, split="train", streaming=True)
        count = 0
        for row in ds:
            yield dict(row)
            count += 1
            if count >= max_per_lang:
                break


def convert_opencodeinstruct_to_sft(
    row: dict[str, Any],
    min_test_score: float = 1.0,
) -> dict[str, Any] | None:
    """Converte uma linha de nvidia/OpenCodeInstruct filtrando apenas código verificado por testes."""
    raw_score = row.get("average_test_score")
    try:
        score = float(raw_score) if raw_score is not None and str(raw_score).strip() != "" else -1.0
    except (ValueError, TypeError):
        score = -1.0

    if score < min_test_score:
        return None

    prompt = str(row.get("input") or "").strip()
    output = str(row.get("output") or "").strip()
    if not prompt or not output:
        return None

    return {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": output},
        ]
    }


def convert_magicoder_to_sft(row: dict[str, Any]) -> dict[str, Any] | None:
    """Converte uma linha de ise-uiuc/Magicoder-OSS-Instruct-75K para o formato SFT."""
    problem = str(row.get("problem") or "").strip()
    solution = str(row.get("solution") or "").strip()
    if not problem or not solution:
        return None
    return {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": problem},
            {"role": "assistant", "content": solution},
        ]
    }


def _parse_swe_messages(raw_messages: Any) -> list[dict[str, Any]]:
    if isinstance(raw_messages, list):
        return [m for m in raw_messages if isinstance(m, dict)]
    if isinstance(raw_messages, str):
        try:
            parsed = json.loads(raw_messages)
            if isinstance(parsed, list):
                return [m for m in parsed if isinstance(m, dict)]
        except json.JSONDecodeError:
            return []
    return []


def convert_swesmith_to_sft(row: dict[str, Any], only_resolved: bool = True) -> dict[str, Any] | None:
    """Converte trajetórias resolvidas do SWE-smith para o protocolo da Lloavece-Koder."""
    if only_resolved and not bool(row.get("resolved", False)):
        return None

    raw_msgs = _parse_swe_messages(row.get("messages"))
    if len(raw_msgs) < 2:
        return None

    converted: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    for msg in raw_msgs:
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            continue
        if role in {"user", "human"}:
            converted.append({"role": "user", "content": content[:6000]})
        elif role == "assistant":
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                tc_blocks: list[str] = []
                for tc in tool_calls:
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    cmd = fn.get("arguments", "")
                    if isinstance(cmd, str):
                        try:
                            args_obj = json.loads(cmd)
                        except json.JSONDecodeError:
                            args_obj = {"command": cmd}
                    elif isinstance(cmd, dict):
                        args_obj = cmd
                    else:
                        args_obj = {}
                    # Normaliza ações de shell do SWE-agent para run_command da Lloavece-Koder
                    if "command" in args_obj:
                        payload = {"name": "run_command", "arguments": {"command": str(args_obj["command"])}}
                    else:
                        payload = {"name": str(fn.get("name") or "run_command"), "arguments": args_obj}
                    tc_blocks.append(f"<|tool_call|>{json.dumps(payload, ensure_ascii=False)}<|/tool_call|>")
                body = f"<|thought|>{content[:2000]}<|/thought|>\n" + "\n".join(tc_blocks)
                converted.append({"role": "assistant", "content": body})
            else:
                converted.append({"role": "assistant", "content": content[:6000]})
        elif role in {"tool", "observation"}:
            converted.append({"role": "tool", "content": content[:4000]})

    if len(converted) < 3:
        return None
    return {"messages": converted}


def export_opencodeinstruct_sft(
    out_jsonl: str | Path,
    max_samples: int = 20_000,
    min_test_score: float = 1.0,
) -> int:
    load_dataset = _require_datasets()
    ds = load_dataset("nvidia/OpenCodeInstruct", split="train", streaming=True)
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("a", encoding="utf-8") as f:
        for row in ds:
            item = convert_opencodeinstruct_to_sft(row, min_test_score=min_test_score)
            if item is None:
                continue
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            written += 1
            if written >= max_samples:
                break
    return written


def export_magicoder_sft(
    out_jsonl: str | Path,
    max_samples: int = 15_000,
) -> int:
    load_dataset = _require_datasets()
    ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("a", encoding="utf-8") as f:
        for row in ds:
            item = convert_magicoder_to_sft(row)
            if item is None:
                continue
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            written += 1
            if written >= max_samples:
                break
    return written


def export_swesmith_agent_sft(
    out_jsonl: str | Path,
    max_samples: int = 3_000,
) -> int:
    load_dataset = _require_datasets()
    ds = load_dataset("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True)
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("a", encoding="utf-8") as f:
        for row in ds:
            item = convert_swesmith_to_sft(row, only_resolved=True)
            if item is None:
                continue
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            written += 1
            if written >= max_samples:
                break
    return written
