"""Banco de desafios em escada (Curriculum Learning) e descontaminação estrita."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import random
from typing import Any

from lloavece.data.senior_sources import _load_streaming_first_split
from lloavece.eval_code import CodeEvalTask, DEFAULT_EVAL_TASKS


EVAL_FORBIDDEN_NAMES: tuple[str, ...] = tuple(t.name for t in DEFAULT_EVAL_TASKS)


@dataclass
class CodingChallenge:
    task_id: str
    prompt: str
    tests: str
    difficulty: str = "easy"
    source: str = "unknown"


def is_contaminated(text: str, extra_forbidden: set[str] | None = None) -> bool:
    """Impede vazamento de tarefas do Lloavece-Eval, MBPP ou HumanEval held-out no treino."""
    low = text.lower()
    for name in EVAL_FORBIDDEN_NAMES:
        if f"def {name}(" in low or f" {name}(" in low:
            return True
    if extra_forbidden:
        for marker in extra_forbidden:
            if not marker:
                continue
            if " " in marker or "(" in marker:
                if marker in low:
                    return True
            elif len(marker) >= 4:
                if f"def {marker}(" in low or f" {marker}(" in low or f"\n{marker}(" in low:
                    return True
    return False


def parse_unit_tests(raw: Any) -> str:
    """Converte `testcase` / `unit_tests` (lista ou string JSON/literal) em bloco de asserts."""
    if raw is None:
        return ""
    items: list[str] = []
    if isinstance(raw, list):
        items = [str(x).strip() for x in raw if str(x).strip()]
    elif isinstance(raw, str):
        s = raw.strip()
        if not s:
            return ""
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    items = [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                try:
                    parsed = ast.literal_eval(s)
                    if isinstance(parsed, list):
                        items = [str(x).strip() for x in parsed if str(x).strip()]
                except (ValueError, SyntaxError):
                    pass
        if not items:
            items = [ln.strip() for ln in s.splitlines() if "assert " in ln]

    valid = [ln for ln in items if "assert" in ln]
    return "\n".join(valid)


def load_humaneval_tasks(limit: int | None = None) -> list[CodeEvalTask]:
    """Carrega tarefas oficiais do openai/openai_humaneval (164 tarefas, avaliação held-out)."""
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks: list[CodeEvalTask] = []
    for row in ds:
        prompt = str(row.get("prompt") or "")
        test_code = str(row.get("test") or "")
        entry_point = str(row.get("entry_point") or "").strip()
        task_id = str(row.get("task_id") or f"HumanEval/{len(tasks)}")
        if not prompt.strip() or not test_code.strip() or not entry_point:
            continue
        harness = f"{test_code}\n\ncheck({entry_point})\n"
        tasks.append(CodeEvalTask(name=f"{task_id}:{entry_point}", prompt=prompt, tests=harness))
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def extract_task_forbidden_names(tasks: list[CodeEvalTask]) -> set[str]:
    """Extrai nomes de funções de tarefas held-out (MBPP / HumanEval) para descontaminação."""
    forbidden: set[str] = set()
    for t in tasks:
        if ":" in t.name:
            forbidden.add(t.name.split(":", 1)[1].strip().lower())
        for line in t.prompt.splitlines():
            s = line.strip()
            if s.startswith("def ") and "(" in s:
                fn = s[4 : s.index("(")].strip().lower()
                if fn:
                    forbidden.add(fn)
    return forbidden


def load_mbpp_eval_tasks(limit: int = 50) -> list[CodeEvalTask]:
    """Carrega tarefas oficiais do MBPP-Sanitized (somente para avaliação held-out)."""
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    tasks: list[CodeEvalTask] = []
    for row in ds:
        prompt_desc = str(row.get("prompt") or "").strip()
        tests_list = row.get("test_list") or []
        imports_list = row.get("test_imports") or []
        if not prompt_desc or not tests_list:
            continue

        # Extrai assinatura da solução de referência para padronizar o prompt
        ref_code = str(row.get("code") or "")
        sig_line = ""
        for ln in ref_code.splitlines():
            if ln.strip().startswith("def "):
                sig_line = ln.strip()
                break
        if not sig_line:
            continue

        imports_hdr = "\n".join(str(x).strip() for x in imports_list if str(x).strip())
        prompt = (
            f"{imports_hdr}\n{sig_line}\n    \"\"\"{prompt_desc}\"\"\"\n"
            if imports_hdr
            else f"{sig_line}\n    \"\"\"{prompt_desc}\"\"\"\n"
        )
        tests_str = "\n".join(str(t).strip() for t in tests_list if str(t).strip())
        tasks.append(CodeEvalTask(name=f"mbpp_{row.get('task_id', len(tasks))}", prompt=prompt, tests=tests_str))
        if len(tasks) >= limit:
            break
    return tasks


def load_curriculum_challenges(
    round_idx: int = 1,
    limit: int = 400,
    seed: int = 42,
    extra_forbidden: set[str] | None = None,
    include_acecode: bool = False,
) -> list[CodingChallenge]:
    """Carrega desafios com testes unitários reais em dificuldade progressiva."""
    challenges: list[CodingChallenge] = []
    seen_prompts: set[str] = set()

    # Rodada 1 foca mais em educational_instruct (degrau 1); rodadas 2+ aumentam OpenCodeInstruct / AceCode
    ace_quota = int(limit * 0.25) if (include_acecode and round_idx >= 2) else (int(limit * 0.15) if include_acecode else 0)
    remaining = limit - ace_quota
    edu_quota = int(remaining * (0.65 if round_idx == 1 else 0.35))
    skip_edu = (round_idx - 1) * 400
    skip_oci = (round_idx - 1) * 600
    skip_ace = (round_idx - 1) * 300

    # 1. OpenCoder-LLM/opc-sft-stage2 (educational_instruct)
    try:
        ds_edu = _load_streaming_first_split("OpenCoder-LLM/opc-sft-stage2", "educational_instruct")
        skipped = 0
        added = 0
        for idx, row in enumerate(ds_edu):
            if skipped < skip_edu:
                skipped += 1
                continue
            inst = str(row.get("instruction") or "").strip()
            tests = parse_unit_tests(row.get("testcase"))
            if not inst or not tests or is_contaminated(inst + "\n" + tests, extra_forbidden):
                continue
            key = inst[:120].lower()
            if key in seen_prompts:
                continue
            seen_prompts.add(key)
            challenges.append(
                CodingChallenge(
                    task_id=f"opc_edu_{idx}",
                    prompt=inst,
                    tests=tests,
                    difficulty="easy",
                    source="opencoder_educational",
                )
            )
            added += 1
            if added >= edu_quota:
                break
    except Exception as exc:
        print(f"    -> Aviso ao carregar OpenCoder educational_instruct: {exc}")

    # 2. TIGER-Lab/AceCode-87K (somente question + test_cases verificáveis, sem completions externas)
    if ace_quota > 0:
        try:
            ds_ace = _load_streaming_first_split("TIGER-Lab/AceCode-87K")
            skipped = 0
            added = 0
            for idx, row in enumerate(ds_ace):
                if skipped < skip_ace:
                    skipped += 1
                    continue
                inst = str(row.get("question") or "").strip()
                tests = parse_unit_tests(row.get("test_cases"))
                if not inst or not tests or is_contaminated(inst + "\n" + tests, extra_forbidden):
                    continue
                key = inst[:120].lower()
                if key in seen_prompts:
                    continue
                seen_prompts.add(key)
                challenges.append(
                    CodingChallenge(
                        task_id=f"ace_{row.get('id', idx)}",
                        prompt=inst,
                        tests=tests,
                        difficulty="hard" if round_idx >= 2 else "medium",
                        source="acecode_tests",
                    )
                )
                added += 1
                if added >= ace_quota:
                    break
        except Exception as exc:
            print(f"    -> Aviso ao carregar AceCode-87K challenges: {exc}")

    # 3. nvidia/OpenCodeInstruct (com unit_tests reais)
    try:
        ds_oci = _load_streaming_first_split("nvidia/OpenCodeInstruct")
        skipped = 0
        for idx, row in enumerate(ds_oci):
            if skipped < skip_oci:
                skipped += 1
                continue
            domain = str(row.get("domain") or "generic").lower()
            if round_idx == 1 and domain == "algorithmic" and len(challenges) < int(limit * 0.8):
                continue
            inst = str(row.get("input") or "").strip()
            tests = parse_unit_tests(row.get("unit_tests"))
            if not inst or not tests or is_contaminated(inst + "\n" + tests, extra_forbidden):
                continue
            key = inst[:120].lower()
            if key in seen_prompts:
                continue
            seen_prompts.add(key)
            challenges.append(
                CodingChallenge(
                    task_id=f"oci_{idx}",
                    prompt=inst,
                    tests=tests,
                    difficulty="hard" if domain == "algorithmic" else "medium",
                    source="opencodeinstruct",
                )
            )
            if len(challenges) >= limit:
                break
    except Exception as exc:
        print(f"    -> Aviso ao carregar OpenCodeInstruct challenges: {exc}")

    rng = random.Random(seed + round_idx)
    rng.shuffle(challenges)
    return challenges[:limit]
