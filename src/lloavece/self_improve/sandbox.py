"""Sandbox paralelo de execução de código + captura de Traceback + filtro de Replay."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import re
import subprocess
import sys
from typing import Any


@dataclass
class SandboxResult:
    passed: bool
    syntax_error: bool
    feedback: str


def run_code_with_feedback(code: str, tests: str, timeout: int = 3) -> SandboxResult:
    """Executa código + asserts em subprocesso isolado retornando Traceback resumido."""
    full_script = f"{code}\n\n{tests}\n"
    try:
        compile(full_script, "<sandbox>", "exec")
    except SyntaxError as exc:
        return SandboxResult(
            passed=False,
            syntax_error=True,
            feedback=f"SyntaxError: {exc.msg} (line {exc.lineno})",
        )

    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return SandboxResult(passed=True, syntax_error=False, feedback="OK")
        err = (proc.stderr or proc.stdout or "").strip()
        tail = "\n".join(err.splitlines()[-8:])[:800]
        return SandboxResult(passed=False, syntax_error=False, feedback=tail or f"exit_code={proc.returncode}")
    except subprocess.TimeoutExpired:
        return SandboxResult(passed=False, syntax_error=False, feedback="TimeoutError: execution timed out")


def _eval_one(args: tuple[str, str, int]) -> SandboxResult:
    code, tests, timeout = args
    return run_code_with_feedback(code, tests, timeout=timeout)


def evaluate_candidates_parallel(
    codes: list[str],
    tests: str,
    timeout: int = 3,
    max_workers: int = 8,
) -> list[SandboxResult]:
    """Avalia `K` candidatos em paralelo usando múltiplos processos."""
    if not codes:
        return []
    workers = min(max_workers, len(codes))
    if workers <= 1:
        return [run_code_with_feedback(c, tests, timeout=timeout) for c in codes]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_eval_one, [(c, tests, timeout) for c in codes]))


_BROKEN_PT_PSEUDOCODE_RE = re.compile(
    r"(\bse\s+[a-zA-Z_]\w*\s*\(|\bsenão\s*:|\bentão\s*:|\benquanto\s+)",
    re.IGNORECASE,
)


def is_clean_sft_replay_example(item: dict[str, Any]) -> bool:
    """Filtra exemplos do Replay removendo pseudocódigo PT-BR quebrado em blocos Python."""
    msgs = item.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False
    for m in msgs:
        if m.get("role") == "assistant":
            content = str(m.get("content") or "")
            if "```python" in content or "def " in content:
                if _BROKEN_PT_PSEUDOCODE_RE.search(content):
                    return False
    return True
