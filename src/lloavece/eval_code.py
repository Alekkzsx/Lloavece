"""Benchmark automático Lloavece-Eval (pass@1 em sandbox Python)."""

from __future__ import annotations

from dataclasses import dataclass
import re
import subprocess
import sys

from lloavece.runtime.engine import LloaveceEngine


@dataclass
class CodeEvalTask:
    name: str
    prompt: str
    tests: str


DEFAULT_EVAL_TASKS: list[CodeEvalTask] = [
    CodeEvalTask(
        name="sum_even",
        prompt="def sum_even(nums: list[int]) -> int:\n    \"\"\"Retorna a soma dos números pares da lista.\"\"\"\n",
        tests="assert sum_even([1, 2, 3, 4]) == 6\nassert sum_even([]) == 0\nassert sum_even([-2, 5, 8]) == 6\n",
    ),
    CodeEvalTask(
        name="is_palindrome",
        prompt="def is_palindrome(s: str) -> bool:\n    \"\"\"Retorna True se s for palíndromo (ignorando maiúsculas e espaços).\"\"\"\n",
        tests="assert is_palindrome('Arara') is True\nassert is_palindrome('python') is False\nassert is_palindrome('A man a plan a canal Panama') is True\n",
    ),
    CodeEvalTask(
        name="fibonacci",
        prompt="def fibonacci(n: int) -> int:\n    \"\"\"Retorna o n-ésimo número de Fibonacci (fib(0)=0, fib(1)=1).\"\"\"\n",
        tests="assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(7) == 13\n",
    ),
    CodeEvalTask(
        name="binary_search",
        prompt="def binary_search(arr: list[int], target: int) -> int:\n    \"\"\"Retorna o índice de target em arr ordenado, ou -1 se não existir.\"\"\"\n",
        tests="assert binary_search([1, 3, 5, 7, 9], 7) == 3\nassert binary_search([1, 3, 5], 2) == -1\nassert binary_search([], 1) == -1\n",
    ),
]

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def extract_python_code(completion: str, prompt: str = "") -> str:
    """Extrai código Python limpo da resposta gerada."""
    m = _CODE_BLOCK_RE.search(completion)
    body = m.group(1) if m else completion
    if prompt and body.lstrip().startswith("def "):
        return body
    return prompt + body


def run_code_sandbox(code: str, tests: str, timeout: int = 5) -> tuple[bool, bool]:
    """Executa código + testes em subprocesso isolado. Retorna (passed, syntax_error)."""
    full_script = f"{code}\n\n{tests}\n"
    try:
        compile(full_script, "<eval>", "exec")
    except SyntaxError:
        return False, True

    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode == 0, False
    except subprocess.TimeoutExpired:
        return False, False


def evaluate_model(
    engine: LloaveceEngine,
    tasks: list[CodeEvalTask] | None = None,
    max_new_tokens: int = 192,
    timeout: int = 5,
) -> dict[str, float | int]:
    """Avalia o modelo Lloavece-Koder em tarefas de código e retorna pass@1."""
    eval_tasks = tasks if tasks is not None else DEFAULT_EVAL_TASKS
    passed = 0
    syntax_errors = 0

    for task in eval_tasks:
        completion = engine.complete(
            task.prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        code = extract_python_code(completion, prompt=task.prompt)
        ok, syn_err = run_code_sandbox(code, task.tests, timeout=timeout)
        if ok:
            passed += 1
        if syn_err:
            syntax_errors += 1

    total = len(eval_tasks)
    return {
        "total": total,
        "passed": passed,
        "syntax_errors": syntax_errors,
        "pass_at_1": (passed / total) if total > 0 else 0.0,
    }
