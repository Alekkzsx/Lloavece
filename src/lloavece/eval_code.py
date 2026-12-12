"""Benchmark automático Lloavece-Eval (pass@1 em sandbox Python)."""

from __future__ import annotations

from dataclasses import dataclass
import re
import subprocess
import sys

from lloavece.prompts import CHAT_SYSTEM_PROMPT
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
    CodeEvalTask(
        name="merge_intervals",
        prompt="def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    \"\"\"Mescla intervalos sobrepostos e retorna lista ordenada.\"\"\"\n",
        tests="assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\nassert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]\nassert merge_intervals([]) == []\n",
    ),
    CodeEvalTask(
        name="is_safe_subpath",
        prompt="from pathlib import Path\n\ndef is_safe_subpath(base: str, user_path: str) -> bool:\n    \"\"\"Retorna True somente se user_path permanecer dentro de base (previne Path Traversal).\"\"\"\n",
        tests="assert is_safe_subpath('/app/data', 'reports/a.txt') is True\nassert is_safe_subpath('/app/data', '../etc/passwd') is False\nassert is_safe_subpath('/app/data', '/etc/passwd') is False\n",
    ),
    CodeEvalTask(
        name="two_sum",
        prompt="def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:\n    \"\"\"Retorna um par de índices (i, j) com i < j tal que nums[i] + nums[j] == target, ou None.\"\"\"\n",
        tests="assert two_sum([2, 7, 11, 15], 9) == (0, 1)\nassert two_sum([3, 2, 4], 6) == (1, 2)\nassert two_sum([1, 2, 3], 99) is None\n",
    ),
    CodeEvalTask(
        name="flatten_dict",
        prompt="def flatten_dict(d: dict, prefix: str = '') -> dict:\n    \"\"\"Achata dicionários aninhados usando '.' como separador de chaves.\"\"\"\n",
        tests="assert flatten_dict({'a': 1, 'b': {'c': 2, 'd': {'e': 3}}}) == {'a': 1, 'b.c': 2, 'b.d.e': 3}\nassert flatten_dict({}) == {}\n",
    ),
    CodeEvalTask(
        name="valid_brackets",
        prompt="def valid_brackets(s: str) -> bool:\n    \"\"\"Verifica se os colchetes/parênteses/chaves (), [], {} estão balanceados.\"\"\"\n",
        tests="assert valid_brackets('({[]})') is True\nassert valid_brackets('([)]') is False\nassert valid_brackets('(((') is False\nassert valid_brackets('') is True\n",
    ),
    CodeEvalTask(
        name="top_k_frequent",
        prompt="def top_k_frequent(items: list[str], k: int) -> list[str]:\n    \"\"\"Retorna os k itens mais frequentes em ordem decrescente de frequência (desempate alfabético).\"\"\"\n",
        tests="assert top_k_frequent(['b', 'a', 'b', 'c', 'a', 'b'], 2) == ['b', 'a']\nassert top_k_frequent(['x', 'a'], 2) == ['a', 'x']\n",
    ),
]

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
_THOUGHT_RE = re.compile(r"<\|thought\|>.*?<\|/thought\|>", re.DOTALL)


def extract_python_code(completion: str, prompt: str = "") -> str:
    """Extrai código Python limpo da resposta gerada (removendo <|thought|> se houver)."""
    cleaned = _THOUGHT_RE.sub("", completion).strip()
    m = _CODE_BLOCK_RE.search(cleaned)
    body = m.group(1) if m else cleaned
    if prompt and body.lstrip().startswith(("def ", "from ", "import ")):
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


def _build_eval_messages(task_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": CHAT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Complete the following Python function. "
                "Return ONLY valid Python code inside ```python ... ```.\n\n"
                f"{task_prompt}"
            ),
        },
    ]


def evaluate_model(
    engine: LloaveceEngine,
    tasks: list[CodeEvalTask] | None = None,
    max_new_tokens: int = 512,
    timeout: int = 5,
    mode: str = "chat",
    repetition_penalty: float = 1.12,
    batch_size: int = 1,
) -> dict[str, float | int]:
    """Avalia o modelo Lloavece-Koder em tarefas de código e retorna pass@1."""
    from lloavece.self_improve.sandbox import evaluate_candidates_parallel

    eval_tasks = tasks if tasks is not None else DEFAULT_EVAL_TASKS
    passed = 0
    syntax_errors = 0

    if batch_size > 1 and mode == "chat" and hasattr(engine, "chat_prompts_batch"):
        completed = 0
        for start in range(0, len(eval_tasks), batch_size):
            chunk = eval_tasks[start : start + batch_size]
            msgs_list = [_build_eval_messages(task.prompt) for task in chunk]
            grouped = engine.chat_prompts_batch(
                msgs_list,
                samples_per_prompt=1,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                repetition_penalty=repetition_penalty,
            )
            for task, raw_list in zip(chunk, grouped):
                completion = raw_list[0] if raw_list else ""
                code = extract_python_code(completion, prompt=task.prompt)
                res = evaluate_candidates_parallel([code], task.tests, timeout=timeout, max_workers=1)[0]
                if res.passed:
                    passed += 1
                if res.syntax_error:
                    syntax_errors += 1
            completed += len(chunk)
            if len(eval_tasks) >= 10 and (completed % 10 == 0 or completed == len(eval_tasks)):
                print(f"    [Eval Single-Shot {completed}/{len(eval_tasks)}] passed={passed}", flush=True)
    else:
        for idx, task in enumerate(eval_tasks, start=1):
            if mode == "chat":
                completion = engine.chat(
                    _build_eval_messages(task.prompt),
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    repetition_penalty=repetition_penalty,
                )
            else:
                completion = engine.complete(
                    task.prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    repetition_penalty=repetition_penalty,
                )
            code = extract_python_code(completion, prompt=task.prompt)
            ok, syn_err = run_code_sandbox(code, task.tests, timeout=timeout)
            if ok:
                passed += 1
            if syn_err:
                syntax_errors += 1
            if len(eval_tasks) >= 10 and (idx % 10 == 0 or idx == len(eval_tasks)):
                print(f"    [Eval Single-Shot {idx}/{len(eval_tasks)}] passed={passed}", flush=True)

    total = len(eval_tasks)
    return {
        "total": total,
        "passed": passed,
        "syntax_errors": syntax_errors,
        "pass_at_1": (passed / total) if total > 0 else 0.0,
    }


def evaluate_model_debate(
    engine: LloaveceEngine,
    tasks: list[CodeEvalTask] | None = None,
    max_rounds: int = 2,
    max_new_tokens: int = 384,
    timeout: int = 5,
    repetition_penalty: float = 1.12,
    refine_samples: int = 4,
) -> dict[str, float | int]:
    """Avalia o Lloavece-Koder usando Multi-Agent Debate ancorado em Sandbox real."""
    from lloavece.agent.debate import MultiAgentDebate

    eval_tasks = tasks if tasks is not None else DEFAULT_EVAL_TASKS
    debate = MultiAgentDebate(
        engine=engine,
        max_rounds=max_rounds,
        max_new_tokens=max_new_tokens,
        timeout=timeout,
        repetition_penalty=repetition_penalty,
        refine_samples=refine_samples,
    )
    passed = 0
    syntax_errors = 0
    total_rounds = 0

    for idx, task in enumerate(eval_tasks, start=1):
        res = debate.solve(
            task_prompt=task.prompt,
            tests=task.tests,
            code_prefix=task.prompt,
        )
        total_rounds += res.rounds_used
        if res.passed:
            passed += 1
        if res.syntax_error:
            syntax_errors += 1
        if len(eval_tasks) >= 10 and (idx % 5 == 0 or idx == len(eval_tasks)):
            print(f"    [Eval Debate {idx}/{len(eval_tasks)}] passed={passed} (avg_rounds={total_rounds / idx:.2f})", flush=True)

    total = len(eval_tasks)
    return {
        "total": total,
        "passed": passed,
        "syntax_errors": syntax_errors,
        "pass_at_1": (passed / total) if total > 0 else 0.0,
        "avg_rounds": (total_rounds / total) if total > 0 else 0.0,
    }
