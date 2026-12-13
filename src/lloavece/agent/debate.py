"""Multi-Agent Debate ancorado em Sandbox real para a Lloavece-Koder (100% do zero).

Orquestra múltiplas personas da própria Lloavece-Koder sem depender de nenhuma IA externa:
1. Painel de Propositores Diversos (Algorítmico, Defensivo/AppSec e Idiomático) via `chat_batch`.
2. Juiz Sandbox Paralelo (usa testes reais da tarefa ou gera asserts adversários quando não há testes).
3. Agente Crítico / Code Reviewer que inspeciona as melhores falhas + Traceback real.
4. Agente Sintetizador / Refinador que gera correções direcionadas e revalida no Sandbox
   com garantia monotônica (nunca piora uma solução que já passava).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from lloavece.eval_code import extract_python_code
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.self_improve.sandbox import evaluate_candidates_parallel, has_valid_python_blocks


_PROPOSER_ROLES: tuple[tuple[str, str, float, int], ...] = (
    (
        "primary",
        CHAT_SYSTEM_PROMPT,
        0.0,
        1,
    ),
    (
        "algorithmic",
        "You are Lloavece-Koder (Algorithmic Specialist). Focus on optimal time/space complexity "
        "and exact Python logic. Return ONLY valid Python code inside ```python ... ```.",
        0.3,
        1,
    ),
    (
        "defensive",
        "You are Lloavece-Koder (Defensive & AppSec Specialist). Guard edge cases: empty inputs, "
        "boundary values, negative numbers, and security. Return ONLY valid Python code inside ```python ... ```.",
        0.45,
        2,
    ),
    (
        "idiomatic",
        "You are Lloavece-Koder (Clean Python Specialist). Write concise, bug-free, idiomatic Python. "
        "Return ONLY valid Python code inside ```python ... ```.",
        0.65,
        3,
    ),
)

_QA_SYSTEM_PROMPT = (
    "You are Lloavece-Koder (Adversarial QA Engineer). Given a Python task, write 3 to 5 concise "
    "`assert` statements covering normal and edge cases. Return ONLY valid Python asserts inside ```python ... ```."
)

_CRITIC_SYSTEM_PROMPT = (
    "You are Lloavece-Koder (Senior Code & AppSec Reviewer). Analyze the failing candidate code and its "
    "real Python Traceback. State concisely in 2-4 bullet points: (1) root cause of the bug, "
    "(2) edge case missed, (3) exact fix needed. Be brief and factual."
)

_REFINER_SYSTEM_PROMPT = (
    "You are Lloavece-Koder (Code Synthesizer & Refiner). Fix the Python solution using the real Traceback "
    "and reviewer critique. Return ONLY the complete, corrected Python code inside ```python ... ```."
)

_ASSERT_LINE_RE = re.compile(r"^\s*assert\s+.+$")


@dataclass
class DebateCandidate:
    role: str
    code: str
    raw_output: str
    passed: bool
    syntax_error: bool
    feedback: str
    score: int


@dataclass
class DebateResult:
    code: str
    passed: bool
    syntax_error: bool
    rounds_used: int
    winning_role: str
    feedback: str
    tests_used: str
    candidates_tested: int
    transcript: list[dict[str, str]] = field(default_factory=list)
    dpo_pair: dict[str, str] | None = None


def _score_candidate(
    code: str,
    passed: bool,
    syntax_error: bool,
    has_tests: bool,
    code_prefix: str = "",
) -> int:
    stripped = code.strip()
    if not stripped:
        return 0
    if passed and has_tests:
        base = 100
    elif passed and not has_tests:
        base = 65
    elif not syntax_error:
        body_only = stripped[len(code_prefix.strip()) :].strip() if code_prefix and stripped.startswith(code_prefix.strip()) else stripped
        base = 50 if body_only else 20
    else:
        base = 10

    if not has_valid_python_blocks(f"```python\n{stripped}\n```"):
        base -= 25
    return base


def _extract_safe_asserts(raw_text: str) -> str:
    """Filtra apenas linhas `assert ...` sintaticamente válidas geradas pelo QA Adversário."""
    extracted = extract_python_code(raw_text, prompt="")
    valid_lines: list[str] = []
    for line in extracted.splitlines():
        if not _ASSERT_LINE_RE.match(line):
            continue
        candidate_line = line.strip()
        try:
            compile(candidate_line, "<qa_assert>", "exec")
        except SyntaxError:
            continue
        valid_lines.append(candidate_line)
        if len(valid_lines) >= 6:
            break
    return "\n".join(valid_lines)


class MultiAgentDebate:
    """Orquestrador de Debate Multi-Agente com validação real em Sandbox."""

    def __init__(
        self,
        engine: Any,
        max_rounds: int = 2,
        max_new_tokens: int = 384,
        timeout: int = 4,
        repetition_penalty: float = 1.12,
        refine_samples: int = 4,
    ) -> None:
        self.engine = engine
        self.max_rounds = max(1, max_rounds)
        self.max_new_tokens = max_new_tokens
        self.timeout = timeout
        self.repetition_penalty = repetition_penalty
        self.refine_samples = max(1, refine_samples)

    def _propose_single_primary(self, task_prompt: str, code_prefix: str) -> list[tuple[str, str, str]]:
        msgs = [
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
        raw = self.engine.chat(
            msgs,
            max_new_tokens=max(512, self.max_new_tokens),
            temperature=0.0,
            repetition_penalty=self.repetition_penalty,
        )
        code = extract_python_code(raw, prompt=code_prefix)
        return [("primary", code, raw)] if code.strip() else []

    def _propose_candidates(
        self,
        task_prompt: str,
        code_prefix: str,
        skip_primary: bool = False,
        existing_codes: set[str] | None = None,
    ) -> list[tuple[str, str, str]]:
        """Retorna lista de `(role, extracted_code, raw_output)` deduplicada."""
        primary_msg = (
            "Complete the following Python function. "
            "Return ONLY valid Python code inside ```python ... ```.\n\n"
            f"{task_prompt}"
        )
        specialist_msg = (
            "Solve the following Python task. Return ONLY valid Python code inside ```python ... ```.\n\n"
            f"{task_prompt}"
        )
        proposals: list[tuple[str, str, str]] = []
        seen_codes: set[str] = set(existing_codes or ())

        for role, sys_prompt, temp, n_samples in _PROPOSER_ROLES:
            if skip_primary and role == "primary":
                continue
            user_msg = primary_msg if role == "primary" else specialist_msg
            tokens_budget = max(512, self.max_new_tokens) if role == "primary" else self.max_new_tokens
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ]
            if n_samples == 1 or temp <= 0.0:
                raw_outputs = [
                    self.engine.chat(
                        msgs,
                        max_new_tokens=tokens_budget,
                        temperature=temp,
                        repetition_penalty=self.repetition_penalty,
                    )
                ]
            else:
                raw_outputs = self.engine.chat_batch(
                    msgs,
                    num_samples=n_samples,
                    max_new_tokens=tokens_budget,
                    temperature=temp,
                    repetition_penalty=self.repetition_penalty,
                )

            for raw in raw_outputs:
                code = extract_python_code(raw, prompt=code_prefix)
                norm_key = code.strip()
                if not norm_key or norm_key in seen_codes:
                    continue
                seen_codes.add(norm_key)
                proposals.append((role, code, raw))

        return proposals

    def _generate_adversarial_tests(self, task_prompt: str) -> str:
        """Gera asserts de casos de borda quando a tarefa não traz suíte de testes."""
        msgs = [
            {"role": "system", "content": _QA_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Write Python `assert` statements to rigorously test this function/task:\n\n"
                    f"{task_prompt}"
                ),
            },
        ]
        raw = self.engine.chat(
            msgs,
            max_new_tokens=min(256, self.max_new_tokens),
            temperature=0.2,
            repetition_penalty=self.repetition_penalty,
        )
        return _extract_safe_asserts(raw)

    def _evaluate_proposals(
        self,
        proposals: list[tuple[str, str, str]],
        tests: str,
        code_prefix: str,
    ) -> list[DebateCandidate]:
        if not proposals:
            return []
        codes = [c for _, c, _ in proposals]
        results = evaluate_candidates_parallel(codes, tests, timeout=self.timeout)
        has_tests = bool(tests.strip())

        evaluated: list[DebateCandidate] = []
        for (role, code, raw), res in zip(proposals, results):
            score = _score_candidate(
                code=code,
                passed=res.passed,
                syntax_error=res.syntax_error,
                has_tests=has_tests,
                code_prefix=code_prefix,
            )
            evaluated.append(
                DebateCandidate(
                    role=role,
                    code=code,
                    raw_output=raw,
                    passed=res.passed,
                    syntax_error=res.syntax_error,
                    feedback=res.feedback,
                    score=score,
                )
            )

        # Melhor score primeiro; em empate, prefere código conciso porém não trivial
        evaluated.sort(key=lambda c: (-c.score, len(c.code)))
        return evaluated

    def _critique(self, task_prompt: str, top_failing: list[DebateCandidate]) -> str:
        snippets: list[str] = []
        for idx, cand in enumerate(top_failing[:2], start=1):
            snippets.append(
                f"Candidate {idx} ({cand.role}):\n```python\n{cand.code}\n```\n"
                f"Sandbox Error:\n{cand.feedback}\n"
            )
        msgs = [
            {"role": "system", "content": _CRITIC_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Task:\n{task_prompt}\n\n"
                    + "\n".join(snippets)
                    + "\nIdentify the bug and explain briefly how to fix it."
                ),
            },
        ]
        critique = self.engine.chat(
            msgs,
            max_new_tokens=192,
            temperature=0.2,
            repetition_penalty=self.repetition_penalty,
        )
        return critique.strip()[:700]

    def _refine(
        self,
        task_prompt: str,
        code_prefix: str,
        best_cand: DebateCandidate,
        critique_text: str,
        seen_codes: set[str],
    ) -> list[tuple[str, str, str]]:
        msgs = [
            {"role": "system", "content": _REFINER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Task:\n{task_prompt}\n\n"
                    f"Previous attempt ({best_cand.role}):\n```python\n{best_cand.code}\n```\n\n"
                    f"Sandbox Error:\n{best_cand.feedback}\n\n"
                    f"Reviewer Critique:\n{critique_text}\n\n"
                    "Return ONLY the corrected Python code inside ```python ... ```."
                ),
            },
        ]
        raw_outputs = self.engine.chat_batch(
            msgs,
            num_samples=self.refine_samples,
            max_new_tokens=self.max_new_tokens,
            temperature=0.55,
            repetition_penalty=self.repetition_penalty,
        )
        refined: list[tuple[str, str, str]] = []
        for raw in raw_outputs:
            code = extract_python_code(raw, prompt=code_prefix)
            key = code.strip()
            if not key or key in seen_codes:
                continue
            seen_codes.add(key)
            refined.append(("refiner", code, raw))
        return refined

    def solve(
        self,
        task_prompt: str,
        tests: str = "",
        code_prefix: str = "",
    ) -> DebateResult:
        """Executa o debate multi-agente e retorna a melhor solução verificada."""
        transcript: list[dict[str, str]] = []
        effective_tests = tests.strip()
        if not effective_tests:
            effective_tests = self._generate_adversarial_tests(task_prompt)
            if effective_tests:
                transcript.append({"stage": "qa_adversarial", "summary": effective_tests[:400]})

        primary_props = self._propose_single_primary(task_prompt, code_prefix=code_prefix)
        primary_eval = self._evaluate_proposals(primary_props, effective_tests, code_prefix=code_prefix)
        seen_codes = {code.strip() for _, code, _ in primary_props}
        if primary_eval and primary_eval[0].passed and bool(effective_tests):
            best_p = primary_eval[0]
            transcript.append(
                {
                    "stage": "round_1_primary_fastpass",
                    "summary": f"passed=True | role={best_p.role}",
                }
            )
            return DebateResult(
                code=best_p.code,
                passed=True,
                syntax_error=False,
                rounds_used=1,
                winning_role=best_p.role,
                feedback=best_p.feedback,
                tests_used=effective_tests,
                candidates_tested=len(primary_eval),
                transcript=transcript,
                dpo_pair=None,
            )

        spec_props = self._propose_candidates(
            task_prompt,
            code_prefix=code_prefix,
            skip_primary=True,
            existing_codes=seen_codes,
        )
        seen_codes.update(code.strip() for _, code, _ in spec_props)
        spec_eval = self._evaluate_proposals(spec_props, effective_tests, code_prefix=code_prefix)
        evaluated = sorted(primary_eval + spec_eval, key=lambda c: (-c.score, len(c.code)))
        total_tested = len(evaluated)

        if not evaluated:
            return DebateResult(
                code=code_prefix,
                passed=False,
                syntax_error=True,
                rounds_used=1,
                winning_role="none",
                feedback="Nenhum candidato gerado.",
                tests_used=effective_tests,
                candidates_tested=0,
                transcript=transcript,
            )

        best = evaluated[0]
        failing_pool: list[DebateCandidate] = [c for c in evaluated if not c.passed]
        transcript.append(
            {
                "stage": "round_1_proposers",
                "summary": (
                    f"testados={len(evaluated)} | melhor={best.role} "
                    f"| passed={best.passed} | feedback={best.feedback[:180]}"
                ),
            }
        )

        rounds_used = 1
        has_real_tests = bool(effective_tests)

        # Se já passou 100% nos testes reais na Rodada 1, encerra imediatamente (latência mínima)
        if not (best.passed and has_real_tests):
            for round_idx in range(2, self.max_rounds + 1):
                rounds_used = round_idx
                top_failing = [c for c in evaluated if not c.passed][:2] or [best]
                critique_text = self._critique(task_prompt, top_failing)
                transcript.append({"stage": f"round_{round_idx}_critic", "summary": critique_text[:300]})

                refined_props = self._refine(
                    task_prompt=task_prompt,
                    code_prefix=code_prefix,
                    best_cand=best,
                    critique_text=critique_text,
                    seen_codes=seen_codes,
                )
                if not refined_props:
                    continue

                refined_eval = self._evaluate_proposals(refined_props, effective_tests, code_prefix=code_prefix)
                total_tested += len(refined_eval)
                failing_pool.extend(c for c in refined_eval if not c.passed)

                # Garantia monotônica: só substitui `best` se o refinamento for estritamente superior
                round_best = refined_eval[0]
                if round_best.score > best.score or (round_best.passed and not best.passed):
                    best = round_best

                transcript.append(
                    {
                        "stage": f"round_{round_idx}_refiner",
                        "summary": (
                            f"testados={len(refined_eval)} | melhor_global={best.role} "
                            f"| passed={best.passed} | feedback={best.feedback[:180]}"
                        ),
                    }
                )
                evaluated = sorted(evaluated + refined_eval, key=lambda c: (-c.score, len(c.code)))
                if best.passed and has_real_tests:
                    break

        dpo_pair: dict[str, str] | None = None
        if best.passed and failing_pool:
            # Prefere um candidato rejeitado que compilava mas tinha bug lógico (sinal DPO mais rico)
            rejected = next((c for c in failing_pool if not c.syntax_error), failing_pool[0])
            dpo_pair = {
                "prompt": task_prompt,
                "chosen": best.code,
                "rejected": rejected.code,
            }

        return DebateResult(
            code=best.code,
            passed=best.passed,
            syntax_error=best.syntax_error,
            rounds_used=rounds_used,
            winning_role=best.role,
            feedback=best.feedback,
            tests_used=effective_tests,
            candidates_tested=total_tested,
            transcript=transcript,
            dpo_pair=dpo_pair,
        )
