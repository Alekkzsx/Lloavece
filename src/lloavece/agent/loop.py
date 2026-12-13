"""Loop agêntico da Lloavece para resolver tarefas de programação."""

from __future__ import annotations

from pathlib import Path

from lloavece.agent.tools import ToolExecutor, parse_tool_calls
from lloavece.prompts import AGENT_SYSTEM_PROMPT
from lloavece.runtime.engine import LloaveceEngine


DEFAULT_SYSTEM_PROMPT = AGENT_SYSTEM_PROMPT


class CodingAgent:
    """Orquestra raciocínio, chamadas de ferramentas e resposta final da Lloavece."""

    def __init__(
        self,
        engine: LloaveceEngine,
        workspace: str | Path = ".",
        auto_approve: bool = False,
        max_turns: int = 8,
    ) -> None:
        self.engine = engine
        self.executor = ToolExecutor(workspace=workspace, auto_approve=auto_approve)
        self.max_turns = max_turns

    def run(self, user_goal: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_goal},
        ]

        for _ in range(self.max_turns):
            reply = self.engine.chat(messages)
            messages.append({"role": "assistant", "content": reply})

            calls = parse_tool_calls(reply)
            if not calls:
                return reply

            results: list[str] = []
            for call in calls:
                res = self.executor.execute(call)
                entry = f"[{call.name}] {res}"
                if call.name == "run_command" and (
                    "Traceback" in res
                    or "FAILED" in res
                    or ("exit_code=" in res and "exit_code=0" not in res)
                ):
                    entry += (
                        "\n[Agent Check] Execution failed. Diagnose the root cause inside "
                        "<|thought|>...<|/thought|>, fix with `edit_file`, and re-run tests."
                    )
                results.append(entry)

            messages.append({"role": "tool", "content": "\n\n".join(results)})

        return messages[-1]["content"]

    def solve_with_debate(self, goal: str, tests: str = "", max_rounds: int = 2) -> str:
        """Aciona o Multi-Agent Debate ancorado em Sandbox para problemas algorítmicos."""
        from lloavece.agent.debate import MultiAgentDebate

        debate = MultiAgentDebate(self.engine, max_rounds=max_rounds, refine_samples=2)
        res = debate.solve(task_prompt=goal, tests=tests)
        return res.code
