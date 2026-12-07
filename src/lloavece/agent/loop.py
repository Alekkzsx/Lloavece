"""Loop agêntico da Lloavece para resolver tarefas de programação."""

from __future__ import annotations

from pathlib import Path

from lloavece.agent.tools import ToolExecutor, parse_tool_calls
from lloavece.runtime.engine import LloaveceEngine


DEFAULT_SYSTEM_PROMPT = (
    "Você é a Lloavece-Koder, uma IA especialista em programação.\n"
    "Antes de agir, raciocine dentro de <|thought|>...<|/thought|>.\n"
    "Use <|tool_call|>{\"name\": \"read_file|edit_file|write_file|grep_search|list_files|run_command\", \"arguments\": {...}}<|/tool_call|>.\n"
    "Prefira grep_search + read_file + edit_file e valide com run_command."
)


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
                results.append(f"[{call.name}] {res}")

            messages.append({"role": "tool", "content": "\n\n".join(results)})

        return messages[-1]["content"]
