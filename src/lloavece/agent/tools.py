"""Ferramentas locais do agente Lloavece-Koder confinadas ao workspace."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TOOL_CALL_RE = re.compile(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", re.DOTALL)


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Extrai chamadas `<|tool_call|>...</|tool_call|>` da resposta do modelo."""
    calls: list[ToolCall] = []
    for raw in TOOL_CALL_RE.findall(text):
        try:
            payload = json.loads(raw.strip())
            name = str(payload.get("name", "")).strip()
            args = payload.get("arguments", {})
            if name and isinstance(args, dict):
                calls.append(ToolCall(name=name, arguments=args))
        except json.JSONDecodeError:
            continue
    return calls


class ToolExecutor:
    """Executa ferramentas cirúrgicas de programação com limite estrito ao workspace."""

    def __init__(self, workspace: str | Path, auto_approve: bool = False) -> None:
        self.workspace = Path(workspace).resolve()
        self.auto_approve = auto_approve

    def _safe_path(self, rel_path: str) -> Path:
        target = (self.workspace / rel_path).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ValueError(f"Acesso negado fora do workspace: {rel_path}")
        return target

    def _confirm(self, prompt: str) -> bool:
        if self.auto_approve:
            return True
        ans = input(prompt).strip().lower()
        return ans in {"s", "sim", "y", "yes"}

    def execute(self, call: ToolCall) -> str:
        if call.name == "read_file":
            path = self._safe_path(str(call.arguments.get("path", "")))
            if not path.is_file():
                return f"Erro: arquivo não encontrado: {path}"
            text = path.read_text(encoding="utf-8", errors="replace")
            start_line = call.arguments.get("start_line")
            end_line = call.arguments.get("end_line")
            if start_line is not None or end_line is not None:
                lines = text.splitlines()
                s = max(1, int(start_line or 1))
                e = min(len(lines), int(end_line or len(lines)))
                numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1)]
                return "\n".join(numbered)[:16000]
            return text[:16000]

        if call.name == "write_file":
            path = self._safe_path(str(call.arguments.get("path", "")))
            content = str(call.arguments.get("content", ""))
            if not self._confirm(f"[Lloavece] Permitir escrever em {path}? [s/N]: "):
                return "Operação cancelada pelo usuário."
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return f"Arquivo salvo com sucesso: {path}"

        if call.name == "edit_file":
            path = self._safe_path(str(call.arguments.get("path", "")))
            if not path.is_file():
                return f"Erro: arquivo não encontrado: {path}"
            target = str(call.arguments.get("target", ""))
            replacement = str(call.arguments.get("replacement", ""))
            if not target:
                return "Erro: 'target' não pode ser vazio."
            original = path.read_text(encoding="utf-8", errors="replace")
            count = original.count(target)
            if count == 0:
                return "Erro: trecho 'target' não encontrado no arquivo."
            if count > 1:
                return f"Erro: 'target' aparece {count} vezes; forneça mais contexto para ser único."
            if not self._confirm(f"[Lloavece] Permitir editar {path}? [s/N]: "):
                return "Edição cancelada pelo usuário."
            path.write_text(original.replace(target, replacement, 1), encoding="utf-8")
            return f"Arquivo editado com sucesso: {path}"

        if call.name == "grep_search":
            query = str(call.arguments.get("query", "")).strip()
            if not query:
                return "Erro: 'query' vazia."
            rel = str(call.arguments.get("path", "."))
            root = self._safe_path(rel)
            if not root.exists():
                return f"Erro: caminho não encontrado: {root}"
            pattern = re.compile(query, re.IGNORECASE)
            matches: list[str] = []
            files = [root] if root.is_file() else sorted(root.rglob("*"))
            for p in files:
                if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts or ".venv" in p.parts:
                    continue
                try:
                    for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                        if pattern.search(line):
                            matches.append(f"{p.relative_to(self.workspace)}:{lineno}: {line.strip()[:160]}")
                            if len(matches) >= 50:
                                return "\n".join(matches)
                except OSError:
                    continue
            return "\n".join(matches) or "(nenhuma ocorrência encontrada)"

        if call.name == "list_files":
            rel = str(call.arguments.get("path", "."))
            root = self._safe_path(rel)
            if not root.exists():
                return f"Erro: diretório não encontrado: {root}"
            items = [
                str(p.relative_to(self.workspace))
                for p in sorted(root.rglob("*"))
                if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts and ".venv" not in p.parts
            ]
            return "\n".join(items[:200]) or "(vazio)"

        if call.name == "run_command":
            cmd = str(call.arguments.get("command", "")).strip()
            if not cmd:
                return "Erro: comando vazio."
            if not self._confirm(f"[Lloavece] Executar comando `{cmd}`? [s/N]: "):
                return "Comando cancelado pelo usuário."
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=self.workspace,
                capture_output=True,
                text=True,
                timeout=30,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            return f"exit_code={proc.returncode}\n{out[:8000]}".strip()

        return f"Erro: ferramenta desconhecida '{call.name}'."
