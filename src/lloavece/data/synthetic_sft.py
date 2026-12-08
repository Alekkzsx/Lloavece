"""Gerador de trajetórias nativas de ferramentas (PT-BR + EN) e Rejection Sampling com Professor."""

from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path
from typing import Any

import requests

from lloavece.agent.loop import DEFAULT_SYSTEM_PROMPT
from lloavece.eval_code import extract_python_code, run_code_sandbox
from lloavece.prompts import CHAT_SYSTEM_PROMPT


def _tool_block(name: str, arguments: dict[str, Any]) -> str:
    payload = {"name": name, "arguments": arguments}
    return f"<|tool_call|>{json.dumps(payload, ensure_ascii=False)}<|/tool_call|>"


def _extract_python_functions(path: Path, root: Path) -> list[dict[str, Any]]:
    try:
        source = path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(source)
    except (OSError, SyntaxError):
        return []

    lines = source.splitlines()
    rel = str(path.relative_to(root))
    funcs: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            start = node.lineno
            end = getattr(node, "end_lineno", start) or start
            if end - start < 2 or end - start > 50:
                continue
            snippet_lines = lines[start - 1 : end]
            numbered = "\n".join(f"{start + i}: {ln}" for i, ln in enumerate(snippet_lines))
            args = [a.arg for a in node.args.args]
            doc = ast.get_docstring(node) or ""
            funcs.append(
                {
                    "name": node.name,
                    "path": rel,
                    "start_line": start,
                    "end_line": end,
                    "args": args,
                    "docstring": doc,
                    "numbered": numbered,
                    "raw": "\n".join(snippet_lines),
                    "def_line": lines[start - 1].strip(),
                }
            )
    return funcs


def _build_inspect_trajectory(fn: dict[str, Any], lang: str) -> dict[str, Any]:
    args_str = ", ".join(fn["args"]) if fn["args"] else "nenhum" if lang == "pt" else "none"
    summary = fn["docstring"].splitlines()[0] if fn["docstring"] else (
        f"Implementa a função `{fn['name']}` recebendo ({args_str})."
        if lang == "pt"
        else f"Implements `{fn['name']}` taking ({args_str})."
    )

    if lang == "pt":
        user_msg = f"Onde está definida a função `{fn['name']}` neste projeto e o que ela faz?"
        thought_1 = f"Vou usar grep_search para localizar a definição da função `{fn['name']}` no repositório."
        thought_2 = f"Encontrei `{fn['name']}` em `{fn['path']}` na linha {fn['start_line']}. Vou ler exatamente o bloco da função com read_file."
        thought_3 = "Agora tenho o código completo da função para responder de forma objetiva."
        final_msg = (
            f"A função `{fn['name']}` está definida em `{fn['path']}` "
            f"(linhas {fn['start_line']}-{fn['end_line']}).\n\n"
            f"- **Parâmetros**: `{args_str}`\n"
            f"- **Resumo**: {summary}"
        )
    else:
        user_msg = f"Where is `{fn['name']}` defined in this codebase and what does it do?"
        thought_1 = f"I will use grep_search to find where `{fn['name']}` is defined."
        thought_2 = f"Found `{fn['name']}` in `{fn['path']}` at line {fn['start_line']}. I will read its exact line range."
        thought_3 = "I have the full implementation and can answer concisely."
        final_msg = (
            f"`{fn['name']}` is defined in `{fn['path']}` "
            f"(lines {fn['start_line']}-{fn['end_line']}).\n\n"
            f"- **Parameters**: `{args_str}`\n"
            f"- **Summary**: {summary}"
        )

    grep_out = f"[grep_search] {fn['path']}:{fn['start_line']}: {fn['def_line']}"
    read_out = f"[read_file] {fn['numbered']}"

    return {
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {
                "role": "assistant",
                "content": f"<|thought|>{thought_1}<|/thought|>\n"
                + _tool_block("grep_search", {"query": f"def {fn['name']}"}),
            },
            {"role": "tool", "content": grep_out},
            {
                "role": "assistant",
                "content": f"<|thought|>{thought_2}<|/thought|>\n"
                + _tool_block(
                    "read_file",
                    {
                        "path": fn["path"],
                        "start_line": fn["start_line"],
                        "end_line": fn["end_line"],
                    },
                ),
            },
            {"role": "tool", "content": read_out},
            {
                "role": "assistant",
                "content": f"<|thought|>{thought_3}<|/thought|>\n{final_msg}",
            },
        ]
    }


def _build_edit_trajectory(fn: dict[str, Any], lang: str) -> dict[str, Any]:
    """Cria trajetória cirúrgica de documentação/edição + verificação de sintaxe."""
    def_line = fn["raw"].splitlines()[0]
    body_lines = fn["raw"].splitlines()[1:]
    indent = "    "
    for ln in body_lines:
        if ln.strip():
            indent = ln[: len(ln) - len(ln.lstrip())]
            break

    doc_note = f"{indent}# Lloavece: função `{fn['name']}` verificada"
    target = def_line
    replacement = f"{def_line}\n{doc_note}"

    if lang == "pt":
        user_msg = f"Adicione um comentário breve no início da função `{fn['name']}` em `{fn['path']}` e valide a sintaxe do arquivo."
        t1 = f"Vou ler as linhas da função `{fn['name']}` em `{fn['path']}` antes de editar."
        t2 = "Agora aplico uma edição cirúrgica com edit_file preservando a indentação."
        t3 = "Vou rodar `python3 -m py_compile` para garantir que a sintaxe continua válida."
        final = f"Comentário adicionado em `{fn['name']}` no arquivo `{fn['path']}` e sintaxe validada com `py_compile` (exit_code=0)."
    else:
        user_msg = f"Add a brief comment at the top of `{fn['name']}` in `{fn['path']}` and check Python syntax."
        t1 = f"I will read `{fn['name']}` in `{fn['path']}` before making a surgical edit."
        t2 = "Now I will apply edit_file while preserving indentation."
        t3 = "I will run `python3 -m py_compile` to verify valid syntax."
        final = f"Added the comment to `{fn['name']}` in `{fn['path']}` and verified syntax with `py_compile` (exit_code=0)."

    return {
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {
                "role": "assistant",
                "content": f"<|thought|>{t1}<|/thought|>\n"
                + _tool_block(
                    "read_file",
                    {
                        "path": fn["path"],
                        "start_line": fn["start_line"],
                        "end_line": fn["end_line"],
                    },
                ),
            },
            {"role": "tool", "content": f"[read_file] {fn['numbered']}"},
            {
                "role": "assistant",
                "content": f"<|thought|>{t2}<|/thought|>\n"
                + _tool_block(
                    "edit_file",
                    {
                        "path": fn["path"],
                        "target": target,
                        "replacement": replacement,
                    },
                ),
            },
            {"role": "tool", "content": f"[edit_file] Arquivo editado com sucesso: {fn['path']}"},
            {
                "role": "assistant",
                "content": f"<|thought|>{t3}<|/thought|>\n"
                + _tool_block("run_command", {"command": f"python3 -m py_compile {fn['path']}"}),
            },
            {"role": "tool", "content": "[run_command] exit_code=0"},
            {"role": "assistant", "content": final},
        ]
    }


def generate_local_tool_trajectories(
    code_root: str | Path,
    out_jsonl: str | Path,
    max_examples: int = 2000,
    seed: int = 42,
) -> int:
    """Sintetiza trajetórias bilíngues (PT-BR + EN) usando funções reais de projetos Python."""
    root = Path(code_root)
    rng = random.Random(seed)
    py_files = [
        p
        for p in sorted(root.rglob("*.py"))
        if ".git" not in p.parts and ".venv" not in p.parts and "__pycache__" not in p.parts
    ]
    rng.shuffle(py_files)

    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with out.open("a", encoding="utf-8") as f:
        for py_path in py_files:
            funcs = _extract_python_functions(py_path, root)
            rng.shuffle(funcs)
            for fn in funcs:
                lang = "pt" if written % 2 == 0 else "en"
                traj = (
                    _build_inspect_trajectory(fn, lang=lang)
                    if (written // 2) % 2 == 0
                    else _build_edit_trajectory(fn, lang=lang)
                )
                f.write(json.dumps(traj, ensure_ascii=False) + "\n")
                written += 1
                if written >= max_examples:
                    return written
    return written


_TEST_BLOCK_RE = re.compile(r"```tests\s*(.*?)```", re.DOTALL)


def generate_verified_sft_with_teacher(
    prompts: list[str],
    out_jsonl: str | Path,
    api_base: str,
    api_key: str,
    model: str,
    timeout: int = 60,
) -> dict[str, int]:
    """Gera exemplos de SFT com modelo professor via API OpenAI-compatível + Rejection Sampling real.

    Só salva no JSONL os exemplos cuja solução Python executa e passa nos testes no sandbox.
    """
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    accepted = 0
    rejected = 0

    system = (
        "You are an elite software engineer. Solve the coding task using:\n"
        "1) Concise reasoning inside <|thought|>...<|/thought|>\n"
        "2) Clean Python solution inside ```python ... ```\n"
        "3) Unit tests with assertions inside ```tests ... ```"
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    url = api_base.rstrip("/") + "/chat/completions"

    with out.open("a", encoding="utf-8") as f:
        for prompt in prompts:
            resp = requests.post(
                url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.4,
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]

            code = extract_python_code(content)
            test_match = _TEST_BLOCK_RE.search(content)
            tests = test_match.group(1).strip() if test_match else ""
            if not code.strip() or not tests:
                rejected += 1
                continue

            ok, _ = run_code_sandbox(code, tests, timeout=5)
            if not ok:
                rejected += 1
                continue

            clean_answer = _TEST_BLOCK_RE.sub("", content).strip()
            sample = {
                "messages": [
                    {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": clean_answer},
                ]
            }
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            accepted += 1

    return {"accepted": accepted, "rejected": rejected}
