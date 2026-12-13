"""Gerador de SFT limpo em PT-BR (Python compilável + instruções variadas em Português)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import random
import re
from typing import Any

from lloavece.eval_code import extract_python_code
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.self_improve.sandbox import has_valid_python_blocks


_PTBR_TEMPLATES: list[tuple[str, str]] = [
    (
        "Escreva uma função Python `{sig}` para resolver o problema abaixo.\n\n**Descrição:** {desc}",
        "Aqui está a implementação em Python para `{name}`, tratando os requisitos principais de forma direta:\n\n```python\n{code}\n```",
    ),
    (
        "Implemente `{name}` em Python seguindo exatamente esta especificação:\n{desc}",
        "<|thought|>Vou implementar `{name}` em Python limpo atendendo aos requisitos e casos de borda.<|/thought|>\n```python\n{code}\n```",
    ),
    (
        "Crie a função `{sig}` em Python. {desc}",
        "```python\n{code}\n```",
    ),
    (
        "Como escrever a função `{name}` em Python?\nRequisito: {desc}",
        "Você pode implementar `{name}` da seguinte forma clara e idiomática:\n\n```python\n{code}\n```",
    ),
    (
        "Explique brevemente em português e escreva a função Python `{sig}`.\nObjetivo: {desc}",
        "A função `{name}` resolve o problema processando a entrada e retornando o resultado esperado:\n\n```python\n{code}\n```",
    ),
]


def _extract_func_meta(code: str) -> tuple[str, str] | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            args = [a.arg for a in node.args.args]
            return node.name, f"{node.name}({', '.join(args)})"
    return None


def _clean_description(user_content: str) -> str:
    # Remove prefixos repetitivos de instrução em inglês mantendo a descrição técnica
    cleaned = re.sub(
        r"^(Solve the following Python programming task\.|Complete the following Python function\.)[^\n]*\n+",
        "",
        user_content.strip(),
    ).strip()
    return cleaned[:1200]


def build_ptbr_from_verified_english(
    source_jsonl_paths: list[Path],
    max_examples: int = 1_500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Converte soluções Python verificadas (RFT / OpenCodeInstruct) para pedidos naturais em PT-BR."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    seen_codes: set[str] = set()

    for path in source_jsonl_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", errors="ignore", newline="\n") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msgs = obj.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 3:
                    continue
                user_msg = ""
                ans_msg = ""
                for m in msgs:
                    if m.get("role") == "user" and not user_msg:
                        user_msg = str(m.get("content") or "")
                    elif m.get("role") == "assistant":
                        ans_msg = str(m.get("content") or "")

                code = extract_python_code(ans_msg).strip()
                if not code or not has_valid_python_blocks(f"```python\n{code}\n```"):
                    continue
                meta = _extract_func_meta(code)
                if meta is None:
                    continue
                name, sig = meta
                code_key = code.strip()
                if code_key in seen_codes:
                    continue
                seen_codes.add(code_key)

                desc = _clean_description(user_msg)
                if not desc:
                    continue
                u_tpl, a_tpl = rng.choice(_PTBR_TEMPLATES)
                items.append(
                    {
                        "messages": [
                            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                            {"role": "user", "content": u_tpl.format(name=name, sig=sig, desc=desc)},
                            {"role": "assistant", "content": a_tpl.format(name=name, sig=sig, code=code)},
                        ]
                    }
                )
                if len(items) >= max_examples:
                    return items
    return items


# Exemplos âncora em PT-BR puro (algoritmos fundamentais + explicações claras em português)
CORE_PTBR_ANCHORS: list[dict[str, Any]] = [
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Escreva uma função Python `soma_pares(nums)` que retorna a soma dos números pares de uma lista."},
            {
                "role": "assistant",
                "content": (
                    "<|thought|>Vou percorrer a lista verificando quais números são divisíveis por 2 (`num % 2 == 0`) e somá-los.<|/thought|>\n"
                    "```python\ndef soma_pares(nums: list[int]) -> int:\n    return sum(num for num in nums if num % 2 == 0)\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Crie uma função em Python que verifica se uma palavra ou frase é palíndromo ignorando espaços e maiúsculas."},
            {
                "role": "assistant",
                "content": (
                    "<|thought|>Preciso normalizar a string removendo espaços/pontuação, converter para minúsculas e comparar com a versão invertida.<|/thought|>\n"
                    "```python\nimport re\n\ndef eh_palindromo(texto: str) -> bool:\n    limpo = re.sub(r'[^a-zA-Z0-9]', '', texto).lower()\n    return limpo == limpo[::-1]\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Como implementar busca binária em Python de forma iterativa?"},
            {
                "role": "assistant",
                "content": (
                    "<|thought|>Vou manter dois ponteiros `inicio` e `fim` reduzindo o intervalo pela metade a cada passo em O(log n).<|/thought|>\n"
                    "```python\ndef busca_binaria(lista: list[int], alvo: int) -> int:\n    inicio, fim = 0, len(lista) - 1\n    while inicio <= fim:\n        meio = (inicio + fim) // 2\n        if lista[meio] == alvo:\n            return meio\n        if lista[meio] < alvo:\n            inicio = meio + 1\n        else:\n            fim = meio - 1\n    return -1\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Explique como evitar Path Traversal em Python usando `pathlib` e escreva uma função de validação."},
            {
                "role": "assistant",
                "content": (
                    "Para evitar *Path Traversal*, resolva os dois caminhos com `.resolve()` e valide se o destino continua dentro do diretório base:\n\n"
                    "```python\nfrom pathlib import Path\n\ndef caminho_seguro(base: str, caminho_usuario: str) -> bool:\n    raiz = Path(base).resolve()\n    alvo = (raiz / caminho_usuario).resolve()\n    return alvo == raiz or raiz in alvo.parents\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Explique brevemente em português e escreva a função Python `def sum_even(nums):` que retorna a soma dos números pares."},
            {
                "role": "assistant",
                "content": (
                    "Para somar apenas os números pares de uma lista em Python, filtramos os valores divisíveis por 2 (`num % 2 == 0`) e aplicamos `sum()`:\n\n"
                    "```python\ndef sum_even(nums: list[int]) -> int:\n    return sum(num for num in nums if num % 2 == 0)\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Escreva um decorador de retry em Python com backoff e explique como ele funciona em português."},
            {
                "role": "assistant",
                "content": (
                    "Um decorador de *retry* reexecuta a função quando ocorre uma exceção temporária, aumentando o tempo de espera a cada tentativa:\n\n"
                    "```python\nimport functools\nimport time\n\ndef retry(tentativas: int = 3, atraso: float = 0.5):\n    def decorator(fn):\n        @functools.wraps(fn)\n        def wrapper(*args, **kwargs):\n            ultima_exc = None\n            for i in range(tentativas):\n                try:\n                    return fn(*args, **kwargs)\n                except Exception as exc:\n                    ultima_exc = exc\n                    if i + 1 < tentativas:\n                        time.sleep(atraso * (2 ** i))\n            raise ultima_exc\n        return wrapper\n    return decorator\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Por que usar índices compostos no SQL/PostgreSQL em filtros com `WHERE status = ... ORDER BY created_at DESC`?"},
            {
                "role": "assistant",
                "content": (
                    "Um índice composto na ordem `(status, created_at DESC)` permite ao banco filtrar pela igualdade exata de `status` e já ler os registros ordenados por `created_at` sem precisar ordenar tudo na memória (*Sort*). "
                    "A coluna de igualdade vem sempre antes da coluna de ordenação/intervalo para aproveitar a estrutura B-Tree."
                ),
            },
        ]
    },
]
