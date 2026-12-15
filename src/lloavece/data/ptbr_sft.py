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


# Âncoras SFT Poliglotas (Rust, TypeScript, Go, C++, Java, SQL, DevOps/IaC, System Design, Segurança)
# e Multilíngues (PT-BR, EN, ES, FR, DE, IT, ZH, JA, RU, AR, KO) para o Micro-Refresh SFT dos marcos.
POLYGLOT_MULTILINGUAL_ANCHORS: list[dict[str, Any]] = [
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Implemente em Rust uma função genérica `dedup_preserve_order` sem alocar cópias desnecessárias e explique brevemente o uso de `HashSet` com referências."},
            {
                "role": "assistant",
                "content": (
                    "<|thought|>Vou manter um `HashSet` de chaves vistas e iterar consumindo o vetor para preservar a ordem em O(n).<|/thought|>\n"
                    "Usando `HashSet` com `Eq + Hash + Clone`, preservamos a ordem original em tempo médio $O(n)$:\n\n"
                    "```rust\nuse std::collections::HashSet;\nuse std::hash::Hash;\n\npub fn dedup_preserve_order<T: Eq + Hash + Clone>(items: Vec<T>) -> Vec<T> {\n    let mut seen = HashSet::with_capacity(items.len());\n    items.into_iter().filter(|item| seen.insert(item.clone())).collect()\n}\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Write a strongly typed TypeScript `withRetry<T>` helper supporting `AbortSignal` and exponential backoff."},
            {
                "role": "assistant",
                "content": (
                    "<|thought|>Need generic Promise factory, exponential delay, and clean AbortSignal cancellation between attempts.<|/thought|>\n"
                    "```typescript\nexport async function withRetry<T>(\n  fn: (attempt: number) => Promise<T>,\n  retries = 3,\n  baseDelayMs = 200,\n  signal?: AbortSignal,\n): Promise<T> {\n  let lastErr: unknown;\n  for (let attempt = 0; attempt <= retries; attempt++) {\n    if (signal?.aborted) throw signal.reason ?? new Error('Aborted');\n    try {\n      return await fn(attempt);\n    } catch (err) {\n      lastErr = err;\n      if (attempt === retries) break;\n      const delay = baseDelayMs * 2 ** attempt;\n      await new Promise<void>((resolve, reject) => {\n        const timer = setTimeout(resolve, delay);\n        signal?.addEventListener('abort', () => {\n          clearTimeout(timer);\n          reject(signal.reason ?? new Error('Aborted'));\n        }, { once: true });\n      });\n    }\n  }\n  throw lastErr;\n}\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Escreva um worker pool concorrente em Go com cancelamento via `context.Context` e `sync.WaitGroup`."},
            {
                "role": "assistant",
                "content": (
                    "<|thought|>Vou criar um canal de jobs, iniciar N goroutines respeitando `ctx.Done()` e fechar o canal de resultados após `wg.Wait()`.<|/thought|>\n"
                    "```go\npackage pool\n\nimport (\n\t\"context\"\n\t\"sync\"\n)\n\nfunc RunPool[T any, R any](ctx context.Context, workers int, jobs <-chan T, fn func(context.Context, T) R) <-chan R {\n\tout := make(chan R)\n\tvar wg sync.WaitGroup\n\tfor i := 0; i < workers; i++ {\n\t\twg.Add(1)\n\t\tgo func() {\n\t\t\tdefer wg.Done()\n\t\t\tfor {\n\t\t\t\tselect {\n\t\t\t\tcase <-ctx.Done():\n\t\t\t\t\treturn\n\t\t\t\tcase job, ok := <-jobs:\n\t\t\t\t\tif !ok {\n\t\t\t\t\t\treturn\n\t\t\t\t\t}\n\t\t\t\t\tres := fn(ctx, job)\n\t\t\t\t\tselect {\n\t\t\t\t\tcase out <- res:\n\t\t\t\t\tcase <-ctx.Done():\n\t\t\t\t\t\treturn\n\t\t\t\t\t}\n\t\t\t\t}\n\t\t\t}\n\t\t}()\n\t}\n\tgo func() {\n\t\twg.Wait()\n\t\tclose(out)\n\t}()\n\treturn out\n}\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Show a modern C++20 RAII file handle wrapper avoiding manual `fclose` leaks."},
            {
                "role": "assistant",
                "content": (
                    "Using `std::unique_ptr` with a custom deleter guarantees deterministic cleanup (RAII) with zero runtime overhead:\n\n"
                    "```cpp\n#include <cstdio>\n#include <memory>\n#include <stdexcept>\n#include <string>\n\nstruct FileCloser {\n    void operator()(std::FILE* fp) const noexcept {\n        if (fp) std::fclose(fp);\n    }\n};\n\nusing UniqueFile = std::unique_ptr<std::FILE, FileCloser>;\n\nUniqueFile open_file(const std::string& path, const char* mode) {\n    UniqueFile f(std::fopen(path.c_str(), mode));\n    if (!f) throw std::runtime_error(\"Failed to open file: \" + path);\n    return f;\n}\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Escreva um Dockerfile multi-stage seguro (usuário non-root) para uma aplicação Go e explique por que reduz a superfície de ataque."},
            {
                "role": "assistant",
                "content": (
                    "O build *multi-stage* compila o binário estático na primeira etapa e copia apenas o executável final para uma imagem mínima sem shell, rodando com usuário não-privilegiado:\n\n"
                    "```dockerfile\nFROM golang:1.23-alpine AS builder\nWORKDIR /src\nCOPY go.mod go.sum ./\nRUN go mod download\nCOPY . .\nRUN CGO_ENABLED=0 GOOS=linux go build -ldflags=\"-s -w\" -o /out/server ./cmd/server\n\nFROM gcr.io/distroless/static-debian12:nonroot\nUSER nonroot:nonroot\nCOPY --from=builder /out/server /server\nEXPOSE 8080\nENTRYPOINT [\"/server\"]\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Como projetar um Rate Limiter distribuído (Token Bucket) com Redis e evitar race conditions?"},
            {
                "role": "assistant",
                "content": (
                    "<|thought|>Para evitar race conditions entre leitura do saldo de tokens, recarga por tempo decorrido e decremento em múltiplas instâncias, a operação precisa ser atômica via script Lua no Redis.<|/thought|>\n"
                    "Execute o cálculo de recarga e consumo dentro de um **script Lua** no Redis (`EVALSHA`), pois o Redis executa scripts Lua atomicamente em single-thread:\n"
                    "1. Armazene `tokens` e `last_refill_ms` em um Hash por chave de cliente (`rl:{user_id}`).\n"
                    "2. No script Lua, calcule `delta = now - last_refill_ms`, reponha `min(capacity, tokens + delta * rate)` e só permita a requisição se `tokens >= 1`.\n"
                    "3. Defina `PEXPIRE` na chave para liberar memória automaticamente de clientes inativos."
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "En español: escribe una consulta SQL con `ROW_NUMBER()` para obtener el último pedido de cada cliente."},
            {
                "role": "assistant",
                "content": (
                    "Podemos usar una CTE con la función de ventana `ROW_NUMBER()` particionada por cliente y ordenada por fecha descendente:\n\n"
                    "```sql\nWITH ranked_orders AS (\n    SELECT\n        order_id,\n        customer_id,\n        total_amount,\n        created_at,\n        ROW_NUMBER() OVER (\n            PARTITION BY customer_id\n            ORDER BY created_at DESC, order_id DESC\n        ) AS rn\n    FROM orders\n)\nSELECT order_id, customer_id, total_amount, created_at\nFROM ranked_orders\nWHERE rn = 1;\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "En français : quelle est la différence entre la concurrence et le parallélisme en génie logiciel ?"},
            {
                "role": "assistant",
                "content": (
                    "La **concurrence** consiste à structurer un programme pour gérer plusieurs tâches en même temps (par exemple via des coroutines ou des goroutines sur un seul cœur CPU en alternant les opérations d'E/S). "
                    "Le **parallélisme** consiste à exécuter réellement plusieurs calculs au même instant sur plusieurs cœurs CPU ou GPU."
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Auf Deutsch: Warum verhindert der Borrow Checker in Rust Data Races bereits zur Kompilierzeit?"},
            {
                "role": "assistant",
                "content": (
                    "Der Borrow Checker erzwingt zur Kompilierzeit zwei Regeln: Entweder existieren beliebig viele unveränderliche Referenzen (`&T`) **oder** genau eine veränderliche Referenz (`&mut T`), niemals beides gleichzeitig. "
                    "Zusammen mit den Traits `Send` und `Sync` werden gleichzeitige unsynchronisierte Schreibzugriffe über Threads hinweg ausgeschlossen."
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "In italiano: scrivi una funzione Java che verifica se una stringa è un anagramma di un'altra in tempo O(n)."},
            {
                "role": "assistant",
                "content": (
                    "Possiamo contare le frequenze dei caratteri usando una `HashMap` in tempo lineare $O(n)$:\n\n"
                    "```java\nimport java.util.HashMap;\nimport java.util.Map;\n\npublic final class Anagrams {\n    public static boolean isAnagram(String a, String b) {\n        if (a.length() != b.length()) return false;\n        Map<Character, Integer> freq = new HashMap<>();\n        for (char c : a.toCharArray()) freq.merge(c, 1, Integer::sum);\n        for (char c : b.toCharArray()) {\n            Integer count = freq.get(c);\n            if (count == null || count == 0) return false;\n            freq.put(c, count - 1);\n        }\n        return true;\n    }\n}\n```"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "请用中文简要解释数据库事务的 ACID 特性。"},
            {
                "role": "assistant",
                "content": (
                    "ACID 是关系型数据库保证数据可靠性的四大核心特性：\n"
                    "- **原子性 (Atomicity)**：事务内的操作要么全部成功，要么全部回滚。\n"
                    "- **一致性 (Consistency)**：事务执行前后，数据库必须保持所有约束与业务规则有效。\n"
                    "- **隔离性 (Isolation)**：并发事务彼此隔离，避免脏读、不可重复读或幻读。\n"
                    "- **持久性 (Durability)**：事务一旦提交，其修改会永久保存（通常通过 WAL 日志保证）。"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "日本語で：HTTP の GET と POST の主な違いを簡潔に説明してください。"},
            {
                "role": "assistant",
                "content": (
                    "**GET** はリソースの取得に使われ、安全かつ冪等（何度実行してもサーバーの状態を変えない）であり、キャッシュ可能です。"
                    "**POST** はリソースの新規作成や副作用を伴う処理に使われ、リクエストボディにデータを格納して送信し、通常は冪等ではありません。"
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "На русском: в чём разница между TCP и UDP?"},
            {
                "role": "assistant",
                "content": (
                    "**TCP** — протокол с установлением соединения: он гарантирует доставку, порядок пакетов и контроль перегрузки (используется для HTTP, баз данных, SSH). "
                    "**UDP** — протокол без установления соединения с минимальной задержкой, но без гарантии доставки и порядка (используется для DNS, видеозвонков, игр)."
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "بالعربية: ما هو الفرق بين المكدس (Stack) والرتل (Queue) في هياكل البيانات؟"},
            {
                "role": "assistant",
                "content": (
                    "**المكدس (Stack)** يعمل بمبدأ آخر من يدخل أول من يخرج (**LIFO**)، مثل استدعاء الدوال في الذاكرة. "
                    "أما **الرتل (Queue)** فيعمل بمبدأ أول من يدخل أول من يخرج (**FIFO**)، ويُستخدم في جدولة المهام ومعالجة الطلبات بالترتيب."
                ),
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "한국어로: REST API에서 멱등성(Idempotency)이란 무엇인가요?"},
            {
                "role": "assistant",
                "content": (
                    "**멱등성(Idempotency)**은 동일한 요청을 한 번 보내든 여러 번 반복해 보내든 서버의 최종 상태가 동일하게 유지되는 성질입니다. "
                    "일반적으로 `GET`, `PUT`, `DELETE`는 멱등해야 하며, `POST`는 재시도 시 중복 생성을 막기 위해 `Idempotency-Key` 헤더를 활용합니다."
                ),
            },
        ]
    },
]


# Prompts curtos para o Smoke Test Poliglota + 11 Idiomas em cada marco de 500M tokens
POLYGLOT_MULTILINGUAL_SMOKE_PROMPTS: list[tuple[str, str]] = [
    ("PT-BR", "Explique brevemente em português o que é um deadlock em programação concorrente."),
    ("EN-Rust", "Write a short Rust function `fn sum_even(nums: &[i32]) -> i32` returning the sum of even numbers."),
    ("EN-TS", "Write a TypeScript function `groupBy<T, K extends string>(items: T[], keyFn: (x: T) => K): Record<K, T[]>`:"),
    ("EN-Go", "Write a Go function `Reverse(s string) string` that reverses a UTF-8 string safely using runes."),
    ("EN-SQL", "Write a PostgreSQL query to find the top 3 users by total purchase amount in the `orders(user_id, amount)` table."),
    ("ES", "Explica brevemente en español qué es una tabla hash y su complejidad promedio."),
    ("FR", "Explique brièvement en français le rôle d'un index B-Tree dans une base de données."),
    ("DE", "Erkläre kurz auf Deutsch den Unterschied zwischen Stack und Heap im Speicher."),
    ("IT", "Spiega brevemente in italiano cos'è la complessità temporale O(log n)."),
    ("ZH", "请用中文简要说明什么是二分查找（Binary Search）以及它的时间复杂度。"),
    ("JA", "日本語でスタック（Stack）とキュー（Queue）の違いを簡潔に説明してください。"),
    ("RU", "Кратко объясни на русском языке, что такое хэш-таблица."),
    ("AR", "اشرح باختصار باللغة العربية ما هو البحث الثنائي (Binary Search)."),
    ("KO", "한국어로 해시 테이블(Hash Table)의 평균 시간 복잡도를 간단히 설명해 주세요."),
]
