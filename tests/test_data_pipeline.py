"""Testes do pipeline de dados de elite, conversores HF, trajetórias bilíngues e notebook Colab."""

from __future__ import annotations

import json
from pathlib import Path

from lloavece.agent.tools import parse_tool_calls
from lloavece.data.dedup import ExactDeduplicator
from lloavece.data.hf_loaders import (
    convert_commitpack_to_pretrain_text,
    convert_commitpack_to_sft,
    convert_magicoder_to_sft,
    convert_opencodeinstruct_to_sft,
    convert_swesmith_to_sft,
)
from lloavece.data.repos import ELITE_REPOS, RepoSpec, iter_elite_repo_code
from lloavece.data.synthetic_sft import generate_local_tool_trajectories
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import SFTDataset


def test_exact_deduplicator_normalizes_whitespace() -> None:
    dedup = ExactDeduplicator()
    assert dedup.is_unique("def f():\r\n    return 1  \r\n") is True
    assert dedup.is_unique("def f():\n    return 1\n") is False
    assert dedup.is_unique("def g():\n    return 2\n") is True
    assert dedup.unique_count == 2
    assert dedup.duplicates_skipped == 1


def test_hf_schema_converters() -> None:
    # OpenCodeInstruct: só passa se average_test_score >= 1.0
    assert convert_opencodeinstruct_to_sft(
        {"input": "write add", "output": "def add(a,b): return a+b", "average_test_score": "0.5"}
    ) is None
    oci = convert_opencodeinstruct_to_sft(
        {"input": "write add", "output": "def add(a,b): return a+b", "average_test_score": "1.0"}
    )
    assert oci is not None and len(oci["messages"]) == 3

    # Magicoder
    mag = convert_magicoder_to_sft({"problem": "sort list", "solution": "sorted(xs)"})
    assert mag is not None and mag["messages"][-1]["content"] == "sorted(xs)"

    # CommitPackFT
    commit_row = {
        "subject": "Fix division by zero",
        "lang": "python",
        "old_contents": "def div(a, b):\n    return a / b\n",
        "new_contents": "def div(a, b):\n    return a / b if b else 0\n",
    }
    pre_text = convert_commitpack_to_pretrain_text(commit_row)
    assert pre_text is not None and "# BEFORE" in pre_text and "# AFTER" in pre_text
    commit_sft = convert_commitpack_to_sft(commit_row)
    assert commit_sft is not None and "<|thought|>" in commit_sft["messages"][-1]["content"]

    # SWE-smith: só aceita resolved == True e traduz tool_calls
    swe_msgs = json.dumps(
        [
            {"role": "user", "content": "Fix bug in calc.py"},
            {
                "role": "assistant",
                "content": "Let me run pytest first.",
                "tool_calls": [
                    {"function": {"name": "bash", "arguments": json.dumps({"command": "pytest"})}}
                ],
            },
            {"role": "tool", "content": "1 failed"},
            {"role": "assistant", "content": "Fixed the issue."},
        ]
    )
    assert convert_swesmith_to_sft({"resolved": False, "messages": swe_msgs}) is None
    swe = convert_swesmith_to_sft({"resolved": True, "messages": swe_msgs})
    assert swe is not None
    assistant_tool_msg = swe["messages"][2]["content"]
    calls = parse_tool_calls(assistant_tool_msg)
    assert len(calls) == 1 and calls[0].name == "run_command" and calls[0].arguments["command"] == "pytest"


def test_bilingual_local_tool_trajectories_and_sft_dataset(tmp_path: Path) -> None:
    repo_dir = tmp_path / "mini_repo"
    repo_dir.mkdir()
    (repo_dir / "utils.py").write_text(
        '''def calculate_total(prices: list[float]) -> float:\n    """Soma os preços válidos."""\n    total = 0.0\n    for p in prices:\n        if p > 0:\n            total += p\n    return total\n\n\ndef normalize_name(name: str) -> str:\n    """Remove espaços e capitaliza."""\n    cleaned = name.strip()\n    return cleaned.title()\n''',
        encoding="utf-8",
    )

    out_jsonl = tmp_path / "tools_sft.jsonl"
    n = generate_local_tool_trajectories(repo_dir, out_jsonl, max_examples=10, seed=1)
    assert n == 2

    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    # Deve conter 1 exemplo em PT-BR e 1 exemplo em EN
    user_texts = [item["messages"][1]["content"] for item in lines]
    assert any("Onde está" in u or "Adicione" in u for u in user_texts)
    assert any("Where is" in u or "Add a brief" in u for u in user_texts)

    # Todas as chamadas de ferramenta geradas precisam ser parseáveis pelo ToolExecutor
    total_calls = 0
    for item in lines:
        for msg in item["messages"]:
            if msg["role"] == "assistant":
                total_calls += len(parse_tool_calls(msg["content"]))
    assert total_calls >= 4

    # Validar compatibilidade direta com SFTDataset + CodeTokenizer
    tok = CodeTokenizer.train(
        [item["messages"][1]["content"] for item in lines] + ["def calculate_total(prices): return sum(prices)"],
        vocab_size=340,
        min_frequency=1,
    )
    ds = SFTDataset(out_jsonl, tok, seq_len=512)
    assert len(ds) == 2


def test_iter_elite_repo_code_and_colab_notebook(tmp_path: Path) -> None:
    assert len(ELITE_REPOS) >= 10
    fake_root = tmp_path / "repos"
    (fake_root / "demo" / "src").mkdir(parents=True)
    (fake_root / "demo" / "src" / "app.py").write_text(
        "def hello(name: str) -> str:\n    return f'Hello {name}'\n",
        encoding="utf-8",
    )
    spec = RepoSpec("demo", "https://example.com/demo.git", "python", ("src",))
    items = list(iter_elite_repo_code(fake_root, repos=[spec]))
    assert len(items) == 1
    assert "# repo: demo" in items[0]["text"]

    nb_path = Path("/home/alekkzsx/Documents/Github/Lloavece/notebooks/Lloavece_Koder_Colab.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5
