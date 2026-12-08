"""Testes da incrementação da Lloavece-Koder: Block Expansion, Freezing, Commits Git, Parquet e Eval."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import torch

from lloavece.data.repos import RepoSpec
from lloavece.data.senior_sources import (
    SENIOR_KNOWLEDGE_REPOS,
    convert_opencode_reasoning_to_sft,
    convert_opencoder_stage2_to_sft,
    extract_git_commits_from_repo,
    format_commit_for_pretrain,
    format_commit_for_review_sft,
    iter_senior_docs,
    mix_with_replay,
)
from lloavece.eval_code import DEFAULT_EVAL_TASKS, run_code_sandbox
from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel
from lloavece.model.upscale import expand_model_depth, upscale_checkpoint_depth
from lloavece.train.trainer import TrainConfig, save_checkpoint, train_model


def test_block_expansion_preserves_exact_logits(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = LloaveceConfig(
        vocab_size=256,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=32,
    )
    orig = LloaveceModel(cfg).eval()
    x = torch.randint(0, 256, (2, 12))

    with torch.no_grad():
        orig_logits, _, _ = orig(x)

    expanded, orig_indices = expand_model_depth(orig, target_layers=4)
    expanded.eval()
    assert expanded.config.n_layers == 4
    assert orig_indices == [0, 2]

    with torch.no_grad():
        exp_logits, _, _ = expanded(x)

    assert torch.allclose(orig_logits, exp_logits, atol=1e-5)

    # Verifica também via checkpoint em disco
    ckpt_in = tmp_path / "base.pt"
    ckpt_out = tmp_path / "expanded.pt"
    opt = torch.optim.AdamW(orig.parameters(), lr=1e-4)
    save_checkpoint(ckpt_in, orig, opt, step=1500, loss=1.8)
    out_path, saved_indices = upscale_checkpoint_depth(ckpt_in, ckpt_out, target_layers=4)
    assert out_path.exists()
    assert saved_indices == [0, 2]


def test_selective_layer_freezing_keeps_original_layers_unchanged(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = LloaveceConfig(
        vocab_size=128,
        dim=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=64,
        max_seq_len=16,
    )
    orig = LloaveceModel(cfg)
    expanded, orig_indices = expand_model_depth(orig, target_layers=4)

    before_orig = expanded.layers[orig_indices[0]].attn.wq.weight.detach().clone()
    before_new = expanded.layers[1].attn.wo.weight.detach().clone()

    class _DummyDS(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 4

        def __getitem__(self, idx: int):
            return torch.randint(0, 128, (16,)), torch.randint(0, 128, (16,))

    train_model(
        expanded,
        _DummyDS(),
        TrainConfig(
            output_dir=str(tmp_path / "freeze_ckpt"),
            batch_size=2,
            grad_accum_steps=1,
            max_steps=3,
            save_every=3,
            log_every=3,
            learning_rate=1e-2,
            freeze_layer_indices=tuple(orig_indices),
            freeze_embeddings=True,
        ),
    )

    after_orig = expanded.layers[orig_indices[0]].attn.wq.weight.detach()
    after_new = expanded.layers[1].attn.wo.weight.detach()
    assert torch.equal(before_orig, after_orig)
    assert not torch.equal(before_new, after_new)


def test_parquet_reasoning_and_opencoder_converters() -> None:
    r1 = convert_opencode_reasoning_to_sft(
        {
            "input": "Find the maximum subarray sum.",
            "output": "<think>Use Kadane's algorithm in O(n).</think>\n```python\ndef kadane(a): pass\n```",
            "solution": "def kadane(a): pass",
        }
    )
    assert r1 is not None
    content = r1["messages"][-1]["content"]
    assert "<|thought|>Use Kadane's algorithm in O(n).<|/thought|>" in content

    opc = convert_opencoder_stage2_to_sft(
        {"instruction": "Write an LRU cache", "output": "from functools import lru_cache"}
    )
    assert opc is not None and len(opc["messages"]) == 3


def test_git_commit_extractor_senior_docs_replay_and_notebook(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@lloavece.dev"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Lloavece Test"], cwd=repo, check=True)

    (repo / "calc.py").write_text("def div(a, b):\n    return a / b\n", encoding="utf-8")
    subprocess.run(["git", "add", "calc.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "Initial calc"], cwd=repo, check=True, capture_output=True)

    (repo / "calc.py").write_text(
        "def div(a: float, b: float) -> float:\n    if b == 0:\n        raise ValueError('zero')\n    return a / b\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "calc.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "Guard division by zero"], cwd=repo, check=True, capture_output=True)

    commits = extract_git_commits_from_repo(repo, max_commits=10)
    assert len(commits) >= 1
    assert any("Guard division by zero" in c["subject"] for c in commits)
    assert "# Real Engineering Commit" in format_commit_for_pretrain(commits[0])
    sft = format_commit_for_review_sft(commits[0], lang="pt")
    assert "<|thought|>" in sft["messages"][-1]["content"]

    # Docs sênior
    docs_root = tmp_path / "docs_root"
    (docs_root / "owasp" / "cheatsheets").mkdir(parents=True)
    (docs_root / "owasp" / "cheatsheets" / "sqli.md").write_text(
        "# SQL Injection Prevention\n" + ("Use parameterized queries everywhere.\n" * 15),
        encoding="utf-8",
    )
    spec = RepoSpec("owasp", "https://example.com/owasp.git", "docs", ("cheatsheets",))
    docs = list(iter_senior_docs(docs_root, repos=[spec]))
    assert len(docs) == 1 and "SQL Injection Prevention" in docs[0]["text"]
    assert len(SENIOR_KNOWLEDGE_REPOS) == 5

    # Replay 25%
    s_file = tmp_path / "senior.jsonl"
    b_file = tmp_path / "base.jsonl"
    o_file = tmp_path / "mixed.jsonl"
    s_file.write_text("\n".join(json.dumps({"text": f"senior {i}"}) for i in range(9)) + "\n", encoding="utf-8")
    b_file.write_text("\n".join(json.dumps({"text": f"base {i}"}) for i in range(20)) + "\n", encoding="utf-8")
    stats = mix_with_replay(s_file, b_file, o_file, replay_ratio=0.25)
    assert stats == {"senior": 9, "replay": 3, "total": 12}

    # Notebook Colab válido
    nb_path = Path("/home/alekkzsx/Documents/Github/Lloavece/notebooks/Lloavece_Koder_Senior_Increment.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 5


def test_all_10_eval_tasks_have_valid_test_harnesses() -> None:
    assert len(DEFAULT_EVAL_TASKS) == 10
    solutions = {
        "sum_even": "def sum_even(nums): return sum(x for x in nums if x % 2 == 0)",
        "is_palindrome": "def is_palindrome(s): c = ''.join(s.lower().split()); return c == c[::-1]",
        "fibonacci": "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a",
        "binary_search": "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        if arr[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1",
        "merge_intervals": "def merge_intervals(intervals):\n    if not intervals: return []\n    intervals = sorted(intervals)\n    out = [intervals[0][:]]\n    for s, e in intervals[1:]:\n        if s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)\n        else: out.append([s, e])\n    return out",
        "is_safe_subpath": "from pathlib import Path\ndef is_safe_subpath(base, user_path):\n    b = Path(base).resolve()\n    t = (b / user_path).resolve()\n    return t == b or b in t.parents",
        "two_sum": "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen: return (seen[target - x], i)\n        seen[x] = i\n    return None",
        "flatten_dict": "def flatten_dict(d, prefix=''):\n    out = {}\n    for k, v in d.items():\n        key = f'{prefix}.{k}' if prefix else k\n        if isinstance(v, dict): out.update(flatten_dict(v, key))\n        else: out[key] = v\n    return out",
        "valid_brackets": "def valid_brackets(s):\n    st, m = [], {')':'(', ']':'[', '}':'{'}\n    for ch in s:\n        if ch in '([{': st.append(ch)\n        elif ch in m:\n            if not st or st.pop() != m[ch]: return False\n    return not st",
        "top_k_frequent": "from collections import Counter\ndef top_k_frequent(items, k):\n    c = Counter(items)\n    return [x for x, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]",
    }
    for task in DEFAULT_EVAL_TASKS:
        ok, syn = run_code_sandbox(solutions[task.name], task.tests, timeout=5)
        assert ok is True and syn is False, f"Falha na tarefa {task.name}"
