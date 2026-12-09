"""Testes do Auto-Aperfeiçoamento Extremo: generate_batch, sandbox paralelo, descontaminação e DPO."""

from __future__ import annotations

import json
from pathlib import Path
import torch

from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel
from lloavece.self_improve.challenges import is_contaminated, parse_unit_tests
from lloavece.self_improve.sandbox import evaluate_candidates_parallel, is_clean_sft_replay_example
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dpo import DPOConfig, DPOPairDataset, train_dpo


def test_generate_batch_matches_greedy_and_stops_independently() -> None:
    torch.manual_seed(0)
    cfg = LloaveceConfig(
        vocab_size=128,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=32,
    )
    model = LloaveceModel(cfg).eval()
    prompt = [1, 2, 3, 4]
    single = model.generate(prompt, max_new_tokens=6, temperature=0.0, repetition_penalty=1.1)
    batched = model.generate_batch(
        prompt, num_samples=3, max_new_tokens=6, temperature=0.0, repetition_penalty=1.1
    )
    assert len(batched) == 3
    assert all(seq == single for seq in batched)


def test_parallel_sandbox_and_contamination_filters() -> None:
    tests = "assert add(2, 3) == 5\nassert add(-1, 1) == 0"
    results = evaluate_candidates_parallel(
        [
            "def add(a, b): return a + b",
            "def add(a, b): return a - b",
            "def add(a, b:",
        ],
        tests,
        timeout=3,
        max_workers=3,
    )
    assert results[0].passed is True and results[0].syntax_error is False
    assert results[1].passed is False and "AssertionError" in results[1].feedback
    assert results[2].passed is False and results[2].syntax_error is True

    assert is_contaminated("def sum_even(xs): pass") is True
    assert is_contaminated("def custom_fn(xs): pass", extra_forbidden={"custom_fn"}) is True
    assert is_contaminated("def safe_helper(xs): pass") is False

    assert "assert f(1) == 2" in parse_unit_tests('["assert f(1) == 2", "assert f(2) == 4"]')

    assert is_clean_sft_replay_example(
        {"messages": [{"role": "user", "content": "oi"}, {"role": "assistant", "content": "```python\ndef f(x):\n    if x > 0:\n        return x\n```"}]}
    )
    assert not is_clean_sft_replay_example(
        {"messages": [{"role": "user", "content": "oi"}, {"role": "assistant", "content": "```python\ndef f(x): se len(x) > 0: return x\n```"}]}
    )


def test_dpo_pair_dataset_and_training_keeps_ref_frozen(tmp_path: Path) -> None:
    tok = CodeTokenizer.train(["def add(a, b): return a + b\n" * 4], vocab_size=300, min_frequency=1)
    dpo_file = tmp_path / "dpo.jsonl"
    pair = {
        "prompt": [{"role": "user", "content": "Write add(a, b)"}],
        "chosen": "def add(a, b): return a + b",
        "rejected": "def add(a, b): return a - b",
    }
    dpo_file.write_text("\n".join(json.dumps(pair) for _ in range(4)) + "\n", encoding="utf-8")

    ds = DPOPairDataset(dpo_file, tok, seq_len=48)
    assert len(ds) == 4

    cfg = LloaveceConfig(
        vocab_size=tok.vocab_size,
        dim=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=64,
        max_seq_len=48,
    )
    policy = LloaveceModel(cfg)
    ref = LloaveceModel(cfg)
    ref.load_state_dict(policy.state_dict())
    ref_before = ref.layers[0].attn.wq.weight.detach().clone()

    ckpt = train_dpo(
        policy,
        ref,
        ds,
        DPOConfig(
            output_dir=str(tmp_path / "dpo_ckpt"),
            batch_size=2,
            grad_accum_steps=1,
            max_steps=2,
            save_every=2,
            log_every=1,
        ),
    )
    assert ckpt.exists()
    assert torch.equal(ref_before, ref.layers[0].attn.wq.weight.detach())
