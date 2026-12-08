"""Testes ponta a ponta da Lloavece-Koder."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
import torch

from lloavece.agent.tools import ToolCall, ToolExecutor, parse_tool_calls
from lloavece.eval_code import evaluate_model, run_code_sandbox
from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel
from lloavece.runtime.engine import LloaveceEngine
from lloavece.server.api import create_app
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import BinaryTokenDataset, SFTDataset, build_pretrain_bin, is_high_quality_code
from lloavece.train.export import export_model
from lloavece.train.trainer import TrainConfig, train_model


SAMPLE_CORPUS = [
    "def soma(a: int, b: int) -> int:\n    return a + b\n",
    "function greet(name) {\n  return `Hello, ${name}!`;\n}\n",
    "for i in range(10):\n    print(i * 2)\n",
]


def test_tokenizer_train_roundtrip_and_save(tmp_path: Path) -> None:
    tok = CodeTokenizer.train(SAMPLE_CORPUS, vocab_size=350, min_frequency=1, max_chars=50_000)
    sample = "<|user|>\ndef soma(x, y):\n    return x + y  # áéíóú\n<|endoftext|>"
    ids = tok.encode(sample, allow_special=True)
    decoded = tok.decode(ids, skip_special_tokens=False)
    assert decoded == sample

    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)
    loaded = CodeTokenizer.load(tok_path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(sample) == ids


def test_quality_filter_and_streaming_bin(tmp_path: Path) -> None:
    assert is_high_quality_code("def ok(x):\n    return x + 1\n")
    assert not is_high_quality_code("x" * 2500)  # linha minificada
    assert not is_high_quality_code(
        '<?xml version="1.0"?>\n<!DOCTYPE TS>\n<TS version="2.1"><context><message><source>Hi</source><translation>Oi</translation></message></context></TS>'
    )

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "good.py").write_text("\n".join(SAMPLE_CORPUS * 10), encoding="utf-8")
    (src_dir / "min.js").write_text("var a=1;" * 400, encoding="utf-8")

    tok = CodeTokenizer.train(SAMPLE_CORPUS, vocab_size=320, min_frequency=1)
    bin_path = tmp_path / "stream.bin"
    n_tokens = build_pretrain_bin(src_dir, tok, bin_path, chunk_tokens=16, filter_quality=True)
    assert n_tokens > 30
    assert bin_path.exists()


def test_model_qk_norm_and_kv_cache_generation() -> None:
    default_cfg = LloaveceConfig()
    assert default_cfg.model_name == "Lloavece-Koder"
    assert default_cfg.max_seq_len == 4096
    assert default_cfg.rope_theta == 100000.0
    assert default_cfg.use_qk_norm is True

    cfg = LloaveceConfig(
        vocab_size=300,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=64,
        use_qk_norm=True,
    )
    model = LloaveceModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss, caches = model(x, targets=y, use_cache=True)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and loss.item() > 0
    assert len(caches) == 2

    out_ids = model.generate([1, 2, 3, 4], max_new_tokens=6, temperature=0.0, repetition_penalty=1.2)
    assert len(out_ids) == 6

    from lloavece.model.transformer import _sample_next_token
    logits = torch.tensor([[10.0, 9.0, 1.0]])
    assert _sample_next_token(logits, temperature=0.0, repetition_penalty=1.0, recent_ids=[0]) == 0
    assert _sample_next_token(logits, temperature=0.0, repetition_penalty=1.5, recent_ids=[0]) == 1


def test_end_to_end_wsd_export_engine_sse_and_eval(tmp_path: Path) -> None:
    src_dir = tmp_path / "code"
    src_dir.mkdir()
    (src_dir / "main.py").write_text("\n".join(SAMPLE_CORPUS * 15), encoding="utf-8")

    tok = CodeTokenizer.train(SAMPLE_CORPUS * 5, vocab_size=320, min_frequency=1)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

    bin_path = tmp_path / "pretrain.bin"
    n_tokens = build_pretrain_bin(src_dir, tok, bin_path, fim_rate=0.2, chunk_tokens=64)
    assert n_tokens > 40

    cfg = LloaveceConfig(
        vocab_size=tok.vocab_size,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=32,
    )
    model = LloaveceModel(cfg)
    ds = BinaryTokenDataset(bin_path, seq_len=32, vocab_size=tok.vocab_size)
    assert len(ds) >= 1

    ckpt = train_model(
        model,
        ds,
        TrainConfig(
            output_dir=str(tmp_path / "ckpt"),
            batch_size=2,
            grad_accum_steps=1,
            max_steps=4,
            log_every=1,
            save_every=4,
            lr_schedule="wsd",
        ),
    )
    assert ckpt.exists()

    export_dir = tmp_path / "exported"
    export_model(ckpt, tok_path, export_dir, quantize_int8=False)

    engine = LloaveceEngine(export_dir, device="cpu", num_threads=2)
    reply = engine.chat([{"role": "user", "content": "def soma"}], max_new_tokens=8)
    assert isinstance(reply, str)

    client = TestClient(create_app(engine))
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").json()["data"][0]["id"] == "Lloavece-Koder"

    resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "def"}], "max_tokens": 5},
    )
    assert resp.status_code == 200
    assert "choices" in resp.json()

    sse = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "def"}], "max_tokens": 4, "stream": True},
    )
    assert sse.status_code == 200
    assert "data: [DONE]" in sse.text

    metrics = evaluate_model(engine, max_new_tokens=8, timeout=2)
    assert metrics["total"] == 10


def test_sft_dataset_masks_non_assistant_tokens(tmp_path: Path) -> None:
    tok = CodeTokenizer.train(SAMPLE_CORPUS, vocab_size=320, min_frequency=1)
    sft_file = tmp_path / "sft.jsonl"
    sft_file.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "oi"},
                    {"role": "assistant", "content": "def f(): pass"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ds = SFTDataset(sft_file, tok, seq_len=64)
    assert len(ds) == 1
    x, y = ds[0]
    assert x.shape == (64,)
    assert y.shape == (64,)
    assert (y == -100).any()
    assert (y != -100).any()


def test_agent_surgical_tools_and_sandbox(tmp_path: Path) -> None:
    calls = parse_tool_calls(
        'Vou checar.\n<|tool_call|>{"name": "write_file", "arguments": {"path": "a.py", "content": "x = 1\\nprint(x)"}}<|/tool_call|>'
    )
    assert len(calls) == 1
    assert calls[0].name == "write_file"

    executor = ToolExecutor(workspace=tmp_path, auto_approve=True)
    assert "sucesso" in executor.execute(calls[0])

    edit_res = executor.execute(
        ToolCall("edit_file", {"path": "a.py", "target": "x = 1", "replacement": "x = 42"})
    )
    assert "sucesso" in edit_res

    grep_res = executor.execute(ToolCall("grep_search", {"query": "42"}))
    assert "a.py:1:" in grep_res

    read_res = executor.execute(ToolCall("read_file", {"path": "a.py", "start_line": 1, "end_line": 1}))
    assert "1: x = 42" in read_res

    out = executor.execute(ToolCall("run_command", {"command": "python3 a.py"}))
    assert "42" in out

    with pytest.raises(ValueError):
        executor.execute(ToolCall("read_file", {"path": "../fora.txt"}))


def test_eval_sandbox() -> None:
    ok, syn = run_code_sandbox("def add(a, b): return a + b", "assert add(2, 3) == 5")
    assert ok is True and syn is False

    ok2, syn2 = run_code_sandbox("def bad(:", "assert True")
    assert ok2 is False and syn2 is True
