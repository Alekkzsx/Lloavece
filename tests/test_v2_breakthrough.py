"""Testes da atualização v2: prompts separados, fontes PT-BR, opc-annealing, FP16 e .bin atômico."""

from __future__ import annotations

from pathlib import Path
import torch

from lloavece.data.v2_sources import (
    build_v2_pretrain_bin,
    convert_canarim_pt_to_sft,
    convert_evol_pt_to_sft,
    extract_opc_annealing_text,
    is_ptbr_coding_or_logic,
)
from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel
from lloavece.prompts import AGENT_SYSTEM_PROMPT, CHAT_SYSTEM_PROMPT
from lloavece.runtime.engine import LloaveceEngine
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.export import export_model
from lloavece.train.trainer import save_checkpoint


def test_chat_vs_agent_prompt_separation() -> None:
    assert "<|tool_call|>" not in CHAT_SYSTEM_PROMPT
    assert "<|tool_call|>" in AGENT_SYSTEM_PROMPT


def test_ptbr_coding_filter_and_converters() -> None:
    assert is_ptbr_coding_or_logic(
        "Escreva uma função Python para ordenar uma lista.",
        "```python\ndef sort_list(xs):\n    return sorted(xs)\n```",
    )
    assert not is_ptbr_coding_or_logic(
        "Qual é a capital da França e receita de bolo?",
        "A capital da França é Paris e o bolo leva farinha e ovos.",
    )

    evol_code = convert_evol_pt_to_sft(
        {
            "conversations": [
                {"from": "human", "value": "Como fazer uma consulta SQL com JOIN?"},
                {"from": "gpt", "value": "```sql\nSELECT u.name FROM users u JOIN orders o ON o.user_id = u.id;\n```"},
            ]
        }
    )
    assert evol_code is not None
    assert evol_code["messages"][0]["content"] == CHAT_SYSTEM_PROMPT

    evol_trivia = convert_evol_pt_to_sft(
        {
            "conversations": [
                {"from": "human", "value": "Quem descobriu o Brasil?"},
                {"from": "gpt", "value": "Pedro Álvares Cabral chegou em 1500."},
            ]
        }
    )
    assert evol_trivia is None

    can = convert_canarim_pt_to_sft(
        {
            "instruction": "Crie uma função em Python que calcula o fatorial.",
            "input": "",
            "output": "```python\ndef fat(n): return 1 if n <= 1 else n * fat(n-1)\n```",
        }
    )
    assert can is not None and can["messages"][0]["content"] == CHAT_SYSTEM_PROMPT
    assert extract_opc_annealing_text({"text": "def f(): pass"}) == "def f(): pass"


def test_atomic_bin_and_fp16_export_engine(tmp_path: Path) -> None:
    tok = CodeTokenizer.train(["def soma(a, b): return a + b\n" * 5], vocab_size=300, min_frequency=1)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

    out_bin = tmp_path / "v2.bin"
    n_tok = build_v2_pretrain_bin(["def f(x):\n    return x * 2\n" * 5], tok, out_bin, chunk_tokens=16)
    assert n_tok > 10
    assert out_bin.exists()
    assert not out_bin.with_suffix(".bin.tmp").exists()

    cfg = LloaveceConfig(vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=128, max_seq_len=32)
    model = LloaveceModel(cfg)
    ckpt = tmp_path / "ckpt.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    save_checkpoint(ckpt, model, opt, step=10, loss=1.5)

    exp_dir = tmp_path / "exp_fp16"
    export_model(ckpt, tok_path, exp_dir, precision="fp16")
    assert (exp_dir / "weights_fp16.pt").exists()

    engine = LloaveceEngine(exp_dir, device="cpu", num_threads=2)
    ans = engine.chat([{"role": "system", "content": CHAT_SYSTEM_PROMPT}, {"role": "user", "content": "def soma"}], max_new_tokens=6)
    assert isinstance(ans, str)
