"""Testes offline de sincronização rclone, trava anti-conflito e revezamento Colab <-> Kaggle."""

from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
from typing import Any, Iterator

import pytest
import torch

from lloavece.data.streaming_corpus import StreamSource
from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.hardware import detect_gpu_profile
from lloavece.train.rclone_sync import (
    RcloneSyncer,
    parse_rclone_modtime,
    parse_step_number,
    write_rclone_config_from_env,
)
from lloavece.train.trainer import save_checkpoint


def _load_kaggle_script_module() -> Any:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "train_streaming_kaggle.py"
    spec = importlib.util.spec_from_file_location("train_streaming_kaggle", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _StatefulMockDataset:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.pos = 0

    def state_dict(self) -> dict[str, int]:
        return {"pos": self.pos}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.pos = int(sd.get("pos", 0))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        while self.pos < len(self.rows):
            row = self.rows[self.pos]
            self.pos += 1
            yield row


def _make_tiny_tokenizer() -> CodeTokenizer:
    return CodeTokenizer.train(
        [
            "fn main() { println!(\"hello\"); }\n"
            "Engenharia de software distribuída em português e inglês.\n"
            "def compute(x): return x * 2 + 1\n"
        ],
        vocab_size=320,
    )


def test_write_rclone_config_permissions_and_missing_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_RCLONE_CONF", raising=False)
    with pytest.raises(RuntimeError, match="TEST_RCLONE_CONF"):
        write_rclone_config_from_env("TEST_RCLONE_CONF", tmp_path / "rclone.conf")

    secret = "[gdrive]\ntype = drive\ntoken = {\"access_token\":\"dummy\"}\n"
    monkeypatch.setenv("TEST_RCLONE_CONF", secret)
    out = write_rclone_config_from_env("TEST_RCLONE_CONF", tmp_path / "nested" / "rclone.conf")
    assert out.exists()
    assert out.read_text(encoding="utf-8") == secret
    mode = stat.S_IMODE(os.stat(out).st_mode)
    assert mode == 0o600


def test_recent_remote_activity_guard_and_modtime_parser(tmp_path: Path) -> None:
    assert parse_step_number("step_005000.pt") == 5000
    assert parse_step_number("latest.pt") is None

    # Timestamp com nanossegundos do Go (rclone lsjson)
    mt = parse_rclone_modtime("2026-12-19T01:00:00.123456789Z")
    assert mt is not None and mt.tzinfo == timezone.utc

    now = datetime(2026, 12, 19, 1, 10, 0, tzinfo=timezone.utc)
    recent_ts = (now - timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
    old_ts = (now - timedelta(minutes=45)).isoformat().replace("+00:00", "Z")

    def fake_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        target = cmd[2] if cmd[1] == "lsjson" else ""
        if target.endswith("streaming_trillion"):
            data = [
                {"Name": ".kaggle_lock.json", "IsDir": False, "Size": 100, "ModTime": recent_ts},
                {"Name": "stream_state.json", "IsDir": False, "Size": 500, "ModTime": old_ts},
            ]
        else:
            data = [{"Name": "step_004145.pt", "IsDir": False, "Size": 7000, "ModTime": old_ts}]
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(data), stderr="")

    syncer = RcloneSyncer("gdrive:Lloavece", tmp_path, runner=fake_runner, which_fn=lambda _n: "/usr/bin/rclone")
    busy, _ = syncer.check_recent_remote_activity("streaming_trillion", guard_minutes=20.0, now=now)
    assert busy is False  # `.kaggle_lock.json` recente deve ser ignorado!

    def fake_runner_colab_busy(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        target = cmd[2] if cmd[1] == "lsjson" else ""
        if target.endswith("pretrain_ckpt"):
            data = [{"Name": "step_005000.pt", "IsDir": False, "Size": 7000, "ModTime": recent_ts}]
        else:
            data = []
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(data), stderr="")

    syncer_busy = RcloneSyncer(
        "gdrive:Lloavece", tmp_path, runner=fake_runner_colab_busy, which_fn=lambda _n: "/usr/bin/rclone"
    )
    busy2, msg = syncer_busy.check_recent_remote_activity("streaming_trillion", guard_minutes=20.0, now=now)
    assert busy2 is True and "step_005000.pt" in msg


def test_bootstrap_picks_highest_step_and_sync_commits_state_last(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    sleeps: list[float] = []
    remote_files = {
        "checkpoints/moe_upcycle/streaming_trillion/pretrain_ckpt": [
            {"Name": "step_004800.pt", "IsDir": False, "Size": 1000, "ModTime": "2026-12-18T10:00:00Z"},
            {"Name": "step_004900.pt", "IsDir": False, "Size": 1000, "ModTime": "2026-12-18T11:00:00Z"},
            {"Name": "step_005000.pt", "IsDir": False, "Size": 1000, "ModTime": "2026-12-18T12:00:00Z"},
            {"Name": "latest.pt", "IsDir": False, "Size": 1000, "ModTime": "2026-12-18T12:00:10Z"},
        ],
    }
    fail_once = {"flag": True}

    def fake_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        op = cmd[1]
        if op == "lsjson":
            target = cmd[2].replace("gdrive:Lloavece/", "")
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(remote_files.get(target, [])), stderr="")
        if op == "copyto":
            src, dst = cmd[2], cmd[3]
            if src.startswith("gdrive:") and dst.startswith("gdrive:"):
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if src.startswith("gdrive:"):
                if fail_once["flag"] and src.endswith("tokenizer.json"):
                    fail_once["flag"] = False
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="transient network error")
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_text(f"from:{src}", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    syncer = RcloneSyncer(
        "gdrive:Lloavece",
        tmp_path,
        runner=fake_runner,
        which_fn=lambda _n: "/usr/bin/rclone",
        sleep_fn=sleeps.append,
    )

    boot = syncer.bootstrap_shared_workspace("streaming_trillion")
    assert boot["pulled_ckpt_name"] == "step_005000.pt"
    assert sleeps == [1.0]  # retry com backoff acionado na falha transitória
    local_latest = tmp_path / "checkpoints" / "moe_upcycle" / "streaming_trillion" / "pretrain_ckpt" / "latest.pt"
    assert local_latest.read_text(encoding="utf-8").endswith("step_005000.pt")

    # Prepara arquivos locais para simular final do chunk em step 5200
    work = tmp_path / "checkpoints" / "moe_upcycle" / "streaming_trillion"
    (work / "metrics_history.jsonl").write_text("{\"step\":5200}\n", encoding="utf-8")
    (work / "stream_state.json").write_text("{\"chunks_trained\":21}\n", encoding="utf-8")
    local_latest.write_bytes(b"ckpt5200")

    calls.clear()
    remote_files["checkpoints/moe_upcycle/streaming_trillion/pretrain_ckpt"].append(
        {"Name": "step_005200.pt", "IsDir": False, "Size": 1000, "ModTime": "2026-12-18T13:00:00Z"}
    )
    pushed = syncer.sync_chunk_to_drive(
        "streaming_trillion",
        global_step=5200,
        local_ckpt=local_latest,
        keep_remote_steps=2,
    )
    assert pushed == "step_005200.pt"

    # Valida ordem estrita: upload step_005200 -> cópia server-side latest.pt -> poda antigos -> metrics -> stream_state ÚLTIMO
    ops = [(c[1], c[2], c[3] if len(c) > 3 else "") for c in calls]
    assert ops[0][0] == "copyto" and ops[0][2].endswith("step_005200.pt")
    assert ops[1][0] == "copyto" and ops[1][1].endswith("step_005200.pt") and ops[1][2].endswith("latest.pt")
    deleted = [c[2] for c in calls if c[1] == "deletefile"]
    assert any(d.endswith("step_004800.pt") for d in deleted)
    assert any(d.endswith("step_004900.pt") for d in deleted)
    assert not any(d.endswith("step_005200.pt") or d.endswith("step_005000.pt") for d in deleted)
    assert ops[-2][0] == "copyto" and ops[-2][2].endswith("metrics_history.jsonl")
    assert ops[-1][0] == "copyto" and ops[-1][2].endswith("stream_state.json")


def test_lock_blocks_concurrent_session_and_recovers_stale_lock(tmp_path: Path) -> None:
    stored: dict[str, str] = {}

    def fake_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        op = cmd[1]
        if op == "copyto":
            src, dst = cmd[2], cmd[3]
            if src.startswith("gdrive:"):
                if src not in stored:
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="object not found")
                Path(dst).write_text(stored[src], encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            stored[dst] = Path(src).read_text(encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if op == "deletefile":
            stored.pop(cmd[2], None)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    syncer = RcloneSyncer("gdrive:Lloavece", tmp_path, runner=fake_runner, which_fn=lambda _n: "/usr/bin/rclone")
    syncer.acquire_lock("streaming_trillion", "sess-A", now_ts=1000.0)

    # Sessão B bloqueada enquanto lock de A tem < 120 min
    with pytest.raises(RuntimeError, match="Lock ativo"):
        syncer.acquire_lock("streaming_trillion", "sess-B", stale_minutes=120.0, now_ts=1000.0 + 600.0)

    # Sessão B assume após lock stale (> 120 min)
    syncer.acquire_lock("streaming_trillion", "sess-B", stale_minutes=120.0, now_ts=1000.0 + 8000.0)
    syncer.release_lock("streaming_trillion")
    assert stored == {}


def test_ddp_global_batch_matches_colab_exactly() -> None:
    mod = _load_kaggle_script_module()
    t4 = detect_gpu_profile("t4")
    # seq=2048: global batch 64 em 1 GPU ou 2 GPUs
    s1, b1, a1, g1 = mod.resolve_chunk_batch_and_seq(t4, 2048, 8192, 0, 5, world_size=1)
    s2, b2, a2, g2 = mod.resolve_chunk_batch_and_seq(t4, 2048, 8192, 0, 5, world_size=2)
    assert s1 == s2 == 2048
    assert b1 * a1 * 1 == 64
    assert b2 * a2 * 2 == 64
    assert g1 is True and g2 is True

    # seq=8192 (chunk #4, long_ctx_every=5): global batch 32 em 1 GPU ou 2 GPUs
    s1l, b1l, a1l, _ = mod.resolve_chunk_batch_and_seq(t4, 2048, 8192, 4, 5, world_size=1)
    s2l, b2l, a2l, _ = mod.resolve_chunk_batch_and_seq(t4, 2048, 8192, 4, 5, world_size=2)
    assert s1l == s2l == 8192
    assert b1l * a1l * 1 == 32
    assert b2l * a2l * 2 == 32


def test_end_to_end_two_session_relay_no_repeat_and_graceful_timeout(tmp_path: Path) -> None:
    mod = _load_kaggle_script_module()
    tok = _make_tiny_tokenizer()
    work_root = tmp_path / "work"
    moe_root = work_root / "checkpoints" / "moe_upcycle"
    moe_root.mkdir(parents=True, exist_ok=True)
    tok.save(work_root / "tokenizer.json")

    cfg = LloaveceConfig(
        vocab_size=tok.vocab_size,
        dim=32,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        hidden_dim=64,
        max_seq_len=64,
        use_moe=True,
        n_routed_experts=2,
        n_experts_per_tok=1,
        expert_hidden_dim=32,
    )
    model = LloaveceModel(cfg)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    save_checkpoint(moe_root / "best.pt", model, opt, step=0, loss=0.0, include_optimizer=False)

    rows = [
        {"text": (f"Documento exclusivo número {i:04d} sobre arquitetura de sistemas distribuídos, consenso e bancos de dados. ") * 2}
        for i in range(400)
    ]
    sources = [
        StreamSource("mock_pt", "mock", "pt", weight=100.0, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text")
    ]

    def factory(_src: StreamSource, saved: dict[str, Any] | None) -> tuple[Any, Iterator[dict[str, Any]]]:
        ds = _StatefulMockDataset(rows)
        if saved and saved.get("hf_state_dict"):
            ds.load_state_dict(saved["hf_state_dict"])
        return ds, iter(ds)

    parser = mod._build_arg_parser()
    # Relógio simulado: faz a Sessão 1 parar graciosamente após 1 chunk (--max-runtime-hours 1.0)
    clock_ticks = iter([0.0, 4000.0, 4000.0])

    args1 = parser.parse_args([
        "--drive-dir", str(work_root),
        "--work-subdir", "streaming_trillion",
        "--target-tokens", "50000",
        "--chunk-tokens", "600",
        "--eval-every-tokens", "999999",
        "--seq-len", "32",
        "--long-ctx-every", "0",
        "--max-runtime-hours", "1.0",
        "--skip-baseline-eval",
        "--gpu-profile", "cpu",
        "--chunk-dir", str(tmp_path / "chunks"),
    ])
    res1 = mod.run_kaggle_engine(
        args1,
        sources_override=sources,
        stream_factory=factory,
        clock_fn=lambda: next(clock_ticks, 4000.0),
    )
    assert res1["chunks_run"] == 1
    assert res1["stopped_due_to_time_limit"] is True

    pre_dir = moe_root / "streaming_trillion" / "pretrain_ckpt"
    assert (pre_dir / "latest.pt").exists()
    assert list(pre_dir.glob("step_*.pt")) == []  # disco local compacto sem duplicar step_*.pt!
    ckpt1 = torch.load(pre_dir / "latest.pt", map_location="cpu", weights_only=False)
    state1 = json.loads((moe_root / "streaming_trillion" / "stream_state.json").read_text(encoding="utf-8"))
    pos_after_s1 = int(state1["mixer_state"]["source_states"]["mock_pt"]["hf_state_dict"]["pos"])
    step_after_s1 = int(ckpt1["step"])
    assert pos_after_s1 > 0 and step_after_s1 > 0

    # Sessão 2 retoma exatamente do mesmo latest.pt e cursor HF, sem repetir docs!
    clock_ticks2 = iter([0.0, 4000.0, 4000.0])
    args2 = parser.parse_args([
        "--drive-dir", str(work_root),
        "--work-subdir", "streaming_trillion",
        "--target-tokens", "50000",
        "--chunk-tokens", "600",
        "--eval-every-tokens", "999999",
        "--seq-len", "32",
        "--long-ctx-every", "0",
        "--max-runtime-hours", "1.0",
        "--skip-baseline-eval",
        "--gpu-profile", "cpu",
        "--chunk-dir", str(tmp_path / "chunks"),
    ])
    res2 = mod.run_kaggle_engine(
        args2,
        sources_override=sources,
        stream_factory=factory,
        clock_fn=lambda: next(clock_ticks2, 4000.0),
    )
    assert res2["chunks_run"] == 1
    ckpt2 = torch.load(pre_dir / "latest.pt", map_location="cpu", weights_only=False)
    state2 = json.loads((moe_root / "streaming_trillion" / "stream_state.json").read_text(encoding="utf-8"))
    pos_after_s2 = int(state2["mixer_state"]["source_states"]["mock_pt"]["hf_state_dict"]["pos"])
    assert int(ckpt2["step"]) > step_after_s1
    assert pos_after_s2 > pos_after_s1


def test_kaggle_notebook_json_and_python_syntax_valid() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "Lloavece_Koder_Kaggle.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 4
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"kaggle_cell_{idx + 1}.py")
