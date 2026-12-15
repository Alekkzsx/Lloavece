"""Testes offline completos do motor de streaming poliglota, cursores O(1), RAM prefetcher e treino contínuo."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest
import torch

from lloavece.data.ptbr_sft import (
    CORE_PTBR_ANCHORS,
    POLYGLOT_MULTILINGUAL_ANCHORS,
    POLYGLOT_MULTILINGUAL_SMOKE_PROMPTS,
)
from lloavece.data.streaming_corpus import (
    AsyncChunkPrefetcher,
    BoundedHashDedup,
    PolyglotEngineeringStreamMixer,
    StreamSource,
    build_default_polyglot_sources,
    format_row_for_source,
    is_clean_prose_text,
)
from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import BinaryTokenDataset
from lloavece.train.hardware import detect_gpu_profile
from lloavece.train.trainer import (
    TrainConfig,
    _compute_lr,
    find_latest_checkpoint,
    load_model_from_checkpoint,
    train_model,
)


class _StatefulMockDataset:
    """Simula um IterableDataset do Hugging Face com state_dict/load_state_dict O(1)."""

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
            "export const add = (a: number, b: number): number => a + b;\n"
            "package main\nimport \"fmt\"\nfunc main() { fmt.Println(\"go\") }\n"
            "SELECT user_id, SUM(amount) FROM orders GROUP BY user_id;\n"
            "Engenharia de software distribuída em português e inglês.\n"
        ],
        vocab_size=320,
    )


def test_default_polyglot_catalog_balance_and_diversity() -> None:
    sources = build_default_polyglot_sources("balanced")
    total_w = sum(s.weight for s in sources)
    assert abs(total_w - 100.0) < 1e-6

    by_pillar: dict[str, float] = {}
    for s in sources:
        by_pillar[s.pillar] = by_pillar.get(s.pillar, 0.0) + s.weight

    assert set(by_pillar.keys()) == {
        "code_polyglot",
        "swe_engineering",
        "math_logic",
        "general_en",
        "ptbr",
        "world_languages",
    }
    assert abs(by_pillar["code_polyglot"] - 26.0) < 1e-6
    assert abs(by_pillar["swe_engineering"] - 16.0) < 1e-6
    assert abs(by_pillar["math_logic"] - 16.0) < 1e-6
    assert abs(by_pillar["general_en"] - 15.0) < 1e-6
    assert abs(by_pillar["ptbr"] - 12.0) < 1e-6
    assert abs(by_pillar["world_languages"] - 15.0) < 1e-6

    # Verifica que Python não domina o catálogo e linguagens diversas estão presentes
    names = {s.name for s in sources}
    py_src = next(s for s in sources if s.name == "gh25_python")
    assert py_src.weight <= 2.0
    for req in (
        "gh25_rust",
        "gh25_cpp",
        "gh25_go",
        "gh25_zig",
        "gh25_typescript",
        "gh25_java",
        "gh25_kotlin",
        "gh25_swift",
        "gh25_haskell",
        "gh25_elixir",
        "gh25_verilog",
        "devops_terraform",
        "devops_helm",
        "swe_rebench_prs",
        "swe_smith_traj",
        "se_crypto",
        "se_reveng",
        "se_dba",
        "gretel_sql",
        "fw2_por_Latn",
        "fw2_spa_Latn",
        "fw2_fra_Latn",
        "fw2_deu_Latn",
        "fw2_ita_Latn",
        "fw2_cmn_Hani",
        "fw2_jpn_Jpan",
        "fw2_rus_Cyrl",
        "fw2_arb_Arab",
        "fw2_kor_Hang",
    ):
        assert req in names

    # Presets alternativos
    swe_ext = build_default_polyglot_sources("swe_extreme")
    multi_h = build_default_polyglot_sources("multilingual_heavy")
    assert len(swe_ext) == len(sources) == len(multi_h)
    with pytest.raises(ValueError):
        build_default_polyglot_sources("invalid_preset")


def test_all_engineering_formatters() -> None:
    # 1. github_code
    s_gh = StreamSource("gh25_rust", "repo", "rust", formatter="github_code", text_field="content", lang_tag="rust", is_code=True)
    out_gh = format_row_for_source(
        {
            "repo_id": "tokio-rs/tokio",
            "file_path": "src/task.rs",
            "content": "pub fn spawn_task(id: usize) -> usize {\n    let next = id + 1;\n    next * 2\n}\n",
        },
        s_gh,
    )
    assert out_gh is not None and "# Repo: tokio-rs/tokio | File: src/task.rs | Lang: rust" in out_gh

    # 2. devops_unit
    s_dev = StreamSource("devops_tf", "repo", "terraform_module", formatter="devops_unit", lang_tag="terraform", is_code=True)
    out_dev = format_row_for_source(
        {
            "unit_type": "terraform_module",
            "repo_path": "org/infra",
            "files": [
                {"path": "main.tf", "content": 'resource "google_compute_instance" "vm" {\n  name = "tpu-host"\n  machine_type = "n2-standard-8"\n}\n'},
            ],
        },
        s_dev,
    )
    assert out_dev is not None and "--- main.tf ---" in out_dev

    # 3. swe_pr
    s_pr = StreamSource("swe_pr", "repo", "default", formatter="swe_pr", is_code=True)
    out_pr = format_row_for_source(
        {
            "repo": "etcd-io/etcd",
            "problem_statement": "Fix race condition during lease revoke under concurrent writes.",
            "patch": "diff --git a/lease.go b/lease.go\n--- a/lease.go\n+++ b/lease.go\n@@ -1,3 +1,4 @@\n+mu.Lock()\n+defer mu.Unlock()",
            "test_patch": "+func TestLeaseRevokeRace(t *testing.T) {}",
        },
        s_pr,
    )
    assert out_pr is not None and "## Solution Diff" in out_pr and "## Verification Test Patch" in out_pr

    # 4. swe_trajectory (aceita resolved=True, rejeita resolved=False)
    s_traj = StreamSource("swe_traj", "repo", "default", formatter="swe_trajectory", is_code=True)
    traj_row = {
        "instance_id": "rust-lang__cargo-123",
        "resolved": True,
        "messages": [
            {"role": "user", "content": "Investigate why cargo check fails when workspace member has a circular dev-dependency in Cargo.toml."},
            {"role": "assistant", "content": "Let me inspect resolver/resolve.rs and run cargo test to reproduce the dependency cycle error cleanly."},
        ],
        "patch": "diff --git a/resolve.rs b/resolve.rs\n+skip_dev_cycle();",
    }
    out_traj = format_row_for_source(traj_row, s_traj)
    assert out_traj is not None and "<|assistant|>" in out_traj
    assert format_row_for_source({**traj_row, "resolved": False}, s_traj) is None

    # 5. stackexchange_md
    s_se = StreamSource("se_crypto", "repo", "crypto.stackexchange.com", formatter="stackexchange_md")
    out_se = format_row_for_source(
        {
            "Title": "How to prevent SSRF in backend webhooks?",
            "Body": "<p>Our service fetches user-provided webhook URLs. How do we block metadata IPs like <code>169.254.169.254</code>?</p>",
            "AcceptedAnswerId": 42,
            "Answers": [
                {"Id": 10, "Score": 5, "Body": "<p>Just check if the string starts with https and hope for the best.</p>"},
                {"Id": 42, "Score": 30, "Body": "<p>Resolve DNS first, block RFC1918/link-local ranges, and pin the resolved IP in the HTTP client.</p><pre><code>ip.is_private()</code></pre>"},
            ],
        },
        s_se,
    )
    assert out_se is not None and "## Accepted Answer" in out_se and "`169.254.169.254`" in out_se and "```" in out_se

    # 6. text_to_sql
    s_sql = StreamSource("gretel_sql", "repo", "default", formatter="text_to_sql", is_code=True)
    out_sql = format_row_for_source(
        {
            "domain": "fintech",
            "sql_complexity": "window functions",
            "sql_context": "CREATE TABLE tx(id INT, acct INT, amt NUMERIC, ts TIMESTAMP);",
            "sql_prompt": "Compute running total per account.",
            "sql": "SELECT acct, SUM(amt) OVER (PARTITION BY acct ORDER BY ts) FROM tx;",
        },
        s_sql,
    )
    assert out_sql is not None and "PARTITION BY acct" in out_sql

    # 7. codeforces_cot (<think> -> <|thought|>)
    s_cf = StreamSource("cf", "repo", "default", formatter="codeforces_cot", is_code=True)
    out_cf = format_row_for_source(
        {
            "prompt": "Find shortest path on weighted DAG.",
            "generation": "<think>Use topological sort followed by DP relaxation in O(V+E).</think>\n```cpp\nint solve(){return 0;}\n```",
        },
        s_cf,
    )
    assert out_cf is not None and "<|thought|>" in out_cf and "<|/thought|>" in out_cf

    # 8. Filtros int_score e language_score
    s_fw2 = StreamSource("fw2_kor", "repo", "kor_Hang", formatter="plain_text", min_lang_score=0.75)
    sample_ko = "해시 테이블은 평균 O(1) 시간에 키와 값을 저장하고 조회할 수 있는 핵심 자료구조입니다. " * 4
    assert format_row_for_source({"text": sample_ko, "language_score": 0.40}, s_fw2) is None
    assert format_row_for_source({"text": sample_ko, "language_score": 0.92}, s_fw2) is not None


def test_multilingual_unicode_filter_and_byte_bpe_roundtrip() -> None:
    tok = _make_tiny_tokenizer()
    samples = {
        "en": "Distributed consensus protocols such as Raft separate leader election from log replication to guarantee linearizable fault tolerance across nodes. " * 2,
        "pt": "Protocolos de consenso distribuído como o Raft separam eleição de líder da replicação de logs para garantir tolerância a falhas consistente. " * 2,
        "es": "Los sistemas distribuidos utilizan particionamiento consistente y replicación por quórum para tolerar fallos de red sin perder disponibilidad. " * 2,
        "fr": "Les moteurs de bases de données relationnelles utilisent des arbres B+ et un journal WAL pour garantir la durabilité des transactions ACID. " * 2,
        "de": "Speichersichere Systemprogrammierung mit Rust verhindert Datenrennen und ungültige Zeiger bereits während der Kompilierung ohne Garbage Collector. " * 2,
        "it": "I compilatori moderni trasformano il codice sorgente in rappresentazione intermedia SSA per applicare ottimizzazioni indipendenti dall'architettura. " * 2,
        "zh": "分布式系统通过一致性哈希与多副本共识算法在节点故障时依然保证高可用性与强一致性，广泛应用于现代云原生数据库架构设计之中。" * 3,
        "ja": "分散システムにおける合意アルゴリズムは、ネットワーク分断やノード障害が発生してもデータの一貫性と可用性を維持するために設計されています。" * 3,
        "ru": "Современные компиляторы используют промежуточное представление SSA для выполнения оптимизаций циклов, инлайнинга функций и распределения регистров процессора. " * 2,
        "ar": "تعتمد قواعد البيانات الموزعة على خوارزميات الإجماع والتجزئة المتسقة لضمان موثوقية البيانات واستمرارية الخدمة عند تعطل العقد في الشبكة. " * 2,
        "ko": "분산 데이터베이스 시스템은 합의 알고리즘과 선행 기입 로그를 결합하여 장애 상황에서도 트랜잭션의 원자성과 지속성을 안정적으로 보장합니다. " * 2,
    }
    for lang, text in samples.items():
        assert is_clean_prose_text(text), f"Filtro rejeitou texto limpo em {lang}"
        ids = tok.encode(text, allow_special=False)
        assert len(ids) > 0, f"Encoding vazio em {lang}"
        assert tok.decode(ids) == text, f"Round-trip falhou em {lang}"


def test_rotation_respects_max_open_streams_and_covers_all_families() -> None:
    sources = build_default_polyglot_sources("balanced")
    mixer = PolyglotEngineeringStreamMixer(sources, max_open_streams=18, seed=7)

    seen_sources: set[str] = set()
    all_families = {s.family for s in sources}
    for c_idx in range(25):
        active = mixer.select_active_sources_for_chunk(c_idx)
        assert len(active) <= 18
        active_fams = {s.family for s, _ in active}
        assert active_fams == all_families
        # Verifica que o peso total dos pilares se mantém exato (100.0) em todo chunk
        assert abs(sum(w for _, w in active) - 100.0) < 1e-4
        for s, w in active:
            seen_sources.add(s.name)
            mixer.source_states[s.name]["tokens_produced"] += int(w * 1000)

    # Após rotação por déficit, todas as 60+ sub-fontes são visitadas
    assert len(seen_sources) == len(sources)


def test_decontamination_dedup_and_o1_cursor_resume(tmp_path: Path) -> None:
    tok = _make_tiny_tokenizer()
    sources = [
        StreamSource("mock_rust", "mock", "rust", weight=50.0, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=False, lang_tag="rust", is_code=True),
        StreamSource("mock_pt", "mock", "por_Latn", weight=50.0, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text"),
    ]

    rust_rows = [
        # Contaminada (Lloavece-Eval sum_even) -> deve ser bloqueada!
        {"repo_id": "bad/repo", "file_path": "a.py", "content": "def sum_even(nums):\n    return sum(x for x in nums if x % 2 == 0)\n" * 3},
        # Contaminada por marcador extra HumanEval -> deve ser bloqueada!
        {"repo_id": "bad/repo", "file_path": "b.py", "content": "def special_humaneval_fn(x):\n    return x * 2 + 1\n" * 3},
        # Duplicada intencional (idêntica à próxima)
        {"repo_id": "ok/repo", "file_path": "c0.rs", "content": "pub fn compute_hash_zero(val: u64) -> u64 {\n    val.wrapping_mul(6364136223846793005).wrapping_add(1)\n}\n"},
        {"repo_id": "ok/repo", "file_path": "c0.rs", "content": "pub fn compute_hash_zero(val: u64) -> u64 {\n    val.wrapping_mul(6364136223846793005).wrapping_add(1)\n}\n"},
    ] + [
        {
            "repo_id": f"org/crate_{i}",
            "file_path": f"src/mod_{i}.rs",
            "content": f"pub fn worker_fn_{i}(input: usize) -> usize {{\n    let acc = input.saturating_add({i + 17});\n    acc ^ 0x5A5A\n}}\n",
        }
        for i in range(1, 80)
    ]

    pt_rows = [
        {
            "text": (
                f"Documento técnico número {i} sobre arquitetura de sistemas distribuídos, "
                f"consenso, índices em bancos de dados relacionais e observabilidade em produção."
            )
            * 2
        }
        for i in range(80)
    ]

    data_by_name = {"mock_rust": rust_rows, "mock_pt": pt_rows}

    def factory(src: StreamSource, saved: dict[str, Any] | None) -> tuple[Any, Iterator[dict[str, Any]]]:
        ds = _StatefulMockDataset(data_by_name[src.name])
        if saved and saved.get("hf_state_dict"):
            ds.load_state_dict(saved["hf_state_dict"])
        return ds, iter(ds)

    # Texto comum em inglês/português contendo 'f', 'add', 'solve', etc. NÃO deve ser bloqueado
    clean_en = "In software engineering, we solve fast addition and search problems using efficient algorithms in Rust and Go. " * 2
    assert is_clean_prose_text(clean_en)
    from lloavece.self_improve.challenges import is_contaminated
    assert is_contaminated(clean_en, extra_forbidden={"f", "add", "solve", "special_humaneval_fn"}) is False

    mixer1 = PolyglotEngineeringStreamMixer(
        sources,
        max_open_streams=4,
        seed=42,
        extra_forbidden_names={"f", "add", "solve", "special_humaneval_fn"},
        stream_factory=factory,
    )
    st1 = mixer1.build_chunk(tok, tmp_path / "c0.bin", target_tokens=2000)
    assert st1.total_tokens >= 2000
    assert st1.docs_contaminated >= 2
    assert st1.docs_duplicate >= 1
    pos_rust_after_c0 = st1.stream_state["source_states"]["mock_rust"]["hf_state_dict"]["pos"]
    pos_pt_after_c0 = st1.stream_state["source_states"]["mock_pt"]["hf_state_dict"]["pos"]
    assert pos_rust_after_c0 > 0 and pos_pt_after_c0 > 0

    # Retoma em um mixer completamente novo usando apenas o stream_state serializado!
    mixer2 = PolyglotEngineeringStreamMixer(
        sources,
        max_open_streams=4,
        seed=42,
        extra_forbidden_names={"special_humaneval_fn"},
        stream_factory=factory,
    )
    mixer2.restore_state(st1.stream_state)
    st2 = mixer2.build_chunk(tok, tmp_path / "c1.bin", target_tokens=800)
    assert st2.chunk_index == 1
    assert st2.stream_state["source_states"]["mock_rust"]["hf_state_dict"]["pos"] > pos_rust_after_c0
    assert st2.stream_state["source_states"]["mock_pt"]["hf_state_dict"]["pos"] > pos_pt_after_c0

    # Valida limite de memória do BoundedHashDedup
    dedup = BoundedHashDedup(max_items=3)
    for k in range(5):
        assert dedup.is_duplicate(f"unique text block {k}") is False
    assert len(dedup) == 3


def test_async_prefetcher_continuous_trainer_and_async_checkpoint_uploader(tmp_path: Path) -> None:
    tok = _make_tiny_tokenizer()
    sources = [
        StreamSource("mock_go", "mock", "go", weight=100.0, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="go", is_code=True),
    ]
    go_rows = [
        {
            "repo_id": f"svc/app_{i}",
            "file_path": f"pkg/handler_{i}.go",
            "content": (
                f"package pkg\n\nfunc ComputeMetric{i}(values []int) int {{\n"
                f"    total := {i}\n"
                f"    for _, v := range values {{\n"
                f"        total += v * 2\n"
                f"    }}\n"
                f"    return total\n}}\n"
            ),
        }
        for i in range(200)
    ]

    def factory(_src: StreamSource, saved: dict[str, Any] | None) -> tuple[Any, Iterator[dict[str, Any]]]:
        ds = _StatefulMockDataset(go_rows)
        if saved and saved.get("hf_state_dict"):
            ds.load_state_dict(saved["hf_state_dict"])
        return ds, iter(ds)

    mixer = PolyglotEngineeringStreamMixer(sources, max_open_streams=2, seed=99, stream_factory=factory)
    chunk_dir = tmp_path / "ram_chunks"
    ckpt_dir = tmp_path / "pretrain_ckpt"

    cfg = LloaveceConfig(
        vocab_size=tok.vocab_size,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=64,
        use_moe=True,
        n_routed_experts=4,
        n_experts_per_tok=2,
        expert_hidden_dim=64,
    )

    # Valida schedule constant_warmup
    tcfg_probe = TrainConfig(learning_rate=1e-4, min_lr=1e-5, warmup_steps=4, max_steps=10, lr_schedule="constant_warmup")
    assert _compute_lr(0, tcfg_probe) == pytest.approx(2.5e-5)
    assert _compute_lr(3, tcfg_probe) == pytest.approx(1e-4)
    assert _compute_lr(50, tcfg_probe) == pytest.approx(1e-4)

    prefetcher = AsyncChunkPrefetcher(
        mixer,
        tok,
        chunk_dir,
        chunk_tokens_fn=lambda _idx: 600,
        max_chunks=2,
        prefetch_ahead=1,
    )
    try:
        for expected_end_step in (2, 4):
            stats = prefetcher.next_chunk()
            assert stats is not None
            try:
                ds = BinaryTokenDataset(stats.bin_path, seq_len=32, vocab_size=tok.vocab_size)
                resume_from = find_latest_checkpoint(ckpt_dir)
                model = load_model_from_checkpoint(resume_from) if resume_from is not None else LloaveceModel(cfg)
                out_ckpt = train_model(
                    model,
                    ds,
                    TrainConfig(
                        output_dir=str(ckpt_dir),
                        batch_size=2,
                        grad_accum_steps=1,
                        learning_rate=1e-4,
                        warmup_steps=2,
                        max_steps=2,
                        extra_steps=2,
                        save_every=2,
                        log_every=1,
                        lr_schedule="constant_warmup",
                        gradient_checkpointing=False,
                        async_checkpoint=True,
                        keep_optimizer_in_final=True,
                    ),
                    resume_from=resume_from,
                )
                assert out_ckpt.exists()
                saved = torch.load(out_ckpt, map_location="cpu", weights_only=False)
                assert int(saved["step"]) == expected_end_step
                assert "optimizer_state" in saved
            finally:
                stats.bin_path.unlink(missing_ok=True)

        assert prefetcher.next_chunk() is None
    finally:
        prefetcher.close()

    # Nenhum .bin temporário restou no diretório RAM
    assert list(chunk_dir.glob("*.bin")) == []


def test_hardware_pretrain_profiles_and_polyglot_anchors() -> None:
    for name, expected_seq in [("a100_80", 4096), ("a100_40", 4096), ("tpu_v6e", 4096), ("l4", 2048), ("t4", 2048)]:
        prof = detect_gpu_profile(name)
        assert prof.pretrain_seq_len == expected_seq
        assert prof.pretrain_batch_size >= 1
        assert prof.pretrain_grad_accum >= 1

    assert len(CORE_PTBR_ANCHORS) >= 7
    assert len(POLYGLOT_MULTILINGUAL_ANCHORS) >= 15
    assert len(POLYGLOT_MULTILINGUAL_SMOKE_PROMPTS) >= 14
    for item in POLYGLOT_MULTILINGUAL_ANCHORS:
        msgs = item["messages"]
        assert len(msgs) == 3
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user" and msgs[1]["content"].strip()
        assert msgs[2]["role"] == "assistant" and msgs[2]["content"].strip()
