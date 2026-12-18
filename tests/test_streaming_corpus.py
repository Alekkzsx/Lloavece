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

    # Verifica que não há nomes duplicados, nsfw foi excluído e todas as novas fontes de escala trilhão existem
    names = [s.name for s in sources]
    assert len(names) == len(set(names)), "Nomes de StreamSource duplicados no catálogo!"
    assert not any(s.config == "nsfw" for s in sources), "Config 'nsfw' nunca deve estar no catálogo!"
    name_set = set(names)
    py_src = next(s for s in sources if s.name == "gh25_python")
    assert py_src.weight <= 2.0
    for req in (
        "gh25_rust",
        "gh25_cpp",
        "gh25_go",
        "gh25_zig",
        "gh25_vhdl",
        "gh25_nim",
        "gh25_typescript",
        "gh25_java",
        "gh25_kotlin",
        "gh25_swift",
        "gh25_haskell",
        "gh25_elixir",
        "gh25_verilog",
        "ud3_rust",
        "ud3_cpp",
        "ud3_go",
        "nemotron_code_v1",
        "devops_terraform",
        "devops_helm",
        "devops_dockerfile",
        "swe_rebench_prs",
        "stack_v2_prs",
        "swe_smith_traj",
        "swe_leaderboard_multi",
        "sc2_docs",
        "sc2_issues",
        "sc2_ir_rust",
        "nvidia_opencode_instruct",
        "nvidia_opencode_reasoning_0",
        "prime_synthetic_1",
        "se_crypto",
        "se_reveng",
        "se_dba",
        "se_pt_so",
        "gretel_sql",
        "megamath_web_pro",
        "finemath_3plus",
        "infiwebmath_3plus",
        "pp2_algebraic",
        "pp2_arxiv",
        "arxiv_complete_tex",
        "nvidia_openmath_cot",
        "nvidia_openmath_instruct2",
        "opc_fineweb_math",
        "finepdfs_edu_en",
        "finepdfs_en",
        "dclm_dedup_en",
        "fw2_por_Latn",
        "gigaverbo_v2_high",
        "gigaverbo_v2_med",
        "gigaverbo_v2_low",
        "gigaverbo_v2_synth",
        "gigaverbo_v1",
        "finepdfs_edu_pt",
        "finepdfs_pt",
        "brwac_pt",
        "wiki_pt",
        "fw2_spa_Latn",
        "fw2_fra_Latn",
        "fw2_deu_Latn",
        "fw2_ita_Latn",
        "fw2_cmn_Hani",
        "fw2_jpn_Jpan",
        "fw2_rus_Cyrl",
        "fw2_arb_Arab",
        "fw2_kor_Hang",
        "finepdfs_edu_es",
        "finepdfs_edu_zh",
        "finepdfs_edu_ja",
        "finepdfs_edu_ko",
    ):
        assert req in name_set, f"Fonte esperada ausente: {req}"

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

    # 9. nemotron_code (Nemotron-Code / UltraData-Stack-v3)
    s_nemo = StreamSource("nemotron_code_v1", "repo", "default", formatter="nemotron_code", text_field="content", is_code=True)
    out_nemo = format_row_for_source(
        {
            "repo": "org/engine",
            "rel_path": "src/Core/Scheduler.cs",
            "content": "public sealed class Scheduler {\n    public int Run(int jobs) => jobs * 2;\n}\n",
        },
        s_nemo,
    )
    assert out_nemo is not None and "# Repo: org/engine | File: src/Core/Scheduler.cs" in out_nemo

    # 10. stack_pr_render (18M GitHub PRs)
    s_spr = StreamSource("stack_v2_prs", "repo", "default", formatter="stack_pr_render", is_code=True)
    out_spr = format_row_for_source(
        {
            "pull_request.guid": "0xProject/protocol/pull/247",
            "render": "<pr>Title: fix race condition in swap router\nDiff: added mutex lock around state update in packages/router.ts and unit tests.</pr>",
        },
        s_spr,
    )
    assert out_spr is not None and "0xProject/protocol/pull/247" in out_spr

    # 11. swe_trajectory com schema `trajectory` + `model_patch` (SWE-rebench-leaderboard)
    out_lb = format_row_for_source(
        {
            "instance_id": "Gentleman-Programming__gentle-ai-595",
            "programming_language": "go",
            "resolved": True,
            "trajectory": [
                {"role": "user", "content": "Fix nil pointer dereference in cmd/sync.go when config path is omitted on Linux."},
                {"role": "assistant", "content": "Inspecting cmd/sync.go and adding a nil guard plus regression test in cmd/sync_test.go."},
            ],
            "model_patch": "diff --git a/cmd/sync.go b/cmd/sync.go\n+if cfg == nil { return nil }",
        },
        s_traj,
    )
    assert out_lb is not None and "| go" in out_lb and "## Final Verified Patch" in out_lb

    # 12. math_cot (OpenMathReasoning / OpenMathInstruct-2)
    s_mcot = StreamSource("nvidia_openmath_cot", "repo", "default", formatter="math_cot")
    out_mcot = format_row_for_source(
        {
            "problem": "Prove that there are infinitely many prime numbers.",
            "generated_solution": "<think>Assume finitely many primes p1..pn and consider N = p1*...*pn + 1.</think>\nTherefore infinitely many primes exist.",
        },
        s_mcot,
    )
    assert out_mcot is not None and "<|thought|>" in out_mcot and "<|/thought|>" in out_mcot

    # 13. synthetic_code_cot (OpenCodeInstruct / OpenCodeReasoning / SYNTHETIC-1)
    s_scc = StreamSource("nvidia_opencode_instruct", "repo", "train", formatter="synthetic_code_cot", is_code=True)
    assert (
        format_row_for_source(
            {"input": "Sort list", "output": "def f(x): return sorted(x) # " + "a" * 30, "average_test_score": 0.5},
            s_scc,
        )
        is None
    )
    out_scc = format_row_for_source(
        {
            "prompt": "Implement lock-free ring buffer in C++20.",
            "llm_response": "<think>Use std::atomic head/tail with acquire-release memory ordering.</think>\n```cpp\nstruct Ring {};\n```",
            "average_test_score": 1.0,
        },
        s_scc,
    )
    assert out_scc is not None and "<|thought|>" in out_scc and "std::atomic" in out_scc

    # 14. wiki_article (Wikipedia PT)
    s_wiki = StreamSource("wiki_pt", "wikimedia/wikipedia", "20231101.pt", formatter="wiki_article", lang_tag="pt")
    out_wiki = format_row_for_source(
        {
            "title": "Computação distribuída",
            "text": "A computação distribuída estuda sistemas compostos por múltiplos nós independentes que se comunicam por rede para atingir um objetivo comum com tolerância a falhas. " * 2,
        },
        s_wiki,
    )
    assert out_wiki is not None and out_wiki.startswith("# Computação distribuída\n\n")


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
    for c_idx in range(45):
        active = mixer.select_active_sources_for_chunk(c_idx)
        assert len(active) <= 18
        active_fams = {s.family for s, _ in active}
        assert active_fams == all_families
        # Verifica que o peso total dos pilares se mantém exato (100.0) em todo chunk
        assert abs(sum(w for _, w in active) - 100.0) < 1e-4
        for s, w in active:
            seen_sources.add(s.name)
            mixer.source_states[s.name]["tokens_produced"] += int(w * 1000)

    # Após rotação por déficit, todas as 120+ sub-fontes são visitadas
    assert len(seen_sources) == len(sources)


def test_hot_upgrade_preserves_old_cursors_and_smooths_new_sources() -> None:
    """Simula migração de um stream_state.json v1 em andamento no Colab para o catálogo v2 expandido."""
    sources_v2 = build_default_polyglot_sources("balanced")

    # Estado v1 simulado após 10 chunks (~250M tokens) contendo apenas um subconjunto legado de fontes
    legacy_state: dict[str, Any] = {
        "version": 1,
        "seed": 42,
        "chunk_index": 10,
        "total_tokens_built": 250_000_000,
        "tokens_by_pillar_total": {"ptbr": 30_000_000, "math_logic": 40_000_000},
        "source_states": {
            "gh25_rust": {"docs_consumed": 4200, "tokens_produced": 12_000_000, "epochs": 0, "hf_state_dict": {"shard_idx": 3, "ex_idx": 88}},
            "finemath_4plus": {"docs_consumed": 18000, "tokens_produced": 28_000_000, "epochs": 0, "hf_state_dict": {"shard_idx": 2, "ex_idx": 512}},
            "fw2_por_Latn": {"docs_consumed": 25000, "tokens_produced": 30_000_000, "epochs": 0, "hf_state_dict": {"shard_idx": 5, "ex_idx": 99}},
        },
    }

    mixer = PolyglotEngineeringStreamMixer(sources_v2, max_open_streams=18, seed=42)
    mixer.restore_state(legacy_state)

    # 1. Cursores antigos preservados bit-a-bit (sem perder nada do treino atual!)
    assert mixer.chunk_index == 10
    assert mixer.total_tokens_built == 250_000_000
    assert mixer.source_states["gh25_rust"]["docs_consumed"] == 4200
    assert mixer.source_states["gh25_rust"]["tokens_produced"] == 12_000_000
    assert mixer.source_states["gh25_rust"]["hf_state_dict"] == {"shard_idx": 3, "ex_idx": 88}
    assert mixer.source_states["gh25_rust"]["scheduling_baseline_tokens"] == 0
    assert mixer.source_states["fw2_por_Latn"]["hf_state_dict"] == {"shard_idx": 5, "ex_idx": 99}

    # 2. Fontes novas recebem scheduling_baseline_tokens > 0 proporcional ao peso da família (tokens_produced continua 0!)
    for new_name in ("nemotron_code_v1", "megamath_web_pro", "gigaverbo_v2_high", "stack_v2_prs", "finepdfs_edu_pt"):
        st = mixer.source_states[new_name]
        assert st["tokens_produced"] == 0
        assert st["docs_consumed"] == 0
        assert st["scheduling_baseline_tokens"] > 0

    # 3. Razão efetiva de `gigaverbo_v2_high` iguala a da irmã `fw2_por_Latn` (zero monopólio no próximo chunk!)
    pt_old = mixer.sources_by_name["fw2_por_Latn"]
    pt_new = mixer.sources_by_name["gigaverbo_v2_high"]
    ratio_old = mixer.source_states["fw2_por_Latn"]["tokens_produced"] / pt_old.weight
    ratio_new = mixer.source_states["gigaverbo_v2_high"]["scheduling_baseline_tokens"] / pt_new.weight
    assert ratio_new == pytest.approx(ratio_old, rel=1e-4)

    # 4. Re-exportar e restaurar novamente é idempotente (não soma baseline duas vezes)
    exported = mixer.export_state()
    assert exported["version"] == 2
    mixer_reloaded = PolyglotEngineeringStreamMixer(sources_v2, max_open_streams=18, seed=42)
    mixer_reloaded.restore_state(exported)
    assert (
        mixer_reloaded.source_states["gigaverbo_v2_high"]["scheduling_baseline_tokens"]
        == mixer.source_states["gigaverbo_v2_high"]["scheduling_baseline_tokens"]
    )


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


def test_swe_leaderboard_dict_trajectory_and_long_arxiv_docs() -> None:
    # 1. Schema real do nebius/SWE-rebench-leaderboard-trajectories (JSON dict com prompts + events)
    s_traj = StreamSource("swe_leaderboard_multi", "repo", "multilingual_2026_07", formatter="swe_trajectory", is_code=True)
    import json as _json

    traj_obj = {
        "prompts": [
            {"role": "system", "content": "You are an autonomous software engineer."},
            {"role": "user", "content": "Fix back-navigation state leak in installer/tui.go when Pi-only mode is enabled."},
        ],
        "events": [
            {"type": "tool_call", "tool": "Bash", "input": {"command": "go test ./internal/tui/..."}},
            {"type": "tool_result", "content": "FAIL TestBackNavigation: expected ScreenAgents, got ScreenPersona"},
            {"type": "assistant_message", "content": "Found the bug in model.go: previousScreen must skip ScreenPersona when piOnly is true."},
            {"type": "final_message", "content": "Applied the fix and verified all Go unit tests pass."},
        ],
    }
    out = format_row_for_source(
        {
            "instance_id": "Gentleman-Programming__gentle-ai-595",
            "programming_language": "go",
            "resolved": 1,
            "trajectory": _json.dumps(traj_obj),
            "model_patch": "diff --git a/internal/tui/model.go b/internal/tui/model.go\n+if m.piOnly { return ScreenAgents }",
        },
        s_traj,
    )
    assert out is not None
    assert "<|user|>" in out
    assert "<|tool_call|>" in out
    assert "<|tool_result|>" in out
    assert "<|assistant|>" in out
    assert "## Final Verified Patch" in out

    # 2. Paper ArXiv / PDF limpo com >120.000 caracteres agora é aceito (antes era rejeitado por max_chars=80K)
    long_paper = "\n".join(
        f"Theorem {i}: Let M be a smooth manifold with curvature tensor R_{i} satisfying the Bianchi identity in section {i}."
        for i in range(1300)
    )
    assert len(long_paper) > 120_000
    assert is_clean_prose_text(long_paper)
    s_arxiv = StreamSource("arxiv_complete_tex", "repo", "paper_text", formatter="plain_text", text_field="text")
    assert format_row_for_source({"text": long_paper}, s_arxiv) is not None


def test_exact_token_budget_with_extreme_doc_length_disparity(tmp_path: Path) -> None:
    """Garante equilíbrio exato dos 6 pilares mesmo com 100x de disparidade no tamanho dos docs e 80% de filtro."""
    tok = _make_tiny_tokenizer()
    sources = [
        StreamSource("s_code", "mock", "rust", weight=26.0, pillar="code_polyglot", family="f_code", formatter="github_code", text_field="content", apply_fim=False, lang_tag="rust", is_code=True),
        StreamSource("s_swe", "mock", "traj", weight=16.0, pillar="swe_engineering", family="f_swe", formatter="swe_trajectory", is_code=True),
        StreamSource("s_math", "mock", "arxiv", weight=16.0, pillar="math_logic", family="f_math", formatter="plain_text", text_field="text"),
        StreamSource("s_en", "mock", "en", weight=15.0, pillar="general_en", family="f_en", formatter="plain_text", text_field="text"),
        StreamSource("s_pt", "mock", "pt", weight=12.0, pillar="ptbr", family="f_pt", formatter="plain_text", text_field="text"),
        StreamSource("s_world", "mock", "ja", weight=15.0, pillar="world_languages", family="f_world", formatter="plain_text", text_field="text"),
    ]

    import json as _json

    # Docs curtos (~80-150 tokens) para code, en e pt
    code_rows = [
        {"repo_id": f"org/r{i}", "file_path": f"src/f{i}.rs", "content": f"pub fn calc_{i}(x: i64) -> i64 {{\n    let y = x * {i + 3};\n    y + 7\n}}\n"}
        for i in range(500)
    ]
    en_rows = [
        {"text": f"Distributed storage article {i}: B-trees and write-ahead logging guarantee durable ACID transactions across replicas in modern databases."}
        for i in range(500)
    ]
    pt_rows = [
        {"text": f"Artigo técnico {i} em português sobre engenharia de compiladores, alocação de registradores e otimização de código de sistemas distribuídos."}
        for i in range(500)
    ]
    # SWE com 80% de docs filtrados (resolved=0) e 20% aceitos (schema dict real)
    swe_rows = []
    for i in range(600):
        swe_rows.append(
            {
                "instance_id": f"org__repo-{i}",
                "programming_language": "go",
                "resolved": 1 if (i % 5 == 0) else 0,
                "trajectory": _json.dumps(
                    {
                        "prompts": [{"role": "user", "content": f"Resolve concurrency bug #{i} in worker pool scheduler."}],
                        "events": [
                            {"type": "tool_call", "tool": "Bash", "input": {"command": f"go test -race ./... # {i}"}},
                            {"type": "tool_result", "content": f"DATA RACE detected on worker_{i}.go line {i + 10}"},
                            {"type": "final_message", "content": f"Added mutex synchronization to worker_{i}.go and verified clean race test."},
                        ],
                    }
                ),
            }
        )
    # Math ArXiv GIGANTE (>110.000 chars cada doc!)
    math_rows = [
        {
            "text": "\n".join(
                f"Lemma {i}.{j}: Consider the spectral sequence E_{j} converging to cohomology H^{j}(X_{i}, Q) with exact differential d_{j}."
                for j in range(950)
            )
        }
        for i in range(20)
    ]
    # World Languages PDF GIGANTE (~15.000+ tokens/doc em caracteres CJK multi-byte!)
    world_rows = [
        {
            "text": "\n".join(
                f"第{i}章・第{j}節：分散システムと合意アルゴリズム（Raft・Paxos）の安全性と活性に関する形式的証明および耐障害性設計。"
                for j in range(180)
            )
        }
        for i in range(30)
    ]

    data_map = {
        "s_code": code_rows,
        "s_swe": swe_rows,
        "s_math": math_rows,
        "s_en": en_rows,
        "s_pt": pt_rows,
        "s_world": world_rows,
    }

    def factory(src: StreamSource, saved: dict[str, Any] | None) -> tuple[Any, Iterator[dict[str, Any]]]:
        ds = _StatefulMockDataset(data_map[src.name])
        if saved and saved.get("hf_state_dict"):
            ds.load_state_dict(saved["hf_state_dict"])
        return ds, iter(ds)

    mixer = PolyglotEngineeringStreamMixer(sources, max_open_streams=18, seed=123, stream_factory=factory)
    stats = mixer.build_chunk(tok, tmp_path / "balanced_chunk.bin", target_tokens=60_000)

    assert len(stats.active_sources) == 6
    expected = {
        "code_polyglot": 26.0,
        "swe_engineering": 16.0,
        "math_logic": 16.0,
        "general_en": 15.0,
        "ptbr": 12.0,
        "world_languages": 15.0,
    }
    for pillar, target_pct in expected.items():
        actual_pct = stats.tokens_by_pillar.get(pillar, 0) / stats.total_tokens * 100.0
        assert abs(actual_pct - target_pct) <= 2.5, (
            f"Pilar '{pillar}' fora do alvo: obtido={actual_pct:.2f}% vs esperado={target_pct:.2f}%"
        )


def test_fallback_source_preserves_pillar_weight_on_failure(tmp_path: Path) -> None:
    """Se uma fonte falhar ao abrir (ex.: HTTP 503), outra da mesma família assume o peso exato."""
    tok = _make_tiny_tokenizer()
    sources = [
        StreamSource("broken_pt", "mock", "pt1", weight=30.0, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text"),
        StreamSource("healthy_pt", "mock", "pt2", weight=20.0, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text"),
        StreamSource("healthy_en", "mock", "en1", weight=50.0, pillar="general_en", family="general_en", formatter="plain_text", text_field="text"),
    ]

    pt_rows = [
        {"text": f"Texto educacional em português número {i} sobre bancos de dados, redes de computadores e sistemas operacionais modernos."}
        for i in range(300)
    ]
    en_rows = [
        {"text": f"Educational English article number {i} covering distributed consensus, compiler design, and memory safety in systems engineering."}
        for i in range(300)
    ]

    def factory(src: StreamSource, saved: dict[str, Any] | None) -> tuple[Any, Iterator[dict[str, Any]]]:
        if src.name == "broken_pt":
            raise ConnectionError("Simulated HF HTTP 503")
        ds = _StatefulMockDataset(pt_rows if src.name == "healthy_pt" else en_rows)
        if saved and saved.get("hf_state_dict"):
            ds.load_state_dict(saved["hf_state_dict"])
        return ds, iter(ds)

    # max_open_streams=2 garante 1 slot para lang_pt (tenta broken_pt primeiro) e 1 para general_en
    mixer = PolyglotEngineeringStreamMixer(sources, max_open_streams=2, seed=7, stream_factory=factory)
    stats = mixer.build_chunk(tok, tmp_path / "fallback_chunk.bin", target_tokens=20_000)

    assert "healthy_pt" in stats.active_sources
    assert "healthy_en" in stats.active_sources
    pt_pct = stats.tokens_by_pillar.get("ptbr", 0) / stats.total_tokens * 100.0
    en_pct = stats.tokens_by_pillar.get("general_en", 0) / stats.total_tokens * 100.0
    assert abs(pt_pct - 50.0) <= 2.5, f"PT-BR após fallback fora do alvo: {pt_pct:.2f}%"
    assert abs(en_pct - 50.0) <= 2.5, f"EN após fallback fora do alvo: {en_pct:.2f}%"


def test_smoke_batch_calling_pattern_matches_engine_signature(tmp_path: Path) -> None:
    """Garante que a chamada em lotes de chat_prompts_batch no marco 500M bate com LloaveceEngine."""
    from lloavece.prompts import CHAT_SYSTEM_PROMPT
    from lloavece.runtime.engine import LloaveceEngine
    from lloavece.train.export import export_model
    from lloavece.train.trainer import save_checkpoint

    tok = _make_tiny_tokenizer()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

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
    ckpt_path = tmp_path / "m.pt"
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    save_checkpoint(ckpt_path, model, opt, step=1, loss=0.0, include_optimizer=False)

    export_dir = tmp_path / "fp16"
    export_model(ckpt_path, tok_path, export_dir, precision="fp16")
    eng = LloaveceEngine(export_dir, device="cpu")

    prompts = [
        [{"role": "system", "content": CHAT_SYSTEM_PROMPT}, {"role": "user", "content": p}]
        for _, p in POLYGLOT_MULTILINGUAL_SMOKE_PROMPTS[:3]
    ]
    grouped = eng.chat_prompts_batch(prompts, samples_per_prompt=1, max_new_tokens=8, temperature=0.0)
    assert len(grouped) == 3
    assert all(isinstance(g, list) and len(g) == 1 and isinstance(g[0], str) for g in grouped)
