"""Motor de pré-treinamento contínuo em streaming poliglota (32+ linguagens SWE + 11 idiomas).

Características principais:
- 6 pilares balanceados (100% públicos, non-gated, Parquet nativo no Hugging Face):
  1. Código Poliglota Total (26%): 32 linguagens (Sistemas/Hardware, Web, Enterprise/Mobile,
     Funcional/Dados, Infra/DevOps/IaC) via github-code-2025-language-split + stack-v3-devops.
  2. Engenharia de Software Real (16%): 101M artigos/docs técnicos, algoritmos multi-linguagem,
     126K Pull Requests com diffs/testes, 24K trajetórias agênticas, StackExchange 2025
     (Arquitetura, Segurança, DBA, DevOps, Linux, CS, Code Review), SQL e Codeforces CoT.
  3. Matemática & Raciocínio Formal (16%): finemath-4plus, infiwebmath-4plus, open-web-math.
  4. Conhecimento Geral & Ciência EN (15%): fineweb-edu (~1,3T tokens) + cosmopedia-v2.
  5. Português Nativo PT-BR / PT (12%): fineweb-2 (por_Latn).
  6. 9 Principais Idiomas Globais (15%): ES, ZH, FR, DE, JA, RU, IT, AR, KO (fineweb-2).
- Rotação controlada de sub-fontes (`<= max_open_streams` conexões HTTP simultâneas por chunk)
  garantindo cobertura de todas as 50+ fontes sem estourar rate-limit do HF Hub.
- Persistência de cursor O(1) via `IterableDataset.state_dict()` + fallback `docs_consumed`.
- Double-buffering assíncrono em System RAM (`/dev/shm`) via `AsyncChunkPrefetcher`.
- Descontaminação estrita (Lloavece-Eval, MBPP, HumanEval) + deduplicação cross-chunk em RAM.
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
import hashlib
import html
import json
import os
from pathlib import Path
import queue
import random
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from lloavece.self_improve.challenges import is_contaminated
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import apply_fim_transform, is_high_quality_code


_HTML_PRE_CODE_RE = re.compile(r"<pre[^>]*><code[^>]*>(.*?)</code></pre>", re.DOTALL | re.IGNORECASE)
_HTML_CODE_RE = re.compile(r"<code[^>]*>(.*?)</code>", re.DOTALL | re.IGNORECASE)
_HTML_BR_RE = re.compile(r"<(?:br|/p|/div|/li|/h[1-6])\s*/?>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_MULTI_NL_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class StreamSource:
    """Especificação declarativa de uma fonte Parquet em streaming."""

    name: str
    repo_id: str
    config: str | None = None
    split: str = "train"
    weight: float = 1.0
    pillar: str = "code_polyglot"
    family: str = "code_systems"
    formatter: str = "plain_text"
    text_field: str = "text"
    apply_fim: bool = False
    fim_rate: float = 0.35
    min_int_score: int | None = None
    min_lang_score: float | None = None
    lang_tag: str = ""
    is_code: bool = False


def build_default_polyglot_sources(preset: str = "balanced") -> list[StreamSource]:
    """Retorna o catálogo verificado dos 6 pilares (soma de pesos = 100.0).

    Presets suportados:
    - `balanced`: 26% Código Poliglota · 16% SWE Real · 16% Matemática · 15% Ciência EN · 12% PT-BR · 15% 9 Idiomas.
    - `swe_extreme`: reforça Código Poliglota + SWE Real (54% total) mantendo Matemática e 11 idiomas.
    - `multilingual_heavy`: reforça PT-BR + 9 Idiomas Globais + Conhecimento Geral (52% total).
    """
    gh = "hasankursun/github-code-2025-language-split"
    ud3 = "openbmb/UltraData-Stack-v3-L2"
    devops_repo = "Helmcode/stack-v3-devops"
    sc2_extras = "bigcode/starcoder2data-extras"
    se_repo = "HuggingFaceTB/stackexchange_2025_md"
    fw2 = "HuggingFaceFW/fineweb-2"
    fpdf_edu = "HuggingFaceFW/finepdfs-edu"
    fpdf_all = "HuggingFaceFW/finepdfs"
    gv2 = "Polygl0t/gigaverbo-v2"

    sources: list[StreamSource] = [
        # =====================================================================
        # PILAR 1: CÓDIGO POLIGLOTA TOTAL (26.0%) — ~1,4T+ tokens (42+ langs + Nemotron + UltraData + DevOps)
        # =====================================================================
        # Família 1A: Sistemas, Baixo Nível & Hardware RTL (6.30%)
        StreamSource("gh25_rust", gh, "rust", weight=1.00, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="rust", is_code=True),
        StreamSource("gh25_cpp", gh, "cpp", weight=0.95, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="cpp", is_code=True),
        StreamSource("gh25_c", gh, "c", weight=0.85, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="c", is_code=True),
        StreamSource("gh25_go", gh, "go", weight=0.90, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="go", is_code=True),
        StreamSource("gh25_zig", gh, "zig", weight=0.35, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="zig", is_code=True),
        StreamSource("gh25_assembly", gh, "assembly", weight=0.30, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="assembly", is_code=True),
        StreamSource("gh25_systemverilog", gh, "systemverilog", weight=0.25, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="systemverilog", is_code=True),
        StreamSource("gh25_verilog", gh, "verilog", weight=0.25, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="verilog", is_code=True),
        StreamSource("gh25_vhdl", gh, "vhdl", weight=0.15, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="vhdl", is_code=True),
        StreamSource("gh25_nim", gh, "nim", weight=0.15, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="nim", is_code=True),
        StreamSource("gh25_objective_c", gh, "objective_c", weight=0.10, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="objective-c", is_code=True),
        StreamSource("gh25_objective_cpp", gh, "objective_cpp", weight=0.10, pillar="code_polyglot", family="code_systems", formatter="github_code", text_field="content", apply_fim=True, lang_tag="objective-cpp", is_code=True),
        StreamSource("ud3_rust", ud3, "default", split="rust", weight=0.35, pillar="code_polyglot", family="code_systems", formatter="nemotron_code", text_field="content", apply_fim=True, lang_tag="rust", is_code=True),
        StreamSource("ud3_cpp", ud3, "default", split="cpp", weight=0.30, pillar="code_polyglot", family="code_systems", formatter="nemotron_code", text_field="content", apply_fim=True, lang_tag="cpp", is_code=True),
        StreamSource("ud3_go", ud3, "default", split="go", weight=0.30, pillar="code_polyglot", family="code_systems", formatter="nemotron_code", text_field="content", apply_fim=True, lang_tag="go", is_code=True),
        # Família 1B: Web & Full-Stack Moderno (5.00%)
        StreamSource("gh25_typescript", gh, "typescript", weight=1.60, pillar="code_polyglot", family="code_web", formatter="github_code", text_field="content", apply_fim=True, lang_tag="typescript", is_code=True),
        StreamSource("gh25_javascript", gh, "javascript", weight=1.20, pillar="code_polyglot", family="code_web", formatter="github_code", text_field="content", apply_fim=True, lang_tag="javascript", is_code=True),
        StreamSource("gh25_html", gh, "html", weight=0.55, pillar="code_polyglot", family="code_web", formatter="github_code", text_field="content", apply_fim=True, lang_tag="html", is_code=True),
        StreamSource("gh25_css", gh, "css", weight=0.55, pillar="code_polyglot", family="code_web", formatter="github_code", text_field="content", apply_fim=True, lang_tag="css", is_code=True),
        StreamSource("gh25_vue", gh, "vue", weight=0.40, pillar="code_polyglot", family="code_web", formatter="github_code", text_field="content", apply_fim=True, lang_tag="vue", is_code=True),
        StreamSource("gh25_svelte", gh, "svelte", weight=0.40, pillar="code_polyglot", family="code_web", formatter="github_code", text_field="content", apply_fim=True, lang_tag="svelte", is_code=True),
        StreamSource("ud3_javascript", ud3, "default", split="javascript", weight=0.30, pillar="code_polyglot", family="code_web", formatter="nemotron_code", text_field="content", apply_fim=True, lang_tag="javascript", is_code=True),
        # Família 1C: Enterprise, Backend & Mobile (4.90%)
        StreamSource("gh25_java", gh, "java", weight=0.95, pillar="code_polyglot", family="code_enterprise", formatter="github_code", text_field="content", apply_fim=True, lang_tag="java", is_code=True),
        StreamSource("gh25_csharp", gh, "csharp", weight=0.80, pillar="code_polyglot", family="code_enterprise", formatter="github_code", text_field="content", apply_fim=True, lang_tag="csharp", is_code=True),
        StreamSource("gh25_kotlin", gh, "kotlin", weight=0.65, pillar="code_polyglot", family="code_enterprise", formatter="github_code", text_field="content", apply_fim=True, lang_tag="kotlin", is_code=True),
        StreamSource("gh25_swift", gh, "swift", weight=0.60, pillar="code_polyglot", family="code_enterprise", formatter="github_code", text_field="content", apply_fim=True, lang_tag="swift", is_code=True),
        StreamSource("gh25_dart", gh, "dart", weight=0.40, pillar="code_polyglot", family="code_enterprise", formatter="github_code", text_field="content", apply_fim=True, lang_tag="dart", is_code=True),
        StreamSource("gh25_php", gh, "php", weight=0.35, pillar="code_polyglot", family="code_enterprise", formatter="github_code", text_field="content", apply_fim=True, lang_tag="php", is_code=True),
        StreamSource("gh25_ruby", gh, "ruby", weight=0.30, pillar="code_polyglot", family="code_enterprise", formatter="github_code", text_field="content", apply_fim=True, lang_tag="ruby", is_code=True),
        StreamSource("gh25_groovy", gh, "groovy", weight=0.10, pillar="code_polyglot", family="code_enterprise", formatter="github_code", text_field="content", apply_fim=True, lang_tag="groovy", is_code=True),
        StreamSource("gh25_gradle", gh, "gradle", weight=0.10, pillar="code_polyglot", family="code_enterprise", formatter="github_code", text_field="content", apply_fim=False, lang_tag="gradle", is_code=True),
        StreamSource("ud3_java", ud3, "default", split="java", weight=0.25, pillar="code_polyglot", family="code_enterprise", formatter="nemotron_code", text_field="content", apply_fim=True, lang_tag="java", is_code=True),
        StreamSource("ud3_csharp", ud3, "default", split="csharp", weight=0.20, pillar="code_polyglot", family="code_enterprise", formatter="nemotron_code", text_field="content", apply_fim=True, lang_tag="csharp", is_code=True),
        StreamSource("ud3_php", ud3, "default", split="php", weight=0.10, pillar="code_polyglot", family="code_enterprise", formatter="nemotron_code", text_field="content", apply_fim=True, lang_tag="php", is_code=True),
        StreamSource("ud3_ruby", ud3, "default", split="ruby", weight=0.10, pillar="code_polyglot", family="code_enterprise", formatter="nemotron_code", text_field="content", apply_fim=True, lang_tag="ruby", is_code=True),
        # Família 1D: Dados, Funcional, Scripting & Smart Contracts (4.00%)
        StreamSource("gh25_python", gh, "python", weight=1.00, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="python", is_code=True),
        StreamSource("gh25_sql", gh, "sql", weight=0.60, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="sql", is_code=True),
        StreamSource("gh25_scala", gh, "scala", weight=0.30, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="scala", is_code=True),
        StreamSource("gh25_haskell", gh, "haskell", weight=0.30, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="haskell", is_code=True),
        StreamSource("gh25_elixir", gh, "elixir", weight=0.30, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="elixir", is_code=True),
        StreamSource("gh25_julia", gh, "julia", weight=0.25, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="julia", is_code=True),
        StreamSource("gh25_r", gh, "r", weight=0.15, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="r", is_code=True),
        StreamSource("gh25_lua", gh, "lua", weight=0.20, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="lua", is_code=True),
        StreamSource("gh25_solidity", gh, "solidity", weight=0.15, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="solidity", is_code=True),
        StreamSource("gh25_ocaml", gh, "ocaml", weight=0.10, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="ocaml", is_code=True),
        StreamSource("gh25_clojure", gh, "clojure", weight=0.10, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="clojure", is_code=True),
        StreamSource("gh25_erlang", gh, "erlang", weight=0.10, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="erlang", is_code=True),
        StreamSource("gh25_fsharp", gh, "fsharp", weight=0.10, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="fsharp", is_code=True),
        StreamSource("gh25_crystal", gh, "crystal", weight=0.05, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="crystal", is_code=True),
        StreamSource("gh25_perl", gh, "perl", weight=0.05, pillar="code_polyglot", family="code_data_fp", formatter="github_code", text_field="content", apply_fim=True, lang_tag="perl", is_code=True),
        StreamSource("ud3_python", ud3, "default", split="python", weight=0.15, pillar="code_polyglot", family="code_data_fp", formatter="nemotron_code", text_field="content", apply_fim=True, lang_tag="python", is_code=True),
        StreamSource("ud3_r", ud3, "default", split="r", weight=0.10, pillar="code_polyglot", family="code_data_fp", formatter="nemotron_code", text_field="content", apply_fim=True, lang_tag="r", is_code=True),
        # Família 1E: Infra, Build, Shell & DevOps / IaC (3.00%)
        StreamSource("gh25_shell", gh, "shell", weight=0.45, pillar="code_polyglot", family="code_devops", formatter="github_code", text_field="content", apply_fim=True, lang_tag="shell", is_code=True),
        StreamSource("gh25_dockerfile", gh, "dockerfile", weight=0.30, pillar="code_polyglot", family="code_devops", formatter="github_code", text_field="content", apply_fim=True, lang_tag="dockerfile", is_code=True),
        StreamSource("gh25_yaml", gh, "yaml", weight=0.25, pillar="code_polyglot", family="code_devops", formatter="github_code", text_field="content", apply_fim=False, lang_tag="yaml", is_code=True),
        StreamSource("gh25_makefile", gh, "makefile", weight=0.25, pillar="code_polyglot", family="code_devops", formatter="github_code", text_field="content", apply_fim=False, lang_tag="makefile", is_code=True),
        StreamSource("gh25_powershell", gh, "powershell", weight=0.20, pillar="code_polyglot", family="code_devops", formatter="github_code", text_field="content", apply_fim=True, lang_tag="powershell", is_code=True),
        StreamSource("gh25_toml", gh, "toml", weight=0.15, pillar="code_polyglot", family="code_devops", formatter="github_code", text_field="content", apply_fim=False, lang_tag="toml", is_code=True),
        StreamSource("devops_terraform", devops_repo, "terraform_module", weight=0.30, pillar="code_polyglot", family="code_devops", formatter="devops_unit", lang_tag="terraform", is_code=True),
        StreamSource("devops_helm", devops_repo, "helm_chart", weight=0.25, pillar="code_polyglot", family="code_devops", formatter="devops_unit", lang_tag="helm", is_code=True),
        StreamSource("devops_compose", devops_repo, "compose", weight=0.20, pillar="code_polyglot", family="code_devops", formatter="devops_unit", lang_tag="docker-compose", is_code=True),
        StreamSource("devops_ansible", devops_repo, "ansible_role", weight=0.15, pillar="code_polyglot", family="code_devops", formatter="devops_unit", lang_tag="ansible", is_code=True),
        StreamSource("devops_k8s", devops_repo, "manifest_set", weight=0.15, pillar="code_polyglot", family="code_devops", formatter="devops_unit", lang_tag="kubernetes", is_code=True),
        StreamSource("devops_workflow", devops_repo, "workflow", weight=0.15, pillar="code_polyglot", family="code_devops", formatter="devops_unit", lang_tag="ci-cd", is_code=True),
        StreamSource("devops_dockerfile", devops_repo, "dockerfile", weight=0.10, pillar="code_polyglot", family="code_devops", formatter="devops_unit", lang_tag="dockerfile", is_code=True),
        StreamSource("ud3_shell", ud3, "default", split="shell", weight=0.10, pillar="code_polyglot", family="code_devops", formatter="nemotron_code", text_field="content", apply_fim=True, lang_tag="shell", is_code=True),
        # Família 1F: Código Poliglota Massivo 2.5TB Nemotron (2.80%)
        StreamSource("nemotron_code_v1", "jordangong/Nemotron-Pretraining-Code-v1-Real", "default", split="train", weight=2.80, pillar="code_polyglot", family="code_massive_polyglot", formatter="nemotron_code", text_field="content", apply_fim=True, is_code=True),

        # =====================================================================
        # PILAR 2: ENGENHARIA DE SOFTWARE REAL (16.0%) — ~565B–600B tokens
        # =====================================================================
        # Família 2A: Docs, Issues, Compiladores LLVM IR & Arquitetura (5.20%)
        StreamSource("opc_fineweb_code", "OpenCoder-LLM/opc-fineweb-code-corpus", "default", weight=3.20, pillar="swe_engineering", family="swe_docs", formatter="plain_text", text_field="text", is_code=False),
        StreamSource("sc2_docs", sc2_extras, "documentation", weight=0.80, pillar="swe_engineering", family="swe_docs", formatter="plain_text", text_field="content", is_code=False),
        StreamSource("sc2_issues", sc2_extras, "issues", weight=0.50, pillar="swe_engineering", family="swe_docs", formatter="plain_text", text_field="content", is_code=False),
        StreamSource("sc2_ir_cpp", sc2_extras, "ir_cpp", weight=0.20, pillar="swe_engineering", family="swe_docs", formatter="plain_text", text_field="content", is_code=True),
        StreamSource("sc2_ir_rust", sc2_extras, "ir_rust", weight=0.20, pillar="swe_engineering", family="swe_docs", formatter="plain_text", text_field="content", is_code=True),
        StreamSource("sc2_ir_python", sc2_extras, "ir_python", weight=0.15, pillar="swe_engineering", family="swe_docs", formatter="plain_text", text_field="content", is_code=True),
        StreamSource("sc2_ir_lowres", sc2_extras, "ir_low_resource", weight=0.15, pillar="swe_engineering", family="swe_docs", formatter="plain_text", text_field="content", is_code=True),
        # Família 2B: Algoritmos, Raciocínio de Código & Verificação (3.30%)
        StreamSource("opc_algo", "OpenCoder-LLM/opc-annealing-corpus", "algorithmic_corpus", weight=0.90, pillar="swe_engineering", family="swe_algo_code", formatter="plain_text", text_field="text", apply_fim=False, is_code=True),
        StreamSource("opc_snippet", "OpenCoder-LLM/opc-annealing-corpus", "synthetic_code_snippet", weight=0.60, pillar="swe_engineering", family="swe_algo_code", formatter="plain_text", text_field="text", apply_fim=True, is_code=True),
        StreamSource("opc_qa", "OpenCoder-LLM/opc-annealing-corpus", "synthetic_qa", weight=0.60, pillar="swe_engineering", family="swe_algo_code", formatter="plain_text", text_field="text", is_code=False),
        StreamSource("nvidia_opencode_instruct", "nvidia/OpenCodeInstruct", "train", split="train", weight=0.45, pillar="swe_engineering", family="swe_algo_code", formatter="synthetic_code_cot", is_code=True),
        StreamSource("nvidia_opencode_reasoning_0", "nvidia/OpenCodeReasoning", "split_0", split="split_0", weight=0.25, pillar="swe_engineering", family="swe_algo_code", formatter="synthetic_code_cot", is_code=True),
        StreamSource("nvidia_opencode_reasoning_1", "nvidia/OpenCodeReasoning", "split_1", split="split_1", weight=0.20, pillar="swe_engineering", family="swe_algo_code", formatter="synthetic_code_cot", is_code=True),
        StreamSource("prime_synthetic_1", "PrimeIntellect/SYNTHETIC-1", "default", split="train", weight=0.30, pillar="swe_engineering", family="swe_algo_code", formatter="synthetic_code_cot", is_code=True),
        # Família 2C: 18M Pull Requests Reais + Trajetórias Agênticas SWE (4.00%)
        StreamSource("swe_rebench_prs", "nebius/SWE-rebench-V2-PRs", "default", weight=0.70, pillar="swe_engineering", family="swe_prs_agents", formatter="swe_pr", is_code=True),
        StreamSource("swe_smith_traj", "SWE-bench/SWE-smith-trajectories", "default", split="tool", weight=0.40, pillar="swe_engineering", family="swe_prs_agents", formatter="swe_trajectory", is_code=True),
        StreamSource("codeforces_cot", "open-r1/codeforces-cots", "solutions_w_editorials_decontaminated", weight=0.40, pillar="swe_engineering", family="swe_prs_agents", formatter="codeforces_cot", is_code=True),
        StreamSource("opc_mceval", "OpenCoder-LLM/opc-sft-stage2", "mceval_instruct", weight=0.25, pillar="swe_engineering", family="swe_prs_agents", formatter="opc_sft", is_code=True),
        StreamSource("opc_package", "OpenCoder-LLM/opc-sft-stage2", "package_instruct", weight=0.25, pillar="swe_engineering", family="swe_prs_agents", formatter="opc_sft", is_code=True),
        StreamSource("stack_v2_prs", "jordangong/the-stack-v2-pr-before-subsampling", "default", split="train", weight=1.40, pillar="swe_engineering", family="swe_prs_agents", formatter="stack_pr_render", is_code=True),
        StreamSource("swe_leaderboard_multi", "nebius/SWE-rebench-leaderboard-trajectories", "multilingual_2026_07", split="train", weight=0.35, pillar="swe_engineering", family="swe_prs_agents", formatter="swe_trajectory", is_code=True),
        StreamSource("swe_leaderboard_py", "nebius/SWE-rebench-leaderboard-trajectories", "python_spring2026", split="train", weight=0.15, pillar="swe_engineering", family="swe_prs_agents", formatter="swe_trajectory", is_code=True),
        StreamSource("sc2_kaggle", sc2_extras, "kaggle", weight=0.10, pillar="swe_engineering", family="swe_prs_agents", formatter="plain_text", text_field="content", is_code=True),
        # Família 2D: StackExchange 2025 Multilíngue & Eng. + SQL (3.50%)
        StreamSource("se_stackoverflow", se_repo, "stackoverflow.com", weight=0.45, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_softeng", se_repo, "softwareengineering.stackexchange.com", weight=0.30, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_crypto", se_repo, "crypto.stackexchange.com", weight=0.15, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_reveng", se_repo, "reverseengineering.stackexchange.com", weight=0.15, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_dba", se_repo, "dba.stackexchange.com", weight=0.25, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_serverfault", se_repo, "serverfault.com", weight=0.20, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_devops", se_repo, "devops.stackexchange.com", weight=0.15, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_cs", se_repo, "cs.stackexchange.com", weight=0.15, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_unix", se_repo, "unix.stackexchange.com", weight=0.15, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_codereview", se_repo, "codereview.stackexchange.com", weight=0.10, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("gretel_sql", "gretelai/synthetic_text_to_sql", "default", weight=0.25, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="text_to_sql", is_code=True),
        StreamSource("se_pt_so", se_repo, "pt.stackoverflow.com", weight=0.20, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md", lang_tag="pt"),
        StreamSource("se_es_so", se_repo, "es.stackoverflow.com", weight=0.10, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md", lang_tag="es"),
        StreamSource("se_ja_so", se_repo, "ja.stackoverflow.com", weight=0.10, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md", lang_tag="ja"),
        StreamSource("se_ru_so", se_repo, "ru.stackoverflow.com", weight=0.10, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md", lang_tag="ru"),
        StreamSource("se_ai", se_repo, "ai.stackexchange.com", weight=0.15, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_datascience", se_repo, "datascience.stackexchange.com", weight=0.15, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_electronics", se_repo, "electronics.stackexchange.com", weight=0.10, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_neteng", se_repo, "networkengineering.stackexchange.com", weight=0.10, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_langdev", se_repo, "langdev.stackexchange.com", weight=0.10, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),
        StreamSource("se_scicomp", se_repo, "scicomp.stackexchange.com", weight=0.10, pillar="swe_engineering", family="swe_stackexchange_sql", formatter="stackexchange_md"),

        # =====================================================================
        # PILAR 3: MATEMÁTICA, PROVAS FORMAIS & ARXIV (16.0%) — ~395B tokens
        # =====================================================================
        # Família 3A: Matemática Web Curada & Algebraic Stack (11.50%)
        StreamSource("finemath_4plus", "HuggingFaceTB/finemath", "finemath-4plus", weight=2.80, pillar="math_logic", family="math_core", formatter="plain_text", text_field="text", min_int_score=4),
        StreamSource("infiwebmath_4plus", "HuggingFaceTB/finemath", "infiwebmath-4plus", weight=2.00, pillar="math_logic", family="math_core", formatter="plain_text", text_field="text", min_int_score=4),
        StreamSource("open_web_math", "open-web-math/open-web-math", "default", weight=1.20, pillar="math_logic", family="math_core", formatter="plain_text", text_field="text"),
        StreamSource("megamath_web_pro", "OctoThinker/MegaMath-Web-Pro-Max", "default", weight=2.50, pillar="math_logic", family="math_core", formatter="plain_text", text_field="text"),
        StreamSource("finemath_3plus", "HuggingFaceTB/finemath", "finemath-3plus", weight=1.00, pillar="math_logic", family="math_core", formatter="plain_text", text_field="text", min_int_score=3),
        StreamSource("infiwebmath_3plus", "HuggingFaceTB/finemath", "infiwebmath-3plus", weight=0.80, pillar="math_logic", family="math_core", formatter="plain_text", text_field="text", min_int_score=3),
        StreamSource("opc_fineweb_math", "OpenCoder-LLM/opc-fineweb-math-corpus", "default", weight=0.50, pillar="math_logic", family="math_core", formatter="plain_text", text_field="text"),
        StreamSource("pp2_algebraic", "lehduong/proof-pile-2", "algebraic-stack", weight=0.70, pillar="math_logic", family="math_core", formatter="plain_text", text_field="text"),
        # Família 3B: Raciocínio Matemático Olímpico CoT & Papers ArXiv LaTeX (4.50%)
        StreamSource("nvidia_openmath_cot", "nvidia/OpenMathReasoning", "default", split="cot", weight=1.10, pillar="math_logic", family="math_reasoning_arxiv", formatter="math_cot"),
        StreamSource("nvidia_openmath_tir", "nvidia/OpenMathReasoning", "default", split="tir", weight=0.70, pillar="math_logic", family="math_reasoning_arxiv", formatter="math_cot"),
        StreamSource("nvidia_openmath_instruct2", "nvidia/OpenMathInstruct-2", "default", split="train", weight=0.70, pillar="math_logic", family="math_reasoning_arxiv", formatter="math_cot"),
        StreamSource("arxiv_complete_tex", "secemp9/arxiv-complete", "paper_text", split="train", weight=1.20, pillar="math_logic", family="math_reasoning_arxiv", formatter="plain_text", text_field="text"),
        StreamSource("pp2_arxiv", "lehduong/proof-pile-2", "arxiv", split="train", weight=0.80, pillar="math_logic", family="math_reasoning_arxiv", formatter="plain_text", text_field="text"),

        # =====================================================================
        # PILAR 4: CONHECIMENTO GERAL, CIÊNCIA & PDFs EN (15.0%) — ~3,5T+ tokens
        # =====================================================================
        StreamSource("fineweb_edu", "HuggingFaceFW/fineweb-edu", "default", weight=6.50, pillar="general_en", family="general_en", formatter="plain_text", text_field="text", min_int_score=3),
        StreamSource("cosmopedia_v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", weight=2.50, pillar="general_en", family="general_en", formatter="plain_text", text_field="text"),
        StreamSource("finepdfs_edu_en", fpdf_edu, "eng_Latn", weight=2.20, pillar="general_en", family="general_en", formatter="plain_text", text_field="text"),
        StreamSource("finepdfs_en", fpdf_all, "eng_Latn", weight=1.80, pillar="general_en", family="general_en", formatter="plain_text", text_field="text"),
        StreamSource("dclm_dedup_en", "Zyphra/dclm-dedup", "default", weight=2.00, pillar="general_en", family="general_en", formatter="plain_text", text_field="text", min_lang_score=0.75),

        # =====================================================================
        # PILAR 5: PORTUGUÊS NATIVO DE ELITE PT-BR / PT (12.0%) — ~840B tokens estáveis
        # =====================================================================
        StreamSource("fw2_por_Latn", fw2, "por_Latn", weight=3.20, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text", min_lang_score=0.75, lang_tag="pt"),
        StreamSource("gigaverbo_v2_high", gv2, "edu_high", weight=2.20, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text", lang_tag="pt"),
        StreamSource("gigaverbo_v2_med", gv2, "edu_medium", weight=1.80, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text", lang_tag="pt"),
        StreamSource("gigaverbo_v2_low", gv2, "edu_low", weight=0.80, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text", lang_tag="pt"),
        StreamSource("gigaverbo_v2_synth", "Polygl0t/gigaverbo-v2-synth", "default", weight=0.90, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text", lang_tag="pt"),
        StreamSource("gigaverbo_v1", "TucanoBR/GigaVerbo", "default", weight=0.90, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text", lang_tag="pt"),
        StreamSource("finepdfs_edu_pt", fpdf_edu, "por_Latn", weight=0.90, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text", lang_tag="pt"),
        StreamSource("finepdfs_pt", fpdf_all, "por_Latn", weight=0.70, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text", lang_tag="pt"),
        StreamSource("brwac_pt", "eduagarcia/brwac", "default", weight=0.30, pillar="ptbr", family="lang_pt", formatter="plain_text", text_field="text", lang_tag="pt"),
        StreamSource("wiki_pt", "wikimedia/wikipedia", "20231101.pt", weight=0.30, pillar="ptbr", family="lang_pt", formatter="wiki_article", text_field="text", lang_tag="pt"),

        # =====================================================================
        # PILAR 6: 9 PRINCIPAIS IDIOMAS GLOBAIS (15.0%) — ~6,1T+ tokens (FineWeb-2 + FinePDFs-Edu)
        # =====================================================================
        StreamSource("fw2_spa_Latn", fw2, "spa_Latn", weight=1.75, pillar="world_languages", family="lang_world_latn", formatter="plain_text", text_field="text", min_lang_score=0.75, lang_tag="es"),
        StreamSource("fw2_fra_Latn", fw2, "fra_Latn", weight=1.35, pillar="world_languages", family="lang_world_latn", formatter="plain_text", text_field="text", min_lang_score=0.75, lang_tag="fr"),
        StreamSource("fw2_deu_Latn", fw2, "deu_Latn", weight=1.35, pillar="world_languages", family="lang_world_latn", formatter="plain_text", text_field="text", min_lang_score=0.75, lang_tag="de"),
        StreamSource("fw2_ita_Latn", fw2, "ita_Latn", weight=1.05, pillar="world_languages", family="lang_world_latn", formatter="plain_text", text_field="text", min_lang_score=0.75, lang_tag="it"),
        StreamSource("finepdfs_edu_es", fpdf_edu, "spa_Latn", weight=0.55, pillar="world_languages", family="lang_world_latn", formatter="plain_text", text_field="text", lang_tag="es"),
        StreamSource("finepdfs_edu_fr", fpdf_edu, "fra_Latn", weight=0.45, pillar="world_languages", family="lang_world_latn", formatter="plain_text", text_field="text", lang_tag="fr"),
        StreamSource("finepdfs_edu_de", fpdf_edu, "deu_Latn", weight=0.45, pillar="world_languages", family="lang_world_latn", formatter="plain_text", text_field="text", lang_tag="de"),
        StreamSource("finepdfs_edu_it", fpdf_edu, "ita_Latn", weight=0.35, pillar="world_languages", family="lang_world_latn", formatter="plain_text", text_field="text", lang_tag="it"),
        StreamSource("fw2_cmn_Hani", fw2, "cmn_Hani", weight=1.60, pillar="world_languages", family="lang_world_nonlatn", formatter="plain_text", text_field="text", min_lang_score=0.75, lang_tag="zh"),
        StreamSource("fw2_jpn_Jpan", fw2, "jpn_Jpan", weight=1.30, pillar="world_languages", family="lang_world_nonlatn", formatter="plain_text", text_field="text", min_lang_score=0.75, lang_tag="ja"),
        StreamSource("fw2_rus_Cyrl", fw2, "rus_Cyrl", weight=1.20, pillar="world_languages", family="lang_world_nonlatn", formatter="plain_text", text_field="text", min_lang_score=0.75, lang_tag="ru"),
        StreamSource("fw2_arb_Arab", fw2, "arb_Arab", weight=0.90, pillar="world_languages", family="lang_world_nonlatn", formatter="plain_text", text_field="text", min_lang_score=0.75, lang_tag="ar"),
        StreamSource("fw2_kor_Hang", fw2, "kor_Hang", weight=0.85, pillar="world_languages", family="lang_world_nonlatn", formatter="plain_text", text_field="text", min_lang_score=0.75, lang_tag="ko"),
        StreamSource("finepdfs_edu_zh", fpdf_edu, "cmn_Hani", weight=0.50, pillar="world_languages", family="lang_world_nonlatn", formatter="plain_text", text_field="text", lang_tag="zh"),
        StreamSource("finepdfs_edu_ja", fpdf_edu, "jpn_Jpan", weight=0.40, pillar="world_languages", family="lang_world_nonlatn", formatter="plain_text", text_field="text", lang_tag="ja"),
        StreamSource("finepdfs_edu_ru", fpdf_edu, "rus_Cyrl", weight=0.40, pillar="world_languages", family="lang_world_nonlatn", formatter="plain_text", text_field="text", lang_tag="ru"),
        StreamSource("finepdfs_edu_ar", fpdf_edu, "arb_Arab", weight=0.30, pillar="world_languages", family="lang_world_nonlatn", formatter="plain_text", text_field="text", lang_tag="ar"),
        StreamSource("finepdfs_edu_ko", fpdf_edu, "kor_Hang", weight=0.25, pillar="world_languages", family="lang_world_nonlatn", formatter="plain_text", text_field="text", lang_tag="ko"),
    ]

    key = preset.strip().lower()
    if key == "balanced":
        return sources

    pillar_scale: dict[str, float]
    if key == "swe_extreme":
        pillar_scale = {
            "code_polyglot": 1.30,
            "swe_engineering": 1.30,
            "math_logic": 1.00,
            "general_en": 0.70,
            "ptbr": 0.80,
            "world_languages": 0.65,
        }
    elif key == "multilingual_heavy":
        pillar_scale = {
            "code_polyglot": 0.80,
            "swe_engineering": 0.80,
            "math_logic": 0.85,
            "general_en": 1.20,
            "ptbr": 1.25,
            "world_languages": 1.35,
        }
    else:
        raise ValueError(f"Preset desconhecido: {preset!r}. Use 'balanced', 'swe_extreme' ou 'multilingual_heavy'.")

    scaled = [
        StreamSource(
            name=s.name,
            repo_id=s.repo_id,
            config=s.config,
            split=s.split,
            weight=round(s.weight * pillar_scale.get(s.pillar, 1.0), 4),
            pillar=s.pillar,
            family=s.family,
            formatter=s.formatter,
            text_field=s.text_field,
            apply_fim=s.apply_fim,
            fim_rate=s.fim_rate,
            min_int_score=s.min_int_score,
            min_lang_score=s.min_lang_score,
            lang_tag=s.lang_tag,
            is_code=s.is_code,
        )
        for s in sources
    ]
    return scaled


def _strip_html_to_markdown(raw: str) -> str:
    """Converte HTML simples do StackExchange para texto/Markdown limpo preservando código."""
    if not raw:
        return ""
    s = _HTML_PRE_CODE_RE.sub(lambda m: f"\n```\n{html.unescape(m.group(1)).strip()}\n```\n", raw)
    s = _HTML_CODE_RE.sub(lambda m: f"`{html.unescape(m.group(1))}`", s)
    s = _HTML_BR_RE.sub("\n", s)
    s = _HTML_TAG_RE.sub("", s)
    s = html.unescape(s)
    return _MULTI_NL_RE.sub("\n\n", s).strip()


def _parse_json_maybe(val: Any) -> Any:
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str):
        stripped = val.strip()
        if stripped.startswith(("[", "{")):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return val
    return val


def is_clean_prose_text(
    text: str,
    min_chars: int = 120,
    max_chars: int = 500_000,
) -> bool:
    """Filtro universal Unicode (Latim, CJK, Cirílico, Árabe, Hangul) contra spam/boilerplate."""
    if not text:
        return False
    n = len(text)
    if n < min_chars or n > max_chars:
        return False

    # Em textos muito longos (PDFs, livros, papers ArXiv), avalia amostra representativa em O(1)
    sample = (text[:16_000] + "\n" + text[-8_000:]) if n > 24_000 else text
    sn = len(sample)

    alnum = sum(1 for ch in sample if ch.isalnum())
    if (alnum / sn) < 0.35:
        return False

    url_count = sample.count("http://") + sample.count("https://")
    if url_count > 25 and (url_count * 40) > sn * 0.30:
        return False

    lines = [ln.strip() for ln in sample.splitlines() if ln.strip()]
    if len(lines) >= 12:
        unique_ratio = len(set(lines)) / len(lines)
        if unique_ratio < 0.45:
            return False
    return True


def _extract_bounded_window(
    text: str,
    max_chars: int,
    rng: random.Random,
    *,
    is_code: bool = False,
) -> str:
    """Recorta documentos muito longos (PDFs/ArXiv/livros) em janela limpa de até `max_chars`."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    # Preserva cabeçalho de metadados (# Repo: ... | File: ... | Lang: ...) em código longo
    prefix = ""
    body = text
    if is_code and text.startswith("# "):
        nl = text.find("\n")
        if 0 < nl < 256:
            prefix = text[: nl + 1]
            body = text[nl + 1 :]
            max_chars = max(256, max_chars - len(prefix))
            if len(body) <= max_chars:
                return prefix + body

    # 50% início do documento (título/abstract/imports), 50% janela aleatória em fronteira de parágrafo/linha
    if rng.random() < 0.5:
        start = 0
    else:
        max_start = max(0, len(body) - max_chars)
        raw_start = rng.randint(0, max_start)
        para_break = body.find("\n\n", raw_start, min(len(body), raw_start + 2000))
        if para_break != -1 and (para_break + 2) < len(body) - 256:
            start = para_break + 2
        else:
            line_break = body.find("\n", raw_start, min(len(body), raw_start + 800))
            start = (line_break + 1) if (line_break != -1 and (line_break + 1) < len(body) - 256) else raw_start

    chunk = body[start : start + max_chars]
    # Fecha em limite limpo de linha quando possível
    last_nl = chunk.rfind("\n")
    if last_nl > int(len(chunk) * 0.85):
        chunk = chunk[:last_nl]
    return prefix + chunk.strip()


def format_row_for_source(row: dict[str, Any], source: StreamSource) -> str | None:
    """Converte uma linha de qualquer dataset suportado em documento limpo pronto para tokenização."""
    if not isinstance(row, dict):
        return None

    # Filtros de qualidade nativos dos metadados do dataset
    if source.min_int_score is not None:
        raw_score = row.get("int_score")
        if raw_score is None:
            raw_score = row.get("score")
        if raw_score is not None:
            try:
                if float(raw_score) < source.min_int_score:
                    return None
            except (TypeError, ValueError):
                pass

    if source.min_lang_score is not None:
        raw_ls = row.get("language_score")
        if raw_ls is not None:
            try:
                if float(raw_ls) < source.min_lang_score:
                    return None
            except (TypeError, ValueError):
                pass

    fmt = source.formatter

    if fmt in ("github_code", "nemotron_code"):
        content = str(row.get(source.text_field) or row.get("content") or row.get("code") or "")
        if len(content) > 80_000 or not is_high_quality_code(content, min_chars=40, max_avg_line=220):
            return None
        repo = str(row.get("repo_id") or row.get("repo_name") or row.get("repo") or "").strip()
        fpath = str(row.get("file_path") or row.get("path") or row.get("rel_path") or row.get("relative_path") or "").strip()
        lang = source.lang_tag or str(row.get("language") or "").strip()
        header_parts = []
        if repo:
            header_parts.append(f"Repo: {repo}")
        if fpath:
            header_parts.append(f"File: {fpath}")
        if lang:
            header_parts.append(f"Lang: {lang}")
        if header_parts:
            return f"# {' | '.join(header_parts)}\n{content}"
        return content

    if fmt == "stack_pr_render":
        render = str(row.get("render") or "").strip()
        if len(render) < 100 or len(render) > 60_000:
            return None
        guid = str(row.get("pull_request.guid") or row.get("repo") or "").strip()
        header = f"# GitHub Pull Request | {guid}\n" if guid else "# GitHub Pull Request\n"
        return header + render

    if fmt == "devops_unit":
        unit_type = str(row.get("unit_type") or source.lang_tag or "devops").strip()
        repo_path = str(row.get("repo_path") or "").strip()
        files = _parse_json_maybe(row.get("files"))
        parts: list[str] = [f"# DevOps {unit_type}" + (f" | Repo: {repo_path}" if repo_path else "")]
        total_chars = 0
        if isinstance(files, list):
            for entry in files[:12]:
                if not isinstance(entry, dict):
                    continue
                p = str(entry.get("path") or entry.get("name") or entry.get("file_path") or "file").strip()
                c = str(entry.get("content") or entry.get("text") or "").strip()
                if not c or len(c) < 15:
                    continue
                if total_chars + len(c) > 30_000:
                    break
                parts.append(f"--- {p} ---\n{c}")
                total_chars += len(c)
        elif isinstance(files, dict):
            for p, c_val in list(files.items())[:12]:
                c = str(c_val or "").strip()
                if not c or len(c) < 15:
                    continue
                if total_chars + len(c) > 30_000:
                    break
                parts.append(f"--- {p} ---\n{c}")
                total_chars += len(c)
        if total_chars < 60:
            return None
        return "\n\n".join(parts)

    if fmt == "swe_pr":
        repo = str(row.get("repo") or row.get("instance_id") or "").strip()
        problem = str(row.get("problem_statement") or "").strip()
        pr_desc = str(row.get("pr_description") or "").strip()
        patch = str(row.get("patch") or "").strip()
        test_patch = str(row.get("test_patch") or "").strip()
        if not patch or len(patch) < 20 or len(patch) > 30_000:
            return None
        sections = [f"# Software Engineering Pull Request | Repo: {repo}"]
        if problem:
            sections.append(f"## Issue / Problem Statement\n{problem[:6000]}")
        if pr_desc and pr_desc != problem:
            sections.append(f"## PR Description\n{pr_desc[:3000]}")
        sections.append(f"## Solution Diff\n```diff\n{patch}\n```")
        if test_patch and len(test_patch) <= 12_000:
            sections.append(f"## Verification Test Patch\n```diff\n{test_patch}\n```")
        return "\n\n".join(sections)

    if fmt == "swe_trajectory":
        resolved = row.get("resolved")
        if resolved is not None and str(resolved).strip().lower() not in ("true", "1", "yes"):
            return None
        raw_traj = _parse_json_maybe(row.get("messages") if row.get("messages") is not None else row.get("trajectory"))
        inst_id = str(row.get("instance_id") or row.get("repo") or "").strip()
        lang_tag = str(row.get("programming_language") or "").strip()
        title_suffix = f" | {lang_tag}" if lang_tag else ""
        lines: list[str] = [f"# Autonomous SWE Trajectory | {inst_id}{title_suffix}"] if inst_id else []
        budget = 32_000
        used = 0

        if isinstance(raw_traj, list) and len(raw_traj) >= 2:
            for m in raw_traj:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or "user").strip().lower()
                content = str(m.get("content") or "").strip()
                if not content or role == "system":
                    continue
                tag = "<|assistant|>" if role == "assistant" else ("<|tool_result|>" if role == "tool" else "<|user|>")
                chunk = f"{tag}\n{content[:6000]}"
                if used + len(chunk) > budget:
                    break
                lines.append(chunk)
                used += len(chunk)
        elif isinstance(raw_traj, dict):
            # Schema estruturado do SWE-rebench-leaderboard-trajectories ({prompts: [...], events: [...]})
            prompts_list = raw_traj.get("prompts")
            if isinstance(prompts_list, list):
                for p in prompts_list:
                    if not isinstance(p, dict):
                        continue
                    role = str(p.get("role") or "user").strip().lower()
                    content = str(p.get("content") or "").strip()
                    if not content or role == "system":
                        continue
                    chunk = f"<|user|>\n{content[:6000]}"
                    if used + len(chunk) <= budget:
                        lines.append(chunk)
                        used += len(chunk)

            events_list = raw_traj.get("events")
            if isinstance(events_list, list):
                for ev in events_list:
                    if not isinstance(ev, dict):
                        continue
                    ev_type = str(ev.get("type") or "").strip().lower()
                    chunk = ""
                    if ev_type in ("assistant_message", "final_message"):
                        content = str(ev.get("content") or "").strip()
                        if content:
                            chunk = f"<|assistant|>\n{content[:4000]}"
                    elif ev_type == "tool_call":
                        tool_name = str(ev.get("tool") or "").strip()
                        tool_in = ev.get("input")
                        if tool_name:
                            try:
                                payload = json.dumps({"tool": tool_name, "input": tool_in}, ensure_ascii=False)
                            except (TypeError, ValueError):
                                payload = f"{tool_name}: {tool_in}"
                            chunk = f"<|tool_call|>\n{payload[:2000]}"
                    elif ev_type == "tool_result":
                        content = str(ev.get("content") or "").strip()
                        if content:
                            chunk = f"<|tool_result|>\n{content[:3000]}"
                    elif ev_type == "user_message":
                        content = str(ev.get("content") or "").strip()
                        if content:
                            chunk = f"<|user|>\n{content[:4000]}"
                    if not chunk:
                        continue
                    if used + len(chunk) > budget:
                        break
                    lines.append(chunk)
                    used += len(chunk)
        else:
            return None

        patch = str(row.get("patch") or row.get("model_patch") or "").strip()
        if patch and len(patch) <= 10_000:
            lines.append(f"## Final Verified Patch\n```diff\n{patch}\n```")
        if used < 120:
            return None
        return "\n\n".join(lines)

    if fmt == "stackexchange_md":
        title = str(row.get("Title") or row.get("title") or "").strip()
        body = _strip_html_to_markdown(str(row.get("Body") or row.get("body") or row.get("question") or ""))
        if not body or len(body) < 40:
            return None
        answers = _parse_json_maybe(row.get("Answers") or row.get("answers"))
        accepted_id = row.get("AcceptedAnswerId")
        selected_answers: list[tuple[int, int, str]] = []
        if isinstance(answers, list):
            for ans in answers:
                if not isinstance(ans, dict):
                    continue
                ans_body = _strip_html_to_markdown(str(ans.get("Body") or ans.get("body") or ans.get("text") or ""))
                if len(ans_body) < 30:
                    continue
                is_acc = 1 if (accepted_id is not None and str(ans.get("Id")) == str(accepted_id)) else 0
                try:
                    score = int(ans.get("Score") or 0)
                except (TypeError, ValueError):
                    score = 0
                selected_answers.append((is_acc, score, ans_body))
        if not selected_answers:
            return None
        selected_answers.sort(key=lambda t: (t[0], t[1]), reverse=True)
        site = source.config or "stackexchange"
        parts = [f"# Engineering Q&A ({site})"]
        if title:
            parts.append(f"## Question: {title}\n{body[:6000]}")
        else:
            parts.append(f"## Question\n{body[:6000]}")
        for idx, (is_acc, score, ans_body) in enumerate(selected_answers[:2]):
            label = "Accepted Answer" if is_acc else f"Top Answer (score={score})"
            parts.append(f"## {label}\n{ans_body[:8000]}")
            if idx == 0 and len(ans_body) > 4000:
                break
        return "\n\n".join(parts)

    if fmt == "text_to_sql":
        sql_prompt = str(row.get("sql_prompt") or "").strip()
        sql_ctx = str(row.get("sql_context") or "").strip()
        sql_query = str(row.get("sql") or "").strip()
        if not sql_prompt or not sql_query:
            return None
        domain = str(row.get("domain") or "database").strip()
        complexity = str(row.get("sql_complexity") or "").strip()
        explanation = str(row.get("sql_explanation") or "").strip()
        parts = [f"# SQL Engineering | Domain: {domain}" + (f" | Complexity: {complexity}" if complexity else "")]
        if sql_ctx:
            parts.append(f"## Schema\n```sql\n{sql_ctx}\n```")
        parts.append(f"## Task\n{sql_prompt}")
        parts.append(f"## SQL Solution\n```sql\n{sql_query}\n```")
        if explanation:
            parts.append(f"## Explanation\n{explanation}")
        return "\n\n".join(parts)

    if fmt == "codeforces_cot":
        prompt = str(row.get("prompt") or row.get("description") or "").strip()
        gen = str(row.get("generation") or "").strip()
        if not gen:
            msgs = _parse_json_maybe(row.get("messages"))
            if isinstance(msgs, list) and len(msgs) >= 2:
                prompt = str(msgs[0].get("content") or prompt).strip()
                gen = str(msgs[-1].get("content") or "").strip()
        if not prompt or not gen:
            return None
        gen = _THINK_OPEN_RE.sub("<|thought|>", gen)
        gen = _THINK_CLOSE_RE.sub("<|/thought|>", gen)
        editorial = str(row.get("editorial") or "").strip()
        out = f"# Competitive Programming Problem\n{prompt[:6000]}\n\n## Reasoning & Solution\n{gen[:14000]}"
        if editorial:
            out += f"\n\n## Editorial Notes\n{editorial[:4000]}"
        return out

    if fmt == "opc_sft":
        inst = str(row.get("instruction") or row.get("prompt") or "").strip()
        ans = str(row.get("output") or row.get("code") or "").strip()
        if not inst or not ans or len(ans) < 20:
            return None
        return f"# Engineering Task\n{inst[:6000]}\n\n## Solution\n{ans[:14000]}"

    if fmt == "math_cot":
        prob = str(row.get("problem") or row.get("question") or "").strip()
        sol = str(row.get("generated_solution") or row.get("solution") or "").strip()
        if not prob or not sol or len(sol) < 30:
            return None
        sol = _THINK_OPEN_RE.sub("<|thought|>", sol)
        sol = _THINK_CLOSE_RE.sub("<|/thought|>", sol)
        return f"# Mathematics Problem\n{prob[:6000]}\n\n## Reasoning & Solution\n{sol[:16000]}"

    if fmt == "synthetic_code_cot":
        avg_score = row.get("average_test_score")
        if avg_score is not None and str(avg_score).strip() != "":
            try:
                if float(avg_score) < 1.0:
                    return None
            except (TypeError, ValueError):
                pass
        prompt = str(row.get("prompt") or row.get("input") or row.get("instruction") or "").strip()
        ans = str(row.get("llm_response") or row.get("output") or row.get("gold_standard_solution") or "").strip()
        if not prompt or not ans or len(ans) < 30:
            return None
        ans = _THINK_OPEN_RE.sub("<|thought|>", ans)
        ans = _THINK_CLOSE_RE.sub("<|/thought|>", ans)
        return f"# Software Engineering Reasoning Task\n{prompt[:6000]}\n\n## Solution\n{ans[:16000]}"

    if fmt == "wiki_article":
        title = str(row.get("title") or "").strip()
        text = str(row.get("text") or "").strip()
        if not is_clean_prose_text(text):
            return None
        return f"# {title}\n\n{text}" if title else text

    # Default: plain_text (fineweb-edu, cosmopedia-v2, finemath, open-web-math, fineweb-2, opc-fineweb-code, opc-annealing)
    text = str(row.get(source.text_field) or row.get("text") or row.get("content") or "").strip()
    if not text:
        return None
    if source.is_code:
        if len(text) > 80_000 or not is_high_quality_code(text, min_chars=40, max_avg_line=220):
            return None
        return text
    if not is_clean_prose_text(text):
        return None
    return text


class BoundedHashDedup:
    """Deduplicador cross-chunk em System RAM com memória estritamente limitada."""

    def __init__(self, max_items: int = 4_000_000) -> None:
        self.max_items = max(1, int(max_items))
        self._seen: set[bytes] = set()
        self._order: deque[bytes] = deque()

    def is_duplicate(self, text: str) -> bool:
        norm = " ".join(text[:4000].split()).encode("utf-8", errors="ignore")
        digest = hashlib.blake2b(norm, digest_size=8).digest()
        if digest in self._seen:
            return True
        if len(self._seen) >= self.max_items:
            oldest = self._order.popleft()
            self._seen.discard(oldest)
        self._seen.add(digest)
        self._order.append(digest)
        return False

    def __len__(self) -> int:
        return len(self._seen)


def default_hf_stream_factory(source: StreamSource, saved_state: dict[str, Any] | None = None) -> tuple[Any, Iterator[dict[str, Any]]]:
    """Abre um dataset Parquet do Hugging Face em streaming com retomada O(1) quando suportado."""
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": source.split, "streaming": True}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        kwargs["token"] = token

    if source.config is not None:
        ds = load_dataset(source.repo_id, source.config, **kwargs)
    else:
        ds = load_dataset(source.repo_id, **kwargs)

    if saved_state:
        hf_sd = saved_state.get("hf_state_dict")
        docs_consumed = int(saved_state.get("docs_consumed", 0))
        restored = False
        if hf_sd and hasattr(ds, "load_state_dict"):
            try:
                ds.load_state_dict(hf_sd)
                restored = True
            except Exception:
                restored = False
        if not restored and docs_consumed > 0 and hasattr(ds, "skip"):
            ds = ds.skip(docs_consumed)

    return ds, iter(ds)


@dataclass
class ChunkBuildStats:
    chunk_index: int
    bin_path: Path
    total_tokens: int
    docs_accepted: int
    docs_filtered: int
    docs_duplicate: int
    docs_contaminated: int
    active_sources: list[str] = field(default_factory=list)
    tokens_by_pillar: dict[str, int] = field(default_factory=dict)
    tokens_by_source: dict[str, int] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    stream_state: dict[str, Any] = field(default_factory=dict)


class PolyglotEngineeringStreamMixer:
    """Misturador poliglota com rotação anti-rate-limit, descontaminação e cursores O(1)."""

    def __init__(
        self,
        sources: list[StreamSource],
        *,
        max_open_streams: int = 18,
        seed: int = 42,
        extra_forbidden_names: set[str] | None = None,
        dedup_max_items: int = 4_000_000,
        stream_factory: Callable[[StreamSource, dict[str, Any] | None], tuple[Any, Iterator[dict[str, Any]]]] | None = None,
        max_retries_per_source: int = 2,
        max_doc_tokens: int = 8192,
        max_consecutive_empty_per_source: int = 250,
    ) -> None:
        if not sources:
            raise ValueError("Lista de fontes não pode ser vazia.")
        self.sources = list(sources)
        self.sources_by_name = {s.name: s for s in self.sources}
        self.max_open_streams = max(1, int(max_open_streams))
        self.seed = int(seed)
        self.extra_forbidden = set(extra_forbidden_names or ())
        self.dedup = BoundedHashDedup(max_items=dedup_max_items)
        self.stream_factory = stream_factory or default_hf_stream_factory
        self.max_retries_per_source = max(1, int(max_retries_per_source))
        self.max_doc_tokens = max(256, int(max_doc_tokens))
        self.max_consecutive_empty_per_source = max(20, int(max_consecutive_empty_per_source))

        # Estado persistente por sub-fonte (sobrevive entre chunks e reinícios)
        self.source_states: dict[str, dict[str, Any]] = {
            s.name: {
                "docs_consumed": 0,
                "tokens_produced": 0,
                "scheduling_baseline_tokens": 0,
                "hf_state_dict": None,
                "epochs": 0,
            }
            for s in self.sources
        }
        self.chunk_index: int = 0
        self.total_tokens_built: int = 0
        self.tokens_by_pillar_total: dict[str, int] = {}

    def export_state(self) -> dict[str, Any]:
        return {
            "version": 2,
            "seed": self.seed,
            "chunk_index": self.chunk_index,
            "total_tokens_built": self.total_tokens_built,
            "tokens_by_pillar_total": dict(self.tokens_by_pillar_total),
            "source_states": {
                name: {
                    "docs_consumed": int(st.get("docs_consumed", 0)),
                    "tokens_produced": int(st.get("tokens_produced", 0)),
                    "scheduling_baseline_tokens": int(st.get("scheduling_baseline_tokens", 0)),
                    "epochs": int(st.get("epochs", 0)),
                    "hf_state_dict": copy.deepcopy(st.get("hf_state_dict")),
                }
                for name, st in self.source_states.items()
            },
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        self.chunk_index = int(state.get("chunk_index", 0))
        self.total_tokens_built = int(state.get("total_tokens_built", 0))
        self.tokens_by_pillar_total = {
            str(k): int(v) for k, v in (state.get("tokens_by_pillar_total") or {}).items()
        }
        saved_sources = state.get("source_states") or {}
        restored_names: set[str] = set()
        for name, st in saved_sources.items():
            if name in self.source_states and isinstance(st, dict):
                self.source_states[name] = {
                    "docs_consumed": int(st.get("docs_consumed", 0)),
                    "tokens_produced": int(st.get("tokens_produced", 0)),
                    "scheduling_baseline_tokens": int(st.get("scheduling_baseline_tokens", 0)),
                    "epochs": int(st.get("epochs", 0)),
                    "hf_state_dict": copy.deepcopy(st.get("hf_state_dict")),
                }
                restored_names.add(name)

        # Hot-Upgrade suave: sincroniza fontes recém-adicionadas com a média de ratio das irmãs existentes
        # para que entrem na rotação equilibradas sem monopolizar chunks nem causar choque de distribuição.
        if restored_names and len(restored_names) < len(self.sources):
            family_ratios: dict[str, list[float]] = {}
            all_ratios: list[float] = []
            for name in restored_names:
                src = self.sources_by_name[name]
                st = self.source_states[name]
                eff = float(st["tokens_produced"]) + float(st["scheduling_baseline_tokens"])
                r = eff / max(1e-6, src.weight)
                family_ratios.setdefault(src.family, []).append(r)
                all_ratios.append(r)

            global_avg = (sum(all_ratios) / len(all_ratios)) if all_ratios else 0.0
            for src in self.sources:
                if src.name in restored_names:
                    continue
                fam_list = family_ratios.get(src.family)
                ref_ratio = (sum(fam_list) / len(fam_list)) if fam_list else global_avg
                self.source_states[src.name]["scheduling_baseline_tokens"] = int(round(ref_ratio * src.weight))

    def select_active_sources_for_chunk(self, chunk_idx: int) -> list[tuple[StreamSource, float]]:
        """Seleciona até `max_open_streams` fontes mantendo a proporção exata de cada família/pilar.

        Em famílias com mais linguagens/fontes do que slots disponíveis, prioriza as fontes
        com menor razão `tokens_produced / weight` (balanceamento por déficit) para que todas
        as 50+ fontes sejam cobertas com peso exato ao longo de chunks consecutivos.
        """
        if len(self.sources) <= self.max_open_streams:
            return [(s, s.weight) for s in self.sources]

        families: dict[str, list[StreamSource]] = {}
        for s in self.sources:
            families.setdefault(s.family, []).append(s)

        family_weights = {fam: sum(s.weight for s in items) for fam, items in families.items()}
        # Aloca 1 slot base para cada família (respeitando max_open_streams)
        sorted_fams = sorted(families.keys(), key=lambda f: family_weights[f], reverse=True)
        slots: dict[str, int] = {}
        remaining = self.max_open_streams

        if remaining >= len(sorted_fams):
            for fam in sorted_fams:
                slots[fam] = 1
                remaining -= 1
            # Distribui slots extras para famílias com múltiplas fontes e maior peso
            while remaining > 0:
                candidates = [f for f in sorted_fams if slots[f] < len(families[f])]
                if not candidates:
                    break
                best_fam = max(candidates, key=lambda f: family_weights[f] / slots[f])
                slots[best_fam] += 1
                remaining -= 1
        else:
            # Caso extremo de max_open_streams < número de famílias: rotaciona famílias
            offset = chunk_idx % len(sorted_fams)
            ordered = sorted_fams[offset:] + sorted_fams[:offset]
            for fam in ordered[:remaining]:
                slots[fam] = 1

        selected: list[tuple[StreamSource, float]] = []
        for fam, k in slots.items():
            items = families[fam]
            fam_w = family_weights[fam]
            if len(items) <= k:
                for s in items:
                    selected.append((s, s.weight))
                continue

            # Ordena pelo déficit relativo ((tokens_produced + baseline) / weight), com rotação determinística no desempate
            def _deficit_key(pair: tuple[int, StreamSource]) -> tuple[float, int]:
                idx, src = pair
                st = self.source_states[src.name]
                produced = float(st.get("tokens_produced", 0)) + float(st.get("scheduling_baseline_tokens", 0))
                ratio = produced / max(1e-6, src.weight)
                rotated_tie = (idx - chunk_idx) % len(items)
                return (ratio, rotated_tie)

            ranked = [src for _, src in sorted(enumerate(items), key=_deficit_key)]
            chosen = ranked[:k]
            chosen_w_sum = sum(s.weight for s in chosen)
            for s in chosen:
                # Herda o peso inteiro da família proporcionalmente
                effective_w = fam_w * (s.weight / max(1e-9, chosen_w_sum))
                selected.append((s, effective_w))

        return selected

    def _open_fallback_for_source(
        self,
        failed_src: StreamSource,
        eff_w: float,
        chunk_idx: int,
        tried_names: set[str],
        open_datasets: dict[str, Any],
        open_iters: dict[str, Iterator[dict[str, Any]]],
        weights_map: dict[str, float],
        failures: dict[str, int],
        avg_doc_tokens: dict[str, float],
        accept_rate: dict[str, float],
        docs_accepted_by_source: dict[str, int],
        consecutive_empty: dict[str, int],
    ) -> str | None:
        """Substitui uma fonte que falhou por uma irmã da mesma família (ou mesmo pilar) herdando o peso."""
        same_family = [s for s in self.sources if s.family == failed_src.family and s.name not in tried_names]
        same_pillar = [
            s for s in self.sources if s.pillar == failed_src.pillar and s.family != failed_src.family and s.name not in tried_names
        ]

        def _rank_candidates(items: list[StreamSource]) -> list[StreamSource]:
            def _key(pair: tuple[int, StreamSource]) -> tuple[float, int]:
                idx, src = pair
                st = self.source_states[src.name]
                produced = float(st.get("tokens_produced", 0)) + float(st.get("scheduling_baseline_tokens", 0))
                return (produced / max(1e-6, src.weight), (idx - chunk_idx) % max(1, len(items)))

            return [s for _, s in sorted(enumerate(items), key=_key)]

        for cand in _rank_candidates(same_family) + _rank_candidates(same_pillar):
            tried_names.add(cand.name)
            try:
                ds_obj, it = self.stream_factory(cand, self.source_states[cand.name])
                open_datasets[cand.name] = ds_obj
                open_iters[cand.name] = it
                weights_map[cand.name] = eff_w
                failures[cand.name] = 0
                avg_doc_tokens[cand.name] = 1000.0
                accept_rate[cand.name] = 0.85
                docs_accepted_by_source[cand.name] = 0
                consecutive_empty[cand.name] = 0
                print(
                    f"[Stream] Fallback ativado: '{cand.name}' assumiu peso {eff_w:.2f} de '{failed_src.name}' ({failed_src.pillar})",
                    flush=True,
                )
                return cand.name
            except Exception as exc:
                print(f"[Stream] Aviso: fallback '{cand.name}' também falhou: {exc}", flush=True)
        return None

    def build_chunk(
        self,
        tokenizer: CodeTokenizer,
        out_bin: str | Path,
        *,
        target_tokens: int = 25_000_000,
        flush_every_tokens: int = 500_000,
    ) -> ChunkBuildStats:
        """Consome os streams ativos com orçamento EXATO de tokens por fonte/pilar e grava `.bin` memmap."""
        t0 = time.monotonic()
        chunk_idx = self.chunk_index
        rng = random.Random(self.seed + chunk_idx * 100_003)
        active_pairs = self.select_active_sources_for_chunk(chunk_idx)

        dtype = np.uint16 if tokenizer.vocab_size < 65535 else np.uint32
        eos = tokenizer.eos_token_id
        out_path = Path(out_bin)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

        # Abre conexões somente das fontes selecionadas neste chunk (com fallback por família/pilar)
        open_datasets: dict[str, Any] = {}
        open_iters: dict[str, Iterator[dict[str, Any]]] = {}
        weights_map: dict[str, float] = {}
        failures: dict[str, int] = {}
        avg_doc_tokens: dict[str, float] = {}
        accept_rate: dict[str, float] = {}
        docs_accepted_by_source: dict[str, int] = {}
        consecutive_empty: dict[str, int] = {}
        tried_names: set[str] = {src.name for src, _ in active_pairs}

        for src, eff_w in active_pairs:
            try:
                ds_obj, it = self.stream_factory(src, self.source_states[src.name])
                open_datasets[src.name] = ds_obj
                open_iters[src.name] = it
                weights_map[src.name] = eff_w
                failures[src.name] = 0
                avg_doc_tokens[src.name] = 1000.0
                accept_rate[src.name] = 0.85
                docs_accepted_by_source[src.name] = 0
                consecutive_empty[src.name] = 0
            except Exception as exc:
                print(f"[Stream] Aviso: falha ao abrir '{src.name}' ({src.repo_id}:{src.config}): {exc}", flush=True)
                self._open_fallback_for_source(
                    src,
                    eff_w,
                    chunk_idx,
                    tried_names,
                    open_datasets,
                    open_iters,
                    weights_map,
                    failures,
                    avg_doc_tokens,
                    accept_rate,
                    docs_accepted_by_source,
                    consecutive_empty,
                )

        if not open_iters:
            raise RuntimeError("Nenhuma fonte de streaming pôde ser aberta para construir o chunk.")

        buffer: list[int] = []
        total_tokens = 0
        docs_accepted = 0
        docs_filtered = 0
        docs_duplicate = 0
        docs_contaminated = 0
        tokens_by_pillar: dict[str, int] = {}
        tokens_by_source: dict[str, int] = {}
        budget_offset: dict[str, int] = {}
        dead_tokens = 0
        max_empty_pulls = max(5_000, len(open_iters) * 500)
        empty_pulls = 0

        def _retire_source(name: str, reason: str) -> None:
            nonlocal dead_tokens
            src_dead = self.sources_by_name[name]
            eff_w_dead = weights_map.pop(name, 0.0)
            produced_slot = tokens_by_source.get(name, 0) + budget_offset.pop(name, 0)
            # Salva cursor se o dataset ainda existir antes de remover
            ds_obj_dead = open_datasets.pop(name, None)
            open_iters.pop(name, None)
            if ds_obj_dead is not None and hasattr(ds_obj_dead, "state_dict"):
                try:
                    sd_dead = ds_obj_dead.state_dict()
                    json.dumps(sd_dead)
                    self.source_states[name]["hf_state_dict"] = sd_dead
                except Exception:
                    pass
            print(f"[Stream] Removendo '{name}' deste chunk ({reason})", flush=True)
            # Se ainda falta bastante do orçamento dessa fonte, tenta fallback na mesma família/pilar
            fb_name: str | None = None
            if eff_w_dead > 0.0 and total_tokens < int(target_tokens * 0.95):
                fb_name = self._open_fallback_for_source(
                    src_dead,
                    eff_w_dead,
                    chunk_idx,
                    tried_names,
                    open_datasets,
                    open_iters,
                    weights_map,
                    failures,
                    avg_doc_tokens,
                    accept_rate,
                    docs_accepted_by_source,
                    consecutive_empty,
                )
            if fb_name is not None:
                # Fallback herda o que já foi cumprido no slot para fechar o pilar no alvo exato
                budget_offset[fb_name] = produced_slot
            else:
                dead_tokens += produced_slot

        try:
            with tmp_path.open("wb") as f:
                while total_tokens < target_tokens and open_iters:
                    # Exact Token-Budget Scheduling:
                    # 1. Calcula o orçamento alvo de TOKENS de cada fonte ativa proporcional a weights_map[n].
                    # 2. Fontes que já bateram seu orçamento de tokens saem do sorteio imediatamente (rem <= 0).
                    # 3. Fontes ainda em déficit são sorteadas pelo número esperado de pulls restantes:
                    #    rem_tokens / (avg_doc_tokens * accept_rate), mantendo distribuição uniforme ao longo do chunk
                    #    mesmo misturando docs de 200 tokens (SQL/código) com PDFs/ArXiv de 8.192 tokens!
                    active_names = list(open_iters.keys())
                    active_w_sum = sum(weights_map[n] for n in active_names)
                    remaining_chunk_budget = max(0.0, float(target_tokens - dead_tokens))

                    cand_names: list[str] = []
                    cand_weights: list[float] = []
                    target_map: dict[str, float] = {}

                    for n in active_names:
                        target_n = remaining_chunk_budget * (weights_map[n] / max(1e-9, active_w_sum))
                        target_map[n] = target_n
                        slot_done = float(tokens_by_source.get(n, 0) + budget_offset.get(n, 0))
                        rem_n = target_n - slot_done
                        if rem_n > 0.0:
                            est_tok_per_pull = max(64.0, avg_doc_tokens[n]) * max(0.05, accept_rate[n])
                            cand_names.append(n)
                            cand_weights.append(rem_n / est_tok_per_pull)

                    if cand_names:
                        chosen_name = rng.choices(cand_names, weights=cand_weights, k=1)[0]
                    else:
                        # Arredondamento no último documento do chunk: escolhe a fonte mais atrasada em tokens/peso
                        chosen_name = min(
                            active_names,
                            key=lambda n: (tokens_by_source.get(n, 0) + budget_offset.get(n, 0)) / max(1e-9, weights_map[n]),
                        )

                    src = self.sources_by_name[chosen_name]
                    target_n_chosen = target_map[chosen_name]

                    try:
                        row = next(open_iters[chosen_name])
                        self.source_states[chosen_name]["docs_consumed"] += 1
                        failures[chosen_name] = 0
                    except StopIteration:
                        # Stream chegou ao fim -> reinicia com época +1 (ex.: datasets menores de PR/SQL)
                        self.source_states[chosen_name]["docs_consumed"] = 0
                        self.source_states[chosen_name]["hf_state_dict"] = None
                        self.source_states[chosen_name]["epochs"] += 1
                        try:
                            ds_obj, it = self.stream_factory(src, self.source_states[chosen_name])
                            open_datasets[chosen_name] = ds_obj
                            open_iters[chosen_name] = it
                        except Exception as exc:
                            _retire_source(chosen_name, f"fim de época sem reabertura: {exc}")
                        continue
                    except Exception as exc:
                        failures[chosen_name] += 1
                        if failures[chosen_name] > self.max_retries_per_source:
                            _retire_source(chosen_name, f"falhas consecutivas: {exc}")
                        else:
                            time.sleep(min(2.0 * failures[chosen_name], 5.0))
                            try:
                                ds_obj, it = self.stream_factory(src, self.source_states[chosen_name])
                                open_datasets[chosen_name] = ds_obj
                                open_iters[chosen_name] = it
                            except Exception as reopen_exc:
                                _retire_source(chosen_name, f"falha ao reconectar: {reopen_exc}")
                        continue

                    text = format_row_for_source(row, src)
                    if not text:
                        docs_filtered += 1
                        empty_pulls += 1
                        accept_rate[chosen_name] = 0.90 * accept_rate[chosen_name]
                        consecutive_empty[chosen_name] += 1
                        if consecutive_empty[chosen_name] >= self.max_consecutive_empty_per_source:
                            _retire_source(
                                chosen_name,
                                f"{consecutive_empty[chosen_name]} linhas seguidas filtradas/vazias",
                            )
                        elif empty_pulls > max_empty_pulls and docs_accepted == 0:
                            break
                        continue

                    # Cap por documento: 8192 tokens em produção (25M chunks) e <= 5% da cota da fonte em chunks menores
                    doc_token_cap = min(self.max_doc_tokens, max(128, int(target_n_chosen * 0.05)))
                    text = _extract_bounded_window(text, max_chars=doc_token_cap * 6, rng=rng, is_code=src.is_code)

                    if is_contaminated(text, extra_forbidden=self.extra_forbidden):
                        docs_contaminated += 1
                        accept_rate[chosen_name] = 0.90 * accept_rate[chosen_name]
                        consecutive_empty[chosen_name] += 1
                        if consecutive_empty[chosen_name] >= self.max_consecutive_empty_per_source:
                            _retire_source(chosen_name, "excesso consecutivo de docs contaminados")
                        continue

                    if self.dedup.is_duplicate(text):
                        docs_duplicate += 1
                        accept_rate[chosen_name] = 0.90 * accept_rate[chosen_name]
                        consecutive_empty[chosen_name] += 1
                        if consecutive_empty[chosen_name] >= self.max_consecutive_empty_per_source:
                            _retire_source(chosen_name, "excesso consecutivo de docs duplicados")
                        continue

                    if src.apply_fim:
                        text = apply_fim_transform(text, rng, fim_rate=src.fim_rate)

                    ids = tokenizer.encode(text, allow_special=True)
                    if not ids:
                        docs_filtered += 1
                        accept_rate[chosen_name] = 0.90 * accept_rate[chosen_name]
                        consecutive_empty[chosen_name] += 1
                        continue
                    if len(ids) > doc_token_cap:
                        ids = ids[:doc_token_cap]
                    ids.append(eos)

                    n_tok = len(ids)
                    buffer.extend(ids)
                    total_tokens += n_tok
                    docs_accepted += 1
                    empty_pulls = 0
                    consecutive_empty[chosen_name] = 0
                    accept_rate[chosen_name] = 0.90 * accept_rate[chosen_name] + 0.10
                    if docs_accepted_by_source[chosen_name] == 0:
                        avg_doc_tokens[chosen_name] = float(n_tok)
                    else:
                        avg_doc_tokens[chosen_name] = 0.85 * avg_doc_tokens[chosen_name] + 0.15 * float(n_tok)
                    docs_accepted_by_source[chosen_name] += 1

                    tokens_by_pillar[src.pillar] = tokens_by_pillar.get(src.pillar, 0) + n_tok
                    tokens_by_source[chosen_name] = tokens_by_source.get(chosen_name, 0) + n_tok
                    self.source_states[chosen_name]["tokens_produced"] += n_tok
                    self.tokens_by_pillar_total[src.pillar] = self.tokens_by_pillar_total.get(src.pillar, 0) + n_tok

                    if len(buffer) >= flush_every_tokens:
                        np.array(buffer, dtype=dtype).tofile(f)
                        buffer.clear()

                if buffer:
                    np.array(buffer, dtype=dtype).tofile(f)
                    buffer.clear()
        finally:
            # Captura o state_dict nativo O(1) de cada IterableDataset antes de liberar conexões
            for name, ds_obj in open_datasets.items():
                if hasattr(ds_obj, "state_dict"):
                    try:
                        sd = ds_obj.state_dict()
                        # Garante serialização limpa em JSON
                        json.dumps(sd)
                        self.source_states[name]["hf_state_dict"] = sd
                    except Exception:
                        pass
            open_iters.clear()
            open_datasets.clear()

        if total_tokens == 0:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError("Nenhum token válido foi produzido neste chunk.")

        os.replace(tmp_path, out_path)
        self.chunk_index += 1
        self.total_tokens_built += total_tokens

        return ChunkBuildStats(
            chunk_index=chunk_idx,
            bin_path=out_path,
            total_tokens=total_tokens,
            docs_accepted=docs_accepted,
            docs_filtered=docs_filtered,
            docs_duplicate=docs_duplicate,
            docs_contaminated=docs_contaminated,
            active_sources=sorted(tokens_by_source.keys()),
            tokens_by_pillar=tokens_by_pillar,
            tokens_by_source=tokens_by_source,
            elapsed_sec=time.monotonic() - t0,
            stream_state=self.export_state(),
        )


def pick_fast_chunk_dir(preferred_dir: str | Path | None = None, min_shm_free_gb: float = 2.0) -> Path:
    """Escolhe `/dev/shm` (System RAM-disk) se houver folga suficiente; senão `/tmp`."""
    if preferred_dir is not None:
        p = Path(preferred_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    shm = Path("/dev/shm")
    if shm.exists() and os.access(shm, os.W_OK):
        try:
            free_gb = shutil.disk_usage(shm).free / (1024**3)
            if free_gb >= min_shm_free_gb:
                d = shm / "lloavece_stream"
                d.mkdir(parents=True, exist_ok=True)
                return d
        except OSError:
            pass

    d = Path(tempfile.gettempdir()) / "lloavece_stream"
    d.mkdir(parents=True, exist_ok=True)
    return d


class AsyncChunkPrefetcher:
    """Double-buffering assíncrono em System RAM: constrói chunk N+1 enquanto GPU/TPU treina chunk N."""

    def __init__(
        self,
        mixer: PolyglotEngineeringStreamMixer,
        tokenizer: CodeTokenizer,
        chunk_dir: Path,
        *,
        chunk_tokens_fn: Callable[[int], int],
        max_chunks: int | None = None,
        prefetch_ahead: int = 1,
    ) -> None:
        self.mixer = mixer
        self.tokenizer = tokenizer
        self.chunk_dir = Path(chunk_dir)
        self.chunk_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_tokens_fn = chunk_tokens_fn
        self.max_chunks = max_chunks
        self._queue: queue.Queue[ChunkBuildStats | BaseException | None] = queue.Queue(maxsize=max(1, prefetch_ahead))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="lloavece-chunk-prefetcher", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        produced = 0
        try:
            while not self._stop.is_set():
                if self.max_chunks is not None and produced >= self.max_chunks:
                    break
                c_idx = self.mixer.chunk_index
                target_toks = int(self.chunk_tokens_fn(c_idx))
                if target_toks <= 0:
                    break
                bin_path = self.chunk_dir / f"chunk_{c_idx:06d}.bin"
                stats = self.mixer.build_chunk(self.tokenizer, bin_path, target_tokens=target_toks)
                produced += 1
                while not self._stop.is_set():
                    try:
                        self._queue.put(stats, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if self._stop.is_set():
                    bin_path.unlink(missing_ok=True)
                    break
        except BaseException as exc:
            try:
                self._queue.put(exc, timeout=2.0)
            except queue.Full:
                pass
        finally:
            try:
                self._queue.put(None, timeout=2.0)
            except queue.Full:
                pass

    def next_chunk(self) -> ChunkBuildStats | None:
        item = self._queue.get()
        if item is None:
            return None
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                item = self._queue.get_nowait()
                if isinstance(item, ChunkBuildStats):
                    item.bin_path.unlink(missing_ok=True)
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
