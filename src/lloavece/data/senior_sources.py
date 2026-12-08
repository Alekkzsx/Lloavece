"""Fontes de ponta extremo para Engenharia de Software Sênior (Git nativo + Parquet).

Inclui:
1. Repositórios de referência em Arquitetura, Design, Segurança e Confiabilidade:
   - python/peps, rust-lang/rfcs, donnemartin/system-design-primer,
     OWASP/CheatSheetSeries, danluu/post-mortems
2. Extrator nativo de commits/diffs reais via `git log -p` (zero scripts legados HF)
3. Adaptadores Parquet nativos para:
   - nvidia/OpenCodeReasoning (traduz <think>...</think> para <|thought|>...<|/thought|>)
   - OpenCoder-LLM/opc-sft-stage2 (educational_instruct, evol_instruct, package_instruct)
4. Misturador de Experience Replay (75% sênior + 25% base) contra esquecimento.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable

from lloavece.agent.loop import DEFAULT_SYSTEM_PROMPT
from lloavece.data.repos import RepoSpec, clone_elite_repos
from lloavece.prompts import CHAT_SYSTEM_PROMPT


SENIOR_KNOWLEDGE_REPOS: list[RepoSpec] = [
    RepoSpec("python-peps", "https://github.com/python/peps.git", "docs", ("peps",)),
    RepoSpec("rust-rfcs", "https://github.com/rust-lang/rfcs.git", "docs", ("text",)),
    RepoSpec("system-design-primer", "https://github.com/donnemartin/system-design-primer.git", "docs", (".",)),
    RepoSpec("owasp-cheatsheets", "https://github.com/OWASP/CheatSheetSeries.git", "docs", ("cheatsheets",)),
    RepoSpec("post-mortems", "https://github.com/danluu/post-mortems.git", "docs", (".",)),
]

DOC_EXTENSIONS = {".md", ".rst", ".txt"}
SKIP_DOC_DIRS = {".git", "node_modules", "__pycache__", ".github", "images", "assets"}


def clone_senior_knowledge_repos(dest_dir: str | Path, depth: int = 1) -> list[Path]:
    """Clona repositórios de PEPs, RFCs, System Design, OWASP e Post-Mortems."""
    return clone_elite_repos(dest_dir, repos=SENIOR_KNOWLEDGE_REPOS, depth=depth)


def iter_senior_docs(
    repos_dir: str | Path,
    repos: list[RepoSpec] | None = None,
    min_chars: int = 200,
    max_chars: int = 120_000,
) -> Iterable[dict[str, str]]:
    """Itera sobre documentos técnicos de arquitetura, segurança e design."""
    root = Path(repos_dir)
    selected = repos if repos is not None else SENIOR_KNOWLEDGE_REPOS

    for spec in selected:
        repo_path = root / spec.name
        if not repo_path.exists():
            continue
        for sub in spec.subpaths:
            scan_root = repo_path / sub
            if not scan_root.exists():
                continue
            for path in sorted(scan_root.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in DOC_EXTENSIONS:
                    continue
                if any(part in SKIP_DOC_DIRS or part.startswith(".") for part in path.parts):
                    continue
                try:
                    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
                except OSError:
                    continue
                if len(raw) < min_chars or len(raw) > max_chars:
                    continue
                rel = path.relative_to(repo_path)
                header = f"# Engineering Reference | source: {spec.name} | path: {rel}\n\n"
                yield {
                    "source": spec.name,
                    "path": str(rel),
                    "text": header + raw,
                }


def extract_git_commits_from_repo(
    repo_dir: str | Path,
    max_commits: int = 120,
    max_patch_chars: int = 8000,
    fetch_depth: int = 0,
) -> list[dict[str, str]]:
    """Extrai commits reais (mensagem + diff unificado) diretamente via `git log -p`."""
    repo = Path(repo_dir)
    if not (repo / ".git").exists():
        return []

    if fetch_depth > 1:
        subprocess.run(
            ["git", "-C", str(repo), "fetch", "--depth", str(fetch_depth)],
            capture_output=True,
            text=True,
            timeout=120,
        )

    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "log",
            "--no-merges",
            f"-n{max_commits}",
            "--pretty=format:<<<COMMIT>>>%H%n%s",
            "-p",
            "--",
            "*.py",
            "*.ts",
            "*.tsx",
            "*.js",
            "*.rs",
            "*.c",
            "*.h",
            "*.go",
        ],
        capture_output=True,
        text=True,
        errors="ignore",
        timeout=120,
    )
    if proc.returncode != 0 or not proc.stdout:
        return []

    commits: list[dict[str, str]] = []
    for block in proc.stdout.split("<<<COMMIT>>>"):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        if len(lines) < 4:
            continue
        sha = lines[0].strip()
        subject = lines[1].strip()
        patch = "\n".join(lines[2:]).strip()
        if not subject or "diff --git" not in patch:
            continue
        if len(patch) < 60 or len(patch) > max_patch_chars:
            continue
        commits.append(
            {
                "repo": repo.name,
                "sha": sha[:12],
                "subject": subject,
                "patch": patch,
            }
        )
    return commits


def format_commit_for_pretrain(commit: dict[str, str]) -> str:
    return (
        f"# Real Engineering Commit | repo: {commit['repo']} | sha: {commit['sha']}\n"
        f"# Message: {commit['subject']}\n"
        f"{commit['patch']}\n"
    )


def format_commit_for_review_sft(commit: dict[str, str], lang: str = "pt") -> dict[str, Any]:
    """Cria exemplo SFT bilíngue de engenharia/patch a partir de um commit real."""
    if lang == "pt":
        user = (
            f"No repositório `{commit['repo']}`, elabore o patch de engenharia (unified diff) "
            f"correspondente à seguinte mudança:\n\n**Objetivo:** {commit['subject']}"
        )
        assistant = (
            f"<|thought|>Vou estruturar a alteração cirúrgica em `{commit['repo']}` "
            f"para atender ao objetivo: {commit['subject']}, preservando compatibilidade e clareza.<|/thought|>\n"
            f"```diff\n{commit['patch']}\n```"
        )
    else:
        user = (
            f"In repository `{commit['repo']}`, produce the engineering patch (unified diff) "
            f"for the following change:\n\n**Goal:** {commit['subject']}"
        )
        assistant = (
            f"<|thought|>I will produce a clean, minimal unified diff in `{commit['repo']}` "
            f"for: {commit['subject']}.<|/thought|>\n"
            f"```diff\n{commit['patch']}\n```"
        )
    return {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


_THINK_OPEN_RE = re.compile(r"<think>\s*", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"\s*</think>", re.IGNORECASE)


def convert_opencode_reasoning_to_sft(row: dict[str, Any], max_output_chars: int = 12_000) -> dict[str, Any] | None:
    """Converte nvidia/OpenCodeReasoning traduzindo <think> para <|thought|> nativo."""
    prompt = str(row.get("input") or "").strip()
    output = str(row.get("output") or "").strip()
    if not prompt or not output:
        return None
    if len(output) > max_output_chars:
        solution = str(row.get("solution") or "").strip()
        if not solution:
            return None
        output = f"<|thought|>Analisando restrições, complexidade e casos de borda antes de implementar a solução ótima.<|/thought|>\n```python\n{solution}\n```"
    else:
        output = _THINK_OPEN_RE.sub("<|thought|>", output)
        output = _THINK_CLOSE_RE.sub("<|/thought|>", output)

    return {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": output},
        ]
    }


def convert_opencoder_stage2_to_sft(row: dict[str, Any]) -> dict[str, Any] | None:
    """Converte OpenCoder-LLM/opc-sft-stage2 (educational/evol/package) para SFT."""
    instruction = str(row.get("instruction") or "").strip()
    output = str(row.get("output") or "").strip()
    if not instruction or not output:
        return None
    return {
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": output},
        ]
    }


def _load_streaming_first_split(dataset_name: str, config_name: str | None = None):
    """Carrega dataset Parquet em streaming selecionando automaticamente o split disponível."""
    from datasets import load_dataset

    if config_name is not None:
        ds_obj = load_dataset(dataset_name, config_name, streaming=True)
    else:
        ds_obj = load_dataset(dataset_name, streaming=True)

    if hasattr(ds_obj, "keys"):
        if "train" in ds_obj:
            return ds_obj["train"]
        first_key = next(iter(ds_obj.keys()))
        return ds_obj[first_key]
    return ds_obj


def export_opencode_reasoning_sft(
    out_jsonl: str | Path,
    max_samples: int = 8_000,
) -> int:
    """Exporta raciocínios algorítmicos de nvidia/OpenCodeReasoning (split_0)."""
    ds = _load_streaming_first_split("nvidia/OpenCodeReasoning", "split_0")
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("a", encoding="utf-8") as f:
        for row in ds:
            item = convert_opencode_reasoning_to_sft(row)
            if item is None:
                continue
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            written += 1
            if written >= max_samples:
                break
    return written


def export_opencoder_stage2_sft(
    out_jsonl: str | Path,
    subsets: tuple[str, ...] = ("educational_instruct", "evol_instruct", "package_instruct"),
    max_per_subset: int = 3_000,
) -> int:
    """Exporta amostras SFT de OpenCoder-LLM/opc-sft-stage2."""
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("a", encoding="utf-8") as f:
        for subset in subsets:
            ds = _load_streaming_first_split("OpenCoder-LLM/opc-sft-stage2", subset)
            sub_count = 0
            for row in ds:
                item = convert_opencoder_stage2_to_sft(row)
                if item is None:
                    continue
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                written += 1
                sub_count += 1
                if sub_count >= max_per_subset:
                    break
    return written


def mix_with_replay(
    senior_jsonl: str | Path,
    replay_jsonl: str | Path,
    out_jsonl: str | Path,
    replay_ratio: float = 0.25,
    seed: int = 42,
) -> dict[str, int]:
    """Mistura dados sênior novos com Experience Replay do pré-treino base."""
    senior_lines = (
        [ln for ln in Path(senior_jsonl).read_text(encoding="utf-8").split("\n") if ln.strip()]
        if Path(senior_jsonl).exists()
        else []
    )
    replay_lines = (
        [ln for ln in Path(replay_jsonl).read_text(encoding="utf-8").split("\n") if ln.strip()]
        if Path(replay_jsonl).exists()
        else []
    )

    rng = random.Random(seed)
    target_replay = int(len(senior_lines) * (replay_ratio / max(1e-6, 1.0 - replay_ratio)))
    if replay_lines and target_replay > 0:
        if len(replay_lines) > target_replay:
            sampled_replay = rng.sample(replay_lines, target_replay)
        else:
            sampled_replay = list(replay_lines)
    else:
        sampled_replay = []

    combined = senior_lines + sampled_replay
    rng.shuffle(combined)

    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(combined) + ("\n" if combined else ""), encoding="utf-8")
    return {
        "senior": len(senior_lines),
        "replay": len(sampled_replay),
        "total": len(combined),
    }
