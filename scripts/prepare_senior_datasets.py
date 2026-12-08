"""Preparador de datasets Sênior (100% Parquet + Git nativo + 25% Replay) para a Lloavece-Koder.

Gera no Google Drive:
- data/pretrain_senior.jsonl: 12 repos de elite + PEPs/RFCs/SystemDesign/OWASP/PostMortems + commits reais (git log) + 25% Replay do pretrain_base.jsonl
- data/sft_senior.jsonl: OpenCodeReasoning (<|thought|>) + OpenCoder Stage 2 + OpenCodeInstruct (score=1.0) + Magicoder + SWE-smith (tool, resolved) + Code Review & Ferramentas PT-BR/EN
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from lloavece.data.dedup import ExactDeduplicator
from lloavece.data.hf_loaders import (
    export_magicoder_sft,
    export_opencodeinstruct_sft,
    export_swesmith_agent_sft,
)
from lloavece.data.repos import ELITE_REPOS, clone_elite_repos, iter_elite_repo_code
from lloavece.data.senior_sources import (
    clone_senior_knowledge_repos,
    export_opencode_reasoning_sft,
    export_opencoder_stage2_sft,
    extract_git_commits_from_repo,
    format_commit_for_pretrain,
    format_commit_for_review_sft,
    iter_senior_docs,
    mix_with_replay,
)
from lloavece.data.synthetic_sft import generate_local_tool_trajectories


SENIOR_PROFILES: dict[str, dict] = {
    "focused": {
        "commit_depth": 80,
        "commits_per_repo": 60,
        "opencode_reasoning": 4_000,
        "opencoder_per_subset": 2_000,
        "opencodeinstruct": 6_000,
        "magicoder": 3_000,
        "swesmith": 1_000,
        "local_tools": 2_500,
        "replay_ratio": 0.25,
    },
    "full": {
        "commit_depth": 180,
        "commits_per_repo": 150,
        "opencode_reasoning": 15_000,
        "opencoder_per_subset": 8_000,
        "opencodeinstruct": 25_000,
        "magicoder": 12_000,
        "swesmith": 3_000,
        "local_tools": 6_000,
        "replay_ratio": 0.25,
    },
}


def _shuffle_jsonl(path: Path, seed: int = 42) -> int:
    if not path.exists():
        return 0
    lines = [ln for ln in path.read_text(encoding="utf-8").split("\n") if ln.strip()]
    rng = random.Random(seed)
    rng.shuffle(lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara datasets Sênior de ponta para incrementação da Lloavece-Koder")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Diretório local rápido para clonar repos (padrão: /content/lloavece_work no Colab, ou <drive>)",
    )
    parser.add_argument("--profile", default="focused", choices=["focused", "full"])
    parser.add_argument("--skip-hf", action="store_true")
    parser.add_argument("--skip-repos", action="store_true")
    parser.add_argument("--force", action="store_true", help="Regera arquivos mesmo se já existirem")
    args = parser.parse_args()

    cfg = SENIOR_PROFILES[args.profile]
    drive = Path(args.drive_dir)
    if args.work_dir:
        work_root = Path(args.work_dir)
    elif Path("/content").exists():
        work_root = Path("/content/lloavece_work")
    else:
        work_root = drive
    data_dir = drive / "data"
    repos_dir = work_root / "elite_repos"
    senior_docs_dir = work_root / "senior_docs"
    data_dir.mkdir(parents=True, exist_ok=True)

    base_jsonl = data_dir / "pretrain_base.jsonl"
    raw_senior_jsonl = data_dir / "pretrain_senior_raw.jsonl"
    senior_jsonl = data_dir / "pretrain_senior.jsonl"
    sft_senior_jsonl = data_dir / "sft_senior.jsonl"

    dedup = ExactDeduplicator()

    # 1. Clonar todos os 12 repositórios de elite + 5 repositórios de arquitetura/OWASP/PEPs/RFCs
    if not args.skip_repos:
        print("[1/4] Clonando/reutilizando os 12 repositórios Open-Source de Elite...")
        clone_elite_repos(repos_dir, repos=ELITE_REPOS, depth=1)
        print("[1/4] Clonando/reutilizando PEPs, Rust RFCs, System Design, OWASP e Post-Mortems...")
        clone_senior_knowledge_repos(senior_docs_dir, depth=1)

    # 2. Montar CPT Sênior + Commits reais (git log -p) + 25% Replay
    commit_sft_examples: list[dict] = []
    if args.force or not senior_jsonl.exists():
        print("[2/4] Montando corpus de Engenharia Sênior (código de elite + docs + commits reais)...")
        counts = {"elite_code": 0, "senior_docs": 0, "git_commits": 0}
        with raw_senior_jsonl.open("w", encoding="utf-8") as f:
            if repos_dir.exists():
                for item in iter_elite_repo_code(repos_dir, repos=ELITE_REPOS):
                    if dedup.is_unique(item["text"]):
                        f.write(json.dumps({"text": item["text"]}, ensure_ascii=False) + "\n")
                        counts["elite_code"] += 1

                print("    -> Extraindo commits/diffs reais via `git log -p` dos projetos de elite...")
                for spec in ELITE_REPOS:
                    repo_path = repos_dir / spec.name
                    if not repo_path.exists():
                        continue
                    commits = extract_git_commits_from_repo(
                        repo_path,
                        max_commits=cfg["commits_per_repo"],
                        fetch_depth=cfg["commit_depth"],
                    )
                    for idx, cm in enumerate(commits):
                        pre_text = format_commit_for_pretrain(cm)
                        if dedup.is_unique(pre_text):
                            f.write(json.dumps({"text": pre_text}, ensure_ascii=False) + "\n")
                            counts["git_commits"] += 1
                        lang = "pt" if idx % 2 == 0 else "en"
                        commit_sft_examples.append(format_commit_for_review_sft(cm, lang=lang))

            if senior_docs_dir.exists():
                for doc in iter_senior_docs(senior_docs_dir):
                    if dedup.is_unique(doc["text"]):
                        f.write(json.dumps({"text": doc["text"]}, ensure_ascii=False) + "\n")
                        counts["senior_docs"] += 1

        mix_stats = mix_with_replay(
            raw_senior_jsonl,
            base_jsonl,
            senior_jsonl,
            replay_ratio=cfg["replay_ratio"],
        )
        print(f"    -> pretrain_senior.jsonl pronto: {counts} | replay_mix={mix_stats}")
    else:
        print("[2/4] pretrain_senior.jsonl já existe (use --force para regerar).")

    # 3. Montar SFT Sênior Bilíngue (100% Parquet nativo + Ferramentas & Code Review PT-BR/EN)
    if args.force or not sft_senior_jsonl.exists():
        if sft_senior_jsonl.exists():
            sft_senior_jsonl.unlink()
        print(f"[3/4] Montando sft_senior.jsonl (perfil={args.profile})...")
        sft_counts: dict[str, int] = {}

        if not args.skip_hf:
            for key, fn, kwargs in [
                ("opencode_reasoning", export_opencode_reasoning_sft, {"max_samples": cfg["opencode_reasoning"]}),
                ("opencoder_stage2", export_opencoder_stage2_sft, {"max_per_subset": cfg["opencoder_per_subset"]}),
                ("opencodeinstruct_verified", export_opencodeinstruct_sft, {"max_samples": cfg["opencodeinstruct"], "min_test_score": 1.0}),
                ("magicoder_oss", export_magicoder_sft, {"max_samples": cfg["magicoder"]}),
                ("swesmith_tool_resolved", export_swesmith_agent_sft, {"max_samples": cfg["swesmith"]}),
            ]:
                try:
                    sft_counts[key] = fn(sft_senior_jsonl, **kwargs)
                    print(f"    -> {key}: {sft_counts[key]:,} amostras")
                except Exception as exc:
                    print(f"    -> Aviso ao baixar {key} (seguindo sem ele): {exc}")
                    sft_counts[key] = 0

        if commit_sft_examples:
            with sft_senior_jsonl.open("a", encoding="utf-8") as f:
                for item in commit_sft_examples:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            sft_counts["git_commit_review_sft"] = len(commit_sft_examples)

        if repos_dir.exists():
            sft_counts["native_bilingual_tools"] = generate_local_tool_trajectories(
                repos_dir, sft_senior_jsonl, max_examples=cfg["local_tools"]
            )

        total_sft = _shuffle_jsonl(sft_senior_jsonl)
        print(f"    -> sft_senior.jsonl: {total_sft:,} conversas embaralhadas | detalhe={sft_counts}")
    else:
        print("[3/4] sft_senior.jsonl já existe (use --force para regerar).")

    print(
        f"\n[4/4] Concluído! Dedup CPT: verificados={dedup.total_checked:,} | "
        f"únicos={dedup.unique_count:,} | duplicatas removidas={dedup.duplicates_skipped:,}"
    )


if __name__ == "__main__":
    main()
