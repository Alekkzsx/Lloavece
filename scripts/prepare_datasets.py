"""Preparador unificado de datasets de referência para a Lloavece-Koder (Colab + Drive 5TB).

Gera 3 arquivos prontos para os 3 estágios de treino:
1. data/pretrain_base.jsonl  (BigCode The Stack Smol XL / StarCoderData, deduplicado)
2. data/pretrain_gold.jsonl  (Projetos Elite Open-Source + CommitPackFT diffs)
3. data/sft_master.jsonl     (OpenCodeInstruct score=1.0 + Magicoder + SWE-smith resolved + Trajetórias PT-BR/EN)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from lloavece.data.dedup import ExactDeduplicator
from lloavece.data.hf_loaders import (
    DEFAULT_STACK_LANGUAGES,
    convert_commitpack_to_pretrain_text,
    convert_commitpack_to_sft,
    export_magicoder_sft,
    export_opencodeinstruct_sft,
    export_swesmith_agent_sft,
    stream_commitpack_diffs,
    stream_the_stack_smol_xl,
)
from lloavece.data.repos import ELITE_REPOS, clone_elite_repos, iter_elite_repo_code
from lloavece.data.synthetic_sft import generate_local_tool_trajectories


PROFILES: dict[str, dict] = {
    "starter": {
        "stack_total": 12_000,
        "elite_repo_names": {"fastapi", "pydantic", "pytest", "flask"},
        "commitpack_per_lang": 500,
        "opencodeinstruct": 4_000,
        "magicoder": 2_500,
        "swesmith": 400,
        "local_tools": 1_500,
    },
    "standard": {
        "stack_total": 60_000,
        "elite_repo_names": None,  # todos os 12 projetos de elite
        "commitpack_per_lang": 2_500,
        "opencodeinstruct": 30_000,
        "magicoder": 15_000,
        "swesmith": 2_000,
        "local_tools": 6_000,
    },
    "massive": {
        "stack_total": 300_000,
        "elite_repo_names": None,
        "commitpack_per_lang": 10_000,
        "opencodeinstruct": 150_000,
        "magicoder": 60_000,
        "swesmith": 8_000,
        "local_tools": 20_000,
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
    parser = argparse.ArgumentParser(description="Prepara datasets de elite da Lloavece-Koder")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/Lloavece")
    parser.add_argument("--profile", default="starter", choices=["starter", "standard", "massive"])
    parser.add_argument("--skip-hf", action="store_true", help="Pula downloads do Hugging Face (usa só repos locais)")
    parser.add_argument("--skip-repos", action="store_true", help="Pula clonagem de repositórios open-source")
    args = parser.parse_args()

    cfg = PROFILES[args.profile]
    drive = Path(args.drive_dir)
    data_dir = drive / "data"
    repos_dir = drive / "elite_repos"
    data_dir.mkdir(parents=True, exist_ok=True)

    base_jsonl = data_dir / "pretrain_base.jsonl"
    gold_jsonl = data_dir / "pretrain_gold.jsonl"
    sft_jsonl = data_dir / "sft_master.jsonl"

    dedup = ExactDeduplicator()

    # 1. Pré-treino Base (BigCode The Stack Smol XL balanceado por linguagem)
    if not args.skip_hf and not base_jsonl.exists():
        print(f"[1/3] Baixando pré-treino base (perfil={args.profile})...")
        lang_counts = {
            lang: max(1, int(cfg["stack_total"] * weight))
            for lang, weight in DEFAULT_STACK_LANGUAGES.items()
        }
        written_base = 0
        try:
            with base_jsonl.open("w", encoding="utf-8") as f:
                for code in stream_the_stack_smol_xl(lang_counts):
                    if not dedup.is_unique(code):
                        continue
                    f.write(json.dumps({"text": code}, ensure_ascii=False) + "\n")
                    written_base += 1
            print(f"    -> pretrain_base.jsonl: {written_base:,} arquivos únicos")
        except Exception as exc:
            print(f"    -> Aviso ao baixar the-stack-smol-xl: {exc}")
            if written_base == 0 and base_jsonl.exists():
                base_jsonl.unlink()
    else:
        print(f"[1/3] Pulando pré-treino base (já existe ou --skip-hf).")

    # 2. Annealing Código-Ouro (Repositórios Elite + CommitPackFT diffs)
    selected_repos = (
        [r for r in ELITE_REPOS if r.name in cfg["elite_repo_names"]]
        if cfg["elite_repo_names"] is not None
        else ELITE_REPOS
    )
    if not args.skip_repos:
        print(f"[2/3] Clonando {len(selected_repos)} repositórios de referência mundial...")
        clone_elite_repos(repos_dir, repos=selected_repos)

    commit_sft_rows: list[dict] = []
    if not gold_jsonl.exists():
        written_gold = 0
        with gold_jsonl.open("w", encoding="utf-8") as f:
            if repos_dir.exists():
                for item in iter_elite_repo_code(repos_dir, repos=selected_repos):
                    if not dedup.is_unique(item["text"]):
                        continue
                    f.write(json.dumps({"text": item["text"]}, ensure_ascii=False) + "\n")
                    written_gold += 1

            if not args.skip_hf:
                print("    -> Adicionando diffs reais do bigcode/commitpackft...")
                try:
                    for row in stream_commitpack_diffs(
                        ["python", "javascript", "typescript", "rust"],
                        max_per_lang=cfg["commitpack_per_lang"],
                    ):
                        pre_text = convert_commitpack_to_pretrain_text(row)
                        if pre_text and dedup.is_unique(pre_text):
                            f.write(json.dumps({"text": pre_text}, ensure_ascii=False) + "\n")
                            written_gold += 1
                        sft_item = convert_commitpack_to_sft(row)
                        if sft_item is not None and len(commit_sft_rows) < cfg["commitpack_per_lang"] * 2:
                            commit_sft_rows.append(sft_item)
                except Exception as exc:
                    print(f"    -> Aviso ao baixar commitpackft (seguindo sem ele): {exc}")

        print(f"    -> pretrain_gold.jsonl: {written_gold:,} arquivos/diffs únicos")
    else:
        print("[2/3] pretrain_gold.jsonl já existe.")

    # 3. SFT Master (Verificado por Testes + Agente + Bilíngue PT-BR/EN)
    if not sft_jsonl.exists():
        print("[3/3] Montando sft_master.jsonl...")
        counts: dict[str, int] = {}

        if not args.skip_hf:
            for key, fn, kwargs in [
                ("opencodeinstruct_verified", export_opencodeinstruct_sft, {"max_samples": cfg["opencodeinstruct"], "min_test_score": 1.0}),
                ("magicoder_oss", export_magicoder_sft, {"max_samples": cfg["magicoder"]}),
                ("swesmith_resolved", export_swesmith_agent_sft, {"max_samples": cfg["swesmith"]}),
            ]:
                try:
                    counts[key] = fn(sft_jsonl, **kwargs)
                    print(f"    -> {key}: {counts[key]:,} amostras")
                except Exception as exc:
                    print(f"    -> Aviso ao baixar {key} (seguindo sem ele): {exc}")
                    counts[key] = 0

        if commit_sft_rows:
            with sft_jsonl.open("a", encoding="utf-8") as f:
                for item in commit_sft_rows:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            counts["commitpack_sft"] = len(commit_sft_rows)

        if repos_dir.exists():
            counts["native_bilingual_tools"] = generate_local_tool_trajectories(
                repos_dir, sft_jsonl, max_examples=cfg["local_tools"]
            )

        total_sft = _shuffle_jsonl(sft_jsonl)
        print(f"    -> sft_master.jsonl: {total_sft:,} conversas embaralhadas | detalhe={counts}")
    else:
        print("[3/3] sft_master.jsonl já existe.")

    print(
        f"\nResumo final: verificados={dedup.total_checked:,} | "
        f"únicos={dedup.unique_count:,} | duplicatas removidas={dedup.duplicates_skipped:,}"
    )


if __name__ == "__main__":
    main()
