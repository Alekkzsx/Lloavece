"""Curadoria de repositórios open-source de referência mundial (Código-Ouro)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Iterable

from lloavece.train.dataset import CODE_EXTENSIONS, is_high_quality_code


@dataclass(frozen=True)
class RepoSpec:
    name: str
    url: str
    language: str
    subpaths: tuple[str, ...] = (".",)


# Projetos enormes e extremamente respeitados, balanceados para máximo aprendizado:
# ~75% Python + TypeScript/JS (alta densidade lógica) + ~25% Rust/C (sistemas e performance).
ELITE_REPOS: list[RepoSpec] = [
    RepoSpec("cpython", "https://github.com/python/cpython.git", "python", ("Lib",)),
    RepoSpec("fastapi", "https://github.com/fastapi/fastapi.git", "python", ("fastapi",)),
    RepoSpec("pydantic", "https://github.com/pydantic/pydantic.git", "python", ("pydantic",)),
    RepoSpec("pytest", "https://github.com/pytest-dev/pytest.git", "python", ("src/_pytest",)),
    RepoSpec("flask", "https://github.com/pallets/flask.git", "python", ("src/flask",)),
    RepoSpec("django", "https://github.com/django/django.git", "python", ("django",)),
    RepoSpec("typescript", "https://github.com/microsoft/TypeScript.git", "typescript", ("src/compiler",)),
    RepoSpec("react", "https://github.com/facebook/react.git", "javascript", ("packages/react/src", "packages/react-reconciler/src")),
    RepoSpec("vite", "https://github.com/vitejs/vite.git", "typescript", ("packages/vite/src",)),
    RepoSpec("tokio", "https://github.com/tokio-rs/tokio.git", "rust", ("tokio/src",)),
    RepoSpec("redis", "https://github.com/redis/redis.git", "c", ("src",)),
    RepoSpec("sqlite", "https://github.com/sqlite/sqlite.git", "c", ("src",)),
]

SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "dist", "build",
    "vendor", "third_party", "testdata", "fixtures", "migrations",
}


def clone_elite_repos(
    dest_dir: str | Path,
    repos: list[RepoSpec] | None = None,
    depth: int = 1,
) -> list[Path]:
    """Clona (ou reutiliza) os repositórios de elite com shallow clone (--depth 1)."""
    root = Path(dest_dir)
    root.mkdir(parents=True, exist_ok=True)
    selected = repos if repos is not None else ELITE_REPOS
    cloned_paths: list[Path] = []

    for spec in selected:
        target = root / spec.name
        if target.exists() and any(target.iterdir()):
            print(f"[Repos] Reutilizando {spec.name} em {target}")
            cloned_paths.append(target)
            continue

        print(f"[Repos] Clonando {spec.name} ({spec.url})...")
        use_sparse = spec.subpaths != (".",)
        if use_sparse:
            cmd = [
                "git", "clone", "--depth", str(depth),
                "--filter=blob:none", "--sparse",
                spec.url, str(target),
            ]
        else:
            cmd = ["git", "clone", "--depth", str(depth), spec.url, str(target)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[Repos] Aviso: falha ao clonar {spec.name}: {proc.stderr.strip()[:200]}")
            continue
        if use_sparse:
            subprocess.run(
                ["git", "-C", str(target), "sparse-checkout", "set", *spec.subpaths],
                capture_output=True,
                text=True,
            )
        cloned_paths.append(target)

    return cloned_paths


def iter_elite_repo_code(
    repos_dir: str | Path,
    repos: list[RepoSpec] | None = None,
    max_file_bytes: int = 250_000,
) -> Iterable[dict[str, str]]:
    """Itera sobre os arquivos de código curados dos repositórios de elite."""
    root = Path(repos_dir)
    selected = repos if repos is not None else ELITE_REPOS

    for spec in selected:
        repo_path = root / spec.name
        if not repo_path.exists():
            continue
        for sub in spec.subpaths:
            scan_root = repo_path / sub
            if not scan_root.exists():
                continue
            for path in sorted(scan_root.rglob("*")):
                if not path.is_file() or path.suffix not in CODE_EXTENSIONS:
                    continue
                if any(part in SKIP_DIRS or part.startswith(".") for part in path.parts):
                    continue
                try:
                    if path.stat().st_size > max_file_bytes:
                        continue
                    content = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if not is_high_quality_code(content):
                    continue
                rel = path.relative_to(repo_path)
                header = f"# repo: {spec.name} | path: {rel}\n"
                yield {
                    "repo": spec.name,
                    "path": str(rel),
                    "language": spec.language,
                    "text": header + content,
                }
