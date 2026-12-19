"""Sincronização segura com Google Drive via rclone para revezamento Colab <-> Kaggle.

Objetivos:
- Reutilizar exatamente a mesma pasta `MyDrive/Lloavece/` usada pelo Colab, sem precisar de FUSE/mount.
- Proteger contra colisão entre sessões paralelas via checagem de atividade recente (`ModTime` no Drive)
  e lock `.kaggle_lock.json` (zero modificação necessária no código do Colab).
- Garantir compatibilidade com `find_latest_checkpoint()` do Colab ao subir `step_XXXXXX.pt` e fazer
  cópia server-side instantânea para `latest.pt` (0 banda extra), mantendo os 2 steps mais novos no Drive.
- Commit lógico seguro: `stream_state.json` é sempre enviado POR ÚLTIMO após o checkpoint estar salvo.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable


_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")


def parse_step_number(filename: str) -> int | None:
    """Extrai o número do passo de `step_XXXXXX.pt`, ou retorna `None`."""
    m = _STEP_CKPT_RE.match(filename)
    return int(m.group(1)) if m else None


def parse_rclone_modtime(raw: str | None) -> datetime | None:
    """Converte timestamps RFC3339 retornados por `rclone lsjson` em `datetime` UTC."""
    if not raw or not isinstance(raw, str):
        return None
    val = raw.strip()
    if val.endswith("Z"):
        val = val[:-1] + "+00:00"
    # Trunca frações de segundo > 6 dígitos (nanossegundos do Go -> microssegundos do Python)
    if "." in val:
        head, tail = val.split(".", 1)
        tz_pos = -1
        for sep in ("+", "-"):
            idx = tail.find(sep)
            if idx != -1 and (tz_pos == -1 or idx < tz_pos):
                tz_pos = idx
        if tz_pos != -1:
            frac = tail[:tz_pos][:6]
            val = f"{head}.{frac}{tail[tz_pos:]}"
        else:
            val = f"{head}.{tail[:6]}"
    try:
        dt = datetime.fromisoformat(val)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def write_rclone_config_from_env(
    env_var: str = "RCLONE_CONF",
    config_path: str | Path | None = None,
) -> Path:
    """Grava o `rclone.conf` a partir de uma variável de ambiente/Secret sem jamais imprimir o conteúdo."""
    content = os.environ.get(env_var, "")
    if not content.strip():
        raise RuntimeError(
            f"Variável/Secret '{env_var}' está ausente ou vazia. "
            "Configure o Secret 'RCLONE_CONF' no Kaggle com o conteúdo de ~/.config/rclone/rclone.conf."
        )
    dest = Path(config_path) if config_path is not None else (Path.home() / ".config" / "rclone" / "rclone.conf")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Grava de forma atômica e com permissão restrita 0600
    fd, tmp_name = tempfile.mkstemp(prefix="rclone_cfg_", suffix=".conf", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content if content.endswith("\n") else content + "\n")
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, dest)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return dest


def _is_not_found_error(stderr: str) -> bool:
    low = (stderr or "").lower()
    return any(
        token in low
        for token in (
            "directory not found",
            "object not found",
            "file not found",
            "not found",
            "doesn't exist",
            "does not exist",
        )
    )


class RcloneSyncer:
    """Cliente rclone robusto para sincronizar o estado da Lloavece entre disco local e Google Drive."""

    def __init__(
        self,
        remote_root: str,
        local_root: str | Path,
        *,
        config_path: str | Path | None = None,
        max_retries: int = 3,
        timeout_sec: int = 1200,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        which_fn: Callable[[str], str | None] = shutil.which,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        clean_remote = remote_root.strip().rstrip("/")
        if not clean_remote or ":" not in clean_remote:
            raise ValueError(
                f"remote_root inválido: {remote_root!r}. Exemplo esperado: 'gdrive:Lloavece'."
            )
        self.remote_root = clean_remote
        self.local_root = Path(local_root)
        self.config_path = Path(config_path) if config_path is not None else None
        self.max_retries = max(1, int(max_retries))
        self.timeout_sec = max(30, int(timeout_sec))
        self._runner = runner
        self._which = which_fn
        self._sleep = sleep_fn

        if self._which("rclone") is None:
            raise RuntimeError("Binário 'rclone' não encontrado no PATH. Instale com `apt-get install -y rclone`.")

    def _base_cmd(self) -> list[str]:
        cmd = ["rclone"]
        if self.config_path is not None:
            cmd.extend(["--config", str(self.config_path)])
        return cmd

    def _remote_path(self, rel_path: str) -> str:
        rel = rel_path.strip("/")
        return f"{self.remote_root}/{rel}" if rel else self.remote_root

    def _local_path(self, rel_path: str) -> Path:
        return self.local_root / rel_path.strip("/")

    def _run(
        self,
        args: list[str],
        *,
        timeout: int | None = None,
        allow_not_found: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        cmd = self._base_cmd() + args
        last_err = ""
        for attempt in range(self.max_retries):
            try:
                proc = self._runner(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout or self.timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                last_err = f"timeout após {timeout or self.timeout_sec}s: {exc}"
                if attempt + 1 < self.max_retries:
                    self._sleep(min(15.0, float(2**attempt)))
                    continue
                raise RuntimeError(f"rclone {' '.join(args[:2])} falhou por {last_err}") from exc

            if proc.returncode == 0:
                return proc

            stderr = (proc.stderr or "").strip()
            if allow_not_found and _is_not_found_error(stderr):
                return proc

            last_err = stderr or f"exit_code={proc.returncode}"
            if attempt + 1 < self.max_retries:
                self._sleep(min(15.0, float(2**attempt)))
                continue

        raise RuntimeError(f"rclone {' '.join(args[:2])} falhou após {self.max_retries} tentativas: {last_err}")

    def list_files(self, rel_dir: str) -> list[dict[str, Any]]:
        """Lista arquivos de um diretório remoto via `rclone lsjson` (retorna `[]` se não existir)."""
        target = self._remote_path(rel_dir)
        proc = self._run(["lsjson", target], timeout=120, allow_not_found=True)
        if proc.returncode != 0:
            return []
        stdout = (proc.stdout or "").strip()
        if not stdout:
            return []
        try:
            items = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Resposta inválida de `rclone lsjson {target}`: {exc}") from exc
        if not isinstance(items, list):
            return []
        return [item for item in items if isinstance(item, dict) and not item.get("IsDir", False)]

    def pull_file(
        self,
        rel_path: str,
        *,
        local_rel_path: str | None = None,
        optional: bool = False,
    ) -> bool:
        """Baixa um arquivo remoto de forma atômica (`.dl_tmp` -> `os.replace`)."""
        dest = self._local_path(local_rel_path or rel_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".dl_tmp")
        remote = self._remote_path(rel_path)

        proc = self._run(
            [
                "copyto",
                remote,
                str(tmp),
                "--transfers", "1",
                "--retries", "3",
                "--low-level-retries", "5",
                "--contimeout", "60s",
                "--timeout", "300s",
            ],
            allow_not_found=optional,
        )
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            return False
        if not tmp.exists():
            if optional:
                return False
            raise RuntimeError(f"Download concluído sem arquivo local esperado: {tmp}")
        os.replace(tmp, dest)
        return True

    def push_file(
        self,
        rel_path_or_abs: str | Path,
        *,
        remote_rel_path: str | None = None,
    ) -> None:
        """Envia um arquivo local ao Google Drive (nunca apaga remoto em caso de falha)."""
        if isinstance(rel_path_or_abs, Path) or os.path.isabs(str(rel_path_or_abs)):
            src = Path(rel_path_or_abs)
            if remote_rel_path is None:
                remote_rel = str(src.relative_to(self.local_root))
            else:
                remote_rel = remote_rel_path
        else:
            src = self._local_path(rel_path_or_abs)
            remote_rel = remote_rel_path or rel_path_or_abs

        if not src.exists():
            raise FileNotFoundError(f"Arquivo local ausente para upload: {src}")

        remote = self._remote_path(remote_rel)
        self._run(
            [
                "copyto",
                str(src),
                remote,
                "--transfers", "1",
                "--retries", "3",
                "--low-level-retries", "5",
                "--contimeout", "60s",
                "--timeout", "300s",
            ]
        )

    def push_dir(self, rel_dir_or_abs: str | Path, *, remote_rel_dir: str | None = None) -> None:
        """Sincroniza um diretório local para o Google Drive via `rclone copy`."""
        if isinstance(rel_dir_or_abs, Path) or os.path.isabs(str(rel_dir_or_abs)):
            src = Path(rel_dir_or_abs)
            remote_rel = remote_rel_dir if remote_rel_dir is not None else str(src.relative_to(self.local_root))
        else:
            src = self._local_path(rel_dir_or_abs)
            remote_rel = remote_rel_dir or rel_dir_or_abs

        if not src.exists():
            raise FileNotFoundError(f"Diretório local ausente para upload: {src}")

        remote = self._remote_path(remote_rel)
        self._run(
            [
                "copy",
                str(src),
                remote,
                "--transfers", "2",
                "--retries", "3",
                "--low-level-retries", "5",
                "--contimeout", "60s",
                "--timeout", "300s",
            ]
        )

    def server_side_copy(self, src_rel_path: str, dst_rel_path: str) -> None:
        """Copia um arquivo dentro do próprio Google Drive (0 banda de upload/download)."""
        self._run(
            [
                "copyto",
                self._remote_path(src_rel_path),
                self._remote_path(dst_rel_path),
                "--retries", "3",
            ],
            timeout=180,
        )

    def delete_file(self, rel_path: str) -> None:
        """Remove um arquivo remoto específico (ignora se já não existir)."""
        self._run(
            ["deletefile", self._remote_path(rel_path)],
            timeout=120,
            allow_not_found=True,
        )

    def check_recent_remote_activity(
        self,
        work_subdir: str = "streaming_trillion",
        guard_minutes: float = 20.0,
        *,
        now: datetime | None = None,
    ) -> tuple[bool, str]:
        """Detecta se outra sessão (ex.: Colab) gravou recentemente no Drive.

        Ignora `.kaggle_lock.json` para não confundir com o próprio lock do Kaggle.
        """
        if guard_minutes <= 0:
            return False, ""
        cur = now or datetime.now(timezone.utc)
        base_rel = f"checkpoints/moe_upcycle/{work_subdir}"
        entries = self.list_files(base_rel) + self.list_files(f"{base_rel}/pretrain_ckpt")

        newest_name = ""
        newest_age_min: float | None = None
        for item in entries:
            name = str(item.get("Name") or item.get("Path") or "")
            if name in (".kaggle_lock.json",):
                continue
            if not (name in ("stream_state.json", "metrics_history.jsonl", "latest.pt") or parse_step_number(name) is not None):
                continue
            mt = parse_rclone_modtime(item.get("ModTime"))
            if mt is None:
                continue
            age_min = (cur - mt).total_seconds() / 60.0
            if age_min < 0:
                age_min = 0.0
            if newest_age_min is None or age_min < newest_age_min:
                newest_age_min = age_min
                newest_name = name

        if newest_age_min is not None and newest_age_min < guard_minutes:
            return (
                True,
                f"Arquivo '{newest_name}' foi atualizado no Drive há {newest_age_min:.1f} min (< {guard_minutes:.0f} min).",
            )
        return False, ""

    def _read_remote_json(self, rel_path: str) -> dict[str, Any] | None:
        fd, tmp_name = tempfile.mkstemp(prefix="lloavece_rjson_", suffix=".json")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            proc = self._run(
                ["copyto", self._remote_path(rel_path), str(tmp_path)],
                timeout=120,
                allow_not_found=True,
            )
            if proc.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
                return None
            data = json.loads(tmp_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (json.JSONDecodeError, OSError):
            return None
        finally:
            tmp_path.unlink(missing_ok=True)

    def acquire_lock(
        self,
        work_subdir: str,
        session_id: str,
        *,
        runner_name: str = "kaggle",
        stale_minutes: float = 120.0,
        force: bool = False,
        now_ts: float | None = None,
    ) -> None:
        """Adquire lock lógico `.kaggle_lock.json` para evitar duas sessões Kaggle simultâneas."""
        lock_rel = f"checkpoints/moe_upcycle/{work_subdir}/.kaggle_lock.json"
        now_val = float(now_ts if now_ts is not None else time.time())
        existing = self._read_remote_json(lock_rel)
        if existing and not force:
            other_id = str(existing.get("session_id") or "")
            other_ts = float(existing.get("ts") or 0.0)
            age_min = max(0.0, (now_val - other_ts) / 60.0)
            if other_id and other_id != session_id and age_min < stale_minutes:
                raise RuntimeError(
                    f"Lock ativo encontrado no Drive ({existing.get('runner', 'kaggle')}, "
                    f"sessão={other_id}, atualizado há {age_min:.1f} min). "
                    "Aguarde a outra sessão encerrar ou use --force-takeover."
                )

        self.heartbeat_lock(work_subdir, session_id, runner_name=runner_name, step=0, now_ts=now_val)

    def heartbeat_lock(
        self,
        work_subdir: str,
        session_id: str,
        *,
        runner_name: str = "kaggle",
        step: int = 0,
        now_ts: float | None = None,
    ) -> None:
        lock_rel = f"checkpoints/moe_upcycle/{work_subdir}/.kaggle_lock.json"
        local_lock = self._local_path(lock_rel)
        local_lock.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "runner": runner_name,
            "session_id": session_id,
            "step": int(step),
            "ts": float(now_ts if now_ts is not None else time.time()),
        }
        tmp = local_lock.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, local_lock)
        self.push_file(local_lock, remote_rel_path=lock_rel)

    def release_lock(self, work_subdir: str) -> None:
        lock_rel = f"checkpoints/moe_upcycle/{work_subdir}/.kaggle_lock.json"
        self.delete_file(lock_rel)
        self._local_path(lock_rel).unlink(missing_ok=True)

    def bootstrap_shared_workspace(self, work_subdir: str = "streaming_trillion") -> dict[str, Any]:
        """Baixa o estado compartilhado mais recente do Drive para retomada exata no disco local."""
        base_rel = f"checkpoints/moe_upcycle/{work_subdir}"
        pre_rel = f"{base_rel}/pretrain_ckpt"

        self.pull_file("tokenizer.json", optional=False)
        self.pull_file("checkpoints/moe_upcycle/best.pt", optional=False)

        has_state = self.pull_file(f"{base_rel}/stream_state.json", optional=True)
        has_metrics = self.pull_file(f"{base_rel}/metrics_history.jsonl", optional=True)
        has_sft = self.pull_file(f"{base_rel}/polyglot_refresh_sft.jsonl", optional=True)

        if not has_sft:
            for replay_rel in (
                "checkpoints/moe_upcycle/bilingual_polish/bilingual_polish.jsonl",
                "checkpoints/moe_upcycle/sft_bilingual_clean.jsonl",
                "data/sft_senior.jsonl",
            ):
                self.pull_file(replay_rel, optional=True)

        # Seleciona exatamente o checkpoint mais recente compatível com `find_latest_checkpoint()` do Colab
        files = self.list_files(pre_rel)
        step_candidates: list[tuple[int, str, datetime | None]] = []
        latest_entry: tuple[str, datetime | None] | None = None
        for item in files:
            name = str(item.get("Name") or item.get("Path") or "")
            size = int(item.get("Size") or 0)
            if size <= 0:
                continue
            mt = parse_rclone_modtime(item.get("ModTime"))
            step_num = parse_step_number(name)
            if step_num is not None:
                step_candidates.append((step_num, name, mt))
            elif name == "latest.pt":
                latest_entry = (name, mt)

        pulled_ckpt: str | None = None
        chosen_remote_name: str | None = None
        if step_candidates:
            step_candidates.sort(key=lambda t: t[0], reverse=True)
            chosen_remote_name = step_candidates[0][1]
            best_step_mt = step_candidates[0][2]
            # Se latest.pt existir e for estritamente mais novo que step_XXXXXX.pt por >60s, prioriza latest.pt
            if latest_entry is not None and latest_entry[1] is not None and best_step_mt is not None:
                if (latest_entry[1] - best_step_mt).total_seconds() > 60.0:
                    chosen_remote_name = latest_entry[0]
        elif latest_entry is not None:
            chosen_remote_name = latest_entry[0]

        if chosen_remote_name is not None:
            self.pull_file(
                f"{pre_rel}/{chosen_remote_name}",
                local_rel_path=f"{pre_rel}/latest.pt",
                optional=False,
            )
            pulled_ckpt = chosen_remote_name

        return {
            "has_stream_state": has_state,
            "has_metrics": has_metrics,
            "has_refresh_sft": has_sft,
            "pulled_ckpt_name": pulled_ckpt,
        }

    def sync_chunk_to_drive(
        self,
        work_subdir: str,
        *,
        global_step: int,
        local_ckpt: Path,
        keep_remote_steps: int = 2,
    ) -> str:
        """Publica checkpoint + estado do chunk no Drive em ordem atômica segura.

        Ordem obrigatória:
        1. Upload único de `local_ckpt` -> `step_XXXXXX.pt`.
        2. Cópia server-side no Google Drive: `step_XXXXXX.pt` -> `latest.pt` (0 banda extra).
        3. Poda de `step_*.pt` remotos antigos mantendo os `keep_remote_steps` mais novos.
        4. Upload de `metrics_history.jsonl` (se existir).
        5. Upload de `stream_state.json` POR ÚLTIMO (commit lógico do chunk).
        """
        base_rel = f"checkpoints/moe_upcycle/{work_subdir}"
        pre_rel = f"{base_rel}/pretrain_ckpt"
        step_name = f"step_{int(global_step):06d}.pt"
        step_rel = f"{pre_rel}/{step_name}"
        latest_rel = f"{pre_rel}/latest.pt"

        # 1. Checkpoint numerado (priorizado por find_latest_checkpoint() no Colab!)
        self.push_file(local_ckpt, remote_rel_path=step_rel)
        # 2. Espelho instantâneo server-side para latest.pt
        self.server_side_copy(step_rel, latest_rel)
        # 3. Poda segura dos antigos (nunca apaga o recém-enviado)
        if keep_remote_steps >= 1:
            remote_steps: list[tuple[int, str]] = []
            for item in self.list_files(pre_rel):
                name = str(item.get("Name") or item.get("Path") or "")
                snum = parse_step_number(name)
                if snum is not None:
                    remote_steps.append((snum, name))
            remote_steps.sort(key=lambda t: t[0], reverse=True)
            for _, old_name in remote_steps[keep_remote_steps:]:
                if old_name != step_name:
                    self.delete_file(f"{pre_rel}/{old_name}")

        # 4. Métricas
        metrics_local = self._local_path(f"{base_rel}/metrics_history.jsonl")
        if metrics_local.exists():
            self.push_file(metrics_local, remote_rel_path=f"{base_rel}/metrics_history.jsonl")

        # 5. Commit lógico: stream_state.json por último
        state_local = self._local_path(f"{base_rel}/stream_state.json")
        if state_local.exists():
            self.push_file(state_local, remote_rel_path=f"{base_rel}/stream_state.json")

        return step_name

    def sync_milestone_to_drive(
        self,
        work_subdir: str,
        *,
        promoted: bool,
        milestone_ckpt: Path | None = None,
        best_refreshed_ckpt: Path | None = None,
        export_dir: Path | None = None,
        keep_remote_milestones: int = 3,
        skip_export_push: bool = False,
    ) -> None:
        """Publica snapshots de marco (500M) e, se promovido pelo Gate, atualiza `best.pt` oficial."""
        base_rel = f"checkpoints/moe_upcycle/{work_subdir}"
        mil_rel = f"{base_rel}/milestones"

        if milestone_ckpt is not None and milestone_ckpt.exists():
            self.push_file(milestone_ckpt, remote_rel_path=f"{mil_rel}/{milestone_ckpt.name}")
            remote_mils = sorted(
                [
                    str(it.get("Name") or "")
                    for it in self.list_files(mil_rel)
                    if str(it.get("Name") or "").startswith("milestone_") and str(it.get("Name") or "").endswith("M.pt")
                ],
                reverse=True,
            )
            protected_name = milestone_ckpt.name
            for old_name in remote_mils[max(1, keep_remote_milestones) :]:
                if old_name != protected_name:
                    self.delete_file(f"{mil_rel}/{old_name}")

        if best_refreshed_ckpt is not None and best_refreshed_ckpt.exists():
            self.push_file(best_refreshed_ckpt, remote_rel_path=f"{mil_rel}/best_refreshed.pt")

        if promoted:
            official_best = self._local_path("checkpoints/moe_upcycle/best.pt")
            if official_best.exists():
                self.push_file(official_best, remote_rel_path="checkpoints/moe_upcycle/best.pt")
            if not skip_export_push and export_dir is not None and export_dir.exists():
                self.push_dir(export_dir, remote_rel_dir="exported/Lloavece-Koder-fp16")
