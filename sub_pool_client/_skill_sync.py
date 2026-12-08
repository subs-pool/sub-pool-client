"""Authenticated best-effort auto-install/update of the `subpool` agent skill.

Called by `sp-*` CLIs *only after* the pool server has verified that the
caller's API key is valid (e.g. a successful `/credentials/lease` or
`/credentials/whoami` 200) AND only for **interactive** terminal runs by
default (never during `-p` / scripted runs, piped automation, containers, or
Harbor sandboxes, unless explicitly opted in via `SUB_POOL_SKILL_SYNC=1`).

Safety guarantees:
- Fetches the deterministic gzipped tarball from
  `GET /skills/subpool/bundle.tar.gz` with `Authorization: Bearer <key>`,
  `follow_redirects=False`, streaming size cap, and `If-None-Match` ETag
  caching (never executes remote shell scripts).
- Validates every tar member against path traversal, symlinks, hardlinks,
  and oversized files, then installs atomically under a cross-process
  non-blocking `fcntl.flock`.
- **Preserves user customizations**:
  - Never overwrites a symlink (e.g. developer linking `~/.claude/skills/subpool`
    to a local git checkout).
  - Never overwrites a `.git` checkout, an unmanaged pre-existing directory
    lacking `.subpool-managed`, or a managed directory whose files were edited
    or added locally (pass `SUB_POOL_SKILL_SYNC=force` to override unmanaged /
    locally-edited directories; symlinks are still never clobbered).

Opt out completely with `SUB_POOL_SKILL_SYNC=0`.
"""
from __future__ import annotations

from contextlib import suppress
import hashlib
import io
import json
import logging
import os
from pathlib import Path, PurePosixPath
import secrets
import shutil
import tarfile
import time
from typing import Any, Mapping

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

import httpx

from sub_pool_client._client_id import client_headers
from sub_pool_client.egress_sidecar import is_running_in_container

log = logging.getLogger(__name__)

SKILL_NAME = "subpool"
MANAGED_MANIFEST_NAME = ".subpool-managed"
SKILL_SYNC_ENV = "SUB_POOL_SKILL_SYNC"
HARBOR_ENV = "SUB_POOL_HARBOR"
CLAUDE_SKILLS_DIR_ENV = "CLAUDE_SKILLS_DIR"

SKILL_SYNC_INTERVAL_S = 3600.0
_MAX_TAR_MEMBERS = 100
_MAX_FILE_BYTES = 2 * 1024 * 1024
_MAX_TOTAL_BYTES = 5 * 1024 * 1024
_BUNDLE_PATH = f"/skills/{SKILL_NAME}/bundle.tar.gz"


def skill_sync_enabled(
    env: Mapping[str, str] | None = None,
    *,
    interactive: bool = True,
) -> bool:
    """True only for interactive developer sessions (or explicit opt-in).

    - `SUB_POOL_SKILL_SYNC=0/false/no/off` always disables.
    - `SUB_POOL_SKILL_SYNC=1/true/yes/on/force` always enables (unless
      `SUB_POOL_HARBOR` is set).
    - Harbor sandboxes (`SUB_POOL_HARBOR=1`), containers, and non-interactive /
      scripted (`-p`, piped) runs default to disabled so automated auditors
      never get unexpected skills injected into their prompt context.
    """
    src = os.environ if env is None else env
    harbor = (src.get(HARBOR_ENV) or "").strip().lower()
    if harbor not in ("", "0", "false", "no", "off"):
        return False
    raw = (src.get(SKILL_SYNC_ENV) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on", "force"):
        return True
    if not interactive:
        return False
    if is_running_in_container():
        return False
    return True


def _force_overwrite_requested(env: Mapping[str, str] | None = None) -> bool:
    src = os.environ if env is None else env
    return (src.get(SKILL_SYNC_ENV) or "").strip().lower() == "force"


def default_skills_dir(env: Mapping[str, str] | None = None) -> Path:
    src = os.environ if env is None else env
    raw = (src.get(CLAUDE_SKILLS_DIR_ENV) or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".claude" / "skills"


def _resolve_target_dirs(
    *,
    env: Mapping[str, str] | None = None,
    claude_home: Path | None = None,
) -> list[Path]:
    """Skill root directories to keep updated (deduplicated after symlink
    resolution)."""
    src = os.environ if env is None else env
    primary = default_skills_dir(src)
    targets = [primary]
    explicit_dir = bool((src.get(CLAUDE_SKILLS_DIR_ENV) or "").strip())
    if claude_home is not None and not explicit_dir:
        pool_skills = claude_home / "skills"
        try:
            same = pool_skills.resolve() == primary.resolve()
        except OSError:
            same = pool_skills == primary
        if not same:
            targets.append(pool_skills)
    return targets


def _compute_dir_manifest(skill_dir: Path) -> dict[str, str] | None:
    """Return `{rel_posix: sha256}` for all regular files under `skill_dir`
    (excluding `.subpool-managed`), or None if any symlink or unreadable file
    is encountered."""
    files: dict[str, str] = {}
    try:
        for entry in sorted(skill_dir.rglob("*")):
            if entry.is_symlink():
                return None
            rel = entry.relative_to(skill_dir).as_posix()
            if rel == MANAGED_MANIFEST_NAME:
                continue
            if entry.is_file():
                files[rel] = hashlib.sha256(entry.read_bytes()).hexdigest()
    except OSError:
        return None
    return files


def is_target_writable_for_sync(
    final_dir: Path,
    *,
    force_overwrite: bool = False,
) -> tuple[bool, str]:
    """Decide whether auto-sync may create or replace `final_dir`.

    Protects symlinks (always), git repos (always), unmanaged pre-existing
    directories, and locally modified managed directories (unless
    `force_overwrite=True`).
    """
    if final_dir.is_symlink():
        return False, "symlink"
    if not final_dir.exists():
        return True, "missing"
    if not final_dir.is_dir():
        return False, "not_dir"
    if (final_dir / ".git").exists():
        return False, "git_repo"
    if force_overwrite:
        return True, "forced"
    manifest_path = final_dir / MANAGED_MANIFEST_NAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return False, "unmanaged"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, "unmanaged"
    expected = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(expected, dict) or not expected:
        return False, "unmanaged"
    actual = _compute_dir_manifest(final_dir)
    if actual is None or actual != expected:
        return False, "modified"
    return True, "managed_clean"


def _state_path(root: Path) -> Path:
    return root / "skill-sync.json"


def _read_state(root: Path) -> dict[str, Any]:
    path = _state_path(root)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_state(root: Path, state: Mapping[str, Any]) -> None:
    path = _state_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if hasattr(os, "fchmod"):
                os.fchmod(f.fileno(), 0o600)
            f.write(json.dumps(state, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def _try_acquire_sync_lock(root: Path) -> int | None:
    """Acquire a non-blocking cross-process lock so concurrent `sp-*` runs
    don't race on directory swaps or duplicate downloads. Returns the lock fd
    on success, or None if another process currently holds it (returns -1 on
    platforms without fcntl)."""
    if fcntl is None:
        return -1
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".skill-sync.lock"
    fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except OSError:
        os.close(fd)
        return -1
    return fd


def _release_sync_lock(fd: int) -> None:
    if fd < 0:
        return
    try:
        if fcntl is not None:
            with suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        with suppress(OSError):
            os.close(fd)


def _validate_member_relpath(raw_name: str, skill_name: str) -> PurePosixPath:
    if not raw_name or "\x00" in raw_name or "\\" in raw_name:
        raise ValueError(f"unsafe tar entry name: {raw_name!r}")
    p = PurePosixPath(raw_name)
    if p.is_absolute():
        raise ValueError(f"absolute tar entry path rejected: {raw_name!r}")
    parts = [part for part in p.parts if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"path traversal entry rejected: {raw_name!r}")
    if parts[0] != skill_name:
        raise ValueError(f"unexpected skill root in tar entry: {raw_name!r}")
    if ":" in parts[0]:
        raise ValueError(f"drive-prefixed tar entry rejected: {raw_name!r}")
    return PurePosixPath(*parts)


def safe_extract_skill_bundle(
    tar_bytes: bytes,
    dest_root: Path,
    *,
    skill_name: str = SKILL_NAME,
    force_overwrite: bool = False,
) -> Path:
    """Validate and atomically unpack a skill `.tar.gz` into `dest_root / skill_name`.

    Rejects symlinks, hardlinks, device files, absolute paths, `..` traversal,
    entries outside `<skill_name>/`, oversized bundles, and archives missing
    `<skill_name>/SKILL.md`. Also writes a `.subpool-managed` SHA-256 manifest
    so future syncs can detect local user edits and avoid clobbering them.
    """
    final_dir = dest_root / skill_name
    writable, reason = is_target_writable_for_sync(
        final_dir, force_overwrite=force_overwrite,
    )
    if not writable:
        raise PermissionError(f"refusing to overwrite protected skill dir ({reason}): {final_dir}")

    dest_root.mkdir(parents=True, exist_ok=True)
    stage_parent = dest_root / f".{skill_name}-stage-{os.getpid()}-{secrets.token_hex(4)}"
    stage_parent.mkdir(mode=0o700)
    backup_dir: Path | None = None

    try:
        total_bytes = 0
        count = 0
        manifest_files: dict[str, str] = {}
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
            for member in tar.getmembers():
                count += 1
                if count > _MAX_TAR_MEMBERS:
                    raise ValueError(f"skill bundle has too many entries (>{_MAX_TAR_MEMBERS})")
                if not (member.isreg() or member.isdir()):
                    raise ValueError(f"unsupported tar entry type for {member.name!r}")
                rel = _validate_member_relpath(member.name, skill_name)
                out_path = stage_parent.joinpath(*rel.parts)
                if member.isdir():
                    out_path.mkdir(parents=True, exist_ok=True)
                    continue
                if member.size < 0 or member.size > _MAX_FILE_BYTES:
                    raise ValueError(f"skill file too large: {member.name!r} ({member.size} bytes)")
                total_bytes += member.size
                if total_bytes > _MAX_TOTAL_BYTES:
                    raise ValueError(f"skill bundle exceeds max size ({_MAX_TOTAL_BYTES} bytes)")
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise ValueError(f"unable to read tar member {member.name!r}")
                data = extracted.read(_MAX_FILE_BYTES + 1)
                if len(data) > _MAX_FILE_BYTES:
                    raise ValueError(f"skill file exceeded declared size: {member.name!r}")
                inner_rel = PurePosixPath(*rel.parts[1:]).as_posix()
                if inner_rel == MANAGED_MANIFEST_NAME:
                    # We compute our own authoritative manifest from the extracted files below.
                    continue
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(data)
                with suppress(OSError):
                    os.chmod(out_path, 0o644)
                manifest_files[inner_rel] = hashlib.sha256(data).hexdigest()

        staged_skill = stage_parent / skill_name
        if not (staged_skill / "SKILL.md").is_file():
            raise ValueError(f"skill bundle missing {skill_name}/SKILL.md")

        manifest_path = staged_skill / MANAGED_MANIFEST_NAME
        manifest_path.write_text(
            json.dumps({"version": 1, "files": manifest_files}, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with suppress(OSError):
            os.chmod(manifest_path, 0o644)

        # Swap staged_skill into dest_root / skill_name, rolling back on error.
        if final_dir.exists() or final_dir.is_symlink():
            backup_dir = dest_root / f".{skill_name}-old-{os.getpid()}-{secrets.token_hex(4)}"
            os.replace(final_dir, backup_dir)
        try:
            os.replace(staged_skill, final_dir)
        except BaseException:
            if backup_dir is not None and backup_dir.exists() and not final_dir.exists():
                with suppress(OSError):
                    os.replace(backup_dir, final_dir)
            raise
        if backup_dir is not None:
            if backup_dir.is_symlink() or backup_dir.is_file():
                with suppress(OSError):
                    backup_dir.unlink()
            else:
                shutil.rmtree(backup_dir, ignore_errors=True)
        return final_dir
    finally:
        shutil.rmtree(stage_parent, ignore_errors=True)


async def sync_skill_from_pool(
    pool_url: str,
    api_key: str,
    *,
    kind: str,
    root: Path,
    claude_home: Path | None = None,
    env: Mapping[str, str] | None = None,
    interactive: bool = True,
    force: bool = False,
    interval_s: float = SKILL_SYNC_INTERVAL_S,
    timeout_s: float = 5.0,
) -> str:
    """Best-effort authenticated install/update of the `subpool` skill.

    Must ONLY be invoked after `api_key` has been verified against `pool_url`.
    Only runs for interactive sessions by default (`interactive=True`, not in
    Harbor/containers). Never raises and never logs or persists `api_key`.
    """
    try:
        if not pool_url or not api_key:
            return "disabled"
        if not skill_sync_enabled(env, interactive=interactive):
            return "disabled"

        force_overwrite = _force_overwrite_requested(env)
        all_targets = _resolve_target_dirs(env=env, claude_home=claude_home)
        writable_targets: list[Path] = []
        for target in all_targets:
            ok, reason = is_target_writable_for_sync(
                target / SKILL_NAME, force_overwrite=force_overwrite,
            )
            if ok:
                writable_targets.append(target)
            else:
                log.debug("skipping skill sync for %s (%s)", target / SKILL_NAME, reason)
        if not writable_targets:
            return "skipped_protected"

        all_installed = all((d / SKILL_NAME / "SKILL.md").is_file() for d in writable_targets)

        base_url = pool_url.rstrip("/")
        state_key = f"{base_url}|{'|'.join(str(d) for d in writable_targets)}"
        state = _read_state(root)
        entry = state.get(state_key) if isinstance(state.get(state_key), dict) else {}
        now = time.time()
        last_checked = float(entry.get("checked_at") or 0.0)
        cached_etag = str(entry.get("etag") or "").strip()

        if all_installed and not force and (now - last_checked) < interval_s:
            return "cooldown"

        lock_fd = _try_acquire_sync_lock(root)
        if lock_fd is None:
            return "busy"
        try:
            # Re-check targets & state after acquiring lock in case a sibling just synced.
            writable_targets = [
                t for t in all_targets
                if is_target_writable_for_sync(
                    t / SKILL_NAME, force_overwrite=force_overwrite,
                )[0]
            ]
            if not writable_targets:
                return "skipped_protected"
            all_installed = all((d / SKILL_NAME / "SKILL.md").is_file() for d in writable_targets)
            state_key = f"{base_url}|{'|'.join(str(d) for d in writable_targets)}"
            state = _read_state(root)
            entry = state.get(state_key) if isinstance(state.get(state_key), dict) else {}
            now = time.time()
            last_checked = float(entry.get("checked_at") or 0.0)
            cached_etag = str(entry.get("etag") or "").strip()
            if all_installed and not force and (now - last_checked) < interval_s:
                return "cooldown"

            req_headers = {
                **client_headers(kind),
                "Authorization": f"Bearer {api_key}",
            }
            if all_installed and cached_etag and not force:
                req_headers["If-None-Match"] = cached_etag

            async with httpx.AsyncClient(
                base_url=base_url,
                follow_redirects=False,
                timeout=httpx.Timeout(timeout_s, connect=min(timeout_s, 3.0)),
            ) as client:
                async with client.stream("GET", _BUNDLE_PATH, headers=req_headers) as resp:
                    status_code = resp.status_code
                    etag = (resp.headers.get("etag") or "").strip()
                    if status_code in (401, 403):
                        return "unauthorized"
                    if status_code == 304:
                        state[state_key] = {"etag": etag or cached_etag, "checked_at": now}
                        with suppress(OSError):
                            _write_state(root, state)
                        return "not_modified"
                    if status_code != 200:
                        return "unavailable"
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes():
                        buf.extend(chunk)
                        if len(buf) > _MAX_TOTAL_BYTES:
                            log.warning("skill bundle response exceeded %d bytes; ignoring", _MAX_TOTAL_BYTES)
                            return "error"
                    raw_bundle = bytes(buf)

            for target in writable_targets:
                safe_extract_skill_bundle(
                    raw_bundle, target, skill_name=SKILL_NAME,
                    force_overwrite=force_overwrite,
                )

            state[state_key] = {"etag": etag, "checked_at": now}
            with suppress(OSError):
                _write_state(root, state)
            log.debug("synced subpool skill (%s) to %s", etag or "no-etag", writable_targets)
            return "updated"
        finally:
            _release_sync_lock(lock_fd)
    except Exception as exc:  # noqa: BLE001 — background sync must never fail a session
        log.debug("skill sync skipped: %s", exc)
        return "error"
