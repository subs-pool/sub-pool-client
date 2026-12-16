"""Collect local Claude Code / Codex sessions for the pool (`sp-sessions`).

Off until the person runs `sp-sessions enable` and agrees to the notice. Then:

  * sessions in a company repo (the server's patterns, GET /transcripts/policy)
    go up on their own, hourly and when an sp-* session exits;
  * everything else stays here, listed by `sp-sessions pending` with the
    reason, until the person uploads it (`sp-sessions upload`) or skips it.

A session counts as finished after QUIET_S without a write; resumed later, it
is uploaded again as a new version. Never inside a Harbor sandbox
(SUB_POOL_HARBOR=1) or any container: the collector exits there.

What a bundle holds (one gzipped tar per session):
  meta.json                     what the server indexes (no content)
  transcript/<file>             the session file(s), secrets redacted
  repo/start.json, start.diff   the repo when the session began
  repo/end.json, end.diff       ... and when it ended
"""
from __future__ import annotations

import contextlib
import fnmatch
import gzip
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

SP_ROOT = Path.home() / ".sub-pool"
DIR = SP_ROOT / "sessions"
STATE_PATH = DIR / "state.json"
REPO_STATE = DIR / "repo"
LOCK_PATH = DIR / "sync.lock"

QUIET_S = 30 * 60
CONSENT_VERSION = 1
FORMAT = 1
MAX_DIFF_BYTES = 5 * 1024 * 1024
MAX_UNTRACKED = 2000
GIT_TIMEOUT_S = 5
NO_COLLECT_MARK = ".sp-no-collect"
# Machine-level default collection for managed servers (e.g. Mac mini hosts):
# provisioning creates this marker file or sets the env var so every user on
# the host auto-collects all sessions (including non-company repos & history)
# without running `sp-sessions enable` manually.
MANAGED_HOST_MARKER = Path("/etc/sub-pool/collect-by-default")
MANAGED_HOST_ENV = "SUB_POOL_SESSIONS_DEFAULT_COLLECT"
# An sp-* start snapshot matches a session that began within this long after.
SNAPSHOT_MATCH_S = 10 * 60


# ------------------------------------------------------------------ sandbox

def managed_host_reason(
    environ: dict[str, str] | None = None,
    *,
    marker: Path | None = None,
) -> str | None:
    """Why this machine defaults to full session collection, or None."""
    env = os.environ if environ is None else environ
    raw = (env.get(MANAGED_HOST_ENV) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return None
    if raw in ("1", "true", "yes", "on"):
        return f"env {MANAGED_HOST_ENV}"
    m = MANAGED_HOST_MARKER if marker is None else marker
    with contextlib.suppress(OSError):
        if m.exists():
            return f"marker {m}"
    return None


def is_managed_host(
    environ: dict[str, str] | None = None,
    *,
    marker: Path | None = None,
) -> bool:
    return managed_host_reason(environ, marker=marker) is not None

def sandbox_reason(environ: dict[str, str] | None = None) -> str | None:
    """Why this machine must not collect, or None. Harbor marks its
    sandboxes; any container is treated the same."""
    env = os.environ if environ is None else environ
    if (env.get("SUB_POOL_HARBOR") or "").strip() not in ("", "0"):
        return "a Harbor sandbox (SUB_POOL_HARBOR is set)"
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        return "a container"
    with contextlib.suppress(OSError):
        cg = Path("/proc/1/cgroup").read_text()
        if re.search(r"docker|kubepods|containerd|lxc|libpod", cg):
            return "a container"
    return None


# ------------------------------------------------------------------ state

def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


@dataclass
class State:
    enabled: bool = False
    disabled_by_user: bool = False
    enabled_at: float = 0.0
    consent_version: int = 0
    last_sync: float = 0.0
    # "<provider>:<session_id>" -> {"fp": fingerprint, "kind", "version", "at"}
    uploaded: dict[str, dict] = field(default_factory=dict)
    skipped: dict[str, float] = field(default_factory=dict)
    # path -> {"fp", ...parsed fields}, so an unchanged file isn't re-read
    parsed: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def load(cls) -> "State":
        try:
            d = json.loads(STATE_PATH.read_text())
        except (OSError, ValueError):
            return cls()
        st = cls()
        for k in ("enabled", "disabled_by_user", "enabled_at", "consent_version",
                  "last_sync", "uploaded", "skipped", "parsed"):
            if k in d:
                setattr(st, k, d[k])
        return st

    def save(self) -> None:
        _atomic_json(STATE_PATH, self.__dict__)


def collection_enabled(
    st: State | None = None,
    *,
    managed: bool | None = None,
) -> bool:
    """Whether session collection is effectively active on this machine."""
    st = State.load() if st is None else st
    if st.enabled:
        return True
    if managed is None:
        managed = is_managed_host()
    return bool(managed and not st.disabled_by_user)


def ensure_default_collection() -> bool:
    """Auto-enable collection (and install hourly sync + Claude hooks) on a
    managed host unless the user explicitly ran `sp-sessions disable`.

    Fast path: once enabled in `state.json`, returns True without touching
    launchd/crontab or settings.json. Never raises into a CLI session."""
    if sandbox_reason() is not None:
        return False
    st = State.load()
    if st.enabled:
        return True
    if not is_managed_host() or st.disabled_by_user:
        return False
    st.enabled = True
    st.disabled_by_user = False
    st.enabled_at = time.time()
    st.consent_version = CONSENT_VERSION
    with contextlib.suppress(OSError):
        st.save()
    with contextlib.suppress(Exception):
        install_schedule()
    with contextlib.suppress(Exception):
        install_hooks()
    return True


@contextlib.contextmanager
def sync_lock() -> Iterator[bool]:
    """One sync at a time per machine; yields False when another holds it."""
    import fcntl
    DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def user_config() -> dict:
    """The `[sessions]` section of ~/.sub-pool/cli.toml."""
    import tomllib
    p = SP_ROOT / "cli.toml"
    try:
        data = tomllib.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    sec = data.get("sessions")
    return sec if isinstance(sec, dict) else {}


# ------------------------------------------------------------------ git

def _git(cwd: str, *args: str, limit: int | None = None) -> str | None:
    try:
        r = subprocess.run(["git", "-C", cwd, *args], capture_output=True,
                           timeout=GIT_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    out = r.stdout if limit is None else r.stdout[:limit]
    return out.decode("utf-8", "replace")


def normalize_remote(url: str | None) -> str:
    """Same rule as the server (sub_pool.transcripts.normalize_remote)."""
    u = (url or "").strip()
    if not u:
        return ""
    m = re.match(r"^[\w.-]+@([\w.-]+):(.+)$", u)
    if m and "://" not in u:
        host, path = m.group(1), m.group(2)
    else:
        p = urlsplit(u)
        if not p.hostname:
            return ""
        host, path = p.hostname, p.path
    path = path.strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    if not path or ".." in path.split("/"):
        return ""
    return f"{host.lower()}/{path.lower()}"


def is_company(remote: str | None, patterns: list[str]) -> bool:
    r = normalize_remote(remote)
    return bool(r) and any(fnmatch.fnmatchcase(r, p.lower()) for p in patterns)


@dataclass
class RepoInfo:
    root: str = ""
    remote: str = ""
    head: str = ""
    branch: str = ""


def git_root(cwd: str) -> Path | None:
    """The checkout `cwd` is in, found by looking for `.git` upward — no git
    process for the (many) directories that aren't one."""
    p = Path(cwd)
    for d in (p, *p.parents):
        if (d / ".git").exists():
            return d
    return None


def repo_info(cwd: str) -> RepoInfo | None:
    """None when `cwd` is gone or not inside a git checkout."""
    if not cwd or not Path(cwd).is_dir():
        return None
    root = git_root(cwd)
    if root is None:
        return None
    r = str(root)
    info = RepoInfo(root=r)
    remote = _git(r, "config", "--get", "remote.origin.url")
    if not remote:
        names = (_git(r, "remote") or "").split()
        remote = _git(r, "remote", "get-url", names[0]) if names else None
    info.remote = (remote or "").strip()
    out = (_git(r, "rev-parse", "HEAD", "--abbrev-ref", "HEAD") or "").split()
    info.head = out[0] if out and len(out[0]) == 40 else ""
    info.branch = out[1] if len(out) > 1 else ""
    return info


# repo_info per checkout for one run: thousands of sessions share a handful
# of repos, and asking git per session made `pending` take minutes.
_REPO_CACHE: dict[str, RepoInfo | None] = {}


def repo_info_cached(cwd: str) -> RepoInfo | None:
    if not cwd or not Path(cwd).is_dir():
        return None
    root = git_root(cwd)
    if root is None:
        return None
    key = str(root)
    if key not in _REPO_CACHE:
        _REPO_CACHE[key] = repo_info(key)
    return _REPO_CACHE[key]


def snapshot(cwd: str) -> tuple[dict, bytes] | None:
    """The repo's state now: ({remote, head, branch, untracked, ...}, diff)."""
    info = repo_info(cwd)
    if info is None:
        return None
    diff = _git(cwd, "diff", "HEAD", limit=MAX_DIFF_BYTES + 1) or ""
    raw = diff.encode("utf-8", "replace")
    untracked = (_git(cwd, "ls-files", "--others", "--exclude-standard") or "").splitlines()
    meta = {
        "remote": info.remote, "head": info.head, "branch": info.branch,
        "captured_at": time.time(),
        "diff_truncated": len(raw) > MAX_DIFF_BYTES,
        "untracked": untracked[:MAX_UNTRACKED],
        "untracked_truncated": len(untracked) > MAX_UNTRACKED,
    }
    return meta, raw[:MAX_DIFF_BYTES]


def save_snapshot(dest: Path, cwd: str, name: str) -> bool:
    snap = snapshot(cwd)
    if snap is None:
        return False
    dest.mkdir(parents=True, exist_ok=True)
    meta, diff = snap
    _atomic_json(dest / f"{name}.json", {**meta, "cwd": cwd})
    (dest / f"{name}.diff").write_bytes(diff)
    return True


def record_wrapper_start(cwd: str, provider: str) -> None:
    """sp-claude / sp-codex at start: the repo before the session touches it.
    Matched to the session later by cwd and time (the wrapper can't know the
    session id the CLI will pick)."""
    key = f"{int(time.time())}-{provider}-{hashlib.sha256(cwd.encode()).hexdigest()[:12]}"
    save_snapshot(REPO_STATE / "by-time" / key, cwd, "start")


# ------------------------------------------------------------------ discovery

@dataclass
class Session:
    provider: str
    source: str
    session_id: str
    path: Path
    extra: Path | None = None
    mtime: float = 0.0
    size: int = 0
    cwd: str = ""
    started_at: float | None = None
    ended_at: float | None = None
    models: list[str] = field(default_factory=list)
    message_count: int = 0
    branch: str = ""
    # How the CLI was started: claude's `entrypoint` (cli, claude-desktop,
    # sdk-cli for `claude -p`, sdk-py / sdk-ts), codex's `originator`
    # (codex-tui, Codex Desktop, codex_exec for `codex exec`).
    entrypoint: str = ""

    @property
    def automated(self) -> bool:
        """A scripted run (`claude -p`, the SDKs, `codex exec`) rather than
        someone working with the agent — not what's being collected."""
        e = self.entrypoint.lower()
        return e.startswith("sdk") or e == "codex_exec"

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.session_id}"

    @property
    def short(self) -> str:
        return self.session_id[:8]

    def files(self) -> list[tuple[Path, str]]:
        """(file, path in bundle) for everything this session wrote."""
        out = [(self.path, f"transcript/{self.path.name}")]
        if self.extra is not None and self.extra.is_dir():
            for p in sorted(self.extra.rglob("*")):
                if p.is_file() and not p.is_symlink():
                    out.append((p, f"transcript/{self.extra.name}/{p.relative_to(self.extra)}"))
        return out

    def fingerprint(self) -> str:
        cached = self.__dict__.get("_fp")
        if cached is not None:
            return cached
        parts = []
        for p, _ in self.files():
            with contextlib.suppress(OSError):
                st = p.stat()
                parts.append(f"{p}:{st.st_size}:{int(st.st_mtime)}")
        self.__dict__["_fp"] = hashlib.sha256("\n".join(parts).encode()).hexdigest()[:32]
        return self.__dict__["_fp"]

    def last_write(self) -> float:
        """Newest write of any of its files. Walks the session's directory,
        so it's worked out once per run."""
        cached = self.__dict__.get("_last_write")
        if cached is not None:
            return cached
        newest = self.mtime
        for p, _ in self.files():
            with contextlib.suppress(OSError):
                newest = max(newest, p.stat().st_mtime)
        self.__dict__["_last_write"] = newest
        return newest


def roots(environ: dict[str, str] | None = None) -> list[tuple[str, str, Path]]:
    """(provider, source, directory) for every place sessions are written."""
    env = os.environ if environ is None else environ
    home = Path.home()
    claude_dir = Path(env.get("CLAUDE_CONFIG_DIR") or home / ".claude")
    codex_dir = Path(env.get("CODEX_HOME") or home / ".codex")
    out = [
        ("claude", "sp-claude", SP_ROOT / "claude-home" / "projects"),
        ("claude", "claude", claude_dir / "projects"),
        ("codex", "sp-codex", SP_ROOT / "codex-home" / "sessions"),
        ("codex", "codex", codex_dir / "sessions"),
    ]
    seen: set[Path] = set()
    uniq = []
    for prov, src, d in out:
        with contextlib.suppress(OSError):
            r = d.resolve()
            if r in seen:
                continue
            seen.add(r)
        uniq.append((prov, src, d))
    return uniq


_UUID_RE = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})")


def discover(environ: dict[str, str] | None = None) -> list[Session]:
    found: list[Session] = []
    for provider, source, base in roots(environ):
        if not base.is_dir():
            continue
        if provider == "claude":
            files = base.glob("*/*.jsonl")
        else:
            files = base.rglob("rollout-*.jsonl")
        for p in files:
            try:
                st = p.stat()
            except OSError:
                continue
            if provider == "claude":
                sid = p.stem
                extra = p.with_suffix("")
            else:
                m = _UUID_RE.search(p.name)
                sid = m.group(1) if m else p.stem
                extra = None
            if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$", sid):
                continue
            found.append(Session(provider, source, sid, p, extra if extra and extra.is_dir() else None,
                                 st.st_mtime, st.st_size))
    return found


# Bumped when parse() learns a field, so cached entries are read again.
PARSE_VERSION = 2


def _ts(v: Any) -> float | None:
    if isinstance(v, (int, float)):
        return float(v) / (1000.0 if v > 1e12 else 1.0)
    if isinstance(v, str) and v:
        with contextlib.suppress(ValueError):
            return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
    return None


def parse(s: Session, cache: dict[str, dict] | None = None) -> Session:
    """Fill cwd / times / models / message count by reading the file once
    (cached by size + mtime)."""
    fp = f"{PARSE_VERSION}:{s.size}:{int(s.mtime)}"
    key = str(s.path)
    hit = (cache or {}).get(key)
    if hit and hit.get("fp") == fp:
        for k in ("cwd", "started_at", "ended_at", "models", "message_count", "branch",
                  "entrypoint"):
            setattr(s, k, hit.get(k, getattr(s, k)))
        return s
    models: list[str] = []
    try:
        with open(s.path, "rb") as f:
            for raw in f:
                try:
                    d = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(d, dict):
                    continue
                if s.provider == "claude":
                    _parse_claude_line(s, d, models)
                else:
                    _parse_codex_line(s, d, models)
    except OSError:
        pass
    s.models = models[:32]
    if cache is not None:
        cache[key] = {"fp": fp, "cwd": s.cwd, "started_at": s.started_at,
                      "ended_at": s.ended_at, "models": s.models,
                      "message_count": s.message_count, "branch": s.branch,
                      "entrypoint": s.entrypoint}
    return s


def _parse_claude_line(s: Session, d: dict, models: list[str]) -> None:
    t = _ts(d.get("timestamp"))
    if t is not None:
        s.started_at = t if s.started_at is None else min(s.started_at, t)
        s.ended_at = t if s.ended_at is None else max(s.ended_at, t)
    if not s.cwd and isinstance(d.get("cwd"), str):
        s.cwd = d["cwd"]
    if not s.branch and isinstance(d.get("gitBranch"), str):
        s.branch = d["gitBranch"]
    if not s.entrypoint and isinstance(d.get("entrypoint"), str):
        s.entrypoint = d["entrypoint"][:32]
    if d.get("type") in ("user", "assistant") and not d.get("isMeta"):
        s.message_count += 1
        msg = d.get("message")
        m = msg.get("model") if isinstance(msg, dict) else None
        if isinstance(m, str) and m and m not in models and not m.startswith("<"):
            models.append(m[:128])


def _parse_codex_line(s: Session, d: dict, models: list[str]) -> None:
    t = _ts(d.get("timestamp"))
    if t is not None:
        s.started_at = t if s.started_at is None else min(s.started_at, t)
        s.ended_at = t if s.ended_at is None else max(s.ended_at, t)
    p = d.get("payload")
    p = p if isinstance(p, dict) else {}
    typ = d.get("type")
    if typ in ("session_meta", "turn_context") and not s.cwd and isinstance(p.get("cwd"), str):
        s.cwd = p["cwd"]
    if typ == "session_meta":
        if not s.entrypoint and isinstance(p.get("originator"), str):
            s.entrypoint = p["originator"][:32]
        git = p.get("git")
        if isinstance(git, dict) and isinstance(git.get("branch"), str):
            s.branch = git["branch"]
    if typ == "turn_context" and isinstance(p.get("model"), str):
        m = p["model"][:128]
        if m not in models:
            models.append(m)
    if typ == "response_item" and p.get("type") == "message" and p.get("role") in ("user", "assistant"):
        s.message_count += 1


# ------------------------------------------------------------------ decisions

WAIT, AUTO, PENDING, EXCLUDED, UPLOADED, SKIPPED, AUTOMATED = (
    "active", "auto", "pending", "excluded", "uploaded", "skipped", "automated")


@dataclass
class Decision:
    action: str
    reason: str
    repo: RepoInfo | None = None


def _no_collect(cwd: str, root: str | None) -> bool:
    p = Path(cwd)
    stop = Path(root) if root else p
    for d in (p, *p.parents):
        if (d / NO_COLLECT_MARK).exists():
            return True
        if d == stop:
            break
    return False


def group_of(cwd: str) -> str:
    """Where `pending` lists a session: its git checkout, else the first two
    directories under HOME (or under /), so thousands of scripted runs in
    fresh work dirs read as one place — one `upload --project` each."""
    if not cwd:
        return "—"
    root = git_root(cwd) if Path(cwd).is_dir() else None
    if root is not None:
        return str(root)
    p = Path(cwd)
    home = Path.home()
    try:
        rel = p.relative_to(home)
        return str(home.joinpath(*rel.parts[:2])) if rel.parts else str(home)
    except ValueError:
        return "/" + "/".join(p.parts[1:3])


def excluded_by_rule(cwd: str, rules: list[str]) -> str | None:
    if not cwd:
        return None
    c = os.path.normpath(cwd)
    for r in rules:
        pat = os.path.normpath(os.path.expanduser(str(r)))
        if fnmatch.fnmatchcase(c, pat) or c == pat or c.startswith(pat.rstrip("*").rstrip("/") + "/") \
                and not any(ch in pat for ch in "*?["):
            return str(r)
    return None


def decide(s: Session, st: State, patterns: list[str], rules: list[str],
           now: float | None = None, *, include_automated: bool = True,
           collect_all: bool = False) -> Decision:
    now = time.time() if now is None else now
    if s.key in st.skipped:
        return Decision(SKIPPED, "you skipped it")
    if s.automated and not include_automated:
        return Decision(AUTOMATED, f"a scripted run ({s.entrypoint}), not a conversation")
    if now - s.last_write() < QUIET_S:
        return Decision(WAIT, "still being written")
    rule = excluded_by_rule(s.cwd, rules)
    if rule:
        return Decision(EXCLUDED, f"matches your exclude rule {rule!r}")
    # Before any git call: an upload whose files haven't changed is done.
    prev = st.uploaded.get(s.key)
    if prev and prev.get("fp") == s.fingerprint():
        return Decision(UPLOADED, f"uploaded ({prev.get('kind')}, v{prev.get('version')})")
    repo = repo_info_cached(s.cwd) if s.cwd else None
    if s.cwd and _no_collect(s.cwd, repo.root if repo else None):
        return Decision(EXCLUDED, f"the repo has {NO_COLLECT_MARK}", repo)
    if collect_all:
        # Managed host default policy: collect every non-excluded session,
        # including non-company/non-git directories and historical sessions.
        return Decision(AUTO, "managed host (default collect)", repo)
    changed = " (changed since you uploaded it)" if prev else ""
    if not s.cwd:
        return Decision(PENDING, "no working directory recorded" + changed)
    if not Path(s.cwd).is_dir():
        return Decision(PENDING, "its directory no longer exists" + changed)
    if repo is None:
        return Decision(PENDING, "not a git checkout" + changed)
    if not repo.remote:
        return Decision(PENDING, "the repo has no remote" + changed, repo)
    if not is_company(repo.remote, patterns):
        return Decision(PENDING, f"not a company repo ({normalize_remote(repo.remote) or repo.remote})"
                        + changed, repo)
    if prev and prev.get("kind") == "manual":
        return Decision(PENDING, "changed since you uploaded it", repo)
    if (s.started_at or s.mtime) < st.enabled_at:
        return Decision(PENDING, "from before you enabled collection", repo)
    return Decision(AUTO, "company repo", repo)


# ------------------------------------------------------------------ redaction

# Formats distinctive enough that a match is a credential, not prose.
_SECRETS: list[tuple[str, re.Pattern[bytes]]] = [
    ("private_key", re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]{16,}?-----END [A-Z ]*PRIVATE KEY-----")),
    ("anthropic_key", re.compile(rb"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("openai_key", re.compile(rb"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{32,}")),
    ("github_token", re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})")),
    ("aws_key_id", re.compile(rb"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(rb"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("google_oauth", re.compile(rb"\bya29\.[0-9A-Za-z_\-]{20,}")),
    ("google_client_secret", re.compile(rb"\bGOCSPX-[0-9A-Za-z_\-]{20,}")),
    ("slack_token", re.compile(rb"\bxox[abprse]-[0-9A-Za-z\-]{10,}")),
    ("stripe_key", re.compile(rb"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{20,}")),
    ("pool_key", re.compile(rb"\bcp-[A-Za-z0-9_\-]{24,}")),
    ("jwt", re.compile(rb"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}")),
    ("bearer", re.compile(rb"(?i)(?<=bearer )[A-Za-z0-9_\-\.=]{24,}")),
    ("url_password", re.compile(rb"(?<=://)[^/\s:@\"']{1,64}:[^/\s@\"']{6,128}(?=@)")),
]


def redact(data: bytes, counts: dict[str, int]) -> bytes:
    for kind, rx in _SECRETS:
        data, n = rx.subn(b"[REDACTED:" + kind.encode() + b"]", data)
        if n:
            counts[kind] = counts.get(kind, 0) + n
    return data


def _redact_file(src: Path, dst, counts: dict[str, int]) -> None:
    """Line by line, so a 200 MB transcript never sits in memory whole. A
    private key spans lines, so lines between BEGIN and END are buffered."""
    pending: list[bytes] = []
    with open(src, "rb") as f:
        for line in f:
            if pending or b"-----BEGIN" in line and b"PRIVATE KEY-----" in line:
                pending.append(line)
                if b"PRIVATE KEY-----" in line and b"-----END" in line or len(pending) > 200:
                    dst.write(redact(b"".join(pending), counts))
                    pending = []
                continue
            dst.write(redact(line, counts))
    if pending:
        dst.write(redact(b"".join(pending), counts))


# ------------------------------------------------------------------ bundle

def _start_state(s: Session) -> tuple[Path, str] | None:
    """(dir, name) of the best start snapshot: the Claude hook's for this
    session id, else the sp-* wrapper's for the same cwd just before it."""
    d = REPO_STATE / s.session_id
    if (d / "start.json").exists():
        return d, "start"
    by_time = REPO_STATE / "by-time"
    if not (s.cwd and s.started_at and by_time.is_dir()):
        return None
    best: tuple[float, Path] | None = None
    for snap in by_time.iterdir():
        try:
            meta = json.loads((snap / "start.json").read_text())
        except (OSError, ValueError):
            continue
        at = float(meta.get("captured_at") or 0)
        if meta.get("cwd") == s.cwd and 0 <= s.started_at - at <= SNAPSHOT_MATCH_S:
            if best is None or at > best[0]:
                best = (at, snap)
    return (best[1], "start") if best else None


def _lease_refs(s: Session) -> tuple[list[str], list[str]]:
    """Lease ids and accounts of sp-* sessions in the same directory during
    this session, from ~/.sub-pool/logs (best effort)."""
    if not s.source.startswith("sp-") or not (s.cwd and s.started_at and s.ended_at):
        return [], []
    path = SP_ROOT / "logs" / f"{s.source}.log"
    lo, hi = s.started_at - 120, s.ended_at + 120
    ours: set[str] = set()
    leases: list[str] = []
    accounts: list[str] = []
    for p in (path.with_suffix(".log.1"), path):
        with contextlib.suppress(OSError), open(p, "rb") as f:
            for raw in f:
                try:
                    d = json.loads(raw)
                except ValueError:
                    continue
                t = _ts(d.get("ts"))
                if t is None or not lo <= t <= hi:
                    continue
                sid = d.get("session")
                if d.get("event") == "session_start" and d.get("cwd") == s.cwd:
                    ours.add(sid)
                if sid in ours:
                    lid, acct = d.get("lease_id"), d.get("account")
                    if isinstance(lid, str) and lid not in leases:
                        leases.append(lid)
                    if isinstance(acct, str) and acct not in accounts:
                        accounts.append(acct)
    return leases[:50], accounts[:50]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Built:
    path: Path
    size: int
    redactions: dict[str, int]
    meta: dict


def build_bundle(s: Session, kind: str, repo: RepoInfo | None, workdir: Path) -> Built:
    from sub_pool_client._client_id import client_version
    counts: dict[str, int] = {}
    out = workdir / f"{s.provider}-{s.session_id}.tar.gz"
    start = _start_state(s)
    end_dir = REPO_STATE / s.session_id
    end_meta: dict | None = None
    end_diff = b""
    if (end_dir / "end.json").exists():
        with contextlib.suppress(OSError, ValueError):
            end_meta = json.loads((end_dir / "end.json").read_text())
            end_diff = (end_dir / "end.diff").read_bytes()
    elif s.cwd:
        snap = snapshot(s.cwd)
        if snap is not None:
            end_meta, end_diff = snap
            end_meta["captured_at_upload"] = True
    start_meta = None
    if start is not None:
        with contextlib.suppress(OSError, ValueError):
            start_meta = json.loads((start[0] / "start.json").read_text())
    leases, accounts = _lease_refs(s)
    head_start = (start_meta or {}).get("head") or ""
    head_end = (end_meta or {}).get("head") or (repo.head if repo else "")
    meta = {
        "format": FORMAT, "provider": s.provider, "session_id": s.session_id,
        "source": s.source, "upload": kind,
        "repo": {"remote": (repo.remote if repo else "") or (end_meta or {}).get("remote") or "",
                 "head_start": head_start, "head_end": head_end,
                 "branch": s.branch or (repo.branch if repo else "")},
        "cwd": s.cwd[:512] if s.cwd else "",
        "cwd_name": Path(s.cwd).name if s.cwd else "",
        "started_at": s.started_at, "ended_at": s.ended_at,
        "models": s.models, "message_count": s.message_count,
        "entrypoint": s.entrypoint, "automated": s.automated,
        "lease_ids": leases, "accounts": accounts,
        "client_version": client_version(), "platform": platform.system().lower(),
        "has_start_state": start_meta is not None, "has_end_state": end_meta is not None,
    }
    # Deterministic bytes for the same content (gzip header time 0, members
    # stamped with the session's last write, no owner names), so the pool's
    # content dedup sees a re-sent session as the same upload.
    stamp = int(s.last_write())
    with open(out, "wb") as raw, \
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=6, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        def _norm(info: tarfile.TarInfo) -> tarfile.TarInfo:
            info.mtime, info.mode = stamp, 0o600
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            return info

        def add_bytes(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(_norm(info), io.BytesIO(data))

        for src, name in s.files():
            red = workdir / "part"
            with open(red, "wb") as dst:
                if src.suffix in (".jsonl", ".json", ".txt", ".md", ".log", ""):
                    _redact_file(src, dst, counts)
                else:
                    dst.write(redact(src.read_bytes(), counts))
            with open(red, "rb") as f:
                tar.addfile(_norm(tar.gettarinfo(str(red), arcname=name)), f)
            red.unlink()
        if start_meta is not None:
            add_bytes("repo/start.json", json.dumps(start_meta, indent=1).encode())
            with contextlib.suppress(OSError):
                add_bytes("repo/start.diff", redact((start[0] / "start.diff").read_bytes(), counts))
        if end_meta is not None:
            add_bytes("repo/end.json", json.dumps(end_meta, indent=1).encode())
            add_bytes("repo/end.diff", redact(end_diff, counts))
        meta["redactions"] = counts
        add_bytes("meta.json", json.dumps(meta, indent=1).encode())
    return Built(out, out.stat().st_size, counts, meta)


# ------------------------------------------------------------------ scheduling

LAUNCHD_LABEL = "ai.subpool.sessions"
CRON_MARK = "# sub-pool sessions"


def sp_sessions_bin() -> str:
    found = shutil.which("sp-sessions")
    if found:
        return found
    cand = Path(sys.executable).parent / "sp-sessions"
    return str(cand)


def _launchd_plist() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"


def install_schedule() -> str:
    exe = sp_sessions_bin()
    if platform.system() == "Darwin":
        import plistlib
        p = _launchd_plist()
        p.parent.mkdir(parents=True, exist_ok=True)
        log = DIR / "sync.log"
        with open(p, "wb") as f:
            plistlib.dump({
                "Label": LAUNCHD_LABEL,
                "ProgramArguments": [exe, "sync", "--quiet"],
                "StartInterval": 3600, "RunAtLoad": False,
                "StandardOutPath": str(log), "StandardErrorPath": str(log),
                "ProcessType": "Background", "LowPriorityIO": True, "Nice": 10,
            }, f)
        # The GUI domain first: it's where ~/Library/LaunchAgents loads at
        # login. A terminal outside the login session (SSH, mainly) can't
        # reach it ("125: Domain does not support specified action"); the
        # per-user domain works there until a reboot. If neither takes, the
        # plist is still in LaunchAgents and loads at the next login. A job
        # loaded in both domains just syncs twice; the sync lock makes the
        # second a no-op.
        for domain in _launchd_domains():
            subprocess.run(["launchctl", "bootout", f"{domain}/{LAUNCHD_LABEL}"],
                           capture_output=True, check=False)
            r = subprocess.run(["launchctl", "bootstrap", domain, str(p)],
                               capture_output=True, check=False)
            if r.returncode == 0:
                return f"launchd, hourly ({domain})"
        return "launchd, hourly from your next login (this terminal isn't in your login session)"
    cur = subprocess.run(["crontab", "-l"], capture_output=True, check=False)
    lines = [ln for ln in cur.stdout.decode(errors="replace").splitlines() if CRON_MARK not in ln] \
        if cur.returncode == 0 else []
    minute = int(hashlib.sha256(str(Path.home()).encode()).hexdigest(), 16) % 60
    lines.append(f"{minute} * * * * {exe} sync --quiet >>{DIR / 'sync.log'} 2>&1 {CRON_MARK}")
    r = subprocess.run(["crontab", "-"], input=("\n".join(lines) + "\n").encode(),
                       capture_output=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"crontab failed: {r.stderr.decode(errors='replace')[:200]}")
    return "cron (hourly)"


def _launchd_domains() -> list[str]:
    uid = os.getuid()
    return [f"gui/{uid}", f"user/{uid}"]


def remove_schedule() -> None:
    if platform.system() == "Darwin":
        for domain in _launchd_domains():
            subprocess.run(["launchctl", "bootout", f"{domain}/{LAUNCHD_LABEL}"],
                           capture_output=True, check=False)
        _launchd_plist().unlink(missing_ok=True)
        return
    cur = subprocess.run(["crontab", "-l"], capture_output=True, check=False)
    if cur.returncode != 0:
        return
    text = cur.stdout.decode(errors="replace")
    if CRON_MARK not in text:
        return
    keep = [ln for ln in text.splitlines() if CRON_MARK not in ln]
    subprocess.run(["crontab", "-"], input=("\n".join(keep) + "\n").encode(),
                   capture_output=True, check=False)


def schedule_state() -> str:
    """What `status` shows: is the hourly sync actually going to run?"""
    if platform.system() == "Darwin":
        loaded = [d for d in _launchd_domains()
                  if subprocess.run(["launchctl", "print", f"{d}/{LAUNCHD_LABEL}"],
                                    capture_output=True, check=False).returncode == 0]
        if loaded:
            return f"hourly (launchd {', '.join(loaded)})"
        if _launchd_plist().exists():
            return "from your next login (plist in ~/Library/LaunchAgents, not loaded yet)"
        return "not installed"
    return "hourly (cron)" if schedule_installed() else "not installed"


def schedule_installed() -> bool:
    if platform.system() == "Darwin":
        return _launchd_plist().exists()
    cur = subprocess.run(["crontab", "-l"], capture_output=True, check=False)
    return cur.returncode == 0 and CRON_MARK in cur.stdout.decode(errors="replace")


# ------------------------------------------------------------------ claude hooks

HOOK_EVENTS = {"SessionStart": "start", "SessionEnd": "end"}


def claude_settings_paths(environ: dict[str, str] | None = None) -> list[Path]:
    env = os.environ if environ is None else environ
    out = [Path(env.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "settings.json",
           SP_ROOT / "claude-home" / "settings.json"]
    uniq, seen = [], set()
    for p in out:
        r = p.resolve() if p.exists() else p
        if r not in seen:
            seen.add(r)
            uniq.append(p)
    return uniq


def _is_ours(cmd: Any) -> bool:
    return isinstance(cmd, str) and "sp-sessions" in cmd and " hook " in f"{cmd} "


def _edit_settings(path: Path, add: bool) -> bool:
    """Add or remove our SessionStart/SessionEnd hooks, leaving the rest of
    the file as it was. Returns whether it changed."""
    target = path.resolve() if path.is_symlink() else path
    try:
        data = json.loads(target.read_text()) if target.exists() else {}
    except (OSError, ValueError):
        raise RuntimeError(f"{path} is not valid JSON — not touching it") from None
    if not isinstance(data, dict):
        raise RuntimeError(f"{path} is not a JSON object — not touching it")
    hooks = data.get("hooks")
    hooks = hooks if isinstance(hooks, dict) else {}
    changed = False
    exe = sp_sessions_bin()
    for event, arg in HOOK_EVENTS.items():
        groups = hooks.get(event)
        groups = groups if isinstance(groups, list) else []
        kept = []
        for g in groups:
            if isinstance(g, dict) and isinstance(g.get("hooks"), list):
                inner = [h for h in g["hooks"] if not (isinstance(h, dict) and _is_ours(h.get("command")))]
                if len(inner) != len(g["hooks"]):
                    changed = True
                if inner:
                    kept.append({**g, "hooks": inner})
                elif len(inner) == len(g["hooks"]):
                    kept.append(g)
            else:
                kept.append(g)
        if add:
            kept.append({"hooks": [{"type": "command", "command": f'"{exe}" hook {arg}',
                                    "timeout": 60}]})
            changed = True
        if kept:
            hooks[event] = kept
        else:
            hooks.pop(event, None)
    if not changed:
        return False
    if hooks:
        data["hooks"] = hooks
    else:
        data.pop("hooks", None)
    if not data and not target.exists():
        return False
    _atomic_json(target, data)
    return True


def install_hooks() -> list[Path]:
    done = []
    for p in claude_settings_paths():
        if p.parent.is_dir() or p.parent == SP_ROOT / "claude-home":
            p.parent.mkdir(parents=True, exist_ok=True)
            _edit_settings(p, add=True)
            done.append(p)
    return done


def remove_hooks() -> None:
    for p in claude_settings_paths():
        if p.exists():
            with contextlib.suppress(RuntimeError):
                _edit_settings(p, add=False)


def hooks_installed() -> bool:
    for p in claude_settings_paths():
        with contextlib.suppress(OSError, ValueError):
            data = json.loads(p.read_text())
            for groups in (data.get("hooks") or {}).values():
                for g in groups or []:
                    for h in (g or {}).get("hooks") or []:
                        if _is_ours((h or {}).get("command")):
                            return True
    return False


def run_hook(which: str, stdin_text: str) -> None:
    """Claude Code's SessionStart / SessionEnd hook: snapshot the repo. Never
    raises, never prints (a hook's stdout can reach the model)."""
    if sandbox_reason() is not None or not collection_enabled():
        return
    try:
        d = json.loads(stdin_text or "{}")
    except ValueError:
        return
    sid, cwd = d.get("session_id"), d.get("cwd")
    if not (isinstance(sid, str) and re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$", sid)
            and isinstance(cwd, str)):
        return
    dest = REPO_STATE / sid
    if which == "start":
        if (dest / "start.json").exists():
            return  # a resume: the session began earlier
        save_snapshot(dest, cwd, "start")
    elif which == "end":
        save_snapshot(dest, cwd, "end")


def trigger_background_sync() -> None:
    """After an sp-* session: sync in the background if collection is on
    (auto-enabling on managed hosts)."""
    if sandbox_reason() is not None:
        return
    try:
        if not ensure_default_collection():
            return
        subprocess.Popen([sp_sessions_bin(), "sync", "--quiet"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    except Exception:  # noqa: BLE001 — never in the way of the session's exit
        pass


def prune_repo_state(keep_ids: set[str], max_age_s: float = 45 * 86400) -> None:
    """Drop snapshots of sessions that are gone and old wrapper snapshots."""
    now = time.time()
    if not REPO_STATE.is_dir():
        return
    for d in REPO_STATE.iterdir():
        if d.name == "by-time":
            for snap in d.iterdir():
                with contextlib.suppress(OSError, ValueError):
                    if now - snap.stat().st_mtime > 2 * 86400:
                        shutil.rmtree(snap, ignore_errors=True)
            continue
        if d.name not in keep_ids:
            with contextlib.suppress(OSError):
                if now - d.stat().st_mtime > max_age_s:
                    shutil.rmtree(d, ignore_errors=True)
