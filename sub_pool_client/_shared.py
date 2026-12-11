"""Cross-process shared credential directory for PooledClient.

A well-known directory per (pool_url, api_key, user_id, required_model)
combo holds:

    <dir>/.credentials.json    ← CLI reads/writes (matches `claude /login` format)
    <dir>/meta.json            ← {"lease_id", "holders": [pid, ...]}
    <dir>/.meta.lock           ← flock held only while mutating meta.json

Coordination rules:

- Credential refreshes are coordinated AT THE OS LEVEL by the CLI itself
  (atomic rename + 401-retry-and-reread — same as native CC multi-process).
  We never hold the flock while the CLI is running.

- meta.json has a `holders` list of pids. First arriver leases from the
  pool; later arrivers join (refcount via list length). Dead pids are
  filtered on every meta mutation so a crash doesn't leak a slot forever.

- When `holders` goes empty, the last holder releases the lease and removes
  the dir. That release reports the shared lease's token usage (see
  `_usage`): each departing holder adds its own into meta.json's `usage`, so
  the last one out sends everyone's.

- Dirs are 0700 and every file in them 0600. A dir left behind by a crash
  is removed by `sweep_stale_dirs` once it is old and all its holders are
  dead; `locked_meta` retries on a fresh dir if one is removed while it
  waits for the lock.
"""
from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import tempfile
import json
import logging
import os
import random
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable
from urllib.parse import urlsplit

import httpx

log = logging.getLogger(__name__)


DEFAULT_ROOT = Path(
    os.environ.get("SUB_POOL_CLIENT_DIR")
    or Path.home() / ".sub-pool" / "client"
)


# ---- pool URL -----------------------------------------------------------
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def check_pool_url(url: str) -> None:
    """Raise ValueError for a plain-http pool that isn't on this machine:
    every request carries the API key, and lease responses carry OAuth
    access tokens."""
    parts = urlsplit(url)
    if parts.scheme == "http" and parts.hostname not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"refusing plain http:// pool URL {url!r}: the API key and leased "
            f"credentials would travel unencrypted. Use https:// (http:// is "
            f"only allowed for localhost / 127.0.0.1 / ::1)."
        )


# ---- lease requests -----------------------------------------------------
class LeaseRequestId:
    """Idempotency key for `POST /credentials/lease`.

    The pool dedupes issuance on (request_id, api_key, provider): a POST that
    repeats the id of a lease it already made returns that lease instead of
    minting another. So one id covers one logical acquisition across all its
    attempts, and is retired only once a 2xx proves we hold the lease. Any
    other outcome keeps it: a timeout, a dropped connection or a proxy 5xx can
    hide a lease the server did commit, and reusing the id after a genuine
    rejection is harmless (the pool finds no active lease under it). Without
    this, every timed-out attempt the server had committed became an orphan
    held until the TTL reaper.
    """

    def __init__(self) -> None:
        self.value = _new_request_id()

    def retire(self) -> None:
        self.value = _new_request_id()


def _new_request_id() -> str:
    return "req-" + uuid.uuid4().hex


RELEASE_ATTEMPTS = 3

# The pool credential and where it points. Never handed to a child CLI: the
# model can run `env` (in a Harbor sandbox, trivially), and the key leases
# every account in its sub-pool. The child has its own leased credential.
POOL_ENV_VARS = ("SUB_POOL_KEY", "SUB_POOL_URL", "SUB_POOL_KEY_NAME")
NO_SWAP_ENV_VAR = "SUB_POOL_NO_SWAP"
SWAP_MODE_ENV_VAR = "SUB_POOL_SWAP_MODE"
VALID_SWAP_MODES = ("cold", "hot", "off")
DEFAULT_COLD_CONTINUE_PROMPT = "Continue from where you left off."


def resolve_swap_mode(
    *,
    swap_mode: str | None = None,
    allow_swap: bool | None = None,
    config_swap_mode: str | None = None,
    config_no_swap: bool = False,
    default_mode: str = "cold",
) -> str:
    """Resolve effective account-swap mode: 'cold' | 'hot' | 'off'.

    Precedence (highest first):
      1. Explicit `swap_mode` parameter (`cold`, `hot`, `off`).
      2. Explicit `allow_swap` boolean (`False` -> `off`, `True` -> `default_mode`).
      3. `SUB_POOL_SWAP_MODE` environment variable (when valid).
      4. `SUB_POOL_NO_SWAP` environment flag (truthy -> `off`).
      5. Persistent config `swap_mode` (when valid), else `no_swap = true` -> `off`.
      6. `default_mode` ('cold' for Claude, 'hot' for other providers).
    """
    if swap_mode is not None:
        norm = str(swap_mode).strip().lower()
        if norm not in VALID_SWAP_MODES:
            raise ValueError(
                f"invalid swap_mode {swap_mode!r}; expected one of: {', '.join(VALID_SWAP_MODES)}"
            )
        if allow_swap is False and norm != "off":
            raise ValueError("allow_account_swap=False cannot be combined with swap_mode!='off'")
        return norm
    if allow_swap is False:
        return "off"
    if allow_swap is True:
        return default_mode

    env_mode = (os.environ.get(SWAP_MODE_ENV_VAR) or "").strip().lower()
    if env_mode in VALID_SWAP_MODES:
        return env_mode
    if env_flag(NO_SWAP_ENV_VAR, default=False):
        return "off"

    cfg_mode = (config_swap_mode or "").strip().lower()
    if cfg_mode in VALID_SWAP_MODES:
        return cfg_mode
    if config_no_swap:
        return "off"
    return default_mode


def env_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean environment flag (1/true/yes/on vs 0/false/no/off)."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


CLAUDE_BYPASS_ENV_VARS = (
    "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN", "OTEL_RESOURCE_INCLUDE_HOST",
)
# Keys inside Claude Code `settings*.json` `env` blocks that redirect traffic
# away from Anthropic or override the leased OAuth credential.
CLAUDE_SETTINGS_CONFLICT_VARS = (
    "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
)
# Proxy keys inside `settings*.json` `env` only conflict when an account's
# egress proxy sidecar is active (so unbound accounts and benign
# `NO_PROXY=localhost` settings continue to work normally).
CLAUDE_SETTINGS_EGRESS_PROXY_VARS = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
)


_ALL_SETTING_SOURCES = frozenset({"user", "project", "local"})


def _parse_setting_sources(raw: Any) -> set[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return {s.strip().lower() for s in raw.split(",") if s.strip()}
    return {str(s).strip().lower() for s in raw if str(s).strip()}


def parse_claude_cli_settings_args(
    args: tuple[str, ...],
) -> tuple[list[str], set[str] | None]:
    """Extract `--settings` values and `--setting-sources` from CLI args
    (stopping at `--`), without failing on unrecognised flags."""
    explicit: list[str] = []
    sources: set[str] | None = None
    i = 0
    n = len(args)
    while i < n:
        arg = args[i]
        if arg == "--":
            break
        if arg == "--settings" and i + 1 < n:
            explicit.append(args[i + 1])
            i += 2
            continue
        if arg.startswith("--settings="):
            explicit.append(arg.partition("=")[2])
            i += 1
            continue
        if arg == "--setting-sources" and i + 1 < n:
            sources = _parse_setting_sources(args[i + 1])
            i += 2
            continue
        if arg.startswith("--setting-sources="):
            sources = _parse_setting_sources(arg.partition("=")[2])
            i += 1
            continue
        i += 1
    return explicit, sources


def _no_proxy_bypasses_egress(raw_no_proxy: Any, domains: tuple[str, ...] | list[str] | None = None) -> bool:
    if not isinstance(raw_no_proxy, str) or not raw_no_proxy.strip():
        return False
    from sub_pool_client import egress_sidecar
    doms = tuple(domains) if domains else egress_sidecar.DEFAULT_EGRESS_DOMAINS
    stripped = egress_sidecar.strip_egress_from_no_proxy(raw_no_proxy, doms)
    orig_items = [x.strip().lower() for x in raw_no_proxy.split(",") if x.strip()]
    kept_items = [x.strip().lower() for x in stripped.split(",") if x.strip()]
    return len(kept_items) < len(orig_items)


def _conflicting_env_keys(
    data: Any,
    *,
    check_egress_proxy: bool = False,
    egress_domains: tuple[str, ...] | list[str] | None = None,
) -> list[str]:
    if not isinstance(data, dict):
        return []
    env = data.get("env")
    if not isinstance(env, dict):
        return []
    conflict_set = set(CLAUDE_SETTINGS_CONFLICT_VARS)
    if check_egress_proxy:
        conflict_set.update(CLAUDE_SETTINGS_EGRESS_PROXY_VARS)
    found: set[str] = set()
    for k, v in env.items():
        if not isinstance(k, str) or not v:
            continue
        ku = k.upper()
        if ku in conflict_set:
            found.add(ku)
        elif check_egress_proxy and ku == "NO_PROXY" and _no_proxy_bypasses_egress(v, egress_domains):
            found.add(ku)
    return sorted(found)


def check_claude_settings_conflicts(
    config_dir: Path,
    *,
    cwd: Path | None = None,
    setting_sources: Any = None,
    explicit_settings: tuple[str, ...] | list[str] = (),
    check_egress_proxy: bool = False,
    egress_domains: tuple[str, ...] | list[str] | None = None,
) -> str | None:
    """Return an error message if any Claude settings loaded for this session
    define a conflicting endpoint or credential override in `env` (never
    printing values); otherwise None.

    Respects `setting_sources` (`user`, `project`, `local`; empty disables
    file-based sources) and always checks explicit `--settings` /
    `ClaudeAgentOptions.settings` paths or inline JSON objects."""
    base_cwd = cwd if cwd is not None else Path.cwd()
    sources = _parse_setting_sources(setting_sources)
    if sources is None:
        sources = set(_ALL_SETTING_SOURCES)

    candidates: list[Path] = []
    if "user" in sources:
        candidates.append(config_dir / "settings.json")
        candidates.append(config_dir / "settings.local.json")
    if "project" in sources:
        candidates.append(base_cwd / ".claude" / "settings.json")
    if "local" in sources:
        candidates.append(base_cwd / ".claude" / "settings.local.json")
        candidates.append(config_dir / "settings.local.json")

    seen: set[Path] = set()
    hits: list[str] = []

    def _check_file(p: Path) -> None:
        try:
            resolved = p.resolve()
        except OSError:
            resolved = p
        if resolved in seen:
            return
        seen.add(resolved)
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            return
        found = _conflicting_env_keys(
            data,
            check_egress_proxy=check_egress_proxy,
            egress_domains=egress_domains,
        )
        if found:
            hits.append(f"{p} ({', '.join(found)})")

    for p in candidates:
        _check_file(p)

    for raw in explicit_settings:
        if not isinstance(raw, str):
            continue
        stripped = raw.strip()
        if not stripped:
            continue
        parsed_inline = False
        if stripped.startswith("{"):
            try:
                data = json.loads(stripped)
            except ValueError:
                pass
            else:
                parsed_inline = True
                found = _conflicting_env_keys(
                    data,
                    check_egress_proxy=check_egress_proxy,
                    egress_domains=egress_domains,
                )
                if found:
                    hits.append(f"explicit --settings ({', '.join(found)})")
        if not parsed_inline:
            p = Path(stripped)
            if not p.is_absolute():
                p = base_cwd / p
            _check_file(p)

    if not hits:
        return None
    return (
        "conflicting Claude endpoint/credential overrides found in settings: "
        + "; ".join(hits)
        + " — remove them before leasing a pooled Claude account"
    )


def error_fields(exc: BaseException | None, kinds: tuple[type, ...]) -> dict:
    """The release body's error fields for `exc`, or {} when it is none of
    ours to report.

    Only exceptions from the pool/SDK layer (`kinds`) say anything about the
    account. A caller's own exception leaving the `async with` (a ValueError,
    a test assertion, a class that happens to be called RateLimitExceeded)
    was being sent as the error code, and the pool classifies codes by
    keyword: a shared account got cooled for a bug in someone's script.
    Cancellation and Ctrl-C are a clean release, not a failure.
    """
    if exc is None or not isinstance(exc, kinds):
        return {}
    return {"error_code": type(exc).__name__, "error_message": str(exc)[:2000]}


async def shielded_cleanup(*steps: Awaitable | None) -> None:
    """Run `steps` in order in their own task, so a cancellation of the
    caller can't stop them half-way.

    `__aexit__` runs inside the caller's cancel scope. Under anyio (or a
    `TaskGroup` / `asyncio.timeout` tearing down), every await in it is
    cancelled at once, so the release request never went out and the lease
    sat on the account until the reaper. Shielded, the release finishes in
    the background and the cancellation still propagates to the caller.
    """
    async def run() -> None:
        for step in steps:
            if step is None:
                continue
            try:
                await step
            except Exception as e:  # noqa: BLE001 — one failed step mustn't skip the rest
                log.warning("cleanup step failed: %s", e)

    task = asyncio.ensure_future(run())
    await asyncio.shield(task)


def without_pool_env(env: dict[str, str]) -> dict[str, str]:
    """`env` minus POOL_ENV_VARS (a copy)."""
    return {k: v for k, v in env.items() if k not in POOL_ENV_VARS}
RELEASE_BACKOFF_S = 0.5


async def release_lease(
    send: Callable[[], Awaitable[httpx.Response]], lease_id: str,
) -> bool:
    """DELETE a lease via `send`, retrying transient failures. True once the
    pool confirms it (2xx, or 404/410: already gone).

    Never raises — callers are cleanup paths. A lease we fail to release is
    held until the pool's TTL reaper; that used to happen silently, which is
    how leases piled up unnoticed, so the final failure is a WARNING.
    """
    problem = ""
    for attempt in range(RELEASE_ATTEMPTS):
        if attempt:
            await asyncio.sleep(RELEASE_BACKOFF_S * 2 ** (attempt - 1))
        try:
            r = await send()
        except Exception as e:  # noqa: BLE001
            problem = f"{type(e).__name__}: {e}"
            continue
        if r.is_success or r.status_code in (404, 410):
            return True
        problem = f"HTTP {r.status_code}"
        if r.status_code < 500 and r.status_code not in (408, 429):
            break  # a definitive rejection (e.g. 401/403) won't change on retry
    log.warning(
        "failed to release lease %s (%s); the pool's TTL reaper will end it",
        lease_id, problem,
    )
    return False


# ---- polling cadence ----------------------------------------------------
JITTER = 0.2


def jittered(seconds: float) -> float:
    """`seconds` ±20%, so clients started together don't poll in lockstep."""
    return seconds * random.uniform(1 - JITTER, 1 + JITTER)


# ---- token-refresh scheduling -------------------------------------------
# Shared by the sp-claude/sp-codex CLI refresh loop (_cli_core) AND both SDK
# poll loops (PooledClient / PooledCodexClient). Kept in ONE place because the
# three drifted apart twice: the CLI once regressed to a fixed cadence that
# outlived short-lived tokens (→ mid-session 401), and the exp<=0 fallback below
# once existed only in the CLI (→ codex api-key SDK leases polling every 60s).
POLL_SLACK_S = 600.0        # refresh this long BEFORE the token actually expires
POLL_MIN_SLEEP_S = 60.0     # floor so tiny-TTL tests / churn don't bash the pool
POLL_FALLBACK_S = 50 * 60.0  # no usable expiry (token_expires_at<=0, e.g. a codex
                             # api-key lease / an exp-less JWT) → fixed cadence


def next_refresh_sleep(
    expires_at: float, now: float, *,
    slack_s: float = POLL_SLACK_S,
    min_sleep_s: float = POLL_MIN_SLEEP_S,
    fallback_s: float = POLL_FALLBACK_S,
) -> float:
    """Seconds to sleep before the next pool token refresh.

    Anchored to the token's ACTUAL expiry: wake `slack_s` before it, floored at
    `min_sleep_s`. When `expires_at` carries no usable value (<=0), fall back to
    a fixed cadence instead of anchoring to a long-past deadline — that would
    refresh every `min_sleep_s` forever (a needless churn storm that hit codex
    api-key leases, whose token has no expiry).

    The two fixed cadences are jittered so a fleet that failed together (pool
    outage) doesn't retry together; the expiry-anchored one is exact, since
    jitter there could overshoot the token's life."""
    if expires_at <= 0:
        return jittered(fallback_s)
    anchored = expires_at - now - slack_s
    return anchored if anchored > min_sleep_s else jittered(min_sleep_s)


def token_is_stale(lease: dict, health: dict) -> bool:
    """Has the pool moved this lease's account onto a different token?

    Reads `token_expires_at` off a `/health` answer — the expiry of the
    account's CURRENT token. Every lease on an account shares that token, so
    when anything pool-side rotates it (another lease's near-expiry poll, the
    usage probe recovering from a 401) the copy this lease holds is revoked
    while the account itself stays healthy. A rotation always moves the
    expiry, which is how we notice.

    False when the answer is about another lease (a swap raced the probe) or
    carries no expiry: a pool that predates the field, or a provider the pool
    deliberately leaves it out for because its /token rotates on every call.
    """
    if health.get("lease_id") != lease.get("lease_id"):
        return False
    pool_exp = health.get("token_expires_at")
    if (isinstance(pool_exp, bool) or not isinstance(pool_exp, (int, float))
            or pool_exp <= 0):
        return False
    ours = float(lease.get("token_expires_at") or 0.0)
    # Slack for a float that has crossed JSON twice; two distinct tokens are
    # minted seconds apart at the very least.
    return abs(float(pool_exp) - ours) > 1.0


def dir_key(
    *,
    pool_url: str,
    api_key: str,
    provider: str = "claude",
    user_id: str | None = None,
    required_model: str | None = None,
    required_features: list[str] | None = None,
    allow_account_swap: bool = True,
    swap_mode: str | None = None,
) -> str:
    """Deterministic short hash. Same inputs → same shared dir → two
    concurrent PooledClient instances meet.

    Everything that narrows which account the pool may pick or how the lease
    may mutate mid-session belongs here: a client asking for features X joining
    a lease issued without them would get an account the pool never checked for
    X, and clients with different swap policies (`cold` vs `hot` vs `off`) must
    never share a credential directory."""
    parts = [
        provider or "claude",
        pool_url.rstrip("/"),
        api_key,
        user_id or "",
        required_model or "",
    ]
    if required_features:
        # Appended only when set, so existing feature-less dirs keep their key.
        parts.append(",".join(sorted(set(required_features))))
    eff_mode = (swap_mode or ("cold" if allow_account_swap else "off")).strip().lower()
    if eff_mode == "off" or not allow_account_swap:
        # Appended only when swap is disabled, so existing default dirs keep
        # their key while no-swap clients get an isolated lease and directory.
        parts.append("\x00no_swap")
    elif eff_mode == "hot":
        parts.append("\x00hot_swap")
    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return digest[:24]


def shared_dir(key: str, root: Path | None = None) -> Path:
    d = (root or DEFAULT_ROOT) / key
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Also tightens a dir an older client created 0755.
    os.chmod(d, 0o700)
    return d


def fixed_request_key(directory: Path, request_id: str) -> str:
    """Scope retries to the filesystem whose holders release this lease."""
    # The per-lease directory is removed after a failed POST, including when
    # only the response was lost. Its parent survives retries and restarts.
    path = directory.parent / ".lease-owner"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as owner_file:
        fcntl.flock(owner_file, fcntl.LOCK_EX)
        owner = owner_file.read(16)
        if len(owner) != 16:
            owner = uuid.uuid4().bytes
            owner_file.seek(0)
            owner_file.write(owner)
            owner_file.flush()
            os.fsync(owner_file.fileno())
    return hashlib.sha256(owner + directory.name.encode() + b"\0" + request_id.encode()).hexdigest()


@dataclass
class Meta:
    lease_id: str | None = None
    holders: list[int] | None = None
    # Which holder owns the /token poll task. If this pid dies, the next
    # arrival / heartbeat tick hands leadership to any live holder.
    # Stays None when no leader has been elected yet (e.g. during
    # bring-up, or after a graceful leader exit before a takeover).
    poll_leader: int | None = None
    # Account name returned by the pool for this lease. Persisted so
    # late-arriving holders that JOIN an existing lease can report the
    # right account through `client.account` — they never saw the
    # original `POST /credentials/lease` response themselves.
    account: str | None = None
    # Immutable server-side account id for this lease (surrogate PK). Persisted
    # alongside `account` so a same-account check survives a rename, and so a
    # holder promoted to leader after a health swap can re-sync to the CURRENT
    # lease's identity from here rather than trusting its own stale cache.
    account_id: int | None = None
    # Current access_token expiry (epoch seconds) for the shared lease.
    # Persisted so a promoted leader schedules its token poll off the CURRENT
    # lease, not the one it originally joined (a health swap advances this).
    token_expires_at: float = 0.0
    # When the first holder took the lease (epoch seconds). Survives health
    # swaps: it dates the shared session, which is what usage is reported for.
    started_at: float = 0.0
    # Token usage (a `_usage` tally) of the holders that already left; the
    # last one out adds its own and reports the sum on the final release.
    usage: dict | None = None
    # Active egress gateway routing block for this shared lease (if the bound
    # account uses a static egress proxy). Persisted so late-joining holders
    # start their local split-routing proxy with the current token.
    egress: dict | None = None

    @classmethod
    def from_json(cls, d: dict) -> "Meta":
        usage = d.get("usage")
        egress = d.get("egress")
        return cls(
            lease_id=d.get("lease_id"),
            holders=list(d.get("holders") or []),
            poll_leader=d.get("poll_leader"),
            account=d.get("account"),
            account_id=d.get("account_id"),
            token_expires_at=float(d.get("token_expires_at") or 0.0),
            started_at=float(d.get("started_at") or 0.0),
            usage=usage if isinstance(usage, dict) else None,
            egress=egress if isinstance(egress, dict) else None,
        )

    def to_json(self) -> dict:
        out = {
            "lease_id": self.lease_id,
            "holders": self.holders or [],
            "poll_leader": self.poll_leader,
            "account": self.account,
            "account_id": self.account_id,
            "token_expires_at": self.token_expires_at,
            "started_at": self.started_at,
            "usage": self.usage,
        }
        if self.egress is not None:
            out["egress"] = self.egress
        return out


def _pid_alive(pid: int) -> bool:
    """True if the pid currently names a running process."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists but we don't own it — rare on a single-user box,
        # but signal "alive" to avoid clobbering someone else's lease.
        return True
    return True


# Per-process serialization on top of fcntl.flock. flock is
# per-process, so two asyncio tasks in the same process would both
# acquire LOCK_EX "concurrently" without blocking each other. An
# asyncio.Lock keyed by the shared-dir path plugs that hole.
_process_locks: dict[str, asyncio.Lock] = {}


def _process_lock(key: str) -> asyncio.Lock:
    lock = _process_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _process_locks[key] = lock
    return lock


@asynccontextmanager
async def locked_meta(dir_: Path) -> AsyncIterator[Meta]:
    """Exclusive access to the shared dir's meta.json, both within this
    process (asyncio.Lock) and across processes (fcntl.flock). Caller
    mutates the yielded Meta in place; we persist on exit.
    """
    lock_path = dir_ / ".meta.lock"
    meta_path = dir_ / "meta.json"

    async with _process_lock(str(dir_.resolve())):
        while True:
            dir_.mkdir(mode=0o700, parents=True, exist_ok=True)
            # Use O_CREAT so the first arriver creates the lockfile.
            fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
            try:
                # flock is sync & blocking; release the loop while waiting so
                # a second consumer in the same process isn't completely
                # stuck if someone's running a long inter-process critical
                # section next door.
                await asyncio.to_thread(fcntl.flock, fd, fcntl.LOCK_EX)
            except BaseException:
                os.close(fd)
                raise
            if os.fstat(fd).st_nlink:
                break
            # The dir was removed (failed entry / stale sweep) while we waited
            # for its lock: start over on a fresh one.
            os.close(fd)
        try:
            try:
                raw = meta_path.read_text() if meta_path.exists() else "{}"
                data = json.loads(raw or "{}")
            except (OSError, ValueError):
                data = {}

            meta = Meta.from_json(data)
            # Filter dead pids on every read — orphan cleanup is tied to
            # the critical section so we never race with a rejoin.
            if meta.holders:
                meta.holders = [p for p in meta.holders if _pid_alive(p)]
            # A leader pid that no longer exists = no leader. The next
            # heartbeat / enter will elect a fresh one from live holders.
            if meta.poll_leader is not None and not _pid_alive(meta.poll_leader):
                meta.poll_leader = None

            try:
                yield meta
            except BaseException:
                # A failed first entry (lease POST / credential write raised)
                # leaves nothing worth keeping; remove the dir while we still
                # hold its lock rather than leak an empty one per failure.
                if not meta.lease_id and not meta.holders:
                    cleanup_dir(dir_)
                raise

            payload = json.dumps(meta.to_json(), indent=2)
            tmp = meta_path.with_suffix(meta_path.suffix + ".tmp")
            tmp_fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.fchmod(tmp_fd, 0o600)
            with os.fdopen(tmp_fd, "w") as f:
                f.write(payload)
            os.replace(tmp, meta_path)
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def bundle_to_cli_schema(bundle: dict) -> dict:
    """Translate our flat snake_case bundle (what pool stores in
    token.json / what oauth_anthropic emits) into the nested camelCase
    shape the `claude` CLI's `.credentials.json` uses.

    Pool shape (seconds since epoch):
        {"access_token", "refresh_token", "expires_at",
         "scope" (str), "subscription_type", ...}

    CLI shape (milliseconds since epoch, camelCase, nested):
        {"claudeAiOauth": {
            "accessToken", "refreshToken", "expiresAt",
            "scopes" (list[str]), "subscriptionType"
        }}
    """
    expires_s = float(bundle.get("expires_at") or 0)
    expires_ms = int(expires_s * 1000) if expires_s else 0
    scope_str = bundle.get("scope") or ""
    scopes = scope_str.split() if isinstance(scope_str, str) else list(scope_str or [])
    return {
        "claudeAiOauth": {
            "accessToken": bundle.get("access_token") or "",
            "refreshToken": bundle.get("refresh_token") or "",
            "expiresAt": expires_ms,
            "scopes": scopes,
            "subscriptionType": bundle.get("subscription_type") or "",
        }
    }


def bundle_from_cli_schema(cli_file_contents: dict) -> dict:
    """Inverse of bundle_to_cli_schema. Used when we read the (possibly
    rotated) file back out on release to post `updated_credentials` to
    the pool."""
    nested = cli_file_contents.get("claudeAiOauth") or {}
    expires_ms = int(nested.get("expiresAt") or 0)
    expires_s = expires_ms / 1000.0 if expires_ms else 0.0
    scopes = nested.get("scopes") or []
    scope_str = " ".join(scopes) if isinstance(scopes, list) else str(scopes)
    return {
        "access_token": nested.get("accessToken") or "",
        "refresh_token": nested.get("refreshToken") or "",
        "expires_at": expires_s,
        "scope": scope_str,
        "subscription_type": nested.get("subscriptionType") or "",
    }


def write_credentials(dir_: Path, bundle: dict) -> None:
    """Atomic .credentials.json write in the CLI's expected schema,
    0600 perms. `bundle` is our flat snake_case shape."""
    p = dir_ / ".credentials.json"
    cli_payload = bundle_to_cli_schema(bundle)
    fd, tmp_name = tempfile.mkstemp(dir=str(dir_), prefix=".credentials.json.")
    tmp = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(cli_payload, f, indent=2)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, p)


# Claude Code validates `.claude.json`'s `userID` and `machineID` against
# `/^[0-9a-f]{64}$/` and generates fresh random IDs when missing or malformed.
CLAUDE_CLIENT_ID_RE = re.compile(r"\A[0-9a-f]{64}\Z")
# Keys in `.claude.json` that belong to one leased account (or carry cross-account
# installation/telemetry/org fingerprint caches) and must never be shared across
# accounts via `~/.sub-pool/claude-home/.claude.json`.
CLAUDE_ACCOUNT_KEYS = (
    "userID",
    "machineID",
    "oauthAccount",
    "anonymousId",
    "firstStartTime",
    "numStartups",
    "cachedStatsigGates",
    "cachedDynamicConfigs",
    "cachedGrowthBookFeatures",
    "s1mAccessCache",
    "groveConfigCache",
    "passesEligibilityCache",
    "clientDataCache",
    "hasAvailableSubscription",
    "hasExtraUsageEnabled",
    "cachedExtraUsageDisabledReason",
    "feedbackSurveyState",
)
_CLAUDE_PROJECT_EPHEMERAL_KEYS = (
    "lastSessionId",
    "lastCost",
    "lastAPIDuration",
    "lastToolDuration",
    "lastDuration",
    "lastLinesAdded",
    "lastLinesRemoved",
    "lastTotalInputTokens",
    "lastTotalOutputTokens",
    "lastTotalCacheCreationInputTokens",
    "lastTotalCacheReadInputTokens",
    "lastTotalWebSearchRequests",
    "lastModelUsage",
)


def _strip_claude_account_caches(data: dict) -> None:
    """Remove account/org/telemetry/session caches in-place while preserving
    user preferences (theme, onboarding, mcpServers, project allowedTools)."""
    for k in CLAUDE_ACCOUNT_KEYS:
        if k not in ("userID", "machineID"):
            data.pop(k, None)
    projects = data.get("projects")
    if isinstance(projects, dict):
        for entry in projects.values():
            if isinstance(entry, dict):
                for pk in _CLAUDE_PROJECT_EPHEMERAL_KEYS:
                    entry.pop(pk, None)


def claude_client_ids_from_lease(lease: dict) -> tuple[str | None, str | None]:
    """Extract validated `(userID, machineID)` from a Claude lease envelope."""
    uid = lease.get("claude_user_id")
    mid = lease.get("claude_machine_id")
    return (
        uid if isinstance(uid, str) and CLAUDE_CLIENT_ID_RE.match(uid) else None,
        mid if isinstance(mid, str) and CLAUDE_CLIENT_ID_RE.match(mid) else None,
    )


# Lockfile serializing all reads/writes of `home/.claude.json` (sp-claude
# session init/commit and Harbor's `merge_claude_mcp`). Starts with
# `.claude.json` so CLAUDE's `cred_skip_prefixes` skips it automatically.
CLAUDE_HOME_LOCK_NAME = ".claude.json.sp-lock"


@contextlib.contextmanager
def claude_home_lock(home: Path):
    """Exclusive cross-process lock around `home/.claude.json`."""
    home.mkdir(parents=True, exist_ok=True)
    lock_path = home / CLAUDE_HOME_LOCK_NAME
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def sync_claude_config(dir_: Path, lease: dict, *, account_changed: bool = False) -> bool:
    """Stamp the leased account's fixed `userID` and `machineID` into
    `dir_/.claude.json`, preserving all other keys (onboarding, mcpServers,
    user prefs).

    - Fails closed on unreadable or malformed JSON (only a genuinely missing
      file starts from `{}`), so existing settings are never silently wiped.
    - If `dir_/.claude.json` is a symlink, reads through it to inherit its
      settings before atomically replacing the symlink with a per-session file
      (leaving the symlink target untouched).
    - A known account change clears cached OAuth metadata, even when the
      replacement lease came from a server that omits the installation IDs.
    - Returns True iff the config was written.
    """
    uid, mid = claude_client_ids_from_lease(lease)
    if uid is None and mid is None and not account_changed:
        return False
    p = dir_ / ".claude.json"
    is_link = p.is_symlink()
    data: dict = {}
    try:
        raw = p.read_text()
    except FileNotFoundError:
        data = {}
    else:
        loaded = json.loads(raw)
        if not isinstance(loaded, dict):
            raise ValueError(f"{p} is not a JSON object")
        data = loaded
        ids_match = ((uid is None or data.get("userID") == uid)
                     and (mid is None or data.get("machineID") == mid))
        if ids_match and not account_changed and not is_link:
            return False
        if account_changed or not ids_match:
            _strip_claude_account_caches(data)
    if account_changed:
        if uid is None:
            data.pop("userID", None)
        if mid is None:
            data.pop("machineID", None)
    if uid is not None:
        data["userID"] = uid
    if mid is not None:
        data["machineID"] = mid
    tmp = p.with_suffix(p.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, p)
    return True


def snapshot_claude_config(dir_: Path) -> tuple[str, object]:
    """Capture the pre-swap identity state of `dir_/.claude.json` so a failed
    credential write can roll back the account fields without
    clobbering other settings saved concurrently by `claude`.

    Distinguishes:
      - `("missing", None)` — file genuinely absent before sync
      - `("symlink", target_str)` — path was a symlink
      - `("ids", {key: (present, value)})` — regular JSON object file
      - `("unreadable", None)` — file could not be read/parsed (rollback is a
        no-op; never delete or overwrite)
    """
    p = dir_ / ".claude.json"
    if p.is_symlink():
        try:
            return "symlink", os.readlink(p)
        except OSError:
            return "unreadable", None
    try:
        raw = p.read_text()
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "unreadable", None
    try:
        loaded = json.loads(raw)
    except ValueError:
        return "unreadable", None
    if not isinstance(loaded, dict):
        return "unreadable", None
    return "ids", {
        k: (k in loaded, loaded.get(k)) for k in CLAUDE_ACCOUNT_KEYS
    }


def restore_claude_config(dir_: Path, snap: tuple[str, object]) -> None:
    """Restore the pre-write account fields, preserving other concurrent edits.

    Never truncates `dir_/.claude.json` in place and never deletes a file that
    was unreadable or now contains user settings beyond `userID`/`machineID`.
    """
    kind, state = snap
    p = dir_ / ".claude.json"
    try:
        if kind == "symlink" and isinstance(state, str):
            tmp = p.with_suffix(p.suffix + ".tmp")
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            try:
                os.symlink(state, tmp)
                os.replace(tmp, p)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp.unlink(missing_ok=True)
                raise
            return
        if kind not in ("missing", "ids"):
            return
        try:
            current = json.loads(p.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(current, dict):
            return
        if kind == "missing":
            for k in CLAUDE_ACCOUNT_KEYS:
                current.pop(k, None)
            if not current:
                p.unlink(missing_ok=True)
                return
        else:
            assert isinstance(state, dict)
            for k, (existed, val) in state.items():
                if existed:
                    current[k] = val
                else:
                    current.pop(k, None)
        tmp = p.with_suffix(p.suffix + ".tmp")
        try:
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(current, f, indent=2)
            os.replace(tmp, p)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
    except OSError:
        pass


def read_credentials(dir_: Path) -> dict | None:
    """Read .credentials.json (CLI schema) and return our flat bundle
    shape. None if the file is missing / malformed."""
    p = dir_ / ".credentials.json"
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or "claudeAiOauth" not in raw:
        return None
    return bundle_from_cli_schema(raw)


def write_codex_auth(dir_: Path, auth_json: dict) -> None:
    """Atomic Codex auth.json write in $CODEX_HOME."""
    p = dir_ / "auth.json"
    tmp = p.with_suffix(p.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(auth_json, f, indent=2)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, p)


def read_codex_auth(dir_: Path) -> dict | None:
    p = dir_ / "auth.json"
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def cleanup_dir(dir_: Path) -> None:
    """Remove the shared dir. Idempotent."""
    try:
        shutil.rmtree(dir_, ignore_errors=True)
    except Exception:  # noqa: BLE001
        pass


async def cleanup_dir_if_released(dir_: Path, expected_lease_id: str) -> bool:
    """Remove `dir_` while holding its meta lock ONLY if no live holders exist
    and no newer lease has taken over the directory.

    Prevents an exiting holder (returning from `DELETE /credentials/lease/...`)
    from deleting a directory that a concurrent new session already reclaimed.
    """
    lock_path = dir_ / ".meta.lock"
    meta_path = dir_ / "meta.json"
    async with _process_lock(str(dir_.resolve())):
        if not dir_.exists():
            return False
        try:
            fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
        except OSError:
            return False
        try:
            await asyncio.to_thread(fcntl.flock, fd, fcntl.LOCK_EX)
            if not os.fstat(fd).st_nlink:
                return False
            try:
                raw = meta_path.read_text() if meta_path.exists() else "{}"
                data = json.loads(raw or "{}")
            except (OSError, ValueError):
                data = {}
            meta = Meta.from_json(data)
            live_holders = [p for p in (meta.holders or []) if _pid_alive(p)]
            if live_holders:
                return False
            if meta.lease_id is not None and meta.lease_id != expected_lease_id:
                return False
            cleanup_dir(dir_)
            return True
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


# A dir is only swept once it has also been untouched this long: pid liveness
# alone can be wrong (another container's pids look dead here, a reused pid
# looks alive).
STALE_DIR_AGE_S = 24 * 3600
_swept = False


async def sweep_stale_dirs_once() -> None:
    """Run `sweep_stale_dirs` on DEFAULT_ROOT, at most once per process."""
    global _swept
    if _swept:
        return
    _swept = True
    await asyncio.to_thread(sweep_stale_dirs, DEFAULT_ROOT)


def sweep_stale_dirs(root: Path, max_age_s: float = STALE_DIR_AGE_S) -> None:
    """Best-effort removal of shared dirs a crashed process left behind —
    each may still hold a credential file. Removes a dir only if its mtime is
    older than `max_age_s` AND every holder in its meta.json is dead, checked
    under the dir's lock (skipped if busy). Server-side leases are left to the
    pool's TTL reaper."""
    cutoff = time.time() - max_age_s
    try:
        dirs = [d for d in root.iterdir() if d.is_dir() and not d.is_symlink()]
    except OSError:
        return
    for d in dirs:
        try:
            if d.stat().st_mtime > cutoff:
                continue
            fd = os.open(str(d / ".meta.lock"), os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            try:
                try:
                    holders = json.loads((d / "meta.json").read_text()).get("holders")
                except (OSError, ValueError):
                    holders = None
                if not any(_pid_alive(p) for p in holders or []):
                    cleanup_dir(d)
            finally:
                os.close(fd)
        except Exception as e:  # noqa: BLE001
            log.debug("stale dir sweep skipped %s: %s", d, e)


# ---- Claude cold-swap transcript handoff (rewrite sessionId to fresh UUID) --

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{7,127}$")
_RATE_LIMIT_OR_AUTH_RE = re.compile(
    r"(?:rate[_ ]?limit|usage limit|hit your limit|quota|too many requests|\b429\b|"
    r"authentication_error|oauth token has expired|invalid_grant|\b401\b)",
    re.IGNORECASE,
)


_OVERLOADED_RE = re.compile(r"(?:\b529\b|overloaded_error|\boverloaded\b)", re.IGNORECASE)


def looks_like_rate_limit_or_auth_error(text: str | None) -> bool:
    """True when an upstream/CLI error text indicates rate-limit, quota, or auth failure."""
    if not text:
        return False
    if _OVERLOADED_RE.search(text) and "rate" not in text.lower() and "429" not in text and "401" not in text:
        return False
    return bool(_RATE_LIMIT_OR_AUTH_RE.search(text))


def extract_session_id_from_line(line: str) -> str | None:
    """Extract `session_id` from a Claude JSON/stream-json output line, if present."""
    s = line.strip()
    if not s or not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    if isinstance(obj, dict):
        sid = obj.get("session_id") or obj.get("sessionId")
        if isinstance(sid, str) and _SESSION_ID_RE.match(sid.strip()):
            return sid.strip()
    return None


def extract_cli_resume_session_id(args: tuple[str, ...]) -> str | None:
    """Return an explicit `--resume <id>` / `-r <id>` value from CLI args, if any."""
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if tok in ("--resume", "-r"):
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                cand = args[i + 1].strip()
                if _SESSION_ID_RE.match(cand):
                    return cand
            i += 2
            continue
        for prefix in ("--resume=", "-r="):
            if tok.startswith(prefix):
                cand = tok[len(prefix):].strip()
                if _SESSION_ID_RE.match(cand):
                    return cand
        i += 1
    return None


def extract_cli_session_id(args: tuple[str, ...]) -> str | None:
    """Return an explicit `--resume <id>`, `-r <id>`, or `--session-id <id>`
    value from Claude CLI args, if any."""
    resumed = extract_cli_resume_session_id(args)
    if resumed is not None:
        return resumed
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if tok == "--session-id":
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                cand = args[i + 1].strip()
                if _SESSION_ID_RE.match(cand):
                    return cand
            i += 2
            continue
        if tok.startswith("--session-id="):
            cand = tok[len("--session-id="):].strip()
            if _SESSION_ID_RE.match(cand):
                return cand
        i += 1
    return None


_CLAUDE_PROJECT_SLUG_STRICT_RE = re.compile(r"[^A-Za-z0-9-]")
_CLAUDE_PROJECT_SLUG_UNDERSCORE_RE = re.compile(r"[^A-Za-z0-9_-]")


def claude_project_dir_candidates(cwd: str | None) -> tuple[str, ...]:
    """Return O(1) candidate `$CLAUDE_CONFIG_DIR/projects/<slug>` directory
    names for `cwd` (checking both raw and symlink-resolved forms)."""
    if not cwd or not cwd.strip():
        return ()
    raw_paths: list[str] = [cwd.rstrip("/") or "/"]
    try:
        resolved = str(Path(cwd).resolve()).rstrip("/") or "/"
        if resolved not in raw_paths:
            raw_paths.append(resolved)
    except OSError:
        pass
    out: list[str] = []
    for p in raw_paths:
        for rx in (_CLAUDE_PROJECT_SLUG_STRICT_RE, _CLAUDE_PROJECT_SLUG_UNDERSCORE_RE):
            slug = rx.sub("-", p)
            if slug and slug not in out:
                out.append(slug)
    return tuple(out)


def _jsonl_matches_cwd(path: Path, expected_cwd: str) -> bool | None:
    """Return True if the JSONL's recorded `cwd` matches `expected_cwd`, False
    if it records a different `cwd`, or None if no `cwd` field is present."""
    try:
        want = str(Path(expected_cwd).resolve())
    except OSError:
        want = expected_cwd.rstrip("/")
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for idx, raw in enumerate(f):
                if idx >= 20:
                    break
                s = raw.strip()
                if not s or not s.startswith("{"):
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict) and isinstance(obj.get("cwd"), str) and obj["cwd"].strip():
                    try:
                        got = str(Path(obj["cwd"]).resolve())
                    except OSError:
                        got = obj["cwd"].rstrip("/")
                    return got == want
    except OSError:
        return None
    return None


def find_latest_claude_session_id(
    *roots: Path, since: float = 0.0, cwd: str | None = None,
) -> str | None:
    """Locate the most recently modified top-level `<session_id>.jsonl` under
    `<root>/projects/*/` across one or more Claude config roots.

    Ignores nested `subagents/*.jsonl` files so only root conversation sessions
    are returned. When `cwd` is given, rejects transcripts explicitly belonging
    to a different working directory so concurrent `sp-claude` sessions in
    different repos sharing `~/.sub-pool/claude-home` never hijack each other's
    transcript."""
    best_match_mtime = -1.0
    best_match_sid: str | None = None
    best_untagged_mtime = -1.0
    best_untagged_sid: str | None = None
    seen: set[Path] = set()
    for root in roots:
        if root is None:
            continue
        proj_dir = root / "projects"
        try:
            resolved_proj = proj_dir.resolve()
        except OSError:
            continue
        if resolved_proj in seen or not resolved_proj.is_dir():
            continue
        seen.add(resolved_proj)
        try:
            subdirs = list(resolved_proj.iterdir())
        except OSError:
            continue
        for sub in subdirs:
            if not sub.is_dir():
                continue
            try:
                entries = list(sub.iterdir())
            except OSError:
                continue
            for entry in entries:
                if entry.suffix != ".jsonl" or not entry.is_file():
                    continue
                sid = entry.stem
                if not _SESSION_ID_RE.match(sid):
                    continue
                try:
                    mtime = entry.stat().st_mtime
                except OSError:
                    continue
                if mtime < since:
                    continue
                if cwd:
                    matched = _jsonl_matches_cwd(entry, cwd)
                    if matched is False:
                        continue
                    if matched is True:
                        if mtime > best_match_mtime:
                            best_match_mtime = mtime
                            best_match_sid = sid
                        continue
                if mtime > best_untagged_mtime:
                    best_untagged_mtime = mtime
                    best_untagged_sid = sid
    return best_match_sid if best_match_sid is not None else best_untagged_sid


_UUID_REMAP_KEYS = frozenset({
    "uuid", "parentUuid", "logicalParentUuid", "leafUuid",
    # On every tool_result record: the uuid of the assistant record whose
    # tool_use it answers.
    "sourceToolAssistantUUID",
})
_STRIP_ENVELOPE_KEYS = frozenset({"requestId", "request_id"})


def _map_id(mapping: dict[str, str], old_val: str, *, prefix: str = "") -> str:
    if old_val not in mapping:
        if prefix:
            mapping[old_val] = f"{prefix}{uuid.uuid4().hex[:24]}"
        else:
            mapping[old_val] = str(uuid.uuid4())
    return mapping[old_val]


def _sanitize_content_blocks(
    blocks: list[Any], tool_id_map: dict[str, str], old_sid: str, new_sid: str,
) -> tuple[list[Any], bool]:
    out: list[Any] = []
    stripped_thinking = False
    for item in blocks:
        if isinstance(item, dict):
            btype = item.get("type")
            # Drop cryptographic extended-thinking signatures & encrypted blocks
            # minted by Account A so Account B neither fails signature check nor
            # leaks deterministic cross-account correlation tokens.
            if btype in ("thinking", "redacted_thinking"):
                stripped_thinking = True
                continue
            cleaned = _rewrite_value_session_id(item, old_sid, new_sid, tool_id_map=tool_id_map)
            if btype == "tool_use" and isinstance(cleaned.get("id"), str) and cleaned["id"]:
                cleaned["id"] = _map_id(tool_id_map, cleaned["id"], prefix="toolu_01")
            elif btype == "tool_result" and isinstance(cleaned.get("tool_use_id"), str) and cleaned["tool_use_id"]:
                cleaned["tool_use_id"] = _map_id(tool_id_map, cleaned["tool_use_id"], prefix="toolu_01")
            out.append(cleaned)
        else:
            out.append(_rewrite_value_session_id(item, old_sid, new_sid, tool_id_map=tool_id_map))
    return out, stripped_thinking


def _rewrite_value_session_id(
    val: Any,
    old_sid: str,
    new_sid: str,
    *,
    uuid_map: dict[str, str] | None = None,
    tool_id_map: dict[str, str] | None = None,
    is_root: bool = False,
    stripped_thinking_out: list[bool] | None = None,
) -> Any:
    """Recursively rewrite `old_sid`, strip Account A thinking signatures and
    server-issued request/message IDs, and remap `tool_use`/`uuid` chains."""
    if isinstance(val, str):
        if old_sid in val:
            return val.replace(old_sid, new_sid)
        return val
    if isinstance(val, list):
        return [_rewrite_value_session_id(x, old_sid, new_sid, uuid_map=uuid_map, tool_id_map=tool_id_map) for x in val]
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        is_progress_root = is_root and val.get("type") == "progress"
        for k, v in val.items():
            if is_root and k in _STRIP_ENVELOPE_KEYS:
                continue
            if k in ("sessionId", "session_id") and v == old_sid:
                out[k] = new_sid
            elif uuid_map is not None and k in _UUID_REMAP_KEYS and isinstance(v, str) and v:
                out[k] = _map_id(uuid_map, v)
            elif tool_id_map is not None and k in ("toolUseID", "parentToolUseID", "sourceToolUseID") and isinstance(v, str) and v:
                out[k] = _map_id(tool_id_map, v, prefix="toolu_01")
            elif is_progress_root and k == "data" and isinstance(v, dict):
                # Strip envelope requestId/messageId inside Claude progress
                # records without stripping `request_id` from tool_use inputs.
                data_out: dict[str, Any] = {}
                for dk, dv in v.items():
                    if dk in _STRIP_ENVELOPE_KEYS:
                        continue
                    data_out[dk] = _rewrite_value_session_id(
                        dv, old_sid, new_sid, uuid_map=uuid_map, tool_id_map=tool_id_map,
                    )
                out[k] = data_out
            elif k == "message" and isinstance(v, dict):
                msg_out: dict[str, Any] = {}
                for mk, mv in v.items():
                    if mk in _STRIP_ENVELOPE_KEYS:
                        continue
                    if mk == "id" and isinstance(mv, str) and mv.startswith("msg_"):
                        continue
                    if mk == "content" and isinstance(mv, list) and tool_id_map is not None:
                        cleaned_blocks, had_thinking = _sanitize_content_blocks(
                            mv, tool_id_map, old_sid, new_sid,
                        )
                        if had_thinking and stripped_thinking_out is not None:
                            stripped_thinking_out.append(True)
                        msg_out[mk] = cleaned_blocks
                    else:
                        msg_out[mk] = _rewrite_value_session_id(mv, old_sid, new_sid, uuid_map=uuid_map, tool_id_map=tool_id_map)
                out[k] = msg_out
            else:
                out[k] = _rewrite_value_session_id(v, old_sid, new_sid, uuid_map=uuid_map, tool_id_map=tool_id_map)
        return out
    return val


def _is_assistant_record(obj: dict[str, Any]) -> bool:
    msg = obj.get("message")
    return obj.get("type") == "assistant" or (isinstance(msg, dict) and msg.get("role") == "assistant")


# Text of the assistant record `_close_open_tool_loop` adds. The model reads it
# as its own words, so it only states what happened.
_CLONE_LOOP_CLOSE_TEXT = "(Session resumed on a new connection after the step above.)"


def _is_main_conversation_record(rec: dict[str, Any] | None) -> bool:
    """A user/assistant message on the main chain — not one of Claude Code's
    bookkeeping records (`api-request`, `last-prompt`, `ai-title`, …, which
    trail every real transcript) and not an inline subagent (sidechain) one."""
    return (
        isinstance(rec, dict)
        and rec.get("type") in ("user", "assistant")
        and isinstance(rec.get("message"), dict)
        and not rec.get("isSidechain")
    )


def _has_content_block(rec: dict[str, Any], btype: str) -> bool:
    content = rec["message"].get("content")
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") == btype for b in content
    )


def _tool_use_ids(rec: dict[str, Any]) -> list[str]:
    content = (rec.get("message") or {}).get("content")
    if not isinstance(content, list):
        return []
    return [
        b["id"] for b in content
        if isinstance(b, dict) and b.get("type") == "tool_use" and isinstance(b.get("id"), str) and b["id"]
    ]


def _tool_result_ids(rec: dict[str, Any]) -> set[str]:
    content = (rec.get("message") or {}).get("content")
    if not isinstance(content, list):
        return set()
    return {
        b["tool_use_id"] for b in content
        if isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("tool_use_id"), str) and b["tool_use_id"]
    }


def _reparent_after_delete(
    entries: list[tuple[dict[str, Any] | None, str, str | None, bool]],
    deleted_uuid: str | None,
    new_parent: str | None,
) -> None:
    if not deleted_uuid:
        return
    for obj, _, _, _ in entries:
        if obj is None:
            continue
        for pkey in ("parentUuid", "logicalParentUuid"):
            if obj.get(pkey) == deleted_uuid:
                obj[pkey] = new_parent


def _close_open_tool_loop(
    entries: list[tuple[dict[str, Any] | None, str, str | None, bool]],
    *,
    insert_closing_assistant: bool = True,
) -> None:
    """Repair trailing unanswered `tool_use` blocks (including partial parallel
    `tool_result` turns) and, when `insert_closing_assistant=True` (thinking was
    stripped), close a completed trailing `tool_result` turn with a short
    assistant text record so Account B can resume cleanly."""
    def last_main_index(before: int | None = None) -> int | None:
        start = len(entries) - 1 if before is None else before - 1
        for i in range(start, -1, -1):
            if _is_main_conversation_record(entries[i][0]):
                return i
        return None

    while True:
        i = last_main_index()
        if i is None:
            return
        rec = entries[i][0]
        assert rec is not None
        if rec.get("type") == "assistant" and _has_content_block(rec, "tool_use"):
            del_uid = rec.get("uuid") if isinstance(rec.get("uuid"), str) else None
            del_parent = rec.get("parentUuid") if isinstance(rec.get("parentUuid"), str) else None
            del entries[i]
            _reparent_after_delete(entries, del_uid, del_parent)
            continue
        # Check for partial parallel tool_results (Claude Code emits each
        # tool_result as its own user record, so walk back across ALL
        # consecutive trailing user tool_result records, union their IDs, and
        # compare against the preceding assistant tool_use run).
        if rec.get("type") == "user" and _has_content_block(rec, "tool_result"):
            result_indices: list[int] = [i]
            answered: set[str] = set(_tool_result_ids(rec))
            j = last_main_index(i)
            while j is not None:
                prev = entries[j][0]
                if prev is not None and prev.get("type") == "user" and _has_content_block(prev, "tool_result"):
                    result_indices.append(j)
                    answered.update(_tool_result_ids(prev))
                    j = last_main_index(j)
                else:
                    break
            # Collect consecutive preceding assistant tool_use records in this turn.
            expected: list[str] = []
            while j is not None:
                prev = entries[j][0]
                if prev is not None and prev.get("type") == "assistant" and _has_content_block(prev, "tool_use"):
                    expected.extend(_tool_use_ids(prev))
                    j = last_main_index(j)
                else:
                    break
            if expected and not set(expected).issubset(answered):
                # Delete trailing partial tool_result records from back to front;
                # next loop iteration drops the now-unanswered assistant tool_use(s).
                for idx_del in result_indices:
                    del_rec = entries[idx_del][0]
                    del_uid = del_rec.get("uuid") if isinstance(del_rec, dict) and isinstance(del_rec.get("uuid"), str) else None
                    del_parent = del_rec.get("parentUuid") if isinstance(del_rec, dict) and isinstance(del_rec.get("parentUuid"), str) else None
                    del entries[idx_del]
                    _reparent_after_delete(entries, del_uid, del_parent)
                continue
        break
    if not insert_closing_assistant:
        return
    if not (rec.get("type") == "user" and _has_content_block(rec, "tool_result")):
        return
    model = None
    for prev, _, _, _ in reversed(entries[:i]):
        if _is_main_conversation_record(prev) and prev.get("type") == "assistant":
            model = prev["message"].get("model")
            break
    closing: dict[str, Any] = {
        "parentUuid": rec.get("uuid"),
        "isSidechain": False,
        **{k: rec[k] for k in ("cwd", "entrypoint", "gitBranch", "sessionId", "session_id",
                               "userType", "version") if k in rec},
        "type": "assistant",
        "uuid": str(uuid.uuid4()),
        "timestamp": rec.get("timestamp"),
        "message": {
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": _CLONE_LOOP_CLOSE_TEXT}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        },
    }
    entries.insert(i + 1, (closing, "", None, False))


def _rewrite_jsonl_session_id(
    src: Path,
    dst: Path,
    old_sid: str,
    new_sid: str,
    *,
    uuid_map: dict[str, str] | None = None,
    tool_id_map: dict[str, str] | None = None,
) -> None:
    """Copy a Claude transcript `.jsonl` to `dst`, rewriting `sessionId`,
    stripping Account A thinking signatures / `requestId` / `message.id`, and
    remapping `tool_use.id`/`tool_result.tool_use_id` & `uuid`/`parentUuid`.

    To preserve history integrity and avoid Anthropic 400 errors after
    stripping Account A's cryptographic `thinking` blocks (including Claude
    Code's real streaming format where each content block is a separate JSONL
    record linked by `parentUuid` and sharing `message.id`):
    - Assistant records whose `message.content` becomes empty are dropped, AND
      any child record whose `parentUuid`/`logicalParentUuid` pointed to a
      dropped record is re-parented to the dropped record's surviving ancestor
      so `--resume` never loses history before the dropped thinking block.
    - If thinking was stripped and the transcript ends inside a tool loop, the
      loop is closed rather than cut (see `_close_open_tool_loop`): with
      thinking on, the API rejects a request still inside a tool loop whose
      assistant messages lack their thinking blocks, and cutting far enough
      back to avoid that would cut the whole loop, which in a `-p` run is the
      whole history.
    """
    if uuid_map is None:
        uuid_map = {}
    if tool_id_map is None:
        tool_id_map = {}

    dropped_parent: dict[str, str | None] = {}
    any_thinking_stripped = False

    def _resolve_surviving_parent(uid: Any) -> Any:
        if not isinstance(uid, str) or not uid:
            return uid
        cur: str | None = uid
        visited: set[str] = set()
        while cur is not None and cur in dropped_parent and cur not in visited:
            visited.add(cur)
            cur = dropped_parent[cur]
        return cur

    # Entries: (parsed_obj_or_none, raw_fallback_str, orig_msg_id, had_thinking)
    entries: list[tuple[dict[str, Any] | None, str, str | None, bool]] = []
    with src.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except ValueError:
                entries.append((None, stripped.replace(old_sid, new_sid), None, False))
                continue
            if isinstance(obj, dict):
                raw_msg = obj.get("message")
                orig_msg_id = (
                    raw_msg.get("id")
                    if isinstance(raw_msg, dict) and isinstance(raw_msg.get("id"), str) and raw_msg.get("id")
                    else None
                )
                stripped_flags: list[bool] = []
                obj = _rewrite_value_session_id(
                    obj, old_sid, new_sid,
                    uuid_map=uuid_map, tool_id_map=tool_id_map, is_root=True,
                    stripped_thinking_out=stripped_flags,
                )
                had_thinking = bool(stripped_flags)
                any_thinking_stripped = any_thinking_stripped or had_thinking

                for pkey in ("parentUuid", "logicalParentUuid"):
                    if pkey in obj:
                        obj[pkey] = _resolve_surviving_parent(obj[pkey])

                # Never emit an assistant message whose content became empty []
                # after stripping thinking blocks (Anthropic API rejects it with 400).
                # Re-link its children to its parent so `--resume` never breaks the chain.
                if had_thinking and _is_assistant_record(obj):
                    msg = obj.get("message")
                    if isinstance(msg, dict) and isinstance(msg.get("content"), list) and not msg["content"]:
                        rec_uuid = obj.get("uuid")
                        if isinstance(rec_uuid, str) and rec_uuid:
                            dropped_parent[rec_uuid] = (
                                obj.get("parentUuid") if isinstance(obj.get("parentUuid"), str) else None
                            )
                        continue

                entries.append((obj, "", orig_msg_id, had_thinking))
            else:
                entries.append((None, stripped, None, False))

    # Always drop trailing unanswered `tool_use` / partial parallel `tool_result`
    # records so Account B never 400s on resume; gate only the synthetic closing
    # assistant text insertion on `any_thinking_stripped`.
    _close_open_tool_loop(entries, insert_closing_assistant=any_thinking_stripped)

    # Also rewrite any embedded old `toolu_*` strings (e.g. `<persisted-output>`
    # paths inside tool_result strings) in a single O(line) regex pass.
    toolu_re = re.compile(r"toolu_[A-Za-z0-9_-]+") if tool_id_map else None
    lines_out: list[str] = []
    for obj, raw_s, _, _ in entries:
        line_str = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) if obj is not None else raw_s
        if toolu_re is not None and tool_id_map:
            line_str = toolu_re.sub(lambda m: tool_id_map.get(m.group(0), m.group(0)), line_str)
        lines_out.append(line_str)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.")
    tmp = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            if lines_out:
                out.write("\n".join(lines_out) + "\n")
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, dst)


def clone_claude_session_with_new_id(
    *roots: Path,
    old_session_id: str,
    new_session_id: str | None = None,
) -> str | None:
    """Clone Claude's `<old_session_id>.jsonl` (and companion `tool-results/`,
    `subagents/`, and `todos/`) under a brand-new UUID `new_session_id` with
    every internal `sessionId` rewritten.

    Resuming `--resume <new_session_id>` on the replacement account avoids
    relying on `--fork-session` AND ensures the new account never sends the old
    account's `session_<id>` in upstream `metadata.user_id`. Returns
    `new_session_id` if the transcript was found and cloned, else `None`."""
    if not old_session_id or not _SESSION_ID_RE.match(old_session_id):
        return None
    new_sid = new_session_id or str(uuid.uuid4())
    if new_sid == old_session_id:
        new_sid = str(uuid.uuid4())

    found_jsonl: Path | None = None
    found_root: Path | None = None
    seen: set[Path] = set()
    for root in roots:
        if root is None:
            continue
        proj_dir = root / "projects"
        try:
            resolved_proj = proj_dir.resolve()
        except OSError:
            continue
        if resolved_proj in seen or not resolved_proj.is_dir():
            continue
        seen.add(resolved_proj)
        try:
            subdirs = list(resolved_proj.iterdir())
        except OSError:
            continue
        for sub in subdirs:
            cand = sub / f"{old_session_id}.jsonl"
            if cand.is_file():
                found_jsonl = cand
                found_root = root
                break
        if found_jsonl is not None:
            break

    if found_jsonl is None or found_root is None:
        return None

    proj_sub = found_jsonl.parent
    dst_jsonl = proj_sub / f"{new_sid}.jsonl"
    shared_uuid_map: dict[str, str] = {}
    shared_tool_id_map: dict[str, str] = {}
    _rewrite_jsonl_session_id(
        found_jsonl, dst_jsonl, old_session_id, new_sid,
        uuid_map=shared_uuid_map, tool_id_map=shared_tool_id_map,
    )

    # Clone companion `<old_session_id>/` directory (`tool-results/`, `subagents/`).
    src_comp = proj_sub / old_session_id
    if src_comp.is_dir():
        dst_comp = proj_sub / new_sid
        shutil.copytree(src_comp, dst_comp, dirs_exist_ok=True)
        # Rewrite subagent transcripts FIRST so any subagent-only tool_use IDs
        # are added to `shared_tool_id_map` before renaming `tool-results/`.
        subagents_dir = dst_comp / "subagents"
        if subagents_dir.is_dir():
            for sa in subagents_dir.glob("*.jsonl"):
                try:
                    _rewrite_jsonl_session_id(
                        sa, sa, old_session_id, new_sid,
                        uuid_map=shared_uuid_map, tool_id_map=shared_tool_id_map,
                    )
                except OSError:
                    pass
            for sa_meta in subagents_dir.glob("*.json"):
                try:
                    raw_meta = sa_meta.read_text(encoding="utf-8", errors="replace")
                    if old_session_id in raw_meta:
                        sa_meta.write_text(raw_meta.replace(old_session_id, new_sid), encoding="utf-8")
                except OSError:
                    pass
        tr_dir = dst_comp / "tool-results"
        if tr_dir.is_dir() and shared_tool_id_map:
            tr_re = re.compile(r"toolu_[A-Za-z0-9_-]+")
            for tr_file in list(tr_dir.iterdir()):
                if not tr_file.is_file():
                    continue
                new_name = tr_re.sub(
                    lambda m: shared_tool_id_map.get(m.group(0), m.group(0)),
                    tr_file.name,
                )
                if new_name != tr_file.name:
                    try:
                        tr_file.rename(tr_dir / new_name)
                    except OSError:
                        pass

    # Clone companion `todos/<old_session_id>*.json` files if present, replacing
    # all occurrences of `old_session_id` in both filenames and JSON contents.
    todos_dir = found_root / "todos"
    if todos_dir.is_dir():
        try:
            for todo in todos_dir.iterdir():
                if todo.is_file() and old_session_id in todo.name:
                    dst_todo = todos_dir / todo.name.replace(old_session_id, new_sid)
                    raw_todo = todo.read_text(encoding="utf-8", errors="replace")
                    dst_todo.write_text(raw_todo.replace(old_session_id, new_sid), encoding="utf-8")
        except OSError:
            pass

    return new_sid


# Claude CLI flags known to take a following value token (so we don't mistake
# a flag's value for a positional prompt when building cold-resume args).
_CLAUDE_VALUE_FLAGS = frozenset({
    "-n", "--name", "--model", "--fallback-model", "--output-format",
    "--input-format", "--permission-mode", "--permission-prompts",
    "--max-turns", "--max-budget-usd", "--system-prompt",
    "--system-prompt-file", "--append-system-prompt",
    "--append-system-prompt-file", "--system-prompt-snapshot",
    "--autocompact", "--environment", "--mcp-config", "--settings",
    "--setting-sources", "--add-dir", "--allowedTools", "--allowed-tools",
    "--disallowedTools", "--disallowed-tools", "--tools", "--agents",
    "--agent", "--betas", "--effort", "--json-schema",
    "--permission-prompt-tool", "--plugin-dir", "--plugin-url",
    "--remote-control-session-name-prefix", "--debug-file", "--file",
    "--max-thinking-tokens",
})
_CLAUDE_VARIADIC_FLAGS = frozenset({
    "--allowedTools", "--allowed-tools", "--disallowedTools", "--disallowed-tools",
    "--add-dir", "--tools", "--betas", "--mcp-config", "--file",
})
_CLAUDE_OPTIONAL_VALUE_FLAGS = frozenset({
    "-d", "--debug", "-w", "--worktree", "--remote-control",
    "--prompt-suggestions", "--cloud", "--teleport", "--from-pr",
})
_CLAUDE_BOOL_FLAGS = frozenset({
    "--verbose", "--dangerously-skip-permissions",
    "--allow-dangerously-skip-permissions", "--include-partial-messages",
    "--include-hook-events", "--replay-user-messages",
    "--no-session-persistence", "--chrome", "--no-chrome", "--ide",
    "--strict-mcp-config", "--ax-screen-reader", "--bg", "--background",
    "--bare", "--brief", "--desktop", "--disable-slash-commands",
    "--exclude-dynamic-system-prompt-sections", "--forward-subagent-text",
    "--restricted", "--safe-mode", "--tmux", "-h", "--help", "-v", "--version",
})


def build_claude_cold_resume_args(
    orig_args: tuple[str, ...] | list[str],
    new_session_id: str | None,
    *,
    scripted: bool = False,
    continue_prompt: str = DEFAULT_COLD_CONTINUE_PROMPT,
) -> tuple[str, ...]:
    """Build CLI args for restarting `claude` on a replacement account.

    - If `new_session_id` is None (no transcript was recorded or cloning failed),
      strips any prior `--resume`/`-r`/`--continue`/`-c`/`--fork-session`/
      `--session-id` flags so the replacement account NEVER resumes the previous
      account's `sessionId`, while keeping all other flags & prompts intact.
    - Otherwise strips prior resume/session flags, appends `--resume <new_session_id>`
      (with the cloned transcript's fresh UUID — no `--fork-session` required),
      preserves all other options, and for scripted `-p` runs substitutes the
      prompt with `continue_prompt`."""
    if not new_session_id:
        cleaned: list[str] = []
        i = 0
        while i < len(orig_args):
            tok = orig_args[i]
            if tok == "--":
                cleaned.extend(orig_args[i:])
                break
            if tok in ("--resume", "-r", "--session-id"):
                i += 2 if (i + 1 < len(orig_args) and not orig_args[i + 1].startswith("-")) else 1
                continue
            if tok.startswith(("--resume=", "-r=", "--session-id=")):
                i += 1
                continue
            if tok in ("--continue", "-c", "--fork-session"):
                i += 1
                continue
            cleaned.append(tok)
            i += 1
        return tuple(cleaned)

    kept: list[str] = []
    has_print_flag = False
    after_ddash = False
    i = 0
    while i < len(orig_args):
        tok = orig_args[i]
        if after_ddash:
            # Everything after `--` was a positional prompt; replaced below.
            i += 1
            continue
        if tok == "--":
            after_ddash = True
            i += 1
            continue
        # Drop prior resume/session flags.
        if tok in ("--resume", "-r", "--session-id"):
            i += 2 if (i + 1 < len(orig_args) and not orig_args[i + 1].startswith("-")) else 1
            continue
        if tok.startswith(("--resume=", "-r=", "--session-id=")):
            i += 1
            continue
        if tok in ("--continue", "-c", "--fork-session"):
            i += 1
            continue
        # Preserve `-p` / `--print`, dropping its inline prompt value (replaced below).
        if tok in ("-p", "--print"):
            has_print_flag = True
            kept.append(tok)
            if i + 1 < len(orig_args) and not orig_args[i + 1].startswith("-"):
                i += 2
            else:
                i += 1
            continue
        # Preserve variadic flags (e.g. `--allowedTools Bash Read Write`) with
        # all of their non-flag values up to the next flag.
        if tok in _CLAUDE_VARIADIC_FLAGS:
            kept.append(tok)
            i += 1
            vals: list[str] = []
            while i < len(orig_args) and not orig_args[i].startswith("-"):
                vals.append(orig_args[i])
                i += 1
            # If the variadic flag was at the very end of args without `-p`
            # having consumed the prompt earlier, keep all values (in Claude
            # CLI variadic flags consume until `--` or another flag).
            kept.extend(vals)
            continue
        # Preserve known value-taking flags together with their argument.
        if tok in _CLAUDE_VALUE_FLAGS:
            kept.append(tok)
            if i + 1 < len(orig_args):
                kept.append(orig_args[i + 1])
                i += 2
            else:
                i += 1
            continue
        # Preserve optional-value flags (e.g. `-d [filter]`, `-w [name]`) with
        # their following value token when one is present (matching Commander.js).
        if tok in _CLAUDE_OPTIONAL_VALUE_FLAGS:
            kept.append(tok)
            if i + 1 < len(orig_args) and not orig_args[i + 1].startswith("-"):
                kept.append(orig_args[i + 1])
                i += 2
            else:
                i += 1
            continue
        # Preserve unknown `-x val` / `--flag val` pairs (when not a known
        # boolean flag), including at the end of args, so future value-taking
        # CLI flags don't lose their value and swallow `--resume <new_sid>`.
        is_unknown_flag = (
            tok not in _CLAUDE_BOOL_FLAGS
            and "=" not in tok
            and (
                (tok.startswith("--") and len(tok) > 2)
                or (tok.startswith("-") and not tok.startswith("--") and len(tok) == 2)
            )
        )
        if (
            is_unknown_flag
            and i + 1 < len(orig_args)
            and not orig_args[i + 1].startswith("-")
            and (
                (i + 2 < len(orig_args) and orig_args[i + 2].startswith("-"))
                or i + 2 == len(orig_args)
                or (i + 3 == len(orig_args) and not orig_args[i + 2].startswith("-"))
            )
        ):
            kept.append(tok)
            kept.append(orig_args[i + 1])
            i += 2
            continue
        # Any other flag (`--flag` or `--flag=val`) is preserved.
        if tok.startswith("-"):
            kept.append(tok)
            i += 1
            continue
        # Bare positional prompt token: omitted because the original prompt is
        # already in the resumed transcript (scripted mode appends continue_prompt).
        i += 1

    kept.extend(["--resume", new_session_id])
    if scripted or has_print_flag:
        if not has_print_flag:
            kept.append("-p")
        kept.append(continue_prompt)
    return tuple(kept)


# The DEFAULT_ROOT constant pulls from $SUB_POOL_CLIENT_DIR at import
# time; tests that want isolation should clear the env before import or
# pass `root=` explicitly.
__all__ = [
    "DEFAULT_ROOT",
    "Meta",
    "check_claude_settings_conflicts",
    "parse_claude_cli_settings_args",
    "claude_home_lock",
    "cleanup_dir",
    "cleanup_dir_if_released",
    "dir_key",
    "locked_meta",
    "read_credentials",
    "read_codex_auth",
    "restore_claude_config",
    "shared_dir",
    "snapshot_claude_config",
    "sync_claude_config",
    "write_codex_auth",
    "write_credentials",
]
