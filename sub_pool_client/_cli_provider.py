"""Per-provider knobs for the sp-claude / sp-codex / sp-grok / sp-muse /
sp-antigravity CLIs.

The lease loop in `_cli_core` is provider-agnostic — same lease /
refresh / release flow regardless of which upstream CLI gets spawned.
Everything that DOES differ between Claude and Codex is collapsed into
this `CliProvider` value: file names, env var names, default binary,
credential payload shape.

Add a third provider by appending an instance below — no other module
needs to change.
"""
from __future__ import annotations

import copy
import datetime
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

import click

from sub_pool_client import _cred_guard, _usage
from sub_pool_client._shared import (
    CLAUDE_ACCOUNT_KEYS,
    CLAUDE_BYPASS_ENV_VARS,
    _strip_claude_account_caches,
    check_claude_settings_conflicts,
    claude_home_lock,
    parse_claude_cli_settings_args,
    restore_claude_config,
    snapshot_claude_config,
    sync_claude_config,
)

log = logging.getLogger(__name__)


def _write_claude_credentials(path: Path, lease: dict, *, account_changed: bool = False) -> None:
    """Write `.credentials.json` in the shape the `claude` CLI reads.

    `refreshToken` is intentionally blanked — the pool owns the refresh
    chain; consumers poll `/credentials/lease/{id}/token` for rotations
    via `_token_refresh_loop`. `scope` arrives as a space-separated
    string (Anthropic OAuth convention) and gets split into the array
    shape claude expects.
    """
    scope_raw = (lease.get("scope") or "").strip()
    scopes = scope_raw.split() if scope_raw else []
    payload = {
        "claudeAiOauth": {
            "accessToken": lease["access_token"],
            "refreshToken": "",
            "expiresAt": int(float(lease["token_expires_at"]) * 1000),
            "scopes": scopes,
            "subscriptionType": (lease.get("subscription_type") or "claude_max"),
        },
    }
    # Write `.claude.json` before `.credentials.json` so a config write failure
    # leaves the previous account's credentials untouched on disk; if the
    # credential write itself fails after `.claude.json` was modified, roll
    # `.claude.json` back to its prior state.
    claude_snap = snapshot_claude_config(path.parent)
    claude_changed = sync_claude_config(path.parent, lease, account_changed=account_changed)
    try:
        _atomic_write_json(path, payload)
    except BaseException:
        if claude_changed:
            restore_claude_config(path.parent, claude_snap)
        raise


def _write_grok_auth(path: Path, lease: dict) -> None:
    """Write the leased `auth.json` for the `grok` CLI.

    Same deal as codex — the pool already stripped `refresh_token`, so this
    just persists the sanitized bundle to `$GROK_HOME/auth.json`. Note the
    payload keys are grok-build's own: the access token is `key`, and expiry
    is `expires_at` as an RFC3339 string. Neither is rewritten here; the pool
    is the only thing that mints them.
    """
    creds = lease.get("credentials") or {}
    auth = creds.get("auth_json")
    if not isinstance(auth, dict):
        raise RuntimeError(
            "lease response did not include a Grok auth_json bundle"
        )
    _atomic_write_json(path, auth)


def _write_codex_auth(path: Path, lease: dict) -> None:
    """Write the leased `auth.json` exactly as the pool returned it.

    The pool already strips `refresh_token` server-side — we just persist
    the sanitized bundle so the local `codex` CLI can read it from
    `$CODEX_HOME/auth.json`.
    """
    creds = lease.get("credentials") or {}
    auth = creds.get("auth_json")
    if not isinstance(auth, dict):
        raise RuntimeError(
            "lease response did not include a Codex auth_json bundle"
        )
    _atomic_write_json(path, auth)


def _write_nothing(path: Path, lease: dict) -> None:
    """muse reads its credential from the environment, not a file — see
    `_muse_env`. Writing the api_key to disk anyway would only add a copy to
    clean up."""
    del path, lease


def _muse_auth(lease: dict) -> dict:
    creds = lease.get("credentials") or {}
    auth = creds.get("auth_json") if isinstance(creds, dict) else None
    return auth if isinstance(auth, dict) else {}


def _muse_key(lease: dict) -> str:
    key = _muse_auth(lease).get("api_key")
    if not isinstance(key, str) or not key:
        raise RuntimeError("lease response did not include a Muse api_key")
    return key


def _muse_env(lease: dict) -> dict[str, str]:
    """`META_API_KEY` for the spawned `muse` — the no-proxy fallback.

    The pool hands out the api_key (never Meta's access_token — that stays
    server-side), and muse documents `META_API_KEY` as winning over any
    logged-in session, so a local `muse login` can't shadow the lease.
    """
    return {"META_API_KEY": _muse_key(lease)}


_MUSE_DEFAULT_BASE = "https://api.meta.ai/v1"


def _muse_origin(lease: dict) -> str:
    from sub_pool_client._api_proxy import origin_of_base_url
    return origin_of_base_url(
        _muse_auth(lease).get("base_url") or lease.get("base_url"),
        _MUSE_DEFAULT_BASE)


def _muse_user_base_url(args: tuple[str, ...]) -> bool:
    """Did the user point muse somewhere themselves? Then we don't proxy —
    theirs wins, and the session falls back to no mid-session swap."""
    return any(a == "--base-url" or a.startswith("--base-url=") for a in args)


def _muse_quota_body(status: int, body: bytes) -> bool:
    """Is this upstream 429 a spent SUBSCRIPTION (swap-worthy) rather than a
    short rate limit (muse's own backoff is right for that)?"""
    return status == 429 and b"quota exhausted" in body.lower()


def _muse_quota_exhausted(line: str) -> bool:
    """Does this stderr line say muse's subscription quota ran out?

    Verified shape (`muse exec`, 1.4.13):
        API error 429 [request_id=…]: Subscription quota exhausted. Your usage
        window resets at 2026-11-02T00:00:00Z. (rate_limit_error)
    Matched on the two transport-level fragments, never on prose alone — the
    pool parses the reset time out of the same line.
    """
    low = line.lower()
    return "api error 429" in low and (
        "rate_limit_error" in low or "quota exhausted" in low)


# What claude prints when Anthropic has stopped the account until its owner
# completes a verification check ("Your account can't receive replies from
# Claude right now. ... Anthropic Verification Portal: https://portal...").
# Mirrors sub_pool.accounts.is_verification_block.
ACCOUNT_VERIFICATION_CODE = "AccountVerificationRequired"
# The account's organization turned off Claude subscription access for Claude
# Code ("Your organization has disabled Claude subscription access for Claude
# Code"): every request 403s until an org admin turns it back on.
ORG_OAUTH_DISABLED_CODE = "OrgOAuthDisabled"
_CLAUDE_ORG_DISABLED_MARKERS = (
    "has disabled claude subscription access",
    "oauth authentication is currently not allowed for this organization",
    "oauth_not_allowed_for_organization",
)


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
_PREFIX_NOISE = " \t✗✘●⎿⚠•*->:"


def _check_claude_cli_config(home: Path, args: tuple[str, ...]) -> str | None:
    explicit, sources = parse_claude_cli_settings_args(args)
    return check_claude_settings_conflicts(
        home, setting_sources=sources, explicit_settings=explicit,
    )


def _claude_account_blocked(line: str) -> str | None:
    """The error code to report when this line says upstream has blocked the
    account until someone acts; None otherwise."""
    text = _ANSI_RE.sub("", line).strip()
    structured = text.startswith("{")
    if structured:
        try:
            event = json.loads(text)
        except ValueError:
            return None
        if not isinstance(event, dict):
            return None
        if event.get("type") in ("user", "assistant"):
            return None
        if event.get("type") == "result" and event.get("is_error") is True:
            text = event.get("result")
        elif event.get("type") == "error" or event.get("error_status", event.get("status")) == 403:
            detail = event.get("error")
            text = detail.get("message") if isinstance(detail, dict) else event.get("message") or detail
        else:
            return None
        if not isinstance(text, str):
            return None
    low = _ANSI_RE.sub("", text).strip().lower().replace("’", "'")
    cleaned = low.lstrip(_PREFIX_NOISE)
    if ((structured or cleaned.startswith(("api error", "error:", "your account")))
            and "can't receive replies from claude" in low
            and ("portal.anthropic.com/verify" in low or "anthropic verification portal" in low)):
        return ACCOUNT_VERIFICATION_CODE
    if any(m in low for m in _CLAUDE_ORG_DISABLED_MARKERS):
        return ORG_OAUTH_DISABLED_CODE
    return None


_CLAUDE_QUOTA_PREFIXES = (
    "you've hit your limit",
    "you have reached your",
    "usage limit reached",
    "claude usage limit reached",
    "5-hour limit",
    "five-hour limit",
    "weekly limit",
)
_CLAUDE_QUOTA_MARKERS = (
    "429",
    "rate_limit_error",
    "rate limit",
    "usage limit",
    "hit your limit",
    "too many requests",
    "quota",
)


_STATUS_529_RE = re.compile(r"\b529\b")


def _claude_quota_exhausted(line: str) -> bool:
    """True when a Claude CLI output line signals upstream 429 / quota exhaustion.

    Skips JSON `user`/`assistant` events and plain prose so model code or
    discussion mentioning rate limits never triggers a false positive.
    """
    text = _ANSI_RE.sub("", line).strip()
    if not text:
        return False
    if text.startswith("{"):
        try:
            event = json.loads(text)
        except ValueError:
            return False
        if not isinstance(event, dict):
            return False
        etype = event.get("type")
        if etype in ("user", "assistant", "api_retry", "system", "progress"):
            return False
        if etype == "result" and event.get("is_error") is True:
            payload = event.get("result")
            if isinstance(payload, str):
                low = _ANSI_RE.sub("", payload).lower().replace("’", "'")
                if "overloaded" in low or _STATUS_529_RE.search(low):
                    return False
                return any(m in low for m in _CLAUDE_QUOTA_MARKERS)
            return False
        if etype == "error" or event.get("error_status", event.get("status")) == 429:
            status = event.get("error_status", event.get("status"))
            if status == 529:
                return False
            if status == 429:
                return True
            detail = event.get("error")
            parts = []
            if isinstance(detail, dict):
                parts.extend(str(detail.get(k) or "") for k in ("type", "message"))
            elif isinstance(detail, str):
                parts.append(detail)
            if isinstance(event.get("message"), str):
                parts.append(event["message"])
            low = _ANSI_RE.sub("", " ".join(parts)).lower().replace("’", "'")
            if "overloaded" in low or _STATUS_529_RE.search(low):
                return False
            return any(m in low for m in _CLAUDE_QUOTA_MARKERS)
        return False

    low = text.lower().replace("’", "'")
    cleaned = low.lstrip(_PREFIX_NOISE)
    if "overloaded" in low or _STATUS_529_RE.search(low):
        return False
    if cleaned.startswith(_CLAUDE_QUOTA_PREFIXES):
        return True
    if cleaned.startswith("api error") and any(
        m in low for m in ("429", "rate_limit_error", "rate limit", "usage limit", "hit your limit")
    ):
        return True
    return False


def _seed_claude_home(home: Path) -> None:
    """Pre-write a minimal `.claude.json` so Claude Code's first-run
    onboarding wizard does not appear inside the leased REPL.

    Claude Code gates its onboarding wizard on the presence of
    `hasCompletedOnboarding` in `$CLAUDE_CONFIG_DIR/.claude.json` —
    not on whether `.credentials.json` already holds a valid OAuth
    token. Worse, the wizard's "Sign in with Claude account" path
    starts a *new* browser OAuth flow rather than reusing the leased
    `.credentials.json`, so falling into the wizard wipes out the
    pool's credential entirely.

    Idempotent: only writes when no `.claude.json` exists yet. If a
    future Claude Code release changes the wizard contract, deleting
    `~/.sub-pool/claude-home/.claude.json` and re-running sp-claude
    is enough to inspect the new schema by hand.
    """
    claude_json = home / ".claude.json"
    if claude_json.exists():
        return
    with claude_home_lock(home):
        if claude_json.exists():
            return
        _atomic_write_json(claude_json, {
            "hasCompletedOnboarding": True,
        })


# Container dicts in `.claude.json` whose children are independent entries
# (so deleting the whole container in one session still preserves entries added
# or edited concurrently by another session without resurrecting untouched ones).
_CLAUDE_JSON_CONTAINER_KEYS = frozenset({"projects", "mcpServers"})
# Sentinel stored in `_CLAUDE_SESSION_BASES` when an existing `home/.claude.json`
# could not be read at session start: on exit we must NOT guess a `{}` baseline
# and overwrite shared user preferences with defaults written by `claude`.
_BASE_UNAVAILABLE = object()
# Baseline snapshot of `session_dir/.claude.json` captured when each session
# starts, keyed by resolved `session_dir`. Used on exit to compute a 3-way
# merge so only changes actually made by this session (including deletions) are
# persisted, and untouched fields never overwrite a sibling session's edits.
_CLAUDE_SESSION_BASES: dict[Path, Any] = {}


def _prune_stale_session_bases() -> None:
    if len(_CLAUDE_SESSION_BASES) <= 64:
        return
    for p in [k for k in _CLAUDE_SESSION_BASES if not k.exists()]:
        _CLAUDE_SESSION_BASES.pop(p, None)


def _merge_json_changes(
    base: dict[str, Any],
    current: dict[str, Any],
    updated: dict[str, Any],
    *,
    _top_level: bool = True,
) -> dict[str, Any]:
    """Three-way merge of changes in `updated` relative to `base` onto `current`.

    - Keys unchanged between `base` and `updated` keep whatever `current` holds.
    - Keys added in `updated` are added (or recursively merged if both `current`
      and `updated` hold dicts).
    - Keys modified in `updated` are applied (recursively for dicts; for
      top-level container maps deleted in `current`, only entries actually
      modified/added in `updated` are kept so untouched entries stay deleted).
    - Keys deleted in `updated` are removed from `current` (for top-level
      container maps like `mcpServers`/`projects`, concurrently-added sibling
      entries in `current` are preserved).
    """
    result = dict(current)
    for key in set(base) | set(updated):
        in_base = key in base
        in_updated = key in updated
        if in_base and in_updated:
            b_val, u_val = base[key], updated[key]
            if u_val == b_val:
                continue
            c_val = result.get(key)
            if (isinstance(b_val, dict)
                    and isinstance(c_val, dict)
                    and isinstance(u_val, dict)):
                result[key] = _merge_json_changes(b_val, c_val, u_val, _top_level=False)
            elif (_top_level and key in _CLAUDE_JSON_CONTAINER_KEYS
                    and key not in result
                    and isinstance(b_val, dict) and isinstance(u_val, dict)):
                merged_sub = _merge_json_changes(b_val, {}, u_val, _top_level=False)
                if merged_sub:
                    result[key] = merged_sub
            else:
                result[key] = copy.deepcopy(u_val)
        elif not in_base and in_updated:
            u_val = updated[key]
            c_val = result.get(key)
            if isinstance(c_val, dict) and isinstance(u_val, dict):
                result[key] = _merge_json_changes({}, c_val, u_val, _top_level=False)
            else:
                result[key] = copy.deepcopy(u_val)
        else:
            b_val = base[key]
            c_val = result.get(key)
            if (_top_level and key in _CLAUDE_JSON_CONTAINER_KEYS
                    and isinstance(b_val, dict) and isinstance(c_val, dict)):
                pruned = _merge_json_changes(b_val, c_val, {}, _top_level=False)
                if pruned:
                    result[key] = pruned
                else:
                    result.pop(key, None)
            else:
                result.pop(key, None)
    return result


def _init_claude_session(home: Path, session_dir: Path) -> None:
    """Materialize a per-session `.claude.json` copied from `home`, stripped of
    account-scoped fields (`userID`, `machineID`, `oauthAccount`).

    `.claude.json` is intentionally NOT symlinked from `home` so concurrent
    sessions on different leased accounts never overwrite each other's `userID`
    and `machineID`. User preferences, onboarding flags and Harbor's
    `mcpServers` are inherited from `home/.claude.json`, and
    `_write_claude_credentials` then stamps the leased account's fixed ID pair
    into the session copy.
    """
    src = home / ".claude.json"
    data: dict[str, Any] = {}
    base_captured = True
    with claude_home_lock(home):
        if src.exists():
            try:
                loaded = json.loads(src.read_text())
                if isinstance(loaded, dict):
                    data = loaded
                else:
                    log.warning("%s is not a JSON object while initializing session", src)
                    base_captured = False
            except (OSError, ValueError) as e:
                log.warning("failed to read %s while initializing session: %s", src, e)
                base_captured = False
    for key in CLAUDE_ACCOUNT_KEYS:
        data.pop(key, None)
    _strip_claude_account_caches(data)
    _prune_stale_session_bases()
    _CLAUDE_SESSION_BASES[session_dir.resolve()] = (
        copy.deepcopy(data) if base_captured else _BASE_UNAVAILABLE
    )
    _atomic_write_json(session_dir / ".claude.json", data)


def _commit_claude_session(session_dir: Path, home: Path) -> Path | None:
    """Persist only the non-identity `.claude.json` changes this session made
    (including deletions) back to `home/.claude.json`, while keeping
    per-account fields (`userID`, `machineID`, `oauthAccount`) strictly out of
    the shared file.

    Returns `session_dir/.claude.json` when this session had unsaved changes
    that could not be written to `home/.claude.json` (so the caller preserves
    the session copy for recovery and warns the user), or `None` otherwise.
    """
    base = _CLAUDE_SESSION_BASES.pop(session_dir.resolve(), None)
    src = session_dir / ".claude.json"
    if not src.exists() or src.is_symlink():
        return None
    try:
        session_data = json.loads(src.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(session_data, dict):
        return None
    for key in CLAUDE_ACCOUNT_KEYS:
        session_data.pop(key, None)
    _strip_claude_account_caches(session_data)

    if base is _BASE_UNAVAILABLE:
        log.warning(
            "skipping %s commit: initial shared config could not be read at session start",
            home / ".claude.json",
        )
        return None

    has_changes = base is None or session_data != base
    dst = home / ".claude.json"
    try:
        with claude_home_lock(home):
            home_data: dict[str, Any] = {}
            had_identity = False
            if dst.exists():
                try:
                    loaded = json.loads(dst.read_text())
                except (OSError, ValueError) as e:
                    log.warning(
                        "failed to read %s during session commit (%s); "
                        "leaving shared config untouched",
                        dst, e,
                    )
                    if has_changes:
                        click.echo(
                            f"[sp-claude] warning: failed to read {dst} ({e}); "
                            "leaving shared config untouched",
                            err=True,
                        )
                        return src
                    return None
                if not isinstance(loaded, dict):
                    log.warning(
                        "%s is not a JSON object during session commit; "
                        "leaving shared config untouched",
                        dst,
                    )
                    if has_changes:
                        click.echo(
                            f"[sp-claude] warning: {dst} is not a JSON object; "
                            "leaving shared config untouched",
                            err=True,
                        )
                        return src
                    return None
                home_data = loaded
            for key in CLAUDE_ACCOUNT_KEYS:
                if key in home_data:
                    had_identity = True
                    home_data.pop(key, None)

            merged = _merge_json_changes(
                base if isinstance(base, dict) else {},
                home_data,
                session_data,
            )

            if had_identity or merged != home_data or not dst.exists():
                _atomic_write_json(dst, merged)
            return None
    except OSError as e:
        log.warning("failed to save %s during session commit: %s", dst, e)
        if has_changes:
            click.echo(
                f"[sp-claude] warning: failed to save .claude.json changes to {dst}: {e}",
                err=True,
            )
            return src
        return None


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Create at 0o600 from the start (no readable window) and atomic-rename."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(payload, indent=2))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, path)


@dataclass(frozen=True)
class ApiProxySpec:
    """How to put a `_api_proxy.KeySwappingProxy` in front of a CLI whose
    credential is fixed in its environment, so it can still swap accounts."""

    # proxy origin (`http://127.0.0.1:N`) -> args prepended to the CLI's own
    args_for: Callable[[str], tuple[str, ...]]
    # the user's args already redirect the CLI → don't proxy
    opted_out: Callable[[tuple[str, ...]], bool]
    # per-session local secret -> env for the child
    env_for: Callable[[str], dict[str, str]]
    # lease -> the real key / upstream origin the proxy forwards with
    key_of: Callable[[dict], str]
    origin_of: Callable[[dict], str]
    # (status, body) -> is this a spent-quota answer worth a swap
    quota_exhausted: Callable[[int, bytes], bool]


def _antigravity_needs_proxy(path: Path, lease: dict) -> None:
    """agy only ever gets a placeholder (see `_write_agy_placeholder`); the
    session swaps this writer for one bound to its proxy's placeholder."""
    del path, lease
    raise RuntimeError("sp-antigravity writes its token file through the proxy")


# Where agy keeps conversation state, per conversation id (seen on agy
# 1.5.21). Each must already exist in the persistent home so the session
# gets a symlink to it: one agy creates itself lands in the throwaway
# session dir instead, and a crash before the exit commit loses it.
_AGY_STATE_DIRS = ("conversations", "brain", "annotations", "implicit")
# Files agy only ever appends to (same inode, earlier bytes untouched), so a
# symlink survives and concurrent sessions share one log, as agy does
# natively. Without one in home at session start, each session keeps its own
# copy and the exit commit can keep only one of them. (Files agy saves by
# atomic rename — settings.json, jetbox_summaries_proto.pb — gain nothing
# from this; `commit_session_to_home` handles those.)
_AGY_APPEND_FILES = ("history.jsonl",)


def _seed_antigravity_home(home: Path) -> None:
    for name in _AGY_STATE_DIRS:
        try:
            (home / name).mkdir(exist_ok=True)
        except OSError:
            pass  # e.g. a file by that name: agy will complain, not us
    for name in _AGY_APPEND_FILES:
        # Create only: touching an existing log would bump its mtime, which
        # `commit_session_to_home` compares against.
        try:
            os.close(os.open(str(home / name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        except OSError:
            pass


# How far ahead the placeholder claims to expire. agy refreshes ~5 min before
# expiry and, with no refresh_token, would then drop the session — so it must
# never get close. Verified on agy 1.5.21 (Linux and macOS) with +30 days.
_AGY_PLACEHOLDER_LIFE = datetime.timedelta(days=30)


def _write_agy_placeholder(path: Path, lease: dict, placeholder: str) -> None:
    """agy's file-storage token (`antigravity-oauth-token`), holding the
    session's placeholder instead of a real token. The proxy puts the real
    one on the wire; this file never sees it."""
    auth = (lease.get("credentials") or {}).get("auth_json") or {}
    expiry = datetime.datetime.now(datetime.timezone.utc) + _AGY_PLACEHOLDER_LIFE
    _atomic_write_json(path, {
        "token": {
            "access_token": placeholder,
            "token_type": "Bearer",
            "refresh_token": "",
            "expiry": expiry.strftime("%Y-%m-%dT%H:%M:%S.000000000Z"),
            "expires_in": int(_AGY_PLACEHOLDER_LIFE.total_seconds()),
        },
        "auth_method": "consumer",
        "id_token_email": auth.get("email") or "",
    })


def _agy_env(proxy_url: str, ca_path: str) -> dict[str, str]:
    return {
        "HTTPS_PROXY": proxy_url,
        "https_proxy": proxy_url,
        "AGY_CA_CERT": ca_path,
        # File storage even where agy would use the OS keyring (macOS
        # Keychain, a desktop Linux secret service): the placeholder file is
        # the only credential it may see, and the user's own agy login in
        # the keyring stays untouched.
        "AGY_CLI_FORCE_FILE_TOKEN_STORAGE": "1",
    }


def _resolve_agy(configured: str) -> str:
    """The agy to run: the configured one, else on PATH, else where Google's
    installer puts it. When there's none, offer to install it (interactive
    terminals only); otherwise say how."""
    from sub_pool_client import _agy_install
    found = _agy_install.find(configured)
    if found:
        return found
    if configured not in ("", "agy"):
        raise RuntimeError(f"agy not found at {configured!r} (from --agy-bin / cli.toml)")
    hint = "run `sp-antigravity --install-agy`"
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        raise RuntimeError(f"agy (Antigravity CLI) is not installed — {hint}")
    import click
    if not click.confirm(
            "agy (Antigravity CLI) is not installed. Download Google's release "
            f"to {_agy_install.DEFAULT_DIR / 'agy'} now?", default=True, err=True):
        raise RuntimeError(f"agy is needed — {hint}, or install it yourself")
    try:
        return str(_agy_install.install(echo=lambda m: click.echo(m, err=True)))
    except _agy_install.AgyInstallError as e:
        raise RuntimeError(str(e)) from None


def _print_flag(args: tuple[str, ...]) -> bool:
    """`-p` / `--print` before any `--`: the one-shot mode of claude, grok
    and agy."""
    for a in args:
        if a == "--":
            return False
        if a in ("-p", "--print") or a.startswith("--print="):
            return True
    return False


def _exec_subcommand(args: tuple[str, ...]) -> bool:
    """A non-TUI subcommand (`exec`, `e`, `review`) of codex / muse."""
    for a in args:
        if a == "--":
            return False
        if a in ("exec", "e", "review"):
            return True
    return False


@dataclass(frozen=True)
class MitmSpec:
    """Run the CLI behind `_mitm_proxy.MitmProxy`: it gets a placeholder
    token and an HTTPS proxy that puts the leased token on the wire."""

    # (token file, lease, placeholder) -> write the file the CLI reads
    write_placeholder: Callable[[Path, dict, str], None]
    # (proxy url, CA cert path) -> env for the child
    env_for: Callable[[str, str], dict[str, str]]


@dataclass(frozen=True)
class CliProvider:
    name: str
    # Default binary name resolved from PATH; overridable via CLI flag /
    # cli.toml.
    default_bin: str
    # Environment variable the spawned binary uses to locate its config
    # dir. The CLI sets this to the per-session temp dir. None: the binary
    # isn't redirected (its credential arrives via `credential_env`).
    config_dir_env: str | None
    # Name of the credentials file written into the per-session dir.
    cred_filename: str
    # File-name prefixes that are per-session and must NOT be symlinked
    # from the persistent home, nor copied back. Lets a stray
    # `auth.json.tmp` or `.credentials.json.bak` from a crashed run never
    # leak into the persistent home.
    cred_skip_prefixes: tuple[str, ...]
    # Subdir under `~/.sub-pool/` for this provider's persistent
    # CLAUDE_CONFIG_DIR / CODEX_HOME equivalent.
    home_subdir: str
    # Ambient env vars that would let the spawned binary skip the leased
    # credential file. Stripped from the child env before spawn.
    bypass_env_vars: tuple[str, ...]
    # Extra body fields included in POST /credentials/lease so the pool
    # routes us to a matching account. Empty for claude (the default).
    lease_body_extras: dict
    # Pluggable credential writer — kept on the provider so the engine
    # never has to switch on `name`.
    write_credentials: Callable[[Path, dict], None]
    # How long before expiry the pool re-mints this provider's token. The
    # default suits a CLI that keeps working on a nearly-expired token; raise
    # it for one that stops early. grok refuses to run once its token is
    # within GROK_AUTH_EARLY_INVALIDATION_SECS (300s) of expiry — and since
    # the leased copy has no refresh_token, it can't self-heal, it just
    # reports "not authenticated". Verified against grok 1.0.5.
    refresh_slack_s: float = 600.0
    # Optional first-run hook called on the persistent home dir before
    # symlinks get laid down. Used by Claude to seed a no-onboarding
    # `.claude.json`; Codex doesn't need it.
    init_home: Callable[[Path], None] | None = None
    # Optional per-session hook called by `setup_session_dir` after symlinking
    # shared entries from `home`. Used by Claude to copy `.claude.json` into
    # `session_dir` as a per-session file (so each account carries its own
    # `userID` and `machineID`).
    init_session: Callable[[Path, Path], None] | None = None
    # Optional exit hook called by `commit_session_to_home` to merge
    # non-identity per-session config back into `home`. May return a `Path`
    # inside `session_dir` to keep on disk when unsaved edits failed to write.
    commit_session: Callable[[Path, Path], Path | None] | None = None
    # Builds the per-session usage collector from the passthrough args (see
    # `_usage.SessionUsage`); its tally rides on the session's final release.
    # None: the provider reports no usage.
    usage: Callable[[tuple[str, ...]], "_usage.SessionUsage"] | None = None
    # Extra env for the child, derived from the lease at spawn. For a CLI
    # that takes its credential from the environment (muse) rather than a
    # file. Env is fixed for the child's lifetime, so such a provider can't
    # pick up a swapped or rotated credential mid-session — see `live_swap`.
    credential_env: Callable[[dict], dict[str, str]] | None = None
    # Can a mid-session swap actually reach the running child? True wherever
    # the credential is a file the CLI re-reads. False for an env-borne one:
    # swapping the lease underneath would move the pool's bookkeeping to a
    # new account while the child keeps spending the old one.
    live_swap: bool = True
    # stderr line -> "upstream says this account's quota is spent". When it
    # matches, the line is reported to the pool (once per lease) so the
    # account cools until the reset time the line names. None: not watched.
    # Only used when `api_proxy` isn't active (the proxy sees the 429 first).
    quota_exhausted: Callable[[str], bool] | None = None
    # Route the CLI's API traffic through a local key-swapping proxy. With
    # it active the session CAN swap (the proxy reads the current lease per
    # request), overriding `live_swap`.
    api_proxy: ApiProxySpec | None = None
    # (credential file, lease) -> secret-free description of the file, and
    # that description -> why the CLI couldn't use it (None = fine). Both set:
    # the session runs a `_cred_guard.CredentialGuard` that re-writes a file
    # gone wrong and logs what it found. None: not guarded.
    inspect_credentials: Callable[[Path, dict], dict] | None = None
    credential_problem: Callable[[dict], str | None] | None = None
    # line of child output -> the error code to report when it says "upstream
    # has blocked this account until someone acts" (claude: Anthropic's
    # verification check, or the org turning off subscription access), else
    # None. On a match the session reports it (once per lease) so the pool
    # takes the account out of rotation, then swaps off it. Only seen when
    # output is watched (see _auth_watch.should_watch).
    account_blocked: Callable[[str], str | None] | None = None
    # When set, `config_dir_env` is HOME and points at an overlay of the
    # user's real HOME: every entry is a symlink to the real one except along
    # this path, whose last directory is the provider's per-session config
    # dir (laid out from `home_subdir` like any other). For a CLI with no way
    # to move its config dir but HOME. What the child creates in the overlay
    # is moved back to the real HOME at exit.
    home_overlay: tuple[str, ...] = ()
    # Put the CLI behind a local MITM proxy (see MitmSpec). Makes the
    # session swappable like `api_proxy` does.
    mitm: MitmSpec | None = None
    # configured binary (name or path) -> the one to run; raises RuntimeError
    # with a message for the user when there's none. None: run it as given.
    resolve_bin: Callable[[str], str] | None = None
    # args -> whether they run the CLI's one-shot / scripted mode rather than
    # its TUI. Such a run is never leased as interactive (see is_interactive).
    scripted_args: Callable[[tuple[str, ...]], bool] = _print_flag
    # Exact names of local state entries to keep inside a single session.
    private_entries: tuple[str, ...] = ()
    # A confirmed account change may require clearing cached account metadata.
    write_new_account: Callable[[Path, dict], None] | None = None
    # Pre-lease local settings check (e.g. conflicting ANTHROPIC_BASE_URL in
    # settings.json or --settings); returns an error message to abort before leasing.
    check_local_config: Callable[[Path, tuple[str, ...]], str | None] | None = None


def is_interactive(provider: "CliProvider", args: tuple[str, ...]) -> bool:
    """A person at a terminal running the CLI's TUI: stdin and stdout are
    both terminals and the args don't ask for the one-shot mode. Such a
    lease sits outside the account's concurrent-lease cap on the pool, which
    is there for scripted bursts — so anything uncertain counts as scripted."""
    try:
        tty = sys.stdin.isatty() and sys.stdout.isatty()
    except Exception:  # noqa: BLE001 — a stream without isatty() is no terminal
        return False
    return bool(tty) and not provider.scripted_args(tuple(args))


CLAUDE = CliProvider(
    name="claude",
    default_bin="claude",
    config_dir_env="CLAUDE_CONFIG_DIR",
    cred_filename=".credentials.json",
    cred_skip_prefixes=(".credentials", ".claude.json"),
    # Keep per-session caches and Claude Code's transient daemon/job state
    # private so one session's daemon files never leak into `~/.sub-pool/claude-home/`.
    private_entries=(
        "statsig",
        "telemetry",
        "cache",
        "daemon",
        "jobs",
        "daemon.lock",
        "daemon.log",
        "daemon.status.json",
        "daemon.json",
        "backups",
        "debug",
        "stats-cache.json",
        "session-env",
        "paste-cache",
        "shell-snapshots",
    ),
    home_subdir="claude-home",
    bypass_env_vars=CLAUDE_BYPASS_ENV_VARS,
    lease_body_extras={},
    write_credentials=_write_claude_credentials,
    write_new_account=partial(_write_claude_credentials, account_changed=True),
    check_local_config=_check_claude_cli_config,
    init_home=_seed_claude_home,
    init_session=_init_claude_session,
    commit_session=_commit_claude_session,
    usage=_usage.ClaudeCliUsage,
    inspect_credentials=_cred_guard.inspect_claude_credentials,
    credential_problem=_cred_guard.claude_credential_problem,
    account_blocked=_claude_account_blocked,
    quota_exhausted=_claude_quota_exhausted,
)


CODEX = CliProvider(
    name="codex",
    default_bin="codex",
    config_dir_env="CODEX_HOME",
    cred_filename="auth.json",
    # Keep per-session auth and runtime logs isolated while preserving
    # `state_*` / `memories_*` / `thread_history_*` so `codex resume` and
    # cross-session memories continue working across sessions.
    cred_skip_prefixes=(
        "auth.json",
        "logs_",
    ),
    home_subdir="codex-home",
    bypass_env_vars=(
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "CHATGPT_BASE_URL",
        "CODEX_API_KEY",
    ),
    lease_body_extras={"provider": "codex"},
    write_credentials=_write_codex_auth,
    usage=_usage.CodexCliUsage,
    scripted_args=_exec_subcommand,
    # Newer codex builds store Unix domain sockets under $CODEX_HOME/app-server-daemon
    # and $CODEX_HOME/app-server-control (refusing to start if either is a symlink)
    # and unpack daemon release binaries under $CODEX_HOME/packages (refusing to
    # overwrite mismatched releases across CLI builds or concurrent sessions).
    # Also keep per-install identity (`installation_id`) and transient runtime
    # artifacts (`shell_snapshots`, `thread-writer-locks`, `tmp`) strictly
    # per-session so pooled Codex accounts never share a persistent device UUID.
    private_entries=(
        "app-server-daemon",
        "app-server-control",
        "packages",
        "installation_id",
        "shell_snapshots",
        "thread-writer-locks",
        "tmp",
    ),
)


GROK = CliProvider(
    name="grok",
    default_bin="grok",
    config_dir_env="GROK_HOME",
    cred_filename="auth.json",
    cred_skip_prefixes=("auth.json",),
    home_subdir="grok-home",
    # An ambient XAI_API_KEY makes grok skip the leased auth.json entirely and
    # bill the pay-per-token API instead of the subscription we leased.
    bypass_env_vars=("XAI_API_KEY",),
    lease_body_extras={"provider": "grok"},
    write_credentials=_write_grok_auth,
    # 30 min, six times grok's own 300s cut-off. Its tokens live 6h, so this
    # still means one rotation per session at most — cheap insurance against
    # a late or briefly-failing refresh dropping the CLI into a login prompt
    # it cannot complete.
    refresh_slack_s=1800.0,
)


MUSE = CliProvider(
    name="muse",
    default_bin="muse",
    # A per-session dir is still laid out (the engine is uniform), but muse
    # isn't pointed at it: its credential comes from META_API_KEY, and its
    # own config/history stay where the user's muse keeps them.
    config_dir_env=None,
    cred_filename="lease.json",
    cred_skip_prefixes=("lease.json",),
    home_subdir="muse-home",
    # Set by `_muse_env` from the lease; any ambient value is dropped first so
    # the user's own key can never be what the child bills.
    bypass_env_vars=("META_API_KEY",),
    lease_body_extras={"provider": "muse"},
    write_credentials=_write_nothing,
    # Fallback (user passed their own --base-url): the real key by env, no
    # swap, 429s scraped off stderr.
    credential_env=_muse_env,
    live_swap=False,
    quota_exhausted=_muse_quota_exhausted,
    # Normal path: `--base-url` at the loopback proxy (verified on muse
    # 1.4.13 for both the TUI and `exec`; plain http to loopback is
    # accepted), with a per-session secret as META_API_KEY. Telemetry still
    # goes straight to api.meta.ai carrying that secret — it's meaningless
    # off this machine, and the 401 it earns there is harmless.
    api_proxy=ApiProxySpec(
        args_for=lambda origin: ("--base-url", f"{origin}/v1"),
        opted_out=_muse_user_base_url,
        env_for=lambda secret: {"META_API_KEY": secret},
        key_of=_muse_key,
        origin_of=_muse_origin,
        quota_exhausted=_muse_quota_body,
    ),
    scripted_args=_exec_subcommand,
)


ANTIGRAVITY = CliProvider(
    name="antigravity",
    default_bin="agy",
    # agy has no config-dir option; its state lives in
    # ~/.gemini/antigravity-cli, so the session moves HOME instead (an
    # overlay of the real one — see `home_overlay`).
    config_dir_env="HOME",
    home_overlay=(".gemini", "antigravity-cli"),
    cred_filename="antigravity-oauth-token",
    cred_skip_prefixes=("antigravity-oauth-token",),
    home_subdir="antigravity-home",
    # Ways agy could pick a credential or a CA other than the session's.
    bypass_env_vars=("AGY_ADC_AUTH", "AGY_ACCOUNT", "AGY_CA_CERT"),
    lease_body_extras={"provider": "antigravity"},
    write_credentials=_antigravity_needs_proxy,
    init_home=_seed_antigravity_home,
    mitm=MitmSpec(write_placeholder=_write_agy_placeholder, env_for=_agy_env),
    resolve_bin=_resolve_agy,
)


_PROVIDERS = {p.name: p for p in (CLAUDE, CODEX, GROK, MUSE, ANTIGRAVITY)}


def get_provider(name: str) -> CliProvider:
    try:
        return _PROVIDERS[name]
    except KeyError:
        raise ValueError(
            f"unknown provider {name!r} (known: {', '.join(sorted(_PROVIDERS))})"
        ) from None
