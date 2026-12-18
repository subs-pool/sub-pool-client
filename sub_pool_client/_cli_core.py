"""Provider-agnostic engine behind `sp-claude` / `sp-codex`.

What lives here is the lease lifecycle: lease → write per-session
credentials → spawn the upstream CLI → background refresh + health
swap → release. The thin click entry-points in `cli_claude.py` and
`cli_codex.py` instantiate a `CliProvider` and hand it to
`run_session`; nothing in this module switches on provider name.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

import click
import httpx

from sub_pool_client._client_id import client_headers
from sub_pool_client import (
    _api_proxy, _auth_watch, _cred_guard, _egress_proxy, _mitm_proxy, _session_log, _sessions, _skill_sync, _usage,
)
from sub_pool_client._client_id import client_version
from sub_pool_client._cli_provider import ACCOUNT_VERIFICATION_CODE, CliProvider, is_interactive
from sub_pool_client._health_watcher import HealthWatcher, STOP_WATCHING
from sub_pool_client._shared import (
    NO_SWAP_ENV_VAR,
    POOL_ENV_VARS,
    VALID_SWAP_MODES,
    _SESSION_ID_RE,
    build_claude_cold_resume_args,
    check_claude_settings_conflicts,
    claude_project_dir_candidates,
    clone_claude_session_with_new_id,
    extract_cli_resume_session_id,
    extract_cli_session_id,
    extract_session_id_from_line,
    find_latest_claude_session_id,
    parse_claude_cli_settings_args,
    resolve_swap_mode,
    without_pool_env,
    LeaseRequestId,
    check_pool_url,
    env_flag,
    next_refresh_sleep,
    release_lease,
    token_is_stale,
)
from sub_pool_client._swap import NoSwapAvailable, apply_swap_lease, swap_credentials


log = logging.getLogger("sp")

# `sp` config + persistent home dirs, sibling to the user's `~/.claude/`
# (or `~/.codex/`). One root per host shared across providers; per-provider
# state lives in subdirs named by `CliProvider.home_subdir`.
SP_ROOT = Path.home() / ".sub-pool"
CONFIG_PATH = SP_ROOT / "cli.toml"
DEFAULT_KEY = "default"      # the name of [pool].api_key
_KEY_NAME_RE = __import__("re").compile(r"\A[A-Za-z0-9_-]{1,32}\Z")


class KeyChoiceError(Exception):
    def __init__(self, name: str, available: list[str]):
        self.name, self.available = name, available
        super().__init__(
            f"no key named {name!r} in {CONFIG_PATH} "
            f"(configured: {', '.join(available) or 'none'})")


# ============================================================ config


class Config:
    """Loaded `~/.sub-pool/cli.toml`.

    Shape:

        [pool]
        url = "https://pool.example.com"
        api_key = "cp-..."        # the key used when nothing else is chosen
        default_key = "home"      # optional: a name from [keys] instead

        [keys]                    # optional named keys — one per sub-pool, say
        home = "cp-..."
        travel = "cp-..."

        [claude]
        bin = "claude"            # optional, defaults to PATH lookup
        default_account = ""      # optional, "" = strategy-picked
        default_key = "dev"       # optional: overrides [pool].default_key for sp-claude

        [codex]
        bin = "codex"
        default_account = ""
        default_key = "default"   # optional: overrides [pool].default_key for sp-codex

    Per-provider sections are optional; absent values fall back to
    the provider's `default_bin` and an empty default account.

    Which key a run uses: `--key NAME`, else $SUB_POOL_KEY_NAME, else a raw
    $SUB_POOL_KEY, else `[<provider>].default_key`, else `[pool].default_key`,
    else `api_key`. The name "default" always means `[pool].api_key`.
    `key_name` records the choice.
    """

    def __init__(self, pool_url: str, api_key: str,
                 per_provider: dict[str, dict[str, str]] | None = None,
                 *, keys: dict[str, str] | None = None,
                 default_key: str | None = None, key_name: str = DEFAULT_KEY,
                 extra_sections: dict[str, Any] | None = None):
        self.pool_url = pool_url.rstrip("/")
        self.api_key = api_key          # the key this run uses
        self._per_provider = per_provider or {}
        self.keys = dict(keys or {})    # named keys from [keys]
        self.default_key = default_key  # [pool].default_key
        self.key_name = key_name        # which one api_key is
        self._base_key = api_key        # [pool].api_key, for write()
        self._extra_sections: dict[str, Any] = dict(extra_sections or {})

    def all_keys(self) -> dict[str, str]:
        """Every configured key by name, "default" being [pool].api_key."""
        out = {DEFAULT_KEY: self._base_key} if self._base_key else {}
        out.update(self.keys)
        return out

    def bin_for(self, provider: CliProvider) -> str:
        return (self._per_provider.get(provider.name, {}).get("bin")
                or provider.default_bin)

    def default_account_for(self, provider: CliProvider) -> str | None:
        return (self._per_provider.get(provider.name, {}).get("default_account")
                or None)

    def no_swap_for(self, provider: CliProvider) -> bool:
        raw = self._per_provider.get(provider.name, {}).get("no_swap")
        if raw is None:
            return False
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in ("1", "true", "yes", "on")

    def swap_mode_for(self, provider: CliProvider) -> str | None:
        raw = self._per_provider.get(provider.name, {}).get("swap_mode")
        if raw is None:
            return None
        val = str(raw).strip().lower()
        return val if val in VALID_SWAP_MODES else None

    def merged_provider_section(
        self, provider: CliProvider, *, bin_override: str | None = None,
        account_override: str | None = None,
    ) -> dict[str, str]:
        """Return what would be written under `[<provider.name>]`, given
        the existing config and any in-flight overrides from `--setup`."""
        existing = dict(self._per_provider.get(provider.name, {}))
        if bin_override is not None:
            existing["bin"] = bin_override
        if account_override is not None:
            existing["default_account"] = account_override
        return existing

    @classmethod
    def load(
        cls,
        key_name: str | None = None,
        *,
        provider: str | None = None,
        ignore_env_key: bool = False,
    ) -> "Config | None":
        """Resolve pool_url + api_key from env vars first, falling back
        to `~/.sub-pool/cli.toml`. Per-provider sections (bin paths /
        default accounts / per-provider default_key) come from the TOML only —
        env vars cover the pool credentials, which is what CI / Docker /
        ephemeral runs actually need.

        Returns None only when neither source supplies both pool_url
        AND api_key — that's the "go run --setup" signal in main().
        Raises KeyChoiceError for a key name that isn't configured.
        """
        env_url = (os.environ.get("SUB_POOL_URL") or "").strip()
        env_key = "" if ignore_env_key else (os.environ.get("SUB_POOL_KEY") or "").strip()

        data: dict = {}
        if CONFIG_PATH.exists():
            import tomllib
            data = tomllib.loads(CONFIG_PATH.read_text())

        per_provider: dict[str, dict[str, str]] = {}
        for name in _PROVIDER_SECTIONS:
            section = data.get(name)
            if isinstance(section, dict):
                per_provider[name] = {
                    k: str(v) for k, v in section.items()
                    if isinstance(v, (str, int, float))
                }

        pool = data.get("pool") or {}
        pool_url = env_url or (pool.get("url") or "")
        base_key = str(pool.get("api_key") or "")
        keys = {str(k): str(v) for k, v in (data.get("keys") or {}).items()
                if isinstance(v, str) and v.strip()}
        default_key = str(pool.get("default_key") or "") or None
        provider_default_key = (
            str((per_provider.get(provider) or {}).get("default_key") or "").strip() or None
            if provider else None
        )
        named = {DEFAULT_KEY: base_key, **keys} if base_key else dict(keys)

        env_key_name = "" if ignore_env_key else (os.environ.get("SUB_POOL_KEY_NAME") or "").strip()
        chosen = key_name or env_key_name or None
        if chosen is not None:
            if chosen not in named:
                raise KeyChoiceError(chosen, sorted(named))
            api_key, key_name = named[chosen], chosen
        elif env_key:
            api_key, key_name = env_key, "env"
        elif provider_default_key and provider_default_key in named:
            api_key, key_name = named[provider_default_key], provider_default_key
        elif default_key and default_key in named:
            api_key, key_name = named[default_key], default_key
        else:
            api_key, key_name = base_key, DEFAULT_KEY
        if not pool_url or not api_key:
            return None

        known = {"pool", "keys", *_PROVIDER_SECTIONS}
        extra_sections = {k: v for k, v in data.items() if k not in known}
        cfg = cls(pool_url=pool_url, api_key=api_key, per_provider=per_provider,
                  keys=keys, default_key=default_key, key_name=key_name,
                  extra_sections=extra_sections)
        cfg._base_key = base_key or (api_key if key_name == "env" else "")
        return cfg

    def write(self) -> None:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        body = (
            "[pool]\n"
            f"url = {_toml_str(self.pool_url)}\n"
            f"api_key = {_toml_str(self._base_key or self.api_key)}\n"
        )
        if self.default_key:
            body += f"default_key = {_toml_str(self.default_key)}\n"
        if self.keys:
            body += "\n[keys]\n"
            for name, key in self.keys.items():
                body += f"{_toml_key(name)} = {_toml_str(key)}\n"
        for name in _PROVIDER_SECTIONS:
            section = self._per_provider.get(name)
            if not section:
                continue
            body += f"\n[{name}]\n"
            for key in ("bin", "default_account"):
                if section.get(key) is not None:
                    body += f"{key} = {_toml_str(str(section[key]))}\n"
            if section.get("default_key"):
                body += f"default_key = {_toml_str(str(section['default_key']))}\n"
            if section.get("no_swap") is not None:
                ns = str(section["no_swap"]).strip().lower() in ("1", "true", "yes", "on")
                body += f"no_swap = {'true' if ns else 'false'}\n"
            if section.get("swap_mode") is not None:
                sm = str(section["swap_mode"]).strip().lower()
                if sm in VALID_SWAP_MODES:
                    body += f"swap_mode = {_toml_str(sm)}\n"
        # Preserve unrecognized top-level sections such as `[sessions]`
        # (sp-sessions exclude rules / include_automated) losslessly.
        for sec_name, sec_val in self._extra_sections.items():
            if isinstance(sec_val, dict):
                body += _render_toml_table([sec_name], sec_val)
        # Write atomically via a 0o600 sibling temp file + fsync + os.replace so
        # a crash or full disk never truncates and loses saved API keys.
        fd, tmp_name = tempfile.mkstemp(
            prefix=".tmp-", suffix=f".{CONFIG_PATH.name}", dir=str(CONFIG_PATH.parent),
        )
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(body)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, CONFIG_PATH)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise


# Every sp-* CLI's section. Listing only claude and codex here meant [grok]
# and [muse] were never read, and the next `--setup` rewrote the file without
# them.
_PROVIDER_SECTIONS = ("claude", "codex", "grok", "muse", "antigravity")
_TOML_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _toml_key(k: str) -> str:
    return k if _TOML_BARE_KEY_RE.match(k) else _toml_str(k)


def _toml_str(s: str) -> str:
    """Render `s` as a TOML literal string (no escape interpretation).
    Falls back to a basic string when `s` contains a literal `'` or control chars."""
    if "'" not in s and "\n" not in s and "\r" not in s:
        return f"'{s}'"
    escaped = (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return _toml_str(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(item) for item in v) + "]"
    if isinstance(v, dict):
        items = ", ".join(f"{_toml_key(str(k))} = {_toml_value(val)}" for k, val in v.items())
        return "{ " + items + " }"
    return _toml_str(str(v))


def _render_toml_table(path: list[str], table: dict[str, Any]) -> str:
    header = ".".join(_toml_key(p) for p in path)
    scalars = [(k, v) for k, v in table.items() if not isinstance(v, dict)]
    subtables = [(k, v) for k, v in table.items() if isinstance(v, dict)]
    out = ""
    if scalars or not subtables:
        out += f"\n[{header}]\n"
        for k, v in scalars:
            out += f"{_toml_key(str(k))} = {_toml_value(v)}\n"
    for k, sub in subtables:
        out += _render_toml_table([*path, str(k)], sub)
    return out


def run_setup(provider: CliProvider) -> int:
    click.echo(f"sub-pool CLI setup ({provider.name})\n")
    existing = Config.load(provider=provider.name, ignore_env_key=True)
    pool_default = existing.pool_url if existing else ""
    while True:
        pool_url = click.prompt(
            "Pool URL", default=pool_default or "https://",
            show_default=bool(pool_default),
        ).strip()
        if not (pool_url.startswith(("http://", "https://"))
                and len(pool_url) > 8):
            click.echo("  → must start with http:// or https://", err=True)
            continue
        try:
            check_pool_url(pool_url)
            break
        except ValueError as e:
            click.echo(f"  → {e}", err=True)
    api_key = click.prompt("API key (cp-...)", hide_input=True).strip()
    default_account = click.prompt(
        f"Default {provider.name} account (empty = strategy-based)",
        default=(existing.default_account_for(provider)
                 if existing else "") or "",
        show_default=False,
    ).strip()

    # Preserve other providers' sections (and existing provider flags like
    # default_key / swap_mode / no_swap) — setup is per-provider.
    per_provider = (
        {k: dict(v) for k, v in existing._per_provider.items()} if existing else {}
    )
    existing_sec = dict(per_provider.get(provider.name) or {})
    existing_sec["bin"] = (existing.bin_for(provider) if existing else provider.default_bin)
    existing_sec["default_account"] = default_account
    per_provider[provider.name] = existing_sec
    cfg = Config(pool_url=pool_url, api_key=api_key, per_provider=per_provider,
                 keys=existing.keys if existing else None,
                 default_key=existing.default_key if existing else None,
                 extra_sections=existing._extra_sections if existing else None)
    cfg.write()
    click.echo(f"\nWrote {CONFIG_PATH}")
    active_default = existing_sec.get("default_key") or (existing.default_key if existing else None)
    if active_default and active_default != DEFAULT_KEY:
        click.echo(
            f"Note: sp-{provider.name} currently defaults to key {active_default!r} "
            f"— run `sp-{provider.name} --set-default-key {DEFAULT_KEY}` to use this key by default."
        )
    return 0


def _load_or_report(
    provider: CliProvider, key_name: str | None, *, ignore_env_key: bool = False,
) -> "Config | None":
    try:
        cfg = Config.load(key_name, provider=provider.name, ignore_env_key=ignore_env_key)
    except KeyChoiceError as e:
        click.echo(f"[sp-{provider.name}] {e}", err=True)
        return None
    if cfg is None:
        click.echo(f"No pool config — run `sp-{provider.name} --setup` first.", err=True)
    return cfg


def run_status(provider: CliProvider, key_name: str | None = None) -> int:
    cfg = _load_or_report(provider, key_name)
    if cfg is None:
        return 1
    click.echo(f"pool_url      {cfg.pool_url}")
    click.echo(f"api_key       {cfg.api_key[:12]}…  (key: {cfg.key_name})")
    others = [n for n in cfg.all_keys() if n != cfg.key_name]
    if others:
        click.echo(f"other keys    {', '.join(others)}  (pick with --key NAME, or --set-default-key NAME)")
    click.echo(f"provider      {provider.name}")
    click.echo(f"binary        {cfg.bin_for(provider)}")
    click.echo(f"default_acct  {cfg.default_account_for(provider) or '(strategy)'}")
    click.echo(f"config_path   {CONFIG_PATH}")
    return 0


def run_add_key(provider: CliProvider, name: str) -> int:
    """`sp-* --add-key NAME`: store another API key under NAME in cli.toml
    (prompted, hidden), e.g. one per sub-pool. Use it with `--key NAME`."""
    if name == DEFAULT_KEY:
        click.echo(
            f"{DEFAULT_KEY!r} is reserved for the main key in [pool].api_key — "
            f"update it with `sp-{provider.name} --setup`, or pick another name (e.g. 'dev').",
            err=True,
        )
        return 2
    if not _KEY_NAME_RE.match(name):
        click.echo("key names are 1-32 letters, digits, '-' or '_'", err=True)
        return 2
    cfg = _load_or_report(provider, None, ignore_env_key=True)
    if cfg is None:
        return 1
    key = click.prompt(f"API key for {name!r} (cp-...)", hide_input=True).strip()
    if not key:
        click.echo("empty key", err=True)
        return 2
    cfg.keys[name] = key
    made_default = click.confirm(f"Use {name!r} by default for sp-{provider.name}?", default=False)
    if made_default:
        cfg._per_provider.setdefault(provider.name, {})["default_key"] = name
    cfg.write()
    if made_default:
        click.echo(f"Saved {name!r} in {CONFIG_PATH} and set it as default for sp-{provider.name}.")
    else:
        click.echo(
            f"Saved {name!r} in {CONFIG_PATH}. "
            f"Use it with `sp-{provider.name} --key {name}`, or make it default with "
            f"`sp-{provider.name} --set-default-key {name}`."
        )
    return 0


def run_set_default_key(provider: CliProvider, name: str) -> int:
    """`sp-* --set-default-key NAME`: persist NAME as this CLI's default key
    in `[<provider>].default_key` inside cli.toml (without touching other
    providers' defaults)."""
    name = (name or "").strip()
    cfg = _load_or_report(provider, None, ignore_env_key=True)
    if cfg is None:
        return 1
    all_keys = cfg.all_keys()
    if name not in all_keys:
        click.echo(f"[sp-{provider.name}] {KeyChoiceError(name, sorted(all_keys))}", err=True)
        return 2
    cfg._per_provider.setdefault(provider.name, {})["default_key"] = name
    cfg.write()
    click.echo(f"Default key for sp-{provider.name} is now {name!r} (saved in {CONFIG_PATH}).")
    if (os.environ.get("SUB_POOL_KEY_NAME") or "").strip() or (os.environ.get("SUB_POOL_KEY") or "").strip():
        click.echo("Note: $SUB_POOL_KEY_NAME / $SUB_POOL_KEY in your environment overrides cli.toml.", err=True)
    return 0


def run_remove_key(provider: CliProvider, name: str) -> int:
    """`sp-* --remove-key NAME`: remove a saved named key from `[keys]` in
    cli.toml and clear any `default_key` pointers referencing it."""
    name = (name or "").strip()
    if name == DEFAULT_KEY:
        click.echo(
            f"cannot remove {DEFAULT_KEY!r} ([pool].api_key) — "
            f"replace it with `sp-{provider.name} --setup` instead.",
            err=True,
        )
        return 2
    cfg = _load_or_report(provider, None, ignore_env_key=True)
    if cfg is None:
        return 1
    if name not in cfg.keys:
        saved = sorted(cfg.keys)
        hint = f" (saved named keys: {', '.join(saved)})" if saved else " (no named keys saved)"
        click.echo(f"[sp-{provider.name}] unknown key {name!r}{hint}", err=True)
        return 2
    del cfg.keys[name]
    if cfg.default_key == name:
        cfg.default_key = None
    for sec in cfg._per_provider.values():
        if sec.get("default_key") == name:
            sec.pop("default_key", None)
    cfg.write()
    click.echo(f"Removed key {name!r} from {CONFIG_PATH}.")
    return 0


def _whoami_lines(name: str, chosen: bool, r: httpx.Response | None, err: str | None) -> list[str]:
    mark = "*" if chosen else " "
    if err is not None:
        return [f"{mark} {name:10} ✗ {err}"]
    if r.status_code == 404:
        return [f"{mark} {name:10} ? the pool is too old for --whoami"]
    if r.status_code in (401, 403):
        return [f"{mark} {name:10} ✗ key rejected (revoked, expired or wrong)"]
    if r.status_code >= 400:
        return [f"{mark} {name:10} ✗ HTTP {r.status_code}"]
    d = r.json()
    pool = d.get("pool") or {}
    fence = ", ".join(pool.get("allowed_ips") or []) or "any address"
    verdict = {None: "✓ can lease from here",
               "ip": f"✗ not from this address (pool allows {fence})",
               "client_version": "✗ client too old — pip install -U sub-pool-client"}
    lines = [f"{mark} {name:10} {d['key']['name']!r} in sub-pool {pool.get('name')!r} — "
             f"{verdict.get(d.get('blocked_by'), d.get('blocked_by'))}",
             f"  {'':10} new leases from: {fence}"]
    return lines


async def _whoami_entries(
    cfg: Config, kind: str, names: list[str],
) -> tuple[list[tuple[str, bool, httpx.Response | None, str | None]], dict | None]:
    keys = cfg.all_keys()
    if cfg.key_name not in keys:          # a raw $SUB_POOL_KEY
        keys = {cfg.key_name: cfg.api_key, **keys}
    entries: list[tuple[str, bool, httpx.Response | None, str | None]] = []
    info: dict | None = None
    async with httpx.AsyncClient(base_url=cfg.pool_url, headers=client_headers(kind),
                                 timeout=httpx.Timeout(15.0, connect=10.0)) as c:
        for name in names:
            try:
                r = await c.get("/credentials/whoami",
                                headers={"Authorization": f"Bearer {keys[name]}"})
                entries.append((name, name == cfg.key_name, r, None))
                if r.status_code == 200 and info is None:
                    info = r.json()
            except httpx.HTTPError as e:
                entries.append((name, name == cfg.key_name, None, f"pool unreachable: {e}"))
    return entries, info


async def _whoami(cfg: Config, kind: str, names: list[str]) -> list[str]:
    entries, info = await _whoami_entries(cfg, kind, names)
    out: list[str] = []
    keys = cfg.all_keys()
    if cfg.key_name not in keys:
        keys = {cfg.key_name: cfg.api_key, **keys}
    verified_key: str | None = None
    for name, chosen, r, err in entries:
        out += _whoami_lines(name, chosen, r, err)
        if err is None and r is not None and r.status_code == 200:
            if chosen or verified_key is None:
                verified_key = keys.get(name)
    if info is not None:
        cl = info.get("client") or {}
        out.append(f"your IP {info.get('your_ip')}   client {cl.get('sent') or kind}"
                   + (f"   minimum {cl['min_version']}" if cl.get("min_version") else ""))
    if verified_key:
        await _skill_sync.sync_skill_from_pool(
            cfg.pool_url,
            verified_key,
            kind=kind,
            root=SP_ROOT,
            claude_home=(SP_ROOT / "claude-home") if kind == "sp-claude" else None,
            interactive=_is_interactive_tty(),
            timeout_s=3.0,
        )
    return out


def run_whoami(provider: CliProvider, key_name: str | None = None) -> int:
    """`sp-* --whoami`: for every configured key (or just `--key NAME`), which
    sub-pool it is in, the pool's IP allowlist, and whether a new lease would
    be allowed from here right now. * marks the key a plain run would use."""
    cfg = _load_or_report(provider, key_name)
    if cfg is None:
        return 1
    names = [cfg.key_name] if key_name else list(dict.fromkeys(
        [cfg.key_name, *cfg.all_keys()]))
    for line in asyncio.run(_whoami(cfg, f"sp-{provider.name}", names)):
        click.echo(line)
    if not key_name and len(names) > 1:
        click.echo(
            f"tip: manage keys interactively with `sp-{provider.name} --keys`, "
            f"or switch default with `sp-{provider.name} --set-default-key NAME`"
        )
    return 0


def _provider_defaults_summary(cfg: Config) -> str:
    pairs = [
        f"{p}={sec['default_key']}"
        for p in _PROVIDER_SECTIONS
        if (sec := cfg._per_provider.get(p)) and sec.get("default_key")
    ]
    return ", ".join(pairs)


def _is_interactive_tty() -> bool:
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except Exception:  # noqa: BLE001
        return False


def _read_menu_key() -> str:
    """Read one keypress (including arrow escape sequences) in raw mode."""
    return click.getchar()


def _normalize_menu_key(raw: str) -> str:
    """Map raw keypress bytes from click.getchar() to a logical action name."""
    if raw in ("\x1b[A", "\x1bOA", "\xe0H", "\x00H", "k", "K"):
        return "up"
    if raw in ("\x1b[B", "\x1bOB", "\xe0P", "\x00P", "j", "J"):
        return "down"
    if raw in ("\r", "\n", " "):
        return "select"
    if raw in ("\x1b", "q", "Q", "\x03", "\x04"):
        return "quit"
    if raw in ("a", "A"):
        return "add"
    if raw in ("d", "D"):
        return "delete"
    if raw in ("r", "R"):
        return "refresh"
    if len(raw) == 1 and "1" <= raw <= "9":
        return f"num:{raw}"
    return "other"


def _add_key_interactive(provider: CliProvider, cfg: Config) -> tuple[Config, str | None]:
    try:
        kname = click.prompt("Key name (e.g. dev, harbor, or 'default' to update main key)").strip()
    except (click.Abort, EOFError):
        click.echo("")
        return cfg, None
    if not kname:
        return cfg, None
    if kname != DEFAULT_KEY and not _KEY_NAME_RE.match(kname):
        return cfg, "✗ key names are 1-32 letters, digits, '-' or '_'"
    try:
        secret = click.prompt(f"API key for {kname!r} (cp-...)", hide_input=True).strip()
    except (click.Abort, EOFError):
        click.echo("")
        return cfg, None
    if not secret:
        return cfg, "✗ empty key — cancelled."
    if kname == DEFAULT_KEY:
        cfg._base_key = secret
        if cfg.key_name == DEFAULT_KEY:
            cfg.api_key = secret
    else:
        cfg.keys[kname] = secret
    try:
        if click.confirm(f"Use {kname!r} by default for sp-{provider.name}?", default=True):
            cfg._per_provider.setdefault(provider.name, {})["default_key"] = kname
    except (click.Abort, EOFError):
        click.echo("")
    cfg.write()
    reloaded = Config.load(provider=provider.name, ignore_env_key=True) or cfg
    return reloaded, f"✓ Saved {kname!r} in {CONFIG_PATH}."


def _delete_key_confirmed(provider: CliProvider, cfg: Config, target: str) -> tuple[Config, str | None]:
    if target == DEFAULT_KEY:
        return cfg, "✗ 'default' is the main key and cannot be deleted (press 'a' to update it)."
    try:
        if not click.confirm(f"Remove key {target!r} from {CONFIG_PATH}?", default=False):
            return cfg, None
    except (click.Abort, EOFError):
        click.echo("")
        return cfg, None
    cfg.keys.pop(target, None)
    if cfg.default_key == target:
        cfg.default_key = None
    for sec in cfg._per_provider.values():
        if sec.get("default_key") == target:
            sec.pop("default_key", None)
    cfg.write()
    reloaded = Config.load(provider=provider.name, ignore_env_key=True) or cfg
    return reloaded, f"✓ Removed key {target!r}."


def _run_keys_tui(provider: CliProvider, cfg: Config, env_override: str) -> int:
    """Arrow-key + single-letter interactive TUI (TTY only, zero external deps)."""
    cursor = 0
    notice: str | None = None
    needs_fetch = True
    names: list[str] = []
    entries: list[tuple[str, bool, httpx.Response | None, str | None]] = []
    info: dict | None = None
    prev_lines = 0

    def _render() -> None:
        nonlocal prev_lines
        if prev_lines:
            sys.stdout.write(f"\x1b[{prev_lines}A\r\x1b[J")
        lines: list[str] = [
            click.style(f"sub-pool keys (sp-{provider.name} · {cfg.pool_url})", bold=True),
        ]
        summary = _provider_defaults_summary(cfg)
        if summary:
            lines.append(click.style(f"per-tool defaults: {summary}", dim=True))
        if env_override:
            lines.append(click.style(
                "note: $SUB_POOL_KEY_NAME / $SUB_POOL_KEY in your shell overrides cli.toml.",
                fg="yellow",
            ))
        lines.append("")
        for idx, (name, _chosen_old, r, err) in enumerate(entries):
            is_active = name == cfg.key_name
            row_lines = _whoami_lines(name, is_active, r, err)
            is_sel = idx == cursor
            pointer = click.style("❯", fg="cyan", bold=True) if is_sel else " "
            head = click.style(row_lines[0], bold=True) if is_sel else row_lines[0]
            lines.append(f"  {pointer} {head}")
            for extra in row_lines[1:]:
                lines.append(f"    {click.style(extra, dim=True)}")
        if info is not None:
            cl = info.get("client") or {}
            lines.append("")
            lines.append(click.style(
                f"your IP {info.get('your_ip')}   client {cl.get('sent') or f'sp-{provider.name}'}"
                + (f"   minimum {cl['min_version']}" if cl.get("min_version") else ""),
                dim=True,
            ))
        if notice:
            lines.append(click.style(notice, fg="green" if notice.startswith("✓") else "yellow"))
        lines.append(click.style(
            "↑/↓ (or j/k) move · Enter set default · a add/update · d delete · r refresh · q/Esc quit",
            dim=True,
        ))
        out = "\n".join(lines) + "\n"
        sys.stdout.write(out)
        sys.stdout.flush()
        prev_lines = len(lines)

    while True:
        if needs_fetch:
            names = list(dict.fromkeys([cfg.key_name, *cfg.all_keys()]))
            entries, info = asyncio.run(_whoami_entries(cfg, f"sp-{provider.name}", names))
            cursor = min(cursor, max(0, len(names) - 1))
            needs_fetch = False
        _render()
        try:
            raw = _read_menu_key()
        except (KeyboardInterrupt, EOFError, click.Abort):
            return 0
        act = _normalize_menu_key(raw)
        if act == "quit":
            return 0
        if act == "up" and names:
            cursor = (cursor - 1) % len(names)
            notice = None
            continue
        if act == "down" and names:
            cursor = (cursor + 1) % len(names)
            notice = None
            continue
        if act == "refresh":
            cfg = Config.load(provider=provider.name, ignore_env_key=True) or cfg
            notice = "✓ Refreshed."
            needs_fetch = True
            continue
        if act == "select" and names:
            target = names[cursor]
            cfg._per_provider.setdefault(provider.name, {})["default_key"] = target
            cfg.write()
            cfg = Config.load(provider=provider.name, ignore_env_key=True) or cfg
            notice = f"✓ Default key for sp-{provider.name} is now {target!r}."
            continue
        if act.startswith("num:"):
            idx = int(act.split(":", 1)[1]) - 1
            if 0 <= idx < len(names):
                cursor = idx
                target = names[cursor]
                cfg._per_provider.setdefault(provider.name, {})["default_key"] = target
                cfg.write()
                cfg = Config.load(provider=provider.name, ignore_env_key=True) or cfg
                notice = f"✓ Default key for sp-{provider.name} is now {target!r}."
            continue
        if act == "add":
            click.echo("")
            prev_lines = 0
            cfg, notice = _add_key_interactive(provider, cfg)
            needs_fetch = True
            continue
        if act == "delete" and names:
            target = names[cursor]
            if target == DEFAULT_KEY:
                notice = "✗ 'default' is the main key and cannot be deleted (press 'a' to update it)."
                continue
            click.echo("")
            prev_lines = 0
            cfg, notice = _delete_key_confirmed(provider, cfg, target)
            needs_fetch = True
            continue


def run_keys_menu(provider: CliProvider) -> int:
    """`sp-* --keys`: interactive key manager — inspect all saved keys with
    live sub-pool status, pick a default key for this CLI with arrow keys (or
    numbered prompt when non-TTY), add/update keys, and delete stale keys."""
    cfg = Config.load(provider=provider.name, ignore_env_key=True)
    if cfg is None:
        click.echo(f"No pool config found at {CONFIG_PATH}.")
        try:
            if click.confirm(f"Run `sp-{provider.name} --setup` now?", default=True):
                rc = run_setup(provider)
                if rc != 0:
                    return rc
                cfg = Config.load(provider=provider.name, ignore_env_key=True)
        except (click.Abort, EOFError):
            return 0
        if cfg is None:
            return 1

    env_override = (
        (os.environ.get("SUB_POOL_KEY_NAME") or "").strip()
        or (os.environ.get("SUB_POOL_KEY") or "").strip()
    )

    if _is_interactive_tty():
        return _run_keys_tui(provider, cfg, env_override)

    while True:
        names = list(dict.fromkeys([cfg.key_name, *cfg.all_keys()]))
        entries, info = asyncio.run(_whoami_entries(cfg, f"sp-{provider.name}", names))
        click.echo(f"\nsub-pool keys (sp-{provider.name} · {cfg.pool_url})")
        for idx, (name, chosen, r, err) in enumerate(entries, start=1):
            lines = _whoami_lines(name, chosen, r, err)
            click.echo(f"  [{idx}] {lines[0]}")
            for extra in lines[1:]:
                click.echo(f"      {extra}")
        if info is not None:
            cl = info.get("client") or {}
            click.echo(
                f"  your IP {info.get('your_ip')}   client {cl.get('sent') or f'sp-{provider.name}'}"
                + (f"   minimum {cl['min_version']}" if cl.get("min_version") else "")
            )
        summary = _provider_defaults_summary(cfg)
        if summary:
            click.echo(f"  per-tool defaults: {summary}")
        if env_override:
            click.echo("  note: $SUB_POOL_KEY_NAME / $SUB_POOL_KEY in your shell overrides cli.toml.")

        click.echo(
            f"\nActions: [1-{len(names)}] set default for sp-{provider.name}  "
            "[a] add/update  [d] delete  [r] refresh  [q] quit"
        )
        try:
            raw = click.prompt("Choice", default="q", show_default=True).strip()
        except (click.Abort, EOFError):
            click.echo("")
            return 0

        low = raw.lower()
        if low in ("q", "quit", "exit", ""):
            return 0
        if low in ("r", "refresh"):
            cfg = Config.load(provider=provider.name, ignore_env_key=True) or cfg
            continue
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(names):
                target = names[idx - 1]
                cfg._per_provider.setdefault(provider.name, {})["default_key"] = target
                cfg.write()
                cfg = Config.load(provider=provider.name, ignore_env_key=True) or cfg
                click.echo(f"✓ Default key for sp-{provider.name} is now {target!r}.")
            else:
                click.echo(f"Enter a number between 1 and {len(names)}.", err=True)
            continue
        if low in ("a", "add"):
            cfg, msg = _add_key_interactive(provider, cfg)
            if msg:
                click.echo(msg, err=msg.startswith("✗"))
            continue
        if low in ("d", "del", "delete", "rm"):
            removable = [n for n in names if n != DEFAULT_KEY]
            if not removable:
                click.echo("No named keys to delete ('default' is the main key and cannot be removed).")
                continue
            try:
                pick = click.prompt(f"Delete which key? (number or name: {', '.join(removable)})").strip()
            except (click.Abort, EOFError):
                click.echo("")
                continue
            target = None
            if pick.isdigit():
                i = int(pick)
                if 1 <= i <= len(names):
                    target = names[i - 1]
            elif pick in names:
                target = pick
            if target is None:
                click.echo(f"Unknown key {pick!r}.", err=True)
                continue
            cfg, msg = _delete_key_confirmed(provider, cfg, target)
            if msg:
                click.echo(msg, err=msg.startswith("✗"))
            continue
        click.echo(f"Unknown choice {raw!r} — enter 1-{len(names)}, a, d, r, or q.", err=True)


def capacity_lines(d: dict) -> list[str]:
    """Render a /credentials/capacity body."""
    label = d.get("provider", "?")
    n = d.get("accounts", 0)
    head = f"sub-pool {d.get('pool')!r} · {label}: {n} account{'s' if n != 1 else ''} available"
    if not n:
        tail = (f" — {d['degraded']} marked degraded (throttled); --allow-degraded uses them"
                if d.get("degraded") and not d.get("include_degraded")
                else " — no account can take a lease right now")
        return [head + tail]
    caps = d.get("max_leases") or []
    if caps == [0]:
        each = "no per-account limit"
    else:
        shown = ["no limit" if c == 0 else str(c) for c in caps]
        each = f"each up to {' / '.join(shown)} concurrent lease{'s' if caps != [1] else ''}"
        if d.get("default_max_leases") is not None:
            each += f" (default {d['default_max_leases']})"
    lines = [head, f"  {each}"]
    if d.get("limit") is None:
        lines.append(f"  in use {d.get('active', 0)} · max concurrent: unlimited")
    else:
        lines.append(f"  max concurrent {d['limit']} · in use {d.get('active', 0)} · "
                     f"free {d.get('free', 0)}"
                     + (f" · {d['full_accounts']} account(s) full" if d.get("full_accounts") else ""))
    blocked = int(d.get("ip_blocked_accounts") or 0)
    if blocked > 0:
        usable = int(d.get("usable_accounts", max(0, n - blocked)))
        ip_cap = int(d.get("max_distinct_ips") or 1)
        usable_free = d.get("usable_free")
        if usable <= 0:
            lines.append(
                f"  usable from your IP: 0 of {n} account(s) "
                f"({blocked} in use by another IP; limit {ip_cap} IP/account)"
            )
        else:
            free_part = "unlimited" if usable_free is None else f"free {usable_free}"
            lines.append(
                f"  usable from your IP: {usable} of {n} account(s) · {free_part} "
                f"({blocked} in use by another IP; limit {ip_cap} IP/account)"
            )
    if d.get("degraded"):
        lines.append(
            f"  {d['degraded']} account(s) marked degraded (throttled) — "
            + ("counted above (--allow-degraded)" if d.get("include_degraded")
               else "not counted; --allow-degraded uses them"))
    return lines


async def _capacity(cfg: Config, kind: str, provider: str,
                    allow_degraded: bool = False) -> list[str]:
    async with httpx.AsyncClient(base_url=cfg.pool_url, headers=client_headers(kind),
                                 timeout=httpx.Timeout(15.0, connect=10.0)) as c:
        try:
            params: dict[str, Any] = {"provider": provider}
            if allow_degraded:
                params["allow_degraded"] = "true"
            r = await c.get("/credentials/capacity", params=params,
                            headers={"Authorization": f"Bearer {cfg.api_key}"})
        except httpx.HTTPError as e:
            return [f"✗ pool unreachable: {e}"]
    if r.status_code == 404:
        return ["? the pool is too old for --capacity"]
    if r.status_code in (401, 403):
        return ["✗ key rejected (revoked, expired or wrong)"]
    if r.status_code >= 400:
        return [f"✗ HTTP {r.status_code}"]
    return capacity_lines(r.json())


def run_capacity(provider: CliProvider, key_name: str | None = None,
                 allow_degraded: bool = False) -> int:
    """`sp-* --capacity`: how many leases the key's sub-pool can hold at once
    for this provider, each account's cap, and how many are in use now."""
    cfg = _load_or_report(provider, key_name)
    if cfg is None:
        return 1
    lines = asyncio.run(_capacity(cfg, f"sp-{provider.name}", provider.name, allow_degraded))
    for line in lines:
        click.echo(line)
    return 1 if lines and lines[0].startswith(("✗", "?")) else 0


# ============================================================ session dir


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Mode 0o600 from the start (no readable window) + atomic rename."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(payload, indent=2))
    os.replace(tmp, path)


_SESSION_PID_FILENAME = ".sp-pid"
# JSON beside `.sp-pid`: what the startup sweep needs to rescue a dead
# session safely — the homes it committed to, when it started, and the
# child's PID (see `_write_session_meta`). Kept apart from `.sp-pid`, whose
# bare-PID format older clients parse.
_SESSION_META_FILENAME = ".sp-session"
# Only true daemon artifacts trigger `claude daemon stop --any`; `jobs/` is
# created by ordinary in-session `run_in_background` tasks and stays isolated
# in `CLAUDE.private_entries` without triggering daemon teardown.
_CLAUDE_DAEMON_MARKERS = ("daemon", "daemon.lock", "daemon.status.json")


def _safe_echo(message: str, *, err: bool = True) -> None:
    """Write a status line without crashing if the controlling tty is already
    gone (EIO / EPIPE on terminal close or SSH drop)."""
    with suppress(OSError):
        click.echo(message, err=err)


def _is_session_marker(name: str) -> bool:
    """`.sp-pid` / `.sp-session` (and the latter's `.tmp` scratch): ours,
    never the CLI's, so never symlinked from or committed to any home."""
    return name == _SESSION_PID_FILENAME or name.startswith(_SESSION_META_FILENAME)


def _is_per_session(name: str, provider: CliProvider) -> bool:
    return (
        _is_session_marker(name)
        or name in provider.private_entries
        or name.startswith(provider.cred_skip_prefixes)
    )


def _extract_transcript_error_text(obj: dict[str, Any]) -> str:
    """Extract candidate API/rate-limit/verification error text from a Claude
    transcript JSONL record. Only examines terminal error-marked records so
    normal user prompts and Claude's own transient retry logs (`Retrying...`,
    `retryAttempt`) never cool healthy accounts or restart an active TUI."""
    # Transient retry telemetry (e.g. `type: "system", subtype: "api_error",
    # retryAttempt: 1`) means Claude Code is still retrying on its own — never
    # treat an in-progress retry as exhausted quota.
    if (
        obj.get("retryAttempt") is not None
        or obj.get("retryInMs") is not None
        or obj.get("maxRetries") is not None
    ):
        return ""
    is_err = bool(obj.get("isApiErrorMessage") or obj.get("isError") or obj.get("is_error"))
    rec_type = str(obj.get("type") or "").lower()
    err_field = obj.get("error")
    parts: list[str] = []
    if isinstance(err_field, str) and err_field.strip():
        parts.append(err_field.strip())
    elif isinstance(err_field, dict):
        for k in ("message", "type", "code"):
            v = err_field.get(k)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip())
        if not parts and isinstance(err_field.get("status"), (int, float)) and int(err_field["status"]) == 401:
            parts.append("HTTP 401")
    # For `type: "system"` and `type: "result"`, require an explicit error
    # marker (`isApiErrorMessage` / `isError` / `is_error` / `error` / error subtype)
    # so normal assistant output mentioning error phrases never false-positives.
    subtype = str(obj.get("subtype") or "").lower()
    if rec_type == "result" and obj.get("is_error") is False and not is_err and not parts:
        return ""
    if is_err or rec_type == "error" or parts or (rec_type == "result" and subtype.startswith("error")):
        msg = obj.get("message")
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                parts.append(content.strip())
            elif isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                        parts.append(blk["text"].strip())
        elif isinstance(msg, str) and msg.strip():
            parts.append(msg.strip())
        raw_content = obj.get("content")
        if isinstance(raw_content, str) and raw_content.strip():
            parts.append(raw_content.strip())
        raw_result = obj.get("result")
        if isinstance(raw_result, str) and raw_result.strip():
            parts.append(raw_result.strip())
    joined = " ".join(p for p in parts if p)
    low = joined.lower()
    if "retrying" in low and "portal.anthropic.com/verify" not in low and "has disabled" not in low:
        return ""
    return joined


def _parse_transcript_timestamp(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _read_claude_pid_session(session_dir: Path, child_pid: int) -> tuple[str | None, str | None]:
    """Read Claude Code's live per-process session file (`sessions/<pid>.json`).

    Claude Code writes `{"pid": ..., "sessionId": "<uuid>", "cwd": "..."}` for
    each running process and updates it in place on `/clear` or `/resume`.
    Reading this single path is O(1) and strictly scoped to our own child PID.
    """
    path = session_dir / "sessions" / f"{child_pid}.json"
    try:
        with path.open("rb") as f:
            raw = f.read(1 << 16).decode("utf-8", errors="replace")
        obj = json.loads(raw)
    except (OSError, ValueError):
        return None, None
    if not isinstance(obj, dict):
        return None, None
    sid = obj.get("sessionId")
    if not isinstance(sid, str) or not _SESSION_ID_RE.match(sid.strip()):
        return None, None
    sess_cwd = obj.get("cwd")
    return sid.strip(), (sess_cwd.strip() if isinstance(sess_cwd, str) and sess_cwd.strip() else None)


CLAUDE_AUTH_ERROR_CODE = "AuthError"
_CLAUDE_TRANSCRIPT_AUTH_MARKERS = (
    "oauth token revoked",
    "oauth token has been revoked",
    "oauth access token has been revoked",
    "oauth token has expired",
    "authentication_failed",
    "authentication_error",
    "invalid_grant",
    "invalid bearer token",
    "invalid authentication credentials",
)
_CLAUDE_TRANSCRIPT_NON_AUTH_EXCLUSIONS = (
    "cdn enforcing a region or network policy",
    "error code: 1020",
    "error 1020",
    "not available in your country",
    "not available in your region",
    "region is not supported",
    "unsupported region",
    "country, region, or territory not supported",
    "request blocked by cloudflare",
)


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def _looks_like_claude_transcript_auth_error(text: str, obj: dict[str, Any]) -> bool:
    """True when an error-marked Claude transcript record signals a revoked or
    rejected OAuth token (401 / authentication_failed / OAuth token revoked)."""
    low = _ANSI_ESCAPE_RE.sub("", text).strip().lower().replace("’", "'")
    if not low:
        return False
    if (
        any(m in low for m in _CLAUDE_TRANSCRIPT_NON_AUTH_EXCLUSIONS)
        or ("cloudflare" in low and ("access denied" in low or "blocked" in low))
        or ("model:" in low and "is suspended" in low)
    ):
        return False
    if any(m in low for m in _CLAUDE_TRANSCRIPT_AUTH_MARKERS):
        return True
    if "please run /login" in low and any(
        k in low for k in ("oauth", "token", "401", "unauthorized", "revoked", "expired", "auth")
    ):
        return True
    err_field = obj.get("error")
    for status in (
        obj.get("error_status"),
        obj.get("status"),
        err_field.get("status") if isinstance(err_field, dict) else None,
    ):
        if isinstance(status, (int, float)) and int(status) == 401:
            return True
    return False


def scan_claude_transcript_error_line(
    line: str,
    *,
    account_blocked: Callable[[str], str | None] | None = None,
    quota_exhausted: Callable[[str], bool] | None = None,
    detect_auth: bool = True,
    expected_session_id: str | None = None,
    min_timestamp: float | None = None,
) -> tuple[str, str] | None:
    """Inspect a single Claude transcript `.jsonl` line for upstream rate-limit
    (429 / 5h limit), account-block (verification / org-disabled), or OAuth
    auth-failure (401 / token revoked) errors.
    Returns `(error_code, sample_text)` or `None`."""
    s = (line or "").strip()
    if not s or not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    if expected_session_id:
        rec_sid = obj.get("sessionId")
        if isinstance(rec_sid, str) and rec_sid.strip() and rec_sid.strip() != expected_session_id:
            return None
    if min_timestamp is not None:
        rec_ts = _parse_transcript_timestamp(obj.get("timestamp"))
        if rec_ts is not None and rec_ts < min_timestamp:
            return None
    text = _extract_transcript_error_text(obj)
    if not text:
        return None
    if account_blocked is not None:
        with suppress(Exception):
            code = account_blocked(text) or account_blocked(f"API Error: {text}")
            if code:
                return code, text[:240]
    if quota_exhausted is not None:
        with suppress(Exception):
            if quota_exhausted(text) or quota_exhausted(f"API Error: {text}"):
                return "RateLimit", text[:240]
            # Real Claude Code `isApiErrorMessage: true` JSONL records often
            # carry `"error": "rate_limit"` or `{"type": "rate_limit_error"}`
            # prepended before the message text, which shifts the prefix.
            err_field = obj.get("error")
            is_err = bool(obj.get("isApiErrorMessage") or obj.get("isError") or obj.get("is_error"))
            if is_err and (
                (isinstance(err_field, str) and err_field.strip().lower() in ("rate_limit", "rate_limit_error"))
                or (isinstance(err_field, dict) and str(err_field.get("type") or "").lower() in ("rate_limit", "rate_limit_error"))
            ):
                return "RateLimit", text[:240]
    if detect_auth and _looks_like_claude_transcript_auth_error(text, obj):
        return CLAUDE_AUTH_ERROR_CODE, text[:240]
    return None


def _extract_transcript_line_timestamp(line: str) -> float | None:
    s = (line or "").strip()
    if not s or not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    return _parse_transcript_timestamp(obj.get("timestamp"))


async def _watch_claude_transcript_errors(
    session_dir: Path,
    *,
    started_at: float,
    current: dict,
    provider: CliProvider,
    pool: PoolHTTP,
    on_swap_needed: Callable[[dict], Awaitable[Any]],
    slog: _session_log.SessionLog,
    child_pid: int | None = None,
    cwd: str | None = None,
    initial_session_id: str | None = None,
    on_session_id: Callable[[str], None] | None = None,
    refresh_now: Callable[[], Awaitable[bool]] | None = None,
    verbose: bool = False,
    poll_interval_s: float = 2.0,
    trigger_swap: bool = True,
    auth_cooldown_s: float = 20.0,
    auth_escalate_after_s: float = 120.0,
    auth_max_actions: int = 6,
) -> None:
    """Tail ONLY this child process's own Claude session `.jsonl` transcript in
    interactive TUI mode (`watch_output=False`) so 5h rate-limit / 429 and
    verification blocks are reported within ~2s without ever scanning the
    shared `projects/` tree or misattributing a sibling session's errors.

    Attribution follows `ClaudeTranscripts` (`_usage.py`):
    1. Read `$CLAUDE_CONFIG_DIR/sessions/<child_pid>.json` (O(1) single open)
       for the child's authoritative current `sessionId` (tracking `/clear` and
       `/resume` automatically), falling back to an explicit CLI `--resume` /
       `--session-id` before the PID file appears.
    2. Resolve `<sid>.jsonl` in O(1) directly under `projects/<cwd-slug>/`
       and cache the path per `sid` (1 `stat()` per poll tick). A bounded
       one-shot fallback scan across `projects/*/<sid>.jsonl` only runs once
       per `sid` when a resumed session lives in a different project slug.
    3. If neither `sessions/<child_pid>.json` nor an explicit CLI session ID
       is known, stay silent (fail-safe: never read another session's file).
    """
    proj_root = session_dir / "projects"
    offsets: dict[Path, int] = {}
    resolved_paths: dict[str, Path] = {}
    fallback_searched: set[str] = set()
    reported: set[tuple[str, str]] = set()
    first_pid_sid: str | None = None
    last_notified_sid: str | None = None
    auth_recovery: _auth_watch.AuthRecovery | None = None
    auth_recovery_lease_id: str | None = current["lease"].get("lease_id")
    if refresh_now is not None:
        async def _tui_auth_refresh() -> bool:
            old_lease_id = current["lease"]["lease_id"]
            old_token = current["lease"].get("access_token")
            ok = await refresh_now()
            if not ok:
                return False
            if current["lease"]["lease_id"] != old_lease_id:
                return True
            new_token = current["lease"].get("access_token")
            # Claude's /token only rotates within its expiry slack; if the pool
            # returned the exact same access_token that Anthropic just rejected,
            # refreshing cannot fix it — escalate immediately to report + swap.
            if old_token and new_token == old_token:
                return False
            return True

        async def _tui_auth_report(code: str, message: str) -> None:
            await pool.report_error(current["lease"]["lease_id"], code, message)

        async def _tui_auth_swap(reason: str) -> bool:
            if not trigger_swap:
                return False
            return bool(await on_swap_needed({"reason": f"tui {reason}"}))

        auth_recovery = _auth_watch.AuthRecovery(
            refresh=_tui_auth_refresh,
            report_error=_tui_auth_report,
            swap=_tui_auth_swap,
            verbose=verbose,
            cooldown_s=auth_cooldown_s,
            escalate_after_s=auth_escalate_after_s,
            max_actions=auth_max_actions,
        )

    def _resolve_transcript(sid: str, sess_cwd: str | None, *, allow_fallback: bool) -> Path | None:
        cached = resolved_paths.get(sid)
        if cached is not None:
            if cached.is_file():
                return cached
            resolved_paths.pop(sid, None)
        if not proj_root.is_dir():
            return None
        fname = f"{sid}.jsonl"
        slugs: list[str] = []
        for c in (sess_cwd, cwd):
            for slug in claude_project_dir_candidates(c):
                if slug not in slugs:
                    slugs.append(slug)
        for slug in slugs:
            cand = proj_root / slug / fname
            if cand.is_file():
                resolved_paths[sid] = cand
                return cand
        # Never scan the shared `projects/` tree on every poll. Only run a
        # single one-shot lookup per `sid` when either this is a resumed /
        # switched session that may live under a different repo's slug, or no
        # `cwd` slug is available at all.
        if (
            sid not in fallback_searched
            and (allow_fallback or not slugs)
        ):
            fallback_searched.add(sid)
            with suppress(OSError):
                with os.scandir(proj_root) as it:
                    for entry in it:
                        if not entry.is_dir():
                            continue
                        cand_str = os.path.join(entry.path, fname)
                        if os.path.isfile(cand_str):
                            cand = Path(cand_str)
                            resolved_paths[sid] = cand
                            return cand
        return None

    # Baseline an explicitly resumed/seeded session file at EOF before polling
    # so historical errors from prior runs are never re-reported on this lease.
    if initial_session_id and _SESSION_ID_RE.match(initial_session_id):
        init_path = _resolve_transcript(initial_session_id, cwd, allow_fallback=True)
        if init_path is not None:
            with suppress(OSError):
                offsets[init_path] = init_path.stat().st_size

    while True:
        await asyncio.sleep(poll_interval_s)
        pid_sid: str | None = None
        sess_cwd: str | None = None
        if child_pid is not None:
            pid_sid, sess_cwd = _read_claude_pid_session(session_dir, child_pid)
            if pid_sid is not None and first_pid_sid is None:
                first_pid_sid = pid_sid
        sid = pid_sid or (
            initial_session_id
            if initial_session_id and _SESSION_ID_RE.match(initial_session_id)
            else None
        )
        if not sid:
            continue
        if on_session_id is not None and sid != last_notified_sid:
            last_notified_sid = sid
            with suppress(Exception):
                on_session_id(sid)

        switched_or_resumed = (
            sid == initial_session_id
            or (first_pid_sid is not None and sid != first_pid_sid)
        )
        p = _resolve_transcript(sid, sess_cwd, allow_fallback=switched_or_resumed)
        if p is None:
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        if p not in offsets:
            if st.st_mtime < started_at - 1.0:
                offsets[p] = st.st_size
                continue
            offsets[p] = 0
        prev_off = offsets[p]
        if st.st_size <= prev_off:
            if st.st_size < prev_off:
                offsets[p] = st.st_size
            continue
        max_read = 256 * 1024
        try:
            with p.open("rb") as f:
                f.seek(prev_off)
                chunk = f.read(min(st.st_size - prev_off, max_read))
        except OSError:
            continue
        if not chunk:
            continue
        last_nl = chunk.rfind(b"\n")
        if last_nl >= 0:
            complete = chunk[:last_nl + 1]
            offsets[p] = prev_off + len(complete)
        elif len(chunk) >= max_read:
            complete = chunk
            offsets[p] = prev_off + len(chunk)
        else:
            # Wait for the trailing newline of a half-written JSONL line.
            continue
        for raw_line in complete.decode("utf-8", errors="replace").splitlines():
            lease_id = current["lease"]["lease_id"]
            if auth_recovery is not None and lease_id != auth_recovery_lease_id:
                auth_recovery.reset()
                auth_recovery_lease_id = lease_id
            min_ts = started_at - 2.0
            if current.get("lease_swapped_lease_id") == lease_id:
                min_ts = max(min_ts, float(current.get("lease_swapped_at") or 0.0))
            hit = scan_claude_transcript_error_line(
                raw_line,
                account_blocked=provider.account_blocked,
                quota_exhausted=provider.quota_exhausted,
                expected_session_id=sid,
                min_timestamp=min_ts,
            )
            if hit is None:
                continue
            code, sample = hit
            if code == CLAUDE_AUTH_ERROR_CODE:
                rec_ts = _extract_transcript_line_timestamp(raw_line)
                rotated_at = (
                    float(current.get("token_rotated_at") or 0.0)
                    if current.get("token_rotated_lease_id") == lease_id
                    else 0.0
                )
                if rec_ts is not None and rotated_at > 0.0 and rec_ts < rotated_at:
                    slog.event("tui_auth_signal_stale", sample=_session_log.sample(sample))
                    continue
                if auth_recovery is not None:
                    slog.event("tui_auth_signal", sample=_session_log.sample(sample))
                    before = len(auth_recovery.history)
                    await auth_recovery.on_signal(sample)
                    if len(auth_recovery.history) > before:
                        slog.event(
                            "tui_auth_recovery",
                            steps=auth_recovery.history[before:],
                            attempts=auth_recovery.actions,
                        )
                    continue
                code = "401"
            lease_id = current["lease"]["lease_id"]
            dedupe_key = (lease_id, code)
            if dedupe_key in reported:
                continue
            reported.add(dedupe_key)
            slog.event(
                "tui_transcript_error",
                code=code,
                sample=_session_log.sample(sample),
            )
            with suppress(Exception):
                await pool.report_error(lease_id, code, sample)
            if trigger_swap:
                with suppress(Exception):
                    await on_swap_needed({"reason": f"tui {code}: {sample[:80]}"})


def _scrub_credentials(session_dir: Path, provider: CliProvider) -> None:
    """Immediately delete the leased credential file (and any `.tmp` scratch)
    so credentials never linger on disk if subsequent cleanup is interrupted."""
    if not session_dir.exists():
        return
    with suppress(OSError):
        (session_dir / provider.cred_filename).unlink(missing_ok=True)
    with suppress(OSError):
        for entry in session_dir.iterdir():
            if entry.name.startswith(f"{provider.cred_filename}.tmp"):
                with suppress(OSError):
                    entry.unlink(missing_ok=True)


def _write_session_pid(session_root: Path) -> None:
    """Record owning wrapper PID inside `session_root` so a future startup can
    safely sweep leftovers left by SIGKILL / power loss without touching live
    sessions."""
    pid_path = session_root / _SESSION_PID_FILENAME
    try:
        fd = os.open(str(pid_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(f"{os.getpid()}\n")
    except OSError:
        pass


def _write_session_meta(session_root: Path, meta: dict) -> None:
    with suppress(OSError):
        _atomic_write_json(session_root / _SESSION_META_FILENAME, meta)


def _read_session_meta(session_root: Path) -> dict:
    path = session_root / _SESSION_META_FILENAME
    try:
        if path.is_symlink():
            return {}
        meta = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _pid_is_dead(pid: int) -> bool:
    if pid <= 1 or pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    except OSError:
        return False
    return False


def _sweep_stale_session_roots(
    provider: CliProvider, *, home: Path | None = None,
    real_home: Path | None = None, tmp_root: Path | None = None,
) -> int:
    """Best-effort sweep of `$TMPDIR/sp-<provider>-*` dirs whose `.sp-pid`
    owner is provably dead. Never touches directories owned by live PIDs or
    without a `.sp-pid` marker.

    With `home` given, what the dead session left behind (a SIGKILL or power
    loss skips the normal exit commit) is first handed back to `home` (and,
    for a `home_overlay` provider, to `real_home`) the way a normal exit
    would, so a crash doesn't cost the session's conversations. Only when its
    `.sp-session` says it committed to these same homes; a root without one
    (older client) is just deleted. The provider's `commit_session` hook is
    not run: it diffs against a base held in the dead process's memory.

    A root whose CLI child outlived the wrapper (`kill -9` of the wrapper
    alone) is still in use and left alone. A dead root is claimed by renaming
    it first, so two sessions starting at once never rescue the same one.
    """
    real_home = real_home if real_home is not None else Path.home()
    base = tmp_root if tmp_root is not None else Path(tempfile.gettempdir())
    prefix = f"sp-{provider.name}-"
    my_uid = os.getuid() if hasattr(os, "getuid") else None
    swept = 0
    try:
        entries = list(base.iterdir())
    except OSError:
        return 0
    for entry in entries:
        if not entry.name.startswith(prefix):
            continue
        try:
            st = entry.lstat()
        except OSError:
            continue
        if not os.path.isdir(entry) or entry.is_symlink():
            continue
        if my_uid is not None and st.st_uid != my_uid:
            continue
        pid_file = entry / _SESSION_PID_FILENAME
        if not pid_file.is_file() or pid_file.is_symlink():
            continue
        try:
            owner_pid = int(pid_file.read_text().strip())
        except (OSError, ValueError):
            continue
        if not _pid_is_dead(owner_pid):
            continue
        meta = _read_session_meta(entry)
        child_pid = meta.get("child_pid")
        if isinstance(child_pid, int) and not _pid_is_dead(child_pid):
            continue
        claimed = entry.with_name(f"{entry.name}.swept-{os.getpid()}")
        try:
            os.rename(entry, claimed)
        except OSError:
            continue  # another session claimed it first
        session_dir = claimed
        if provider.home_overlay:
            session_dir = claimed.joinpath(*provider.home_overlay)
        _scrub_credentials(session_dir, provider)
        started = meta.get("started")
        if (home is not None and isinstance(started, (int, float))
                and meta.get("home") == str(home)):
            with suppress(Exception):
                commit_session_to_home(
                    session_dir, home, provider, since=float(started), run_hook=False)
            if provider.home_overlay and meta.get("real_home") == str(real_home):
                with suppress(Exception):
                    commit_home_overlay(
                        claimed, real_home, provider.home_overlay, float(started))
        shutil.rmtree(claimed, ignore_errors=True)
        swept += 1
    return swept


def _iter_process_cmdlines() -> list[tuple[int, str]]:
    """Return `(pid, cmdline)` pairs for running processes without 80-column
    truncation: read `/proc/<pid>/cmdline` directly on Linux, and fall back to
    `ps -ww -axo pid=,args=` on macOS / other POSIX platforms."""
    if os.name != "posix":
        return []
    proc_root = Path("/proc")
    if sys.platform.startswith("linux") and proc_root.is_dir():
        out: list[tuple[int, str]] = []
        try:
            entries = list(proc_root.iterdir())
        except OSError:
            return []
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                raw = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if not raw:
                continue
            cmdline = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
            if cmdline:
                out.append((int(entry.name), cmdline))
        return out
    try:
        res = subprocess.run(
            ["ps", "-ww", "-axo", "pid=,args="],
            capture_output=True, text=True, timeout=2.0, check=False,
        )
    except Exception:  # noqa: BLE001
        return []
    if res.returncode != 0:
        return []
    out = []
    for line in res.stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        pid_s, _, cmdline = s.partition(" ")
        if pid_s.isdigit():
            out.append((int(pid_s), cmdline))
    return out


def _terminate_session_snapshot_shells(session_root: Path) -> int:
    """Terminate any detached background shell processes handed off by Claude
    Code's transient daemon whose command line references this session's
    `shell-snapshots/` directory.

    When a matched shell is its own process-group leader (`getpgid(pid) == pid`
    and distinct from our own pgrp), signal the whole process group via
    `os.killpg` so user commands running inside the handed-off shell (e.g. a
    long-running `sleep`/rollout command) don't survive as `ppid=1` orphans.
    """
    if os.name != "posix":
        return 0
    needles = {f"{session_root}/shell-snapshots/"}
    with suppress(OSError):
        needles.add(f"{session_root.resolve()}/shell-snapshots/")
    my_pid = os.getpid()
    my_pgrp = os.getpgrp() if hasattr(os, "getpgrp") else -1
    targets: list[tuple[int, bool]] = []
    for pid, cmdline in _iter_process_cmdlines():
        if pid <= 1 or pid == my_pid:
            continue
        if any(n in cmdline for n in needles):
            use_pg = False
            if hasattr(os, "getpgid") and hasattr(os, "killpg"):
                with suppress(OSError):
                    pgid = os.getpgid(pid)
                    use_pg = (pgid == pid and pgid != my_pgrp)
            targets.append((pid, use_pg))
    if not targets:
        return 0
    signalled: list[tuple[int, bool]] = []
    for pid, use_pg in targets:
        try:
            if use_pg:
                os.killpg(pid, signal.SIGTERM)
            else:
                os.kill(pid, signal.SIGTERM)
            signalled.append((pid, use_pg))
        except OSError:
            pass
    if signalled:
        time.sleep(0.25)
        for pid, use_pg in signalled:
            with suppress(OSError):
                if use_pg:
                    # Probe the whole group (`-pid`) so child commands still
                    # running after the leader exited also receive SIGKILL.
                    os.kill(-pid, 0)
                    os.killpg(pid, signal.SIGKILL)
                else:
                    os.kill(pid, 0)
                    os.kill(pid, signal.SIGKILL)
    return len(signalled)


def _daemon_stop_did_stop(res: subprocess.CompletedProcess[str] | None) -> bool:
    if res is None or res.returncode != 0:
        return False
    out = f"{res.stdout or ''}\n{res.stderr or ''}".lower()
    if "no daemon running" in out:
        return False
    return "stopped" in out or "ended" in out


def _cleanup_claude_transient_daemon(
    bin_path: str, session_root: Path, session_dir: Path, *,
    slog: "_session_log.SessionLog | None" = None,
) -> bool:
    """Stop any Claude Code transient daemon bound to this ephemeral
    `session_root` (e.g. from the exit menu's 'Move to background and exit')
    and terminate leftover handed-off shells.

    Must run BEFORE `commit_session_to_home()` and `_cleanup_session_root()`
    because `claude daemon stop --any` recreates `.claude.json`/`daemon/`
    under `CLAUDE_CONFIG_DIR`.
    """
    if not any((session_dir / m).exists() for m in _CLAUDE_DAEMON_MARKERS):
        return False
    stop_env = dict(os.environ)
    stop_env["CLAUDE_CONFIG_DIR"] = str(session_root)
    stop_res: subprocess.CompletedProcess[str] | None = None
    with suppress(Exception):
        stop_res = subprocess.run(
            [bin_path, "daemon", "stop", "--any"],
            env=stop_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    daemon_stopped = _daemon_stop_did_stop(stop_res)
    killed_shells = _terminate_session_snapshot_shells(session_root)
    if not daemon_stopped and killed_shells == 0:
        return False
    if slog is not None:
        slog.event(
            "claude_daemon_stopped",
            daemon_stopped=daemon_stopped,
            killed_shells=killed_shells,
        )
    _safe_echo(
        "[sp-claude] backgrounded sessions aren't supported under sp-claude "
        "(ephemeral credentials) and were stopped.",
        err=True,
    )
    return True


_CODEX_DAEMON_MARKERS: tuple[str, ...] = ("app-server-daemon", "app-server-control")


def _cleanup_codex_transient_daemon(
    bin_path: str, session_dir: Path, *,
    slog: "_session_log.SessionLog | None" = None,
) -> bool:
    """Stop any Codex managed `app-server` daemon bound to this ephemeral
    `session_dir` before closing `LocalEgressProxy` and removing the temp dir.

    Zero overhead for `codex exec` or `--no-daemon` runs where neither marker
    directory was created.
    """
    if not any((session_dir / m).exists() for m in _CODEX_DAEMON_MARKERS):
        return False
    stop_env = dict(os.environ)
    stop_env["CODEX_HOME"] = str(session_dir)
    stop_res: subprocess.CompletedProcess[str] | None = None
    with suppress(Exception):
        stop_res = subprocess.run(
            [bin_path, "app-server", "daemon", "stop"],
            env=stop_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    stopped = False
    if stop_res is not None and stop_res.returncode == 0:
        out = f"{stop_res.stdout or ''}\n{stop_res.stderr or ''}".lower()
        stopped = "notrunning" not in out and "not running" not in out
    if stopped and slog is not None:
        slog.event("codex_daemon_stopped", daemon_stopped=True)
    return stopped


def _session_copy_wins(entry: Path, dst: Path, since: float | None) -> bool:
    """`entry` (a session's copy) should replace the existing file `dst`: the
    session wrote it (mtime >= `since`, the session's start) and nothing has
    changed `dst` since the session started. Catches a CLI that saves by
    atomic rename, which swaps our symlink for a regular file and strands
    every later write in the session dir. When `dst` did change meanwhile
    (another session committed or wrote through its symlink), `dst` wins:
    the session's copy never saw that change. ctime, not mtime, for `dst`:
    `copy2` keeps the source's mtime, so only ctime dates the commit."""
    if since is None or entry.is_symlink():
        return False
    try:
        if not (entry.is_file() and dst.is_file()):
            return False
        e, d = entry.stat(), dst.stat()
    except OSError:
        return False
    return e.st_mtime >= since and max(d.st_ctime, d.st_mtime) < since


def _replace_copy(src: Path, dst: Path) -> None:
    """Copy `src` to `dst` by temp file + rename, so a live session reading
    `dst` through its symlink never sees it torn or empty."""
    tmp = dst.with_name(f".{dst.name}.sp-commit-{os.getpid()}")
    try:
        shutil.copy2(src, tmp, follow_symlinks=True)
        os.replace(tmp, dst)
    except BaseException:
        with suppress(OSError):
            tmp.unlink()
        raise


def _commit_file(entry: Path, dst: Path, since: float | None) -> None:
    """Hand one session file to the shared home: when home lacks it, or per
    `_session_copy_wins`. A symlink in home is never replaced."""
    if dst.is_symlink():
        return
    if dst.exists() and not _session_copy_wins(entry, dst, since):
        return
    _replace_copy(entry, dst)


def _merge_into(src: Path, dst: Path, since: float | None = None) -> None:
    """Recursively copy entries from `src` into `dst`. An entry already in
    `dst` wins (a concurrent session may have committed its own copy) unless
    `_session_copy_wins`.
    """
    dst.mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
        d = dst / entry.name
        if entry.is_dir() and not entry.is_symlink():
            _merge_into(entry, d, since)
            continue
        try:
            _commit_file(entry, d, since)
        except Exception:  # noqa: BLE001
            pass


def commit_session_to_home(
    session_dir: Path, home: Path, provider: CliProvider, *,
    since: float | None = None, run_hook: bool = True,
) -> Path | None:
    """Persist anything the spawned CLI wrote into `session_dir` back
    into the persistent `home`.

    Entries that are symlinks pointed at `home` already routed writes
    there; nothing to do. Entries matching `cred_skip_prefixes` are
    per-session and must never leak (would persist a stale token). A file
    `home` already has is replaced only per `_session_copy_wins` (`since` is
    the session's start), e.g. one the CLI saved by atomic rename, which
    broke our symlink. `run_hook=False` skips `provider.commit_session`.

    Best-effort — IO failures suppressed; shutdown must remain
    unblockable. Returns a `Path` inside `session_dir` to preserve for user
    recovery when provider-specific config persistence fails with unsaved
    edits, or `None` when the session directory can be removed completely.
    """
    if not session_dir.exists():
        return None
    home.mkdir(parents=True, exist_ok=True)
    for entry in session_dir.iterdir():
        if _is_per_session(entry.name, provider):
            continue
        if provider.name == "codex" and _egress_proxy.is_session_private_codex_config(entry):
            continue
        if entry.is_symlink():
            continue
        dst = home / entry.name
        try:
            if entry.is_dir():
                _merge_into(entry, dst, since)
            else:
                _commit_file(entry, dst, since)
        except Exception:  # noqa: BLE001
            pass
    if run_hook and provider.commit_session is not None:
        try:
            return provider.commit_session(session_dir, home)
        except Exception as e:  # noqa: BLE001
            log.warning("session config commit failed for %s: %s", provider.name, e)
            _safe_echo(
                f"[sp-{provider.name}] warning: failed to save session config ({e})",
                err=True,
            )
            return None
    return None


def _cleanup_session_root(
    session_root: Path, session_dir: Path, provider: CliProvider,
    preserved: Path | None,
) -> None:
    """Remove `session_root`, or — when `preserved` points to an unsaved config
    file that failed to persist — scrub credentials and everything else while
    keeping only `preserved` so the user can recover their edits without needing
    extra disk space (safe even under ENOSPC)."""
    if preserved is None or not preserved.exists():
        shutil.rmtree(session_root, ignore_errors=True)
        return
    try:
        keep = preserved.resolve()
    except OSError:
        keep = preserved
    for entry in list(session_dir.iterdir()):
        try:
            if not entry.is_symlink() and entry.resolve() == keep:
                continue
        except OSError:
            if entry == preserved:
                continue
        try:
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
        except OSError:
            pass
    _safe_echo(
        f"[sp-{provider.name}] warning: kept unsaved session config at {preserved}",
        err=True,
    )


def setup_session_dir(
    home: Path, session_dir: Path, provider: CliProvider,
) -> None:
    """Wire `session_dir` so the spawned CLI sees it as its config dir.

    Every top-level entry in `home` (skipping `cred_skip_prefixes`)
    gets symlinked into `session_dir`. The credentials file is NOT
    symlinked — we write a per-session copy so two concurrent sessions
    can bind to different leases without clobbering each other.

    Re-runnable: rebuilds the symlink layout from `home`'s current
    contents on each call, so files persisted by a previous session
    show up automatically.
    """
    home.mkdir(parents=True, exist_ok=True)
    os.chmod(home, 0o700)
    # Seed any first-run state the provider needs in its persistent
    # home (claude wants a `.claude.json` so Code's onboarding wizard
    # is skipped on the leased REPL). Runs before the symlink loop so
    # the seeded file shows up in the session dir too.
    if provider.init_home is not None:
        provider.init_home(home)
    for entry in home.iterdir():
        if _is_per_session(entry.name, provider):
            continue
        target = session_dir / entry.name
        if target.is_symlink() or target.exists():
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
        os.symlink(entry.resolve(), target)
    if provider.init_session is not None:
        provider.init_session(home, session_dir)


def build_home_overlay(root: Path, real_home: Path, subpath: tuple[str, ...]) -> Path:
    """Lay out `root` as a stand-in HOME (see CliProvider.home_overlay):
    each level along `subpath` symlinks every entry of the real directory
    except the next step, which is a real directory. Returns the last one."""
    cur, real = root, real_home
    for part in subpath:
        if real.is_dir():
            for entry in real.iterdir():
                # `root` already holds the session's own markers; a stray
                # `.sp-pid` in the real HOME (leaked by an older client) must
                # not collide with it.
                if entry.name != part and not _is_session_marker(entry.name):
                    os.symlink(entry, cur / entry.name)
        cur = cur / part
        cur.mkdir(mode=0o700)
        real = real / part
    return cur


def commit_home_overlay(
    root: Path, real_home: Path, subpath: tuple[str, ...], since: float,
) -> None:
    """Hand what the child left in the overlay back to the real HOME.

    Writes through a symlink already landed there. What's left: entries it
    created (moved over when the real HOME has no such name) and files it
    replaced rather than edited in place, e.g. by an atomic rename, which
    turns our symlink into a regular file (copied over per
    `_session_copy_wins`: never over a file that changed in the real HOME
    since the session started). Best-effort, like `commit_session_to_home`.
    """
    cur, real = root, real_home
    for part in subpath:
        if not cur.is_dir():
            return
        for entry in cur.iterdir():
            if entry.name == part or _is_session_marker(entry.name) or entry.is_symlink():
                continue
            dst = real / entry.name
            try:
                if not dst.exists() and not dst.is_symlink():
                    shutil.move(str(entry), str(dst))
                elif entry.is_dir() and dst.is_dir() and not dst.is_symlink():
                    _merge_into(entry, dst, since)
                elif _session_copy_wins(entry, dst, since):
                    # In place: the real HOME's file may be a user's symlink
                    # into a dotfiles repo, which a rename would replace.
                    shutil.copy2(entry, dst)
            except Exception:  # noqa: BLE001
                pass
        cur, real = cur / part, real / part


# ============================================================ pool I/O


class PoolHTTP:
    def __init__(self, cfg: Config, kind: str = "sp", *, allow_degraded: bool = False,
                 interactive: bool = False):
        self._cfg = cfg
        # A person at the CLI's TUI (see _cli_provider.is_interactive): the
        # pool leaves such leases out of its per-account concurrent cap.
        self._interactive = interactive
        # Ask for accounts an operator marked degraded (upstream throttling)
        # too, on the first lease and every swap. `--allow-degraded`.
        self._allow_degraded = allow_degraded
        client_kwargs: dict[str, Any] = {}
        raw_env = os.environ
        if (
            raw_env.get(_egress_proxy.AMBIENT_PROXY_SAVED_ENV_VAR) == "1"
            or any(
                _egress_proxy.is_sp_local_egress_proxy(raw_env.get(k))
                for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
            )
        ):
            clean_env = _egress_proxy.strip_nested_egress_proxy_env(raw_env)
            parts = urlsplit(cfg.pool_url)
            scheme = (parts.scheme or "https").lower()
            host = parts.hostname or ""
            no_proxy = clean_env.get("NO_PROXY") or clean_env.get("no_proxy") or ""
            if not _egress_proxy.host_in_no_proxy(host, no_proxy):
                amb = (
                    (clean_env.get("HTTPS_PROXY") or clean_env.get("https_proxy") or "")
                    if scheme == "https"
                    else (clean_env.get("HTTP_PROXY") or clean_env.get("http_proxy") or "")
                ).strip()
                if amb:
                    client_kwargs["proxy"] = amb
            client_kwargs["trust_env"] = False
        self._client = httpx.AsyncClient(
            base_url=cfg.pool_url,
            headers={"Authorization": f"Bearer {cfg.api_key}", **client_headers(kind)},
            timeout=httpx.Timeout(30.0, connect=10.0),
            **client_kwargs,
        )
        # Covers the initial lease and every swap; see LeaseRequestId.
        self._lease_rid = LeaseRequestId()
        # Called with the status whenever the pool answers 401/403.
        self.on_key_rejected: Callable[[int], None] | None = None

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _send(self, method: str, url: str, **kw: Any) -> httpx.Response:
        r = await self._client.request(method, url, **kw)
        if r.status_code in (401, 403) and self.on_key_rejected is not None:
            self.on_key_rejected(r.status_code)
        return r

    async def lease(self, provider: CliProvider, *,
                    account: str | None = None,
                    user_id: str | None = None,
                    required_model: str | None = None,
                    require_unbound_egress: bool = False) -> dict:
        body: dict[str, Any] = dict(provider.lease_body_extras)
        body["request_id"] = self._lease_rid.value
        if account:
            body["account"] = account
        if user_id:
            body["user_id"] = user_id
        if required_model:
            body["required_model"] = required_model
        if self._allow_degraded:
            body["allow_degraded"] = True
        if self._interactive:
            body["interactive"] = True
        if require_unbound_egress:
            body["require_unbound_egress"] = True
        r = await self._send("POST", "/credentials/lease", json=body)
        r.raise_for_status()
        self._lease_rid.retire()
        return r.json()

    async def refresh_token(self, lease_id: str) -> dict:
        r = await self._send("POST", f"/credentials/lease/{lease_id}/token")
        r.raise_for_status()
        return r.json()

    async def release(self, lease_id: str, usage: dict | None = None) -> None:
        """End a lease. `usage` (a `_usage` tally) goes only on the session's
        final release — a swap's release carries none, so a session reports
        once however many accounts it went through."""
        body: dict[str, Any] = {}
        wire = _usage.to_wire(usage)
        if wire is not None:
            body["usage"] = wire
        await release_lease(lambda: self._send(
            "DELETE", f"/credentials/lease/{lease_id}", json=body,
        ), lease_id)

    async def health(self, lease_id: str) -> dict:
        r = await self._send("GET", f"/credentials/lease/{lease_id}/health")
        r.raise_for_status()
        return r.json()

    async def report_error(self, lease_id: str, code: str, message: str) -> None:
        """Tell the pool the leased credential was rejected upstream.

        The pool cools the account (never INVALID — see
        `AccountRegistry.classify_error`, which refuses to let a consumer
        report sticky-park a shared account), so parallel leases route
        elsewhere and, critically, so OUR next lease request does not get
        handed the same account straight back.

        Best-effort by construction: this is an advisory signal on a
        recovery path, and failing to deliver it must not stop the swap
        that follows.
        """
        with suppress(Exception):
            await self._send(
                "POST", f"/credentials/lease/{lease_id}/report-error",
                json={"code": code, "message": message},
            )

    async def quota_check(self, lease_id: str, model: str) -> bool:
        """Have the pool re-read this lease's account quota after an upstream
        429; True if it can still serve `model` (the 429 was a short rate
        limit). A pool that predates QuotaCheck treats the report as a rate
        limit and cools the account, which answers False — also right."""
        r = await self._send(
            "POST", f"/credentials/lease/{lease_id}/report-error",
            json={"code": "QuotaCheck", "message": "upstream 429",
                  "model": model or ""},
        )
        r.raise_for_status()
        return bool(r.json().get("usable", False))


# ============================================================ session main


# `claude` flags we know take no value, so a `--model` following one is a
# real flag rather than that option's argument. Deliberately a small
# allow-list of switches people actually combine with --model, NOT an
# attempt to mirror claude's option table: an entry going stale only costs
# us a detection (safe), while a missing entry costs nothing at all.
_CLAUDE_VALUELESS_FLAGS = frozenset({
    "-p", "--print", "-c", "--continue", "-r", "--resume",
    "--verbose", "--debug", "--dangerously-skip-permissions",
    "--no-color", "--strict-mcp-config", "--include-partial-messages",
    "--replay-user-messages", "--fork-session", "--help", "-h",
    "--version", "-v",
})


# `--model` values that SELECT a model rather than naming one. Verified
# against claude 2.1.220: `default` resolves to whatever the user configured,
# `best` and `opusplan` are routing modes (observed running opus-5 and
# sonnet-5 respectively), `inherit` defers to the parent session.
#
# Short names like `sonnet` / `opus` / `fable` are NOT here — those do name a
# model, and they match upstream's sub-cap display names directly.
#
# Read off one binary version, so it will drift. That's tolerable in one
# direction only: a missing alias means we forward a string no model is
# called, the pool matches nothing, and the lease goes unfiltered — the same
# safe outcome as any other miss. It would only bite if a future alias
# happened to equal the slug of a model that has a sub-cap.
_CLAUDE_MODEL_ALIASES = frozenset({
    "default", "best", "inherit", "opusplan", "opus-plan", "sonnet-plan",
    "builtindefault",
})


def _consumes_a_value(token: str) -> bool:
    """Could `token` swallow whatever comes after it?

    Unknown flags answer True — that's the conservative side. A flag written
    with `=` carries its own value and cannot consume the next token, and a
    non-flag (prompt text, a previous option's value) never could.
    """
    if not token.startswith("-"):
        return False
    if "=" in token:
        return False
    return token not in _CLAUDE_VALUELESS_FLAGS


def model_from_args(args: tuple[str, ...]) -> str | None:
    """Read the model out of the passthrough args, if we can be SURE of it.

    Read-only: the flag is still forwarded to the upstream CLI untouched, so
    this can't change what the binary does. The pool wants it because some
    models carry their own weekly sub-cap, and a lease issued without knowing
    the model can land on an account whose cap is already spent.

    This is NOT a reimplementation of `claude`'s argument parser. We don't
    have its full option table, so some inputs are genuinely ambiguous — and
    the two ways of being wrong are not equally bad:

      - MISS a model  -> the lease isn't filtered, so a spent account can be
        handed out and 429. That is the behaviour that predates this feature,
        and it self-corrects.
      - INVENT a model -> the lease is filtered by something the user never
        asked for, which can exclude every healthy account and turn a working
        request into a 503.

    So ambiguity resolves to None:

      - scanning stops at `--`; everything after it is prompt text;
      - a `--model` (either spelling) whose preceding token might consume it
        is skipped — `--append-system-prompt --model=x` means `x` is that
        option's value, not a model;
      - a value starting with `-` is declined. `claude` would take it; this
        is a deliberate miss on a shape nobody writes;
      - alias values (`default`, `opusplan`, `inherit`) are declined: they
        select a model rather than naming one, so passing them on would have
        the pool match against a string no model is called.

    Last occurrence wins, matching how a CLI resolves a repeated flag.
    """
    found: str | None = None
    for i, a in enumerate(args):
        if a == "--":
            break
        is_eq = a.startswith("--model=")
        if not is_eq and a != "--model":
            continue
        # Same guard for both spellings. Applying it only to the bare form
        # let `--append-system-prompt --model=not-a-model` invent a model —
        # the unsafe direction this function exists to avoid.
        if i > 0 and _consumes_a_value(args[i - 1]):
            found = None
            continue
        if is_eq:
            found = _real_model(a[len("--model="):])
            continue
        nxt = args[i + 1] if i + 1 < len(args) else None
        found = _real_model(nxt) if (nxt and not nxt.startswith("-")) else None
    return found


def _real_model(value: str | None) -> str | None:
    """The value, unless it's an alias that selects rather than names.

    `[1m]` / `[2m]` are context-length suffixes that attach to a model name OR
    an alias — `best[1m]` runs opus-5 exactly as `best` does. The suffix is
    stripped before the alias lookup, or an exact-match check waves it
    through. The suffix is KEPT on the returned value: it's part of what the
    user asked for, and the pool's slug matching handles `sonnet[1m]` against
    a `Sonnet` cap by segment containment.
    """
    v = (value or "").strip()
    if not v:
        return None
    base = v.split("[", 1)[0].strip().lower()
    return None if base in _CLAUDE_MODEL_ALIASES else v


async def _acquire_cold_replacement(
    pool: PoolHTTP,
    old_lease: dict,
    provider: CliProvider,
    *,
    account: str | None,
    required_model: str | None,
    lease_gone: bool = False,
    require_unbound_egress: bool = False,
    failure_reason_out: list[str] | None = None,
) -> dict | None:
    """Lease a replacement account for a clean cold-restart swap.

    Returns the new lease dict when a usable replacement was acquired, or None
    when the pool has no candidate (503 / transient error / same account while
    the current lease is still alive), releasing any duplicate lease so nothing
    leaks. When `failure_reason_out` is provided, appends `"egress_required"`
    if the pool specifically refused because no unbound account remained."""
    old_lease_id = old_lease.get("lease_id")
    old_acct_id = old_lease.get("pool_account_id")
    try:
        new_lease = await pool.lease(
            provider,
            account=account,
            required_model=required_model,
            require_unbound_egress=require_unbound_egress,
        )
    except httpx.HTTPStatusError as e:
        body_low = (e.response.text or "")[:300].lower()
        if (
            failure_reason_out is not None
            and e.response.status_code == 503
            and ("require an egress proxy" in body_low or "no unbound" in body_low)
        ):
            failure_reason_out.append("egress_required")
        log.info("cold swap deferred: pool returned %s: %s",
                 e.response.status_code, e.response.text[:120])
        return None
    except httpx.HTTPError as e:
        log.info("cold swap deferred: pool unreachable: %s", e)
        return None

    new_lease_id = new_lease.get("lease_id")
    new_acct_id = new_lease.get("pool_account_id")
    same_lease = bool(new_lease_id and new_lease_id == old_lease_id)
    same_account = (
        same_lease
        or (old_acct_id is not None and new_acct_id is not None and old_acct_id == new_acct_id)
    )
    if not new_lease_id or same_lease or (same_account and not lease_gone):
        if new_lease_id and new_lease_id != old_lease_id:
            with suppress(Exception):
                await pool.release(new_lease_id)
        log.info("cold swap deferred: no distinct replacement account available")
        return None
    return new_lease


async def run_session(
    provider: CliProvider,
    prompt_args: tuple[str, ...],
    account: str | None,
    bin_override: str | None,
    verbose: bool,
    key_name: str | None = None,
    allow_degraded: bool = False,
    allow_swap: bool | None = None,
    swap_mode: str | None = None,
    max_cold_swaps: int = 5,
) -> int:
    cfg = _load_or_report(provider, key_name)
    if cfg is None:
        return 2
    try:
        check_pool_url(cfg.pool_url)
    except ValueError as e:
        click.echo(f"[sp-{provider.name}] {e}", err=True)
        return 2

    if verbose:
        logging.basicConfig(
            level=logging.INFO, format=f"[sp-{provider.name}] %(message)s",
            stream=sys.stderr,
        )
    bin_path = bin_override or cfg.bin_for(provider)
    if provider.resolve_bin is not None:
        try:
            bin_path = provider.resolve_bin(bin_path)
        except RuntimeError as e:
            click.echo(f"[sp-{provider.name}] {e}", err=True)
            return 2
    chosen_account = account or cfg.default_account_for(provider)
    home_dir = SP_ROOT / provider.home_subdir
    # Before the preflight: a crashed session's rescued settings must be
    # checked like any other.
    _sweep_stale_session_roots(provider, home=home_dir)
    if provider.check_local_config is not None:
        config_err = provider.check_local_config(home_dir, tuple(prompt_args))
        if config_err:
            click.echo(f"[sp-{provider.name}] {config_err}", err=True)
            return 2
    user_id = os.environ.get("USER") or os.environ.get("USERNAME")
    # Declared once at startup: a lease is model-stable in practice, and the
    # upstream CLI's own `/model` switch mid-session is out of scope (the pool
    # would need a re-lease to act on it anyway).
    required_model = model_from_args(prompt_args)

    # A MITM provider's traffic leaves through the user's own proxy, if they
    # had one. Checked before leasing: the CLI behind it would only say "EOF".
    upstream: str | None = None
    if provider.mitm is not None:
        if os.name == "nt":
            click.echo(f"[sp-{provider.name}] not supported on Windows yet", err=True)
            return 2
        upstream = _mitm_proxy.upstream_from_env(dict(os.environ))
        if upstream is not None:
            try:
                _mitm_proxy.check_upstream(upstream)
                await _mitm_proxy.probe_upstream(upstream)
            except _mitm_proxy.UpstreamError as e:
                click.echo(f"[sp-{provider.name}] {e}", err=True)
                return 2

    try:
        effective_swap_mode = resolve_swap_mode(
            swap_mode=swap_mode,
            allow_swap=allow_swap,
            config_swap_mode=cfg.swap_mode_for(provider),
            config_no_swap=cfg.no_swap_for(provider),
            default_mode=("cold" if provider.name == "claude" else "hot"),
        )
    except ValueError as e:
        click.echo(f"[sp-{provider.name}] {e}", err=True)
        return 2
    if effective_swap_mode == "cold" and provider.name != "claude":
        effective_swap_mode = "hot"

    interactive = is_interactive(provider, prompt_args)
    pool = PoolHTTP(cfg, kind=f"sp-{provider.name}", allow_degraded=allow_degraded,
                    interactive=interactive)
    slog_holder: dict = {}
    slog = _session_log.SessionLog(
        _session_log.default_path(SP_ROOT, provider.name), provider.name,
        current=slog_holder,
    )
    slog_token = _session_log.CURRENT.set(slog)
    slog.start(
        client_version=client_version(), bin_path=bin_path, args=prompt_args,
        interactive=interactive,
        watch_output=_auth_watch.should_watch(),
        others=_session_log.other_sessions(provider.name),
        stripped_env=sorted(k for k in (*provider.bypass_env_vars, *POOL_ENV_VARS)
                            if k in os.environ),
        cwd=_cwd(),
    )
    _sessions_on_start(provider.name)
    prev_sighup = None
    prev_sigterm = None
    with suppress(ValueError, OSError):
        prev_sigterm = signal.getsignal(signal.SIGTERM)
    if hasattr(signal, "SIGHUP"):
        with suppress(ValueError, OSError):
            prev_sighup = signal.getsignal(signal.SIGHUP)
    # Set once we hold a lease. The outer finally releases whatever it points
    # at by then (a swap may have advanced it), however the session ends —
    # including a failure before the child ever starts (e.g. a missing binary).
    current: dict | None = None
    # What the session consumed, for that final release only. Stays None when
    # it can't be worked out (see _usage), which sends no `usage` at all.
    usage: dict | None = None
    # Pending replacement lease held across a cold-swap child restart; declared
    # before `try:` so early returns (e.g. initial lease 503) never trip
    # UnboundLocalError in the outer `finally:`.
    pending_cold_lease_outer: dict | None = None
    terminate_requested = False
    skill_sync_task: asyncio.Task[str] | None = None
    try:
        try:
            lease = await pool.lease(
                provider, account=chosen_account, user_id=user_id,
                required_model=required_model,
            )
        except httpx.HTTPStatusError as e:
            click.echo(_describe_http_error(e, "lease"), err=True)
            slog.event("lease", result="failed", **_session_log.error_fields(e))
            return 3
        except httpx.HTTPError as e:
            click.echo(f"[sp-{provider.name}] pool unreachable: {e}", err=True)
            slog.event("lease", result="failed", **_session_log.error_fields(e))
            return 3
        current = {"lease": lease}
        slog.current = current
        slog.event(
            "lease", result="ok", model=required_model,
            expires_in_s=round(float(lease.get("token_expires_at") or 0) - time.time()),
        )
        # Key just passed server-side auth on /credentials/lease: best-effort
        # background install/update of the `subpool` skill (interactive runs
        # only by default — skipped for `-p`, scripted runs, containers, and Harbor).
        if _skill_sync.skill_sync_enabled(interactive=interactive):
            skill_sync_task = asyncio.create_task(
                _skill_sync.sync_skill_from_pool(
                    cfg.pool_url,
                    cfg.api_key,
                    kind=f"sp-{provider.name}",
                    root=SP_ROOT,
                    claude_home=home_dir if provider.name == "claude" else None,
                    interactive=interactive,
                ),
                name=f"sp-{provider.name}-skill-sync",
            )
        if verbose:
            log.info("leased %s (lease_id=%s)",
                     lease.get("account"), lease.get("lease_id"))

        # A MITM provider's CLI gets a per-session placeholder instead of the
        # token; every credential write (this one, refreshes, swaps) writes
        # that placeholder, and the proxy puts the real token on the wire.
        placeholder = ""
        if provider.mitm is not None:
            placeholder = _mitm_proxy.new_placeholder()
            _write_ph = provider.mitm.write_placeholder
            provider = replace(
                provider,
                write_credentials=lambda path, lease: _write_ph(path, lease, placeholder),
            )

        current_args = tuple(prompt_args)
        known_session_id = extract_cli_resume_session_id(current_args)
        cold_swaps_done = 0

        async def _run_once(run_args: tuple[str, ...]) -> tuple[int, str | None, float]:
            nonlocal usage, pending_cold_lease_outer, terminate_requested
            lease = current["lease"]
            session_root = Path(tempfile.mkdtemp(prefix=f"sp-{provider.name}-"))
            _write_session_pid(session_root)
            session_dir = session_root
            real_home = Path.home()
            # Session start, for the exit commits (see commit_session_to_home).
            session_since = time.time()
            session_meta: dict[str, Any] = {
                "home": str(home_dir), "real_home": str(real_home),
                "started": session_since,
            }
            _write_session_meta(session_root, session_meta)
            ca_dir: Path | None = None
            observed_sid: str | None = known_session_id
            started_at = time.time()
            proc: asyncio.subprocess.Process | None = None
            proxy: "_api_proxy.KeySwappingProxy | None" = None
            mitm: "_mitm_proxy.MitmProxy | None" = None
            egress_proxy: "_egress_proxy.LocalEgressProxy | None" = None
            try:
                if provider.home_overlay:
                    session_dir = build_home_overlay(
                        session_root, real_home, provider.home_overlay)
                setup_session_dir(home_dir, session_dir, provider)
                # Refresh `session_since` after first-run home seeding so
                # seeded files' ctime/mtime do not beat atomic saves from this
                # session (PR #263).
                session_since = time.time()
                session_meta["started"] = session_since
                _write_session_meta(session_root, session_meta)
                provider.write_credentials(
                    session_dir / provider.cred_filename, lease,
                )

                env = _egress_proxy.strip_nested_egress_proxy_env(without_pool_env(os.environ))
                if provider.config_dir_env is not None:
                    env[provider.config_dir_env] = str(session_root)
                for k in provider.bypass_env_vars:
                    env.pop(k, None)
                # A CLI whose credential is fixed in its env gets a loopback
                # key-swapping proxy in front of its API traffic (see _api_proxy),
                # unless the user already redirected it themselves.
                spec = provider.api_proxy
                child_args = tuple(run_args)
                swap_ready = asyncio.Event()
                if spec is not None and not spec.opted_out(child_args):
                    async def _proxy_swap_from(lease_id: str, reason: str) -> None:
                        await swap_ready.wait()
                        if not live_swap:
                            return
                        async with swap_lock:
                            if current["lease"]["lease_id"] != lease_id:
                                return  # a concurrent request already moved us
                            await _do_swap({"reason": reason})

                    async def _proxy_report(lease_id: str, code: str, message: str) -> None:
                        await pool.report_error(lease_id, code, message)

                    proxy = _api_proxy.KeySwappingProxy(
                        current, key_of=spec.key_of, origin_of=spec.origin_of,
                        swap_from=_proxy_swap_from, report=_proxy_report,
                        quota_exhausted=spec.quota_exhausted,
                    )
                    origin = await proxy.start()
                    child_args = (*spec.args_for(origin), *child_args)
                    if verbose:
                        log.info("api proxy on %s", origin)
                if provider.mitm is not None:
                    async def _mitm_refresh(lease_id: str) -> None:
                        await swap_ready.wait()
                        if current["lease"]["lease_id"] == lease_id:
                            await _refresh_now()

                    async def _mitm_quota(lease_id: str, model: str) -> bool:
                        usable = await pool.quota_check(lease_id, model)
                        slog.event("quota_check", model=model or None, usable=usable)
                        return usable

                    async def _mitm_report(lease_id: str, code: str, message: str) -> None:
                        await pool.report_error(lease_id, code, message)

                    async def _mitm_swap(lease_id: str, reason: str, model: str) -> None:
                        await swap_ready.wait()
                        if not live_swap:
                            return
                        async with swap_lock:
                            if current["lease"]["lease_id"] != lease_id:
                                return  # a concurrent request already moved us
                            await _do_swap({"reason": reason}, model=model or None)

                    ca_dir = _mitm_proxy.new_workdir()
                    mitm = _mitm_proxy.MitmProxy(
                        current, ca=_mitm_proxy.SessionCA(ca_dir),
                        placeholder=placeholder, refresh=_mitm_refresh,
                        quota_check=_mitm_quota, report=_mitm_report,
                        swap_from=_mitm_swap, upstream=upstream,
                    )
                    proxy_url = await mitm.start()
                    env.update(provider.mitm.env_for(proxy_url, str(mitm.ca.cert_path)))
                    no_proxy = _mitm_proxy.without_intercepted(
                        env.get("NO_PROXY") or env.get("no_proxy") or "")
                    for k in ("NO_PROXY", "no_proxy"):
                        if k in env:
                            env[k] = no_proxy
                    if verbose:
                        log.info("https proxy on %s%s", proxy_url,
                                 " (via your proxy)" if upstream else "")
                # Per-session loopback split-routing egress proxy (when the
                # leased account has a static egress proxy bound and the
                # standalone gateway is active). Routes only provider domains
                # (Anthropic for Claude, OpenAI/ChatGPT for Codex) through the
                # gateway (strict fail-closed) and leaves all developer traffic
                # (git/npm/pip/localhost) untouched.
                # Always strip any inherited parent sp-claude/sp-codex loopback
                # proxy first so a nested unbound session never leaks through
                # the parent account's static ISP proxy (RT-O2 / P0-4).
                if provider.name in ("claude", "codex") and proxy is None and mitm is None:
                    env = _egress_proxy.strip_nested_egress_proxy_env(env)
                egress_proxy: "_egress_proxy.LocalEgressProxy | None" = None
                use_egress = False
                if provider.name in ("claude", "codex") and proxy is None and mitm is None:
                    use_egress = _egress_proxy.require_egress_or_raise(
                        lease.get("egress"), env=os.environ,
                    )
                if use_egress:
                    if provider.name == "claude":
                        explicit_s, sources_s = parse_claude_cli_settings_args(child_args)
                        egress_cfg_err = check_claude_settings_conflicts(
                            session_dir,
                            setting_sources=sources_s,
                            explicit_settings=explicit_s,
                            check_egress_proxy=True,
                            egress_domains=lease["egress"].get("domains"),
                        )
                        if egress_cfg_err:
                            raise _egress_proxy.EgressRequiredError(egress_cfg_err)
                    elif provider.name == "codex":
                        codex_cwd = _egress_proxy.extract_codex_cd_arg(child_args) or Path.cwd()
                        codex_conflicts = _egress_proxy.check_codex_egress_conflicts(
                            child_args,
                            domains=lease["egress"].get("domains") or _egress_proxy.DEFAULT_CODEX_EGRESS_DOMAINS,
                            cwd=codex_cwd,
                            config_files=(session_dir / "config.toml",),
                        )
                        if codex_conflicts:
                            raise _egress_proxy.EgressRequiredError(
                                "codex egress proxy conflict: " + "; ".join(codex_conflicts)
                            )
                    def _on_egress_tunnel_error(
                        target_host: str, target_port: int, exc: Exception,
                    ) -> None:
                        slog.event(
                            "egress_tunnel_error",
                            host=target_host,
                            port=target_port,
                            **_session_log.error_fields(exc),
                        )

                    egress_proxy = _egress_proxy.LocalEgressProxy(
                        lease["egress"],
                        ambient_env=os.environ,
                        # Never spray stderr over an interactive TUI — record
                        # failures in the structured session log instead.
                        quiet_tunnel_errors=interactive and not verbose,
                        on_tunnel_error=_on_egress_tunnel_error,
                    )
                    await egress_proxy.start()
                    env.update(egress_proxy.env_overrides(
                        env,
                        sync_tz=_egress_proxy.should_sync_tz(os.environ),
                        sync_locale=_egress_proxy.should_sync_locale(os.environ),
                    ))
                    if verbose:
                        log.info(
                            "egress split-proxy on 127.0.0.1:%d → %s (region=%s)",
                            egress_proxy.port,
                            lease["egress"].get("gateway_url"),
                            egress_proxy.region or "-",
                        )
                    if provider.name == "codex":
                        # Disable Codex's fail-open system proxy fallback in BOTH
                        # a session-private `$CODEX_HOME/config.toml` (read by
                        # the interactive TUI's managed `app-server` daemon,
                        # which does NOT inherit `-c` CLI flags) and CLI args so
                        # neither `codex exec` nor interactive TUI leaks direct IP.
                        _egress_proxy.write_codex_egress_config(
                            session_dir,
                            home_dir / "config.toml",
                            isolate_shell_proxy=_egress_proxy.should_isolate_codex_shell_proxy(os.environ),
                            ambient_proxy_env=os.environ,
                        )
                        child_args = [*_egress_proxy.CODEX_EGRESS_CLI_FLAGS, *child_args]

                # Swap policy:
                #   - "cold" (Claude default): cleanly terminate child, clone
                #     transcript under a fresh UUID sessionId, and restart a
                #     brand-new child process on the replacement account.
                #   - "hot" (legacy): overwrite credentials in place mid-process.
                #   - "off" (--no-swap / SUB_POOL_NO_SWAP=1): never swap accounts.
                swap_enabled = effective_swap_mode != "off"
                provider_can_swap = provider.live_swap or proxy is not None or mitm is not None
                cold_swap_active = (effective_swap_mode == "cold") and provider_can_swap
                live_swap = provider_can_swap and (effective_swap_mode == "hot")

                # After the bypass strip, so a credential the lease supplies by
                # env isn't immediately removed again.
                if proxy is not None:
                    env.update(spec.env_for(proxy.secret))
                elif provider.credential_env is not None:
                    env.update(provider.credential_env(lease))

                if terminate_requested:
                    return 143, observed_sid, started_at
                watch_output = _auth_watch.should_watch()
                _pipe = asyncio.subprocess.PIPE if watch_output else None
                started_at = time.time()
                proc = await asyncio.create_subprocess_exec(
                    bin_path, *child_args, env=env,
                    stdout=_pipe, stderr=_pipe,
                )
                session_meta["child_pid"] = proc.pid
                _write_session_meta(session_root, session_meta)
                meter = _start_usage(provider, run_args, session_dir=session_dir,
                                     pid=proc.pid, started_at=started_at)

                loop = asyncio.get_running_loop()
                installed_signals: list[int] = []

                def _on_term_signal(sig_num: int) -> None:
                    nonlocal terminate_requested
                    if sig_num in (signal.SIGTERM, getattr(signal, "SIGHUP", -1)):
                        terminate_requested = True
                    _forward(proc, sig_num)

                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    try:
                        loop.add_signal_handler(sig, lambda s=sig: _on_term_signal(s))
                    except (NotImplementedError, RuntimeError):
                        continue
                    installed_signals.append(sig)
                if terminate_requested:
                    # Arrived after the pre-spawn check, before the handlers
                    # above: the child never got it.
                    _forward(proc, signal.SIGTERM)

                refresh_wake = asyncio.Event()
                swap_lock = asyncio.Lock()
                swap_disabled_notified: set[str] = set()
                lease_ended_triggered = False

                async def on_swap_needed(health: dict) -> Any:
                    nonlocal lease_ended_triggered, pending_cold_lease_outer
                    slog.event("unhealthy", reason=_session_log.sample(
                        str(health.get("reason") or "unhealthy")), live_swap=live_swap)
                    if cold_swap_active:
                        seen_lease_id = current["lease"]["lease_id"]
                        async with swap_lock:
                            if pending_cold_lease_outer is not None:
                                return STOP_WATCHING
                            if current["lease"]["lease_id"] != seen_lease_id:
                                return True
                            if cold_swaps_done >= max_cold_swaps:
                                log.warning(
                                    "cold swap cap (%d) reached; staying on %s",
                                    max_cold_swaps, current["lease"].get("account"),
                                )
                                return False
                            new_lease = await _acquire_cold_replacement(
                                pool, current["lease"], provider,
                                account=chosen_account,
                                required_model=required_model,
                                lease_gone=bool(health.get("lease_gone")),
                            )
                            if new_lease is None:
                                slog.event("swap", result="deferred",
                                           reason=_session_log.sample(health.get("reason") or "unhealthy"))
                                return False
                            # Store immediately in outer scope so any Ctrl-C /
                            # CancelledError during child shutdown still releases
                            # the replacement lease in `run_session`'s finally.
                            pending_cold_lease_outer = new_lease
                            old_acct = current["lease"].get("account")
                            new_acct = new_lease.get("account")
                            reason_s = (health.get("reason") or "unhealthy")[:80]
                            slog.event(
                                "swap", result="cold_restart",
                                from_account=old_acct, to_account=new_acct,
                                reason=_session_log.sample(reason_s),
                            )
                            _safe_echo(
                                f"[sp-{provider.name}] switching account {old_acct} → {new_acct} "
                                f"via clean restart ({reason_s})…",
                                err=True,
                            )
                            current_task = asyncio.current_task()
                            for t in maintenance:
                                if t is not current_task:
                                    t.cancel()
                            if proc.returncode is None:
                                _forward(proc, signal.SIGTERM)
                                async def _escalate_kill() -> None:
                                    await asyncio.sleep(5.0)
                                    if proc.returncode is None:
                                        with suppress(ProcessLookupError, OSError):
                                            proc.kill()
                                aux.append(asyncio.create_task(
                                    _escalate_kill(),
                                    name=f"sp-{provider.name}-coldkill",
                                ))
                            return STOP_WATCHING
                    if not live_swap:
                        reason_s = (health.get("reason") or "unhealthy")[:80]
                        if health.get("lease_gone") and not swap_enabled:
                            if not lease_ended_triggered:
                                lease_ended_triggered = True
                                slog.event("lease_ended", reason=_session_log.sample(reason_s))
                                _safe_echo(
                                    f"[sp-{provider.name}] lease ended on the pool ({reason_s}); "
                                    "mid-session swap is disabled (--no-swap / SUB_POOL_NO_SWAP) — "
                                    "stopping session.",
                                    err=True,
                                )
                                current_task = asyncio.current_task()
                                for t in maintenance:
                                    if t is not current_task:
                                        t.cancel()
                                if proc.returncode is None:
                                    _forward(proc, signal.SIGTERM)
                            return STOP_WATCHING
                        if not swap_enabled and provider_can_swap:
                            lease_id = current["lease"]["lease_id"]
                            if lease_id not in swap_disabled_notified:
                                swap_disabled_notified.add(lease_id)
                                click.echo(
                                    f"[sp-{provider.name}] account became unhealthy ({reason_s}); "
                                    "mid-session swap is disabled (--no-swap / SUB_POOL_NO_SWAP) — "
                                    f"restart sp-{provider.name} for a fresh account.",
                                    err=True,
                                )
                            if verbose:
                                log.info("swap skipped: disabled by --no-swap / SUB_POOL_NO_SWAP (%s)",
                                         reason_s)
                        elif verbose:
                            log.info("swap skipped: %s can't switch credentials "
                                     "mid-session (%s)", provider.name, reason_s)
                        return False
                    seen_lease_id = current["lease"]["lease_id"]
                    async with swap_lock:
                        if current["lease"]["lease_id"] != seen_lease_id:
                            if verbose:
                                log.info("swap skipped: already moved off %s",
                                         seen_lease_id)
                            return True
                        return await _do_swap(health)

                async def _do_swap(health: dict, model: str | None = None) -> bool:
                    nonlocal pending_cold_lease_outer
                    old_account = current["lease"].get("account")
                    # Hot-swap crossing unbound -> proxied cannot inject
                    # HTTPS_PROXY into an already-running child:
                    #   - For Claude (which has UUID transcript-clone resume),
                    #     escalate to a clean cold-restart so the new account
                    #     never leaks out of the host's direct IP.
                    #   - For Codex (no seamless mid-turn restart without
                    #     losing TUI state or re-running `codex exec`), request
                    #     a same-class unbound replacement; if only proxied
                    #     accounts remain, defer cleanly and advise restarting.
                    if (
                        provider.name == "codex"
                        and egress_proxy is None
                        and not _egress_proxy.egress_disabled_by_env(os.environ)
                    ):
                        fail_reasons: list[str] = []
                        new_lease = await _acquire_cold_replacement(
                            pool, current["lease"], provider,
                            account=chosen_account,
                            required_model=model or required_model,
                            lease_gone=bool(health.get("lease_gone")),
                            require_unbound_egress=True,
                            failure_reason_out=fail_reasons,
                        )
                        if new_lease is None:
                            if "egress_required" in fail_reasons:
                                lease_id = current["lease"]["lease_id"]
                                if lease_id not in swap_disabled_notified:
                                    swap_disabled_notified.add(lease_id)
                                    _safe_echo(
                                        "[sp-codex] account became unhealthy; no unbound replacement "
                                        "available (remaining accounts require an egress proxy) — "
                                        "restart sp-codex to switch safely.",
                                        err=True,
                                    )
                            return False
                        if _egress_proxy.is_valid_egress_payload(new_lease.get("egress")):
                            # Older server ignored `require_unbound_egress`:
                            # never write a proxied account's token into an
                            # unbound process (would leak host IP).
                            with suppress(Exception):
                                await pool.release(new_lease["lease_id"])
                            lease_id = current["lease"]["lease_id"]
                            if lease_id not in swap_disabled_notified:
                                swap_disabled_notified.add(lease_id)
                                _safe_echo(
                                    "[sp-codex] account became unhealthy; replacement requires an "
                                    "egress proxy — restart sp-codex to switch safely.",
                                    err=True,
                                )
                            return False
                        try:
                            await apply_swap_lease(
                                pool, current, new_lease, session_dir, provider,
                            )
                        except NoSwapAvailable as e:
                            if verbose:
                                log.info("swap skipped: %s", e)
                            slog.event("swap", result="none", from_account=old_account,
                                       reason=_session_log.sample(str(e)))
                            return False
                        refresh_wake.set()
                        slog.event("swap", result="ok", from_account=old_account,
                                   reason=_session_log.sample(health.get("reason") or "unhealthy"))
                        return True
                    if (
                        provider.name == "claude"
                        and egress_proxy is None
                        and not _egress_proxy.egress_disabled_by_env(os.environ)
                    ):
                        if pending_cold_lease_outer is not None:
                            return STOP_WATCHING
                        new_lease = await _acquire_cold_replacement(
                            pool, current["lease"], provider,
                            account=chosen_account,
                            required_model=model or required_model,
                            lease_gone=bool(health.get("lease_gone")),
                        )
                        if new_lease is None:
                            return False
                        if pending_cold_lease_outer is not None:
                            with suppress(Exception):
                                await pool.release(new_lease["lease_id"])
                            return STOP_WATCHING
                        if _egress_proxy.is_valid_egress_payload(new_lease.get("egress")):
                            pending_cold_lease_outer = new_lease
                            click.echo(
                                f"[sp-{provider.name}] switching account {old_account} → "
                                f"{new_lease.get('account')} via clean restart (egress proxy required)…",
                                err=True,
                            )
                            current_task = asyncio.current_task()
                            for t in maintenance:
                                if t is not current_task:
                                    t.cancel()
                            if proc.returncode is None:
                                _forward(proc, signal.SIGTERM)
                                async def _escalate_hot_kill() -> None:
                                    await asyncio.sleep(5.0)
                                    if proc.returncode is None:
                                        with suppress(ProcessLookupError, OSError):
                                            proc.kill()
                                aux.append(asyncio.create_task(
                                    _escalate_hot_kill(),
                                    name=f"sp-{provider.name}-hotkill",
                                ))
                            return STOP_WATCHING
                        # Unbound -> unbound: apply via shared swap helper so
                        # same-lease detection, identity-aware credential write,
                        # and write-failure lease cleanup match swap_credentials.
                        try:
                            await apply_swap_lease(
                                pool, current, new_lease, session_dir, provider,
                            )
                        except NoSwapAvailable as e:
                            if verbose:
                                log.info("swap skipped: %s", e)
                            slog.event("swap", result="none", from_account=old_account,
                                       reason=_session_log.sample(str(e)))
                            return False
                        refresh_wake.set()
                        slog.event("swap", result="ok", from_account=old_account,
                                   reason=_session_log.sample(health.get("reason") or "unhealthy"))
                        return True
                    def _cutover_egress(new_lease: dict) -> None:
                        if egress_proxy is None:
                            return
                        if _egress_proxy.is_valid_egress_payload(new_lease.get("egress")):
                            egress_proxy.update_egress(new_lease["egress"], close_tunnels=True)
                        else:
                            # Hot-swap proxied -> unbound: sever existing
                            # keep-alive tunnels on Account A's ISP proxy
                            # and switch local proxy to passthrough.
                            egress_proxy.set_passthrough(True, close_tunnels=True)

                    try:
                        new = await swap_credentials(
                            pool, current, session_dir, provider,
                            account=chosen_account,
                            required_model=model or required_model,
                            on_before_write=_cutover_egress,
                        )
                        refresh_wake.set()
                        if verbose:
                            log.info(
                                "swapped %s → %s (reason: %s)",
                                old_account, new.get("account"),
                                (health.get("reason") or "unhealthy")[:80],
                            )
                        slog.event("swap", result="ok", from_account=old_account,
                                   reason=_session_log.sample(health.get("reason") or "unhealthy"))
                        return True
                    except NoSwapAvailable as e:
                        if verbose:
                            log.info("swap deferred: %s", e)
                        slog.event("swap", result="deferred", message=_session_log.sample(str(e)))
                        return False

                swap_ready.set()

                def _on_egress_update(egress_data: Any) -> None:
                    if egress_proxy is not None and _egress_proxy.is_valid_egress_payload(egress_data):
                        egress_proxy.update_egress(egress_data)

                async def _refresh_now() -> bool:
                    ok = await _refresh_once(
                        pool, current, session_dir, provider, verbose,
                    )
                    if ok:
                        if current["lease"].get("egress") is not None:
                            _on_egress_update(current["lease"].get("egress"))
                        refresh_wake.set()
                    return ok

                async def on_healthy(health: dict) -> None:
                    if "egress" in health:
                        if health["egress"] is None:
                            if egress_proxy is not None:
                                egress_proxy.set_passthrough(True, close_tunnels=True)
                        elif egress_proxy is None and isinstance(health["egress"], dict) and health["egress"].get("required"):
                            # Account started unbound and gained a required static
                            # egress proxy mid-session; route through `on_swap_needed`
                            # so `swap_lock`, `--no-swap`, and cold-swap mode are
                            # respected. Only return early when a swap actually
                            # succeeded/restarted so token-staleness checks keep running.
                            lid_now = current["lease"].get("lease_id")
                            if lid_now not in swap_disabled_notified:
                                slog.event("egress_bound_mid_session")
                                log.warning(
                                    "account %s gained a required egress proxy mid-session; requesting swap",
                                    current["lease"].get("account"),
                                )
                                swapped = await on_swap_needed({"reason": "egress proxy bound mid-session"})
                                if swapped:
                                    return
                                if lid_now is not None:
                                    swap_disabled_notified.add(lid_now)
                        else:
                            _on_egress_update(health["egress"])
                    if token_is_stale(current["lease"], health):
                        slog.event("token_rotated_by_pool")
                        if verbose:
                            log.info("pool rotated %s's token; pulling the "
                                     "current one", current["lease"].get("account"))
                        await _refresh_now()

                refresher = asyncio.create_task(
                    _token_refresh_loop(
                        pool, current, session_dir, provider, verbose,
                        wake=refresh_wake, on_egress=_on_egress_update,
                    ),
                    name=f"sp-{provider.name}-refresh",
                )
                watcher = asyncio.create_task(
                    HealthWatcher(
                        fetch=lambda: pool.health(current["lease"]["lease_id"]),
                        on_unhealthy=on_swap_needed,
                        on_healthy=on_healthy,
                    ).run(),
                    name=f"sp-{provider.name}-health",
                )
                maintenance = [refresher, watcher]

                guard: _cred_guard.CredentialGuard | None = None
                if (provider.inspect_credentials is not None
                        and provider.credential_problem is not None):
                    def _rewrite_credentials() -> None:
                        if not session_dir.is_dir():
                            session_dir.mkdir(parents=True, exist_ok=True)
                            setup_session_dir(home_dir, session_dir, provider)
                        provider.write_credentials(
                            session_dir / provider.cred_filename, current["lease"],
                        )

                    guard = _cred_guard.CredentialGuard(
                        path=session_dir / provider.cred_filename,
                        current=current, provider_name=provider.name,
                        inspect=provider.inspect_credentials,
                        problem=provider.credential_problem,
                        rewrite=_rewrite_credentials,
                        slog=slog, interval_s=_cred_guard.INTERVAL_S,
                    )

                aux: list[asyncio.Task] = []
                pumps: list[asyncio.Task] = []
                last_quota_hit: str | None = None
                quota_reported: set[str] = set()
                last_blocked_hit: tuple[str, str, str] | None = None
                blocked_reported: set[str] = set()
                last_auth_hit: tuple[str, str] | None = None
                last_auth_terminal: bool = False
                auth_reported: set[str] = set()
                if guard is not None:
                    aux.append(asyncio.create_task(
                        guard.run(), name=f"sp-{provider.name}-credguard",
                    ))
                if meter is not None:
                    aux.append(asyncio.create_task(
                        _poll_usage(meter), name=f"sp-{provider.name}-usage",
                    ))
                if (
                    not watch_output
                    and provider.name == "claude"
                    and (provider.quota_exhausted is not None or provider.account_blocked is not None)
                ):
                    def _record_tui_sid(sid: str) -> None:
                        nonlocal observed_sid
                        observed_sid = sid

                    aux.append(asyncio.create_task(
                        _watch_claude_transcript_errors(
                            session_dir,
                            started_at=started_at,
                            current=current,
                            provider=provider,
                            pool=pool,
                            on_swap_needed=on_swap_needed,
                            slog=slog,
                            child_pid=proc.pid,
                            cwd=_cwd(),
                            initial_session_id=extract_cli_session_id(child_args),
                            on_session_id=_record_tui_sid,
                            refresh_now=_refresh_now,
                            verbose=verbose,
                            trigger_swap=(cold_swap_active or live_swap),
                        ),
                        name=f"sp-{provider.name}-tui-transcript-watch",
                    ))
                if watch_output:
                    async def _auth_refresh() -> bool:
                        nonlocal last_auth_hit, last_auth_terminal
                        old_lease_id = current["lease"]["lease_id"]
                        old_token = current["lease"].get("access_token")
                        ok = await _refresh_now()
                        if ok and (
                            current["lease"]["lease_id"] != old_lease_id
                            or (old_token and current["lease"].get("access_token") != old_token)
                        ):
                            # A fresh token actually landed; clear any prior
                            # auth hit so a later unrelated non-zero exit
                            # won't falsely report 401 on this lease.
                            last_auth_hit = None
                            last_auth_terminal = False
                        return ok

                    async def _auth_report(code: str, message: str) -> None:
                        lid = current["lease"]["lease_id"]
                        await pool.report_error(lid, code, message)
                        auth_reported.add(lid)

                    async def _auth_swap(reason: str) -> bool:
                        return bool(await on_swap_needed({"reason": reason}))

                    recovery = _auth_watch.AuthRecovery(
                        refresh=_auth_refresh,
                        report_error=_auth_report,
                        swap=_auth_swap,
                        verbose=verbose,
                    )
                    signals: asyncio.Queue[str] = asyncio.Queue(maxsize=1)
                    blocked_hits: asyncio.Queue[tuple[str, str]] = asyncio.Queue(maxsize=1)

                    def _on_line(line: str) -> None:
                        nonlocal observed_sid, last_blocked_hit, last_auth_hit, last_auth_terminal
                        if cold_swap_active:
                            sid = extract_session_id_from_line(line)
                            if sid is not None:
                                observed_sid = sid
                        blocked: str | None = None
                        if provider.account_blocked is not None:
                            try:
                                blocked = provider.account_blocked(line)
                            except Exception:  # noqa: BLE001
                                blocked = None
                            if blocked:
                                last_blocked_hit = (
                                    current["lease"]["lease_id"], blocked, line,
                                )
                                with suppress(asyncio.QueueFull):
                                    blocked_hits.put_nowait((blocked, line))
                        if not blocked and _auth_watch.looks_like_auth_failure(line):
                            lid = current["lease"]["lease_id"]
                            same_lease = (
                                last_auth_hit is not None and last_auth_hit[0] == lid
                            )
                            last_auth_hit = (lid, line)
                            last_auth_terminal = (
                                (last_auth_terminal and same_lease)
                                or _auth_watch.is_terminal_auth_error_line(line)
                            )
                            slog.event("auth_signal", sample=_session_log.sample(line))
                            with suppress(asyncio.QueueFull):
                                signals.put_nowait(line)
                        if guard is not None and _cred_guard.looks_like_not_logged_in(line):
                            slog.event("child_not_logged_in", sample=_session_log.sample(line))
                            guard.on_child_signal("child_not_logged_in")
                        if meter is not None:
                            try:
                                meter.on_line(line)
                            except Exception as e:  # noqa: BLE001
                                log.debug("usage line hook raised (ignored): %s", e)

                    async def _consume_signals() -> None:
                        while True:
                            sample = await signals.get()
                            before = len(recovery.history)
                            await recovery.on_signal(sample)
                            if len(recovery.history) > before:
                                slog.event("auth_recovery",
                                           steps=recovery.history[before:],
                                           attempts=recovery.actions)

                    maintenance.append(asyncio.create_task(
                        _consume_signals(), name=f"sp-{provider.name}-authrecover",
                    ))
                    aux.append(maintenance[-1])

                    async def _report_blocked() -> None:
                        seen: set[str] = set()
                        while True:
                            code, line = await blocked_hits.get()
                            lease_id = current["lease"]["lease_id"]
                            if lease_id in seen or lease_id in blocked_reported:
                                continue
                            seen.add(lease_id)
                            slog.event("account_blocked", code=code,
                                       sample=_session_log.sample(line))
                            try:
                                await pool.report_error(lease_id, code, line.strip()[:500])
                            except Exception as e:  # noqa: BLE001
                                log.warning("blocked-account report failed: %s", e)
                            else:
                                blocked_reported.add(lease_id)
                            why = ("verification required" if code == ACCOUNT_VERIFICATION_CODE
                                   else "its organization turned off subscription access")
                            await on_swap_needed({
                                "reason": f"upstream blocked the account ({why})"})

                    if provider.account_blocked is not None:
                        maintenance.append(asyncio.create_task(
                            _report_blocked(), name=f"sp-{provider.name}-blocked",
                        ))
                        aux.append(maintenance[-1])

                    _on_out_line = _on_line
                    _on_err_line = _on_line
                    if provider.quota_exhausted is not None and proxy is None:
                        quota_hits: asyncio.Queue[str] = asyncio.Queue(maxsize=1)
                        detect = provider.quota_exhausted

                        def _with_quota(line: str) -> None:
                            nonlocal last_quota_hit
                            _on_line(line)
                            try:
                                hit = detect(line)
                            except Exception:  # noqa: BLE001
                                hit = False
                            if hit:
                                last_quota_hit = line
                                with suppress(asyncio.QueueFull):
                                    quota_hits.put_nowait(line)

                        _on_out_line = _with_quota
                        _on_err_line = _with_quota

                        async def _report_quota() -> None:
                            while True:
                                line = await quota_hits.get()
                                lease_id = current["lease"]["lease_id"]
                                if lease_id in quota_reported:
                                    continue
                                quota_reported.add(lease_id)
                                try:
                                    await pool.report_error(
                                        lease_id, "RateLimit", line.strip()[:500])
                                except Exception as e:  # noqa: BLE001
                                    log.warning("quota report failed: %s", e)
                                    slog.event("quota_reported", result="failed",
                                               **_session_log.error_fields(e))
                                else:
                                    slog.event("quota_reported", result="ok",
                                               sample=_session_log.sample(line))
                                    if verbose:
                                        log.info("reported quota exhaustion on %s",
                                                 current["lease"].get("account"))
                                if cold_swap_active:
                                    await on_swap_needed({"reason": "upstream quota exhausted"})

                        maintenance.append(asyncio.create_task(
                            _report_quota(), name=f"sp-{provider.name}-quota",
                        ))
                        aux.append(maintenance[-1])

                    for stream, sink, hook in (
                        (proc.stdout, _auth_watch.stdout_sink(), _on_out_line),
                        (proc.stderr, _auth_watch.stderr_sink(), _on_err_line),
                    ):
                        if stream is None:
                            continue
                        t = asyncio.create_task(
                            _auth_watch.pump(stream, sink, hook),
                            name=f"sp-{provider.name}-pump",
                        )
                        pumps.append(t)
                        aux.append(t)

                def _on_key_rejected(status: int) -> None:
                    pool.on_key_rejected = None
                    slog.event("key_rejected", status=status)
                    _safe_echo(
                        f"[sp-{provider.name}] API key rejected by the pool "
                        f"({status}) — stopping lease maintenance. The session "
                        f"keeps its current credential until it expires; check "
                        f"the key with `sp-{provider.name} --setup`.",
                        err=True,
                    )
                    for t in maintenance:
                        t.cancel()

                pool.on_key_rejected = _on_key_rejected

                try:
                    exit_code = await proc.wait()
                    slog.event("child_exit", code=exit_code,
                               duration_s=round(time.time() - started_at, 1))
                    # Immediately scrub the leased credential file before any
                    # terminal I/O or post-exit work so a dying tty / signal
                    # cannot leave `.credentials.json` behind on disk (#254).
                    _scrub_credentials(session_dir, provider)
                    if pumps:
                        with suppress(Exception):
                            await asyncio.wait_for(
                                asyncio.gather(*pumps, return_exceptions=True),
                                timeout=5.0,
                            )
                    # If the child exited right after printing a blocked-account,
                    # quota/429, or 401 auth error (common in scripted
                    # `sp-claude -p`), the async watchers (`_report_blocked`,
                    # `_report_quota`, `_consume_signals`) may not have reported
                    # before `finally` cancels `aux` — or `AuthRecovery` may
                    # have paused on a cached same-token refresh while the
                    # child exited non-zero. Drain synchronously here so dead
                    # accounts are immediately cooled/probed and cold-swap can
                    # recover cleanly onto a healthy account.
                    if (
                        last_blocked_hit is not None
                        and (exit_code != 0 or last_blocked_hit[2].lstrip().startswith("{"))
                    ):
                        hit_lease_id, blocked_code, blocked_line = last_blocked_hit
                        lease_id = current["lease"]["lease_id"]
                        if hit_lease_id == lease_id:
                            if lease_id not in blocked_reported:
                                slog.event("account_blocked", code=blocked_code,
                                           sample=_session_log.sample(blocked_line))
                                try:
                                    await pool.report_error(
                                        lease_id, blocked_code, blocked_line.strip()[:500],
                                    )
                                except Exception as e:  # noqa: BLE001
                                    log.warning("blocked-account report failed: %s", e)
                                else:
                                    blocked_reported.add(lease_id)
                            if cold_swap_active and pending_cold_lease_outer is None:
                                why = (
                                    "verification required"
                                    if blocked_code == ACCOUNT_VERIFICATION_CODE
                                    else "its organization turned off subscription access"
                                )
                                await on_swap_needed({
                                    "reason": f"upstream blocked the account ({why})",
                                })
                    elif (
                        last_quota_hit is not None
                        and (exit_code != 0 or last_quota_hit.lstrip().startswith("{"))
                    ):
                        lease_id = current["lease"]["lease_id"]
                        if lease_id not in quota_reported:
                            quota_reported.add(lease_id)
                            try:
                                await pool.report_error(
                                    lease_id, "RateLimit", last_quota_hit.strip()[:500],
                                )
                            except Exception as e:  # noqa: BLE001
                                log.warning("quota report failed: %s", e)
                                slog.event("quota_reported", result="failed",
                                           **_session_log.error_fields(e))
                            else:
                                slog.event("quota_reported", result="ok",
                                           sample=_session_log.sample(last_quota_hit))
                        if cold_swap_active and pending_cold_lease_outer is None:
                            await on_swap_needed({"reason": "upstream quota exhausted"})
                    elif (
                        last_auth_hit is not None
                        and (exit_code != 0 or last_auth_terminal)
                    ):
                        hit_lease_id, auth_line = last_auth_hit
                        lease_id = current["lease"]["lease_id"]
                        if hit_lease_id == lease_id:
                            if lease_id not in auth_reported:
                                try:
                                    await pool.report_error(
                                        lease_id, "401", auth_line.strip()[:500],
                                    )
                                except Exception as e:  # noqa: BLE001
                                    log.warning("auth error report failed: %s", e)
                                    slog.event("auth_error_reported", result="failed",
                                               **_session_log.error_fields(e))
                                else:
                                    auth_reported.add(lease_id)
                                    slog.event("auth_error_reported", result="ok",
                                               sample=_session_log.sample(auth_line))
                            if cold_swap_active and pending_cold_lease_outer is None:
                                await on_swap_needed({"reason": "upstream auth failure"})
                    if meter is not None:
                        usage = await _usage.collect(meter.total)
                        if verbose and usage is not None:
                            log.info("session usage: %d in / %d out tokens",
                                     usage["input_tokens"], usage["output_tokens"])
                finally:
                    # Keep SIGHUP and SIGTERM neutralized during cleanup so
                    # credentials are scrubbed and leases released cleanly,
                    # while recording `terminate_requested` so the outer cold-
                    # swap loop exits immediately instead of spawning a new child.
                    neutralize_sigs = {
                        sig for sig in (getattr(signal, "SIGHUP", None), getattr(signal, "SIGTERM", None))
                        if sig is not None
                    }

                    def _mark_terminate(*_: Any) -> None:
                        nonlocal terminate_requested
                        terminate_requested = True

                    for sig in installed_signals:
                        with suppress(NotImplementedError, RuntimeError):
                            loop.remove_signal_handler(sig)
                        if sig not in neutralize_sigs:
                            continue
                        # A plain handler, not the loop's: the loop runs its
                        # handlers only between iterations, and the cold-swap
                        # gap (release, transcript clone, next setup) has long
                        # synchronous stretches, so a SIGTERM there would be
                        # seen only once the next child was already running.
                        # Python runs this one at the next bytecode. Stays in
                        # place until the next child's handlers replace it, or
                        # run_session restores the original.
                        try:
                            signal.signal(sig, _mark_terminate)
                        except (ValueError, OSError):  # not the main thread
                            with suppress(NotImplementedError, RuntimeError):
                                loop.add_signal_handler(sig, _mark_terminate)
                    pool.on_key_rejected = None
                    refresher.cancel()
                    watcher.cancel()
                    for t in aux:
                        t.cancel()
                    for t in (refresher, watcher, *aux):
                        with suppress(asyncio.CancelledError, Exception):
                            await t
                    # Re-scrub after refresher & CredentialGuard have stopped so
                    # neither could have rewritten the file during shutdown.
                    _scrub_credentials(session_dir, provider)
            finally:
                # Ensure the direct child has exited before removing its
                # ephemeral `session_root` (handles abnormal unwind / cancel).
                if proc is not None and proc.returncode is None:
                    _forward(proc, signal.SIGTERM)
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except (asyncio.TimeoutError, TimeoutError):
                        with suppress(ProcessLookupError, OSError):
                            proc.kill()
                        with suppress(Exception):
                            await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except Exception:  # noqa: BLE001
                        pass
                # Stop any transient Claude daemon + handed-off shells BEFORE
                # closing local proxies (a backgrounded daemon inherits
                # HTTPS_PROXY and holds tunnels open to `egress_proxy`) and
                # BEFORE committing or removing `session_root` (#251).
                if provider.name == "claude":
                    _cleanup_claude_transient_daemon(
                        bin_path, session_root, session_dir, slog=slog,
                    )
                elif provider.name == "codex":
                    _cleanup_codex_transient_daemon(
                        bin_path, session_dir, slog=slog,
                    )
                if proxy is not None:
                    with suppress(Exception):
                        await proxy.aclose()
                if mitm is not None:
                    with suppress(Exception):
                        await mitm.aclose()
                if egress_proxy is not None:
                    with suppress(Exception):
                        await egress_proxy.aclose()
                _scrub_credentials(session_dir, provider)
                if provider.name == "codex":
                    cfg_path = session_dir / "config.toml"
                    if _egress_proxy.is_session_private_codex_config(cfg_path):
                        with suppress(OSError):
                            cfg_path.unlink()
                # Inspect this process's private `session_dir` BEFORE merging
                # into shared `home_dir` so concurrent `sp-claude` sessions in
                # the same repository never pick up each other's transcript.
                if (
                    observed_sid is None
                    and pending_cold_lease_outer is not None
                    and provider.name == "claude"
                ):
                    with suppress(Exception):
                        observed_sid = find_latest_claude_session_id(
                            session_dir, since=started_at - 1.0, cwd=_cwd(),
                        )
                preserved: Path | None = None
                with suppress(Exception):
                    preserved = commit_session_to_home(
                        session_dir, home_dir, provider, since=session_since)
                if provider.home_overlay:
                    with suppress(Exception):
                        commit_home_overlay(session_root, real_home,
                                            provider.home_overlay, session_since)
                _cleanup_session_root(session_root, session_dir, provider, preserved)
                if ca_dir is not None:
                    shutil.rmtree(ca_dir, ignore_errors=True)
            return exit_code, observed_sid, started_at

        while True:
            exit_code, observed_sid, run_started_at = await _run_once(
                current_args,
            )
            if pending_cold_lease_outer is None or terminate_requested:
                return 128 - exit_code if exit_code < 0 else exit_code
            # Promote the replacement lease before releasing the old one so the
            # outer finally always cleans up the live lease if anything fails.
            next_lease = pending_cold_lease_outer
            pending_cold_lease_outer = None
            old_lease_id = current["lease"]["lease_id"]
            old_usage = usage
            usage = None
            current["lease"] = next_lease
            await pool.release(old_lease_id, usage=old_usage)
            if terminate_requested:
                return 143

            if provider.name == "claude":
                # Clone the transcript under a brand-new UUID sessionId so the
                # restarted claude process resumes full conversation history via
                # `--resume <new_uuid>` without `--fork-session` or session linkage.
                old_sid = observed_sid or find_latest_claude_session_id(
                    home_dir, since=run_started_at - 1.0, cwd=_cwd(),
                )
                new_sid = (
                    clone_claude_session_with_new_id(home_dir, old_session_id=old_sid)
                    if old_sid else None
                )
                if terminate_requested:
                    return 143
                known_session_id = new_sid or old_sid
                current_args = build_claude_cold_resume_args(
                    prompt_args, new_sid, scripted=not interactive,
                )
            else:
                if terminate_requested:
                    return 143
                current_args = prompt_args
            cold_swaps_done += 1
    except _egress_proxy.EgressRequiredError as e:
        slog.event("egress_required_error", message=_session_log.sample(str(e)))
        _safe_echo(f"[sp-{provider.name}] {e}", err=True)
        return 2
    except BaseException as e:
        slog.event("session_error", **_session_log.error_fields(e))
        raise
    finally:
        if pending_cold_lease_outer is not None:
            with suppress(Exception):
                await pool.release(pending_cold_lease_outer["lease_id"])
        if current is not None:
            await pool.release(current["lease"]["lease_id"], usage=usage)
            slog.event("released", usage=None if usage is None else {
                k: usage.get(k) for k in ("input_tokens", "output_tokens", "model")})
        if skill_sync_task is not None:
            if not skill_sync_task.done():
                with suppress(asyncio.TimeoutError, TimeoutError, Exception):
                    await asyncio.wait_for(asyncio.shield(skill_sync_task), timeout=0.5)
                if not skill_sync_task.done():
                    skill_sync_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await skill_sync_task
        await pool.aclose()
        _session_log.CURRENT.reset(slog_token)
        if hasattr(signal, "SIGHUP"):
            with suppress(NotImplementedError, RuntimeError):
                asyncio.get_running_loop().remove_signal_handler(signal.SIGHUP)
            if prev_sighup is not None:
                with suppress(ValueError, OSError):
                    signal.signal(signal.SIGHUP, prev_sighup)
        with suppress(NotImplementedError, RuntimeError):
            asyncio.get_running_loop().remove_signal_handler(signal.SIGTERM)
        if prev_sigterm is not None:
            with suppress(ValueError, OSError):
                signal.signal(signal.SIGTERM, prev_sigterm)
        if provider.name in _COLLECTED:
            _sessions.trigger_background_sync()


# Providers whose sessions `sp-sessions` collects (when the person opted in).
_COLLECTED = ("claude", "codex")


def _cwd() -> str | None:
    try:
        return os.getcwd()
    except OSError:
        return None


def _sessions_on_start(provider: str) -> None:
    """With collection on (or auto-enabled on a managed host), snapshot the
    repo before the CLI touches it (the session's start state; see
    _sessions.record_wrapper_start). Best-effort."""
    if provider not in _COLLECTED or _sessions.sandbox_reason() is not None:
        return
    try:
        if _sessions.ensure_default_collection() and (cwd := _cwd()):
            _sessions.record_wrapper_start(cwd, provider)
    except Exception as e:  # noqa: BLE001
        log.debug("session start snapshot skipped: %s", e)


def _start_usage(
    provider: CliProvider, args: tuple[str, ...], *, session_dir: Path,
    pid: int, started_at: float,
) -> "_usage.SessionUsage | None":
    """The provider's usage collector, started on the spawned child — or None
    when it has none or it fails to start (no report, nothing else lost)."""
    if provider.usage is None:
        return None
    try:
        meter = provider.usage(args)
        meter.start(config_dir=session_dir, pid=pid, started_at=started_at,
                    cwd=os.getcwd())
        return meter
    except Exception as e:  # noqa: BLE001
        log.debug("usage collection not started: %s", e)
        return None


async def _poll_usage(meter: "_usage.SessionUsage") -> None:
    while True:
        await asyncio.sleep(_usage.POLL_INTERVAL_S)
        try:
            meter.poll()
        except Exception as e:  # noqa: BLE001
            log.debug("usage poll raised (ignored): %s", e)


def _forward(proc: asyncio.subprocess.Process, sig: int) -> None:
    with suppress(ProcessLookupError, OSError):
        proc.send_signal(sig)


async def _refresh_once(
    pool: PoolHTTP, current: dict, session_dir: Path,
    provider: CliProvider, verbose: bool,
) -> bool:
    """Refresh access_token once. Returns True iff the new token was
    persisted; False if the call failed OR a concurrent swap rotated
    `current["lease"]` while our POST /token was in flight — in that
    case our refresh is stale and writing it would clobber the swap's
    credentials file with the (now-cooled) prior account's token.
    """
    old_lease_id = current["lease"]["lease_id"]
    prev_token = current["lease"].get("access_token")
    try:
        new = await pool.refresh_token(old_lease_id)
    except Exception as e:  # noqa: BLE001
        if verbose:
            log.info("token refresh failed: %s", e)
        _session_log.emit("token_refresh", result="failed",
                          **_session_log.error_fields(e))
        return False
    if current["lease"]["lease_id"] != old_lease_id:
        if verbose:
            log.info("token refresh dropped (lease swapped during refresh)")
        _session_log.emit("token_refresh", result="dropped_swapped")
        return False
    merged = {**current["lease"], **new}
    try:
        provider.write_credentials(session_dir / provider.cred_filename, merged)
    except Exception as e:  # noqa: BLE001
        if verbose:
            log.info("credential write after token refresh failed: %s", e)
        _session_log.emit("token_refresh", result="write_failed",
                          **_session_log.error_fields(e))
        return False
    current["lease"] = merged
    new_token = merged.get("access_token")
    if new_token and new_token != prev_token:
        current["token_rotated_at"] = time.time()
        current["token_rotated_lease_id"] = old_lease_id
    _session_log.emit(
        "token_refresh", result="ok",
        expires_in_s=round(float(merged.get("token_expires_at") or 0) - time.time()),
    )
    if verbose:
        log.info("token refreshed (expires_at=%s)",
                 merged.get("token_expires_at"))
    return True


async def _token_refresh_loop(
    pool: PoolHTTP, current: dict, session_dir: Path,
    provider: CliProvider, verbose: bool,
    *, wake: "asyncio.Event | None" = None,
    slack_s: float | None = None, min_sleep_s: float = 60.0,
    fallback_s: float = 50 * 60,
    on_egress: Callable[[Any], None] | None = None,
) -> None:
    """Rotate access_token via the pool BEFORE it expires.

    Anthropic access tokens live only ~1h and the leased bundle is
    sanitized (refreshToken=""), so the spawned CLI can't self-refresh —
    the pool is the sole refresher, and the running `claude` re-reads the
    rewritten .credentials.json across requests (see _swap.py).

    The catch that broke this: a leased token is NOT freshly minted. The
    pool only re-mints at seal time when under `slack_s` of life remains,
    so a lease can hand out a token with as little as ~10min left. The old
    fixed 50-min cadence therefore fired long AFTER such a token had
    already died mid-session → an unrecoverable 401 (the exact failure
    users hit). So anchor every sleep to the token's ACTUAL expiry
    (mirrors PooledClient._poll_loop), and let a swap wake us to re-anchor
    against the replacement token — which may itself be short-lived.

    See `_refresh_once` for the concurrent-swap race-safety guard.
    """
    if wake is None:
        wake = asyncio.Event()  # never set → wait_for always times out
    while True:
        exp = float(current["lease"].get("token_expires_at") or 0.0)
        # Shared with both SDK poll loops (see _shared.next_refresh_sleep) so the
        # three schedulers can't drift again. A refresh that FAILS leaves exp
        # near-now, so the min_sleep_s floor makes us retry every min_sleep_s
        # until it lands — or the token dies, at which point a genuinely-dead
        # refresh_token has already flipped the account INVALID and the health
        # watcher swaps us off it.
        sleep_s = next_refresh_sleep(
            exp, time.time(),
            slack_s=(provider.refresh_slack_s if slack_s is None else slack_s),
            min_sleep_s=min_sleep_s, fallback_s=fallback_s,
        )
        try:
            await asyncio.wait_for(wake.wait(), timeout=sleep_s)
        except asyncio.TimeoutError:
            # A swap can land in the same tick the deadline fires (set the
            # wake just after wait_for times out); honor it so we re-anchor
            # to the swapped-in token rather than refreshing a lease the swap
            # already wrote fresh credentials for.
            if wake.is_set():
                wake.clear()
                continue
        except asyncio.CancelledError:
            return
        else:
            # Woken by a swap: current["lease"] already points at the new
            # token (written by swap_credentials); re-anchor without
            # refreshing, since the swap installed fresh credentials.
            wake.clear()
            continue
        ok = await _refresh_once(pool, current, session_dir, provider, verbose)
        if ok and on_egress is not None and current["lease"].get("egress") is not None:
            on_egress(current["lease"].get("egress"))


def _describe_http_error(e: httpx.HTTPStatusError, action: str) -> str:
    try:
        detail = e.response.json()
        if isinstance(detail, dict):
            inner = detail.get("detail")
            if isinstance(inner, dict):
                return (f"[sp] {action} failed ({e.response.status_code}): "
                        f"{inner.get('code')}: {inner.get('message')}")
            if isinstance(inner, str):
                return (f"[sp] {action} failed ({e.response.status_code}): "
                        f"{inner}")
    except Exception:
        pass
    return (f"[sp] {action} failed ({e.response.status_code}): "
            f"{e.response.text[:200]}")
