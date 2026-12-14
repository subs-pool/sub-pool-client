#!/usr/bin/env python3
"""Public split-routing egress sidecar and loopback proxy for `sub-pool`.

Routes Anthropic/Claude domains strictly through the `sub-pool` egress gateway
(fail-closed: never falls back to direct local egress) while sending all other
traffic (`github.com`, `registry.npmjs.org`, `pypi.org`, internal services)
directly or through the host's pre-existing proxy.

Design goals:
- **Zero third-party dependencies, zero internal package imports**: Python
  standard library only, compatible with **Python 3.8+**.
- **Three supported entry points**:
  1. Module CLI: ``python -m sub_pool_client.egress_sidecar --egress-file F``
     (or console script ``sp-egress-sidecar --egress-file F``).
  2. Standalone single-file copy for sandboxes without ``sub-pool-client``
     (including Python 3.8–3.11 images): export via ``--dump-script`` or
     ``standalone_source()`` and run ``python3 egress_sidecar.py --egress-file F``.
  3. In-process Python API: ``LocalEgressProxy``, ``is_valid_egress_payload``,
     ``should_sync_tz``, ``should_sync_locale``.

Egress file contract (``--egress-file``):
- JSON object matching the ``egress`` field returned by ``/credentials/lease``
  and ``/credentials/lease/{id}/health``::

      {
        "gateway_url": "https://egress.example.com",
        "token": "<short-lived-egress-token>",
        "domains": ["anthropic.com", "claude.ai", "claude.com", "datadoghq.com"],
        "tz": "America/New_York",
        "region": "US"
      }

- ``{"passthrough": true}`` switches the proxy into direct / ambient
  passthrough mode (e.g. if an account's egress proxy is unbound mid-session).
  Bare JSON ``null`` is rejected so a buggy caller never disables fail-closed
  silently.
- Outer runners should update the file atomically (write ``.tmp`` then
  ``os.replace``). The sidecar polls file contents (immune to coarse mtime
  container filesystems) and also reloads immediately on ``SIGHUP``. Corrupt /
  transient reads keep the last known good configuration instead of crashing.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from contextlib import suppress
import hmac
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import ssl
import sys
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import unquote, urlsplit

log = logging.getLogger(__name__)

SIDECAR_PROTOCOL_VERSION = 1

DEFAULT_EGRESS_DOMAINS: tuple[str, ...] = (
    "anthropic.com",
    "claude.ai",
    "claude.com",
    "datadoghq.com",
    "browser-intake-datadoghq.com",
    "browser-intake-us3-datadoghq.com",
    "browser-intake-us5-datadoghq.com",
    "browser-intake-eu1-datadoghq.com",
    "sentry.io",
    "statsigapi.net",
    "statsig.com",
)
DEFAULT_CODEX_EGRESS_DOMAINS: tuple[str, ...] = (
    "chatgpt.com",
    "openai.com",
    "oaiusercontent.com",
    "oaistatic.com",
)
DEFAULT_NO_PROXY_ENTRIES: tuple[str, ...] = (
    "localhost",
    "127.0.0.1",
    "::1",
    ".local",
)
# IPv4 private / link-local CIDRs only: do NOT include IPv6 CIDRs (`fc00::/7`,
# `fe80::/10`) because Python `httpx`'s `URLPattern` parser treats them as
# `host:port` and raises `httpx.InvalidURL: Invalid port: ':'` at client init.
DEFAULT_PRIVATE_NO_PROXY_ENTRIES: tuple[str, ...] = (
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "169.254.0.0/16",
)
_CODEX_SHELL_PROXY_EXCLUDES: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SUB_POOL_AMBIENT_*",
)
_AMBIENT_PROXY_RESTORE_KEYS: tuple[str, ...] = (
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "ALL_PROXY",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
)
# Codex CLI defaults `features.system_proxy_fallback = true`, which falls back
# to OS system proxy resolution (returning Direct when no OS proxy is set) on
# bootstrap proxy errors or 5s timeouts. Passing these CLI `-c` overrides
# forces strict fail-closed `HTTPS_PROXY` routing with zero direct-IP leaks.
CODEX_EGRESS_CLI_FLAGS: tuple[str, ...] = (
    "-c",
    "features.system_proxy_fallback=false",
    "-c",
    "features.respect_system_proxy=false",
)
CODEX_EGRESS_CONFIG_MARKER = "# sub-pool: session-private egress config"
_CODEX_EGRESS_FEATURE_KEYS = ("system_proxy_fallback", "respect_system_proxy")
_TOML_TABLE_RE = re.compile(
    r"^\s*(?:\[\[\s*([^\[\]]+?)\s*\]\]|\[\s*([^\[\]]+?)\s*\])\s*(?:#.*)?$"
)
_TOML_FEATURES_INLINE_RE = re.compile(r"^(\s*features\s*=\s*\{)(.*?)(\}\s*(?:#.*)?)$")
_TOML_PROFILE_FEATURES_RE = re.compile(
    r'^(?:profiles\s*\.\s*(?:"[^"]+"|\'[^\']+\'|[^.\s]+)\s*\.\s*features)$'
)
_TOML_PROFILE_RE = re.compile(
    r'^(?:profiles\s*\.\s*(?:"[^"]+"|\'[^\']+\'|[^.\s]+))$'
)
_TOML_QUOTED_FEATURES_RE = re.compile(r'^(?:"features"|\'features\')$')
_CODEX_EGRESS_MINIMAL_CONFIG = (
    CODEX_EGRESS_CONFIG_MARKER
    + "\n[features]\n"
    + "system_proxy_fallback = false\n"
    + "respect_system_proxy = false\n"
)


def _split_toml_inline_entries(body: str) -> list[str]:
    """Split a TOML inline table body on top-level commas (respecting quotes/braces)."""
    parts: list[str] = []
    buf: list[str] = []
    in_quote: str | None = None
    escaped = False
    depth = 0
    for ch in body:
        if in_quote:
            buf.append(ch)
            if in_quote == '"' and not escaped and ch == "\\":
                escaped = True
                continue
            if ch == in_quote and not escaped:
                in_quote = None
            escaped = False
            continue
        if ch in ('"', "'"):
            in_quote = ch
            buf.append(ch)
        elif ch in ("{", "["):
            depth += 1
            buf.append(ch)
        elif ch in ("}", "]"):
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _strip_codex_feature_key_re(key: str) -> str:
    return r'^(?:"' + re.escape(key) + r'"|\'' + re.escape(key) + r'\'|' + re.escape(key) + r')\s*='


def _load_toml_module():
    try:
        import tomllib as toml_mod  # type: ignore[import-not-found]
        return toml_mod
    except ImportError:
        try:
            import tomli as toml_mod  # type: ignore[import-not-found,no-redef]
            return toml_mod
        except ImportError:
            return None


def _toml_key(k: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", k):
        return k
    return json.dumps(k)


def _toml_value(v: Any) -> str | None:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        rendered: list[str] = []
        for item in v:
            r = _toml_value(item)
            if r is None:
                return None
            rendered.append(r)
        return "[" + ", ".join(rendered) + "]"
    if isinstance(v, dict):
        pairs: list[str] = []
        for dk, dv in v.items():
            rv = _toml_value(dv)
            if rv is None:
                return None
            pairs.append(f"{_toml_key(str(dk))} = {rv}")
        return "{ " + ", ".join(pairs) + " }"
    return None


def _extract_ambient_proxy_restore_map(
    ambient_proxy_env: Mapping[str, str] | None,
) -> dict[str, str]:
    """Extract non-empty host proxy vars (never our own local sidecar URL)
    so Codex `[shell_environment_policy.set]` restores the user's original
    host proxy inside agent shell commands."""
    if ambient_proxy_env is None:
        return {}
    clean = strip_nested_egress_proxy_env(ambient_proxy_env)
    restored: dict[str, str] = {}
    for k in _AMBIENT_PROXY_RESTORE_KEYS:
        v = (clean.get(k) or "").strip()
        if v:
            restored[k] = v
    return restored


def _merge_codex_shell_env_policy(
    existing_policy: Mapping[str, Any] | None,
    *,
    ambient_proxy_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Merge proxy-isolation excludes (and optional ambient host proxy restore)
    into a Codex `shell_environment_policy` table without losing user settings."""
    merged: dict[str, Any] = dict(existing_policy) if isinstance(existing_policy, Mapping) else {}

    raw_excl = merged.get("exclude")
    excl_list: list[str] = [str(x) for x in raw_excl] if isinstance(raw_excl, list) else []
    seen_excl = {x.lower() for x in excl_list}
    for pat in _CODEX_SHELL_PROXY_EXCLUDES:
        if pat.lower() not in seen_excl:
            excl_list.append(pat)
            seen_excl.add(pat.lower())
    merged["exclude"] = excl_list

    inherit_mode = str(merged.get("inherit") or "all").strip().lower()
    restore_map = _extract_ambient_proxy_restore_map(ambient_proxy_env)
    if restore_map and inherit_mode != "none":
        raw_set = merged.get("set")
        set_map: dict[str, Any] = dict(raw_set) if isinstance(raw_set, Mapping) else {}
        existing_set_lower = {str(k).lower() for k in set_map}
        for k, v in restore_map.items():
            if k.lower() not in existing_set_lower:
                set_map[k] = v
        if set_map:
            merged["set"] = set_map

    return merged


def _render_shell_environment_policy_toml(policy: Mapping[str, Any]) -> str:
    lines: list[str] = ["[shell_environment_policy]"]
    subtables: list[tuple[str, Mapping[str, Any]]] = []
    for k, v in policy.items():
        if isinstance(v, Mapping):
            subtables.append((str(k), v))
            continue
        rv = _toml_value(v)
        if rv is not None:
            lines.append(f"{_toml_key(str(k))} = {rv}")
    for sub_k, sub_v in subtables:
        if not sub_v:
            continue
        lines.append("")
        lines.append(f"[shell_environment_policy.{_toml_key(sub_k)}]")
        for dk, dv in sub_v.items():
            rv = _toml_value(dv)
            if rv is not None:
                lines.append(f"{_toml_key(str(dk))} = {rv}")
    return "\n".join(lines)


def _toml_bracket_delta(line: str) -> int:
    """Net change in `[`/`]` and `{`/`}` depth outside TOML strings/comments."""
    delta = 0
    in_quote: str | None = None
    escaped = False
    for ch in line:
        if in_quote:
            if in_quote == '"' and not escaped and ch == "\\":
                escaped = True
                continue
            if ch == in_quote and not escaped:
                in_quote = None
            escaped = False
            continue
        if ch == "#":
            break
        if ch in ('"', "'"):
            in_quote = ch
        elif ch in ("[", "{"):
            delta += 1
        elif ch in ("]", "}"):
            delta -= 1
    return delta


def _strip_shell_environment_policy_toml(toml_text: str) -> str:
    """Remove any existing top-level `shell_environment_policy` keys/tables so a
    cleanly merged `[shell_environment_policy]` block can be appended."""
    lines = toml_text.splitlines()
    out: list[str] = []
    current_table: str | None = None
    in_sep_table = False
    multiline_delim: str | None = None
    skip_bracket_depth = 0

    sep_tbl_re = re.compile(
        r'^(?:shell_environment_policy|"shell_environment_policy"|\'shell_environment_policy\')(?:\s*\.|$)'
    )
    sep_key_re = re.compile(
        r'^(?:shell_environment_policy|"shell_environment_policy"|\'shell_environment_policy\')\s*(?:=|\.)'
    )

    for line in lines:
        if multiline_delim is not None:
            if not in_sep_table and skip_bracket_depth <= 0:
                out.append(line)
            if line.count(multiline_delim) % 2 == 1:
                multiline_delim = None
            continue
        if skip_bracket_depth > 0:
            skip_bracket_depth += _toml_bracket_delta(line)
            continue
        for delim in ('"""', "'''"):
            if delim in line and line.count(delim) % 2 == 1:
                multiline_delim = delim
                break
        if multiline_delim is not None:
            if not in_sep_table:
                out.append(line)
            continue

        m_tbl = _TOML_TABLE_RE.match(line)
        if m_tbl is not None:
            is_array_table = m_tbl.group(1) is not None
            tbl_name = (m_tbl.group(1) if is_array_table else m_tbl.group(2)).strip()
            current_table = tbl_name
            in_sep_table = bool(sep_tbl_re.match(tbl_name))
            if not in_sep_table:
                out.append(line)
            continue

        if in_sep_table:
            continue

        if current_table is None and sep_key_re.match(line.lstrip()):
            depth = _toml_bracket_delta(line)
            if depth > 0:
                skip_bracket_depth = depth
            continue

        out.append(line)

    return "\n".join(out)


def _build_codex_minimal_config(
    *,
    isolate_shell_proxy: bool = True,
    ambient_proxy_env: Mapping[str, str] | None = None,
) -> str:
    if not isolate_shell_proxy:
        return _CODEX_EGRESS_MINIMAL_CONFIG
    policy = _merge_codex_shell_env_policy(None, ambient_proxy_env=ambient_proxy_env)
    return (
        _CODEX_EGRESS_MINIMAL_CONFIG
        + "\n"
        + _render_shell_environment_policy_toml(policy)
        + "\n"
    )


def _codex_egress_config_valid(
    toml_text: str,
    *,
    require_shell_proxy_isolation: bool = False,
) -> bool:
    """Validate patched TOML when `tomllib`/`tomli` is available.

    Ensures the document parses cleanly and enforces both egress flags as
    `False` in `[features]` (and not overridden to `True` in any profile),
    and when `require_shell_proxy_isolation` is set, verifies that
    `[shell_environment_policy].exclude` strips all sidecar proxy vars.
    """
    toml_mod = _load_toml_module()
    if toml_mod is None:
        if '"""' in toml_text or "'''" in toml_text:
            return False
        if re.search(r'(?:system_proxy_fallback|respect_system_proxy)\s*=\s*true', toml_text, re.IGNORECASE):
            return False
        base_ok = (
            "system_proxy_fallback = false" in toml_text
            and "respect_system_proxy = false" in toml_text
        )
        if not base_ok:
            return False
        if require_shell_proxy_isolation:
            return "[shell_environment_policy]" in toml_text and "HTTPS_PROXY" in toml_text
        return True
    try:
        data = toml_mod.loads(toml_text)
    except Exception:  # noqa: BLE001
        return False
    feats = data.get("features")
    if not isinstance(feats, dict):
        return False
    if feats.get("system_proxy_fallback") is not False:
        return False
    if feats.get("respect_system_proxy") is not False:
        return False
    profiles = data.get("profiles")
    if isinstance(profiles, dict):
        for pval in profiles.values():
            if not isinstance(pval, dict):
                continue
            pf = pval.get("features")
            if isinstance(pf, dict):
                if pf.get("system_proxy_fallback") is True or pf.get("respect_system_proxy") is True:
                    return False
    if require_shell_proxy_isolation:
        sep = data.get("shell_environment_policy")
        if not isinstance(sep, dict):
            return False
        excl = sep.get("exclude")
        if not isinstance(excl, list):
            return False
        excl_lower = {str(x).lower() for x in excl}
        if not all(p.lower() in excl_lower for p in _CODEX_SHELL_PROXY_EXCLUDES):
            return False
    return True


def patch_codex_egress_config_toml(
    raw: str,
    *,
    isolate_shell_proxy: bool = True,
    ambient_proxy_env: Mapping[str, str] | None = None,
) -> str:
    """Return a TOML config string enforcing `system_proxy_fallback = false`
    and `respect_system_proxy = false` in `[features]` (and any
    `[profiles.<p>]` / `[profiles.<p>.features]` table), and — when
    `isolate_shell_proxy=True` — configuring `[shell_environment_policy]` so
    agent-spawned shell commands do not inherit `sp-codex`'s local loopback
    proxy env vars (while restoring any pre-existing host ambient proxy).

    Required for Codex's interactive TUI managed `app-server` daemon, which
    reads `$CODEX_HOME/config.toml` and does not inherit `-c` CLI flags.
    Preserves all other user settings cleanly without mutating the source file.
    Validates with `tomllib`/`tomli` and falls back to a minimal fail-closed
    config if the patched document is invalid or misses required invariants.
    """
    lines = raw.splitlines()
    out: list[str] = []
    current_table: str | None = None
    in_features_table = False
    in_profile_table = False
    in_profile_features_table = False
    injected_in_features = False
    handled_inline_features = False
    has_top_level_dotted_features = False
    first_table_out_idx: int | None = None
    multiline_delim: str | None = None

    def _emit_overrides() -> None:
        out.append("system_proxy_fallback = false")
        out.append("respect_system_proxy = false")

    for line in lines:
        if multiline_delim is not None:
            out.append(line)
            if line.count(multiline_delim) % 2 == 1:
                multiline_delim = None
            continue
        if line.strip() == CODEX_EGRESS_CONFIG_MARKER:
            continue
        # Detect entering a multiline string literal before inspecting table headers.
        for delim in ('"""', "'''"):
            if delim in line and line.count(delim) % 2 == 1:
                multiline_delim = delim
                break
        if multiline_delim is not None:
            out.append(line)
            continue

        m_tbl = _TOML_TABLE_RE.match(line)
        if m_tbl is not None:
            if in_features_table and not injected_in_features:
                _emit_overrides()
                injected_in_features = True
            elif in_profile_features_table:
                _emit_overrides()
            if first_table_out_idx is None:
                first_table_out_idx = len(out)
            is_array_table = m_tbl.group(1) is not None
            tbl_name = (m_tbl.group(1) if is_array_table else m_tbl.group(2)).strip()
            current_table = tbl_name
            in_features_table = (not is_array_table) and (
                tbl_name == "features" or bool(_TOML_QUOTED_FEATURES_RE.match(tbl_name))
            )
            in_profile_features_table = (not is_array_table) and bool(
                _TOML_PROFILE_FEATURES_RE.match(tbl_name)
            )
            in_profile_table = (
                (not is_array_table)
                and (not in_profile_features_table)
                and bool(_TOML_PROFILE_RE.match(tbl_name))
            )
            out.append(line)
            continue

        if current_table is None or in_profile_table:
            stripped = line.lstrip()
            # Strip dotted overrides like `features.system_proxy_fallback = true`
            # (both at top-level and inside `[profiles.<name>]`).
            if any(
                re.match(
                    r'^(?:features|"features"|\'features\')\s*\.\s*'
                    + r'(?:"' + re.escape(k) + r'"|\'' + re.escape(k) + r'\'|' + re.escape(k) + r')\s*=',
                    stripped,
                )
                for k in _CODEX_EGRESS_FEATURE_KEYS
            ):
                continue
            if current_table is None and re.match(r'^(?:features|"features"|\'features\')\s*\.[^=#\n]+=', stripped):
                has_top_level_dotted_features = True
            # Handle inline table: `features = { ... }` (top-level or inside `[profiles.<name>]`).
            m_inline = _TOML_FEATURES_INLINE_RE.match(line)
            if m_inline is not None:
                prefix, body, suffix = m_inline.groups()
                parts = _split_toml_inline_entries(body)
                kept = [
                    p for p in parts
                    if not any(
                        re.match(_strip_codex_feature_key_re(k), p)
                        for k in _CODEX_EGRESS_FEATURE_KEYS
                    )
                ]
                if current_table is None:
                    kept.append("system_proxy_fallback = false")
                    kept.append("respect_system_proxy = false")
                    handled_inline_features = True
                out.append(f"{prefix} {', '.join(kept)} {suffix}")
                continue

        if in_features_table or in_profile_features_table:
            stripped = line.lstrip()
            if any(
                re.match(_strip_codex_feature_key_re(k), stripped)
                for k in _CODEX_EGRESS_FEATURE_KEYS
            ):
                continue

        out.append(line)

    if in_features_table and not injected_in_features:
        _emit_overrides()
        injected_in_features = True
    elif in_profile_features_table:
        _emit_overrides()

    if not injected_in_features and not handled_inline_features:
        if has_top_level_dotted_features:
            insert_at = first_table_out_idx if first_table_out_idx is not None else len(out)
            out[insert_at:insert_at] = [
                "features.system_proxy_fallback = false",
                "features.respect_system_proxy = false",
            ]
        else:
            if out and out[-1].strip():
                out.append("")
            out.append("[features]")
            _emit_overrides()

    result = CODEX_EGRESS_CONFIG_MARKER + "\n" + "\n".join(out) + "\n"
    if isolate_shell_proxy:
        existing_sep: Mapping[str, Any] | None = None
        toml_mod = _load_toml_module()
        if toml_mod is not None:
            try:
                parsed_pre = toml_mod.loads(result)
                sep_val = parsed_pre.get("shell_environment_policy")
                if isinstance(sep_val, Mapping):
                    existing_sep = sep_val
            except Exception:  # noqa: BLE001
                return _build_codex_minimal_config(
                    isolate_shell_proxy=True,
                    ambient_proxy_env=ambient_proxy_env,
                )
        stripped_body = _strip_shell_environment_policy_toml(result).rstrip()
        merged_sep = _merge_codex_shell_env_policy(
            existing_sep,
            ambient_proxy_env=ambient_proxy_env,
        )
        result = (
            stripped_body
            + "\n\n"
            + _render_shell_environment_policy_toml(merged_sep)
            + "\n"
        )
    if not _codex_egress_config_valid(result, require_shell_proxy_isolation=isolate_shell_proxy):
        log.warning(
            "codex egress config.toml validation failed after patching; "
            "falling back to minimal fail-closed config",
        )
        return _build_codex_minimal_config(
            isolate_shell_proxy=isolate_shell_proxy,
            ambient_proxy_env=ambient_proxy_env,
        )
    return result


_CODEX_CONFLICT_CONFIG_KEYS: tuple[str, ...] = (
    "features.system_proxy_fallback",
    "features.respect_system_proxy",
    "system_proxy_fallback",
    "respect_system_proxy",
    "chatgpt_base_url",
    "openai_base_url",
)


def extract_codex_cd_arg(args: Sequence[str]) -> Path | None:
    """Return the effective working directory specified by Codex CLI `-C` / `--cd`
    flags (last flag wins), or None when absent."""
    arg_list = list(args)
    found: str | None = None
    i = 0
    while i < len(arg_list):
        a = arg_list[i]
        if a == "--":
            break
        if a in ("-C", "--cd") and i + 1 < len(arg_list):
            found = arg_list[i + 1]
            i += 2
        elif a.startswith("--cd="):
            found = a.split("=", 1)[1]
            i += 1
        elif a.startswith("-C") and len(a) > 2:
            found = a[2:]
            i += 1
        else:
            i += 1
    if not found:
        return None
    return Path(found).expanduser()


def _check_codex_base_url(
    url_val: Any, *, source: str, key_label: str, domains: Sequence[str],
) -> str | None:
    if not isinstance(url_val, str) or not url_val.strip():
        return None
    u = url_val.strip()
    host = (urlsplit(u).hostname or "").lower()
    if not host or not host_matches_egress_domains(host, domains):
        return f"{source} sets {key_label} to non-egress host {u!r}"
    return None


def _scan_codex_config_toml(
    cand: Path,
    *,
    domains: Sequence[str],
    check_proxy_fallback: bool = True,
    cli_profile: str | None = None,
    cli_model_provider: str | None = None,
) -> list[str]:
    """Scan a Codex `config.toml` (project or user) for egress bypass settings.

    Only flags `model_providers.<name>.base_url` when `<name>` is actually
    selected (`model_provider`, active profile's `model_provider`, or CLI
    `-c model_provider=...`) OR explicitly sets `requires_openai_auth = true`,
    so idle local/third-party providers (e.g. Ollama) never block startup.
    """
    try:
        raw = cand.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    found: list[str] = []
    parsed: dict[str, Any] | None = None
    try:
        import tomllib  # Python 3.11+
        loaded = tomllib.loads(raw)
        if isinstance(loaded, dict):
            parsed = loaded
    except ImportError:
        parsed = None
    except Exception:  # noqa: BLE001
        parsed = None

    if parsed is not None:
        if check_proxy_fallback:
            feats = parsed.get("features")
            if isinstance(feats, dict) and (
                feats.get("system_proxy_fallback") is True
                or feats.get("respect_system_proxy") is True
            ):
                found.append(f"{cand} enables system_proxy_fallback/respect_system_proxy")
        for k in ("chatgpt_base_url", "openai_base_url"):
            msg = _check_codex_base_url(parsed.get(k), source=str(cand), key_label=k, domains=domains)
            if msg:
                found.append(msg)

        profs = parsed.get("profiles")
        cfg_profile = parsed.get("profile") if isinstance(parsed.get("profile"), str) else None
        active_profile = cli_profile or cfg_profile
        selected_providers: set[str] = set()
        if cli_model_provider:
            selected_providers.add(cli_model_provider)
        top_mp = parsed.get("model_provider")
        if isinstance(top_mp, str) and top_mp.strip():
            selected_providers.add(top_mp.strip())
        if active_profile and isinstance(profs, dict):
            ap_val = profs.get(active_profile)
            if isinstance(ap_val, dict):
                ap_mp = ap_val.get("model_provider")
                if isinstance(ap_mp, str) and ap_mp.strip():
                    selected_providers.add(ap_mp.strip())

        mp = parsed.get("model_providers")
        if isinstance(mp, dict):
            for pname, pval in mp.items():
                if not isinstance(pval, dict):
                    continue
                if pname not in selected_providers and pval.get("requires_openai_auth") is not True:
                    continue
                msg = _check_codex_base_url(
                    pval.get("base_url"),
                    source=str(cand),
                    key_label=f"model_providers.{pname}.base_url",
                    domains=domains,
                )
                if msg:
                    found.append(msg)

        if isinstance(profs, dict):
            for pname, pval in profs.items():
                if not isinstance(pval, dict):
                    continue
                if check_proxy_fallback:
                    pfeats = pval.get("features")
                    if isinstance(pfeats, dict) and (
                        pfeats.get("system_proxy_fallback") is True
                        or pfeats.get("respect_system_proxy") is True
                    ):
                        found.append(f"{cand} [profiles.{pname}] enables system_proxy_fallback/respect_system_proxy")
                for k in ("chatgpt_base_url", "openai_base_url"):
                    msg = _check_codex_base_url(
                        pval.get(k), source=str(cand), key_label=f"profiles.{pname}.{k}", domains=domains,
                    )
                    if msg:
                        found.append(msg)
                pmp = pval.get("model_providers")
                if isinstance(pmp, dict):
                    prof_sel = set(selected_providers)
                    p_sel_mp = pval.get("model_provider")
                    if isinstance(p_sel_mp, str) and p_sel_mp.strip():
                        prof_sel.add(p_sel_mp.strip())
                    for mp_name, mp_val in pmp.items():
                        if not isinstance(mp_val, dict):
                            continue
                        if mp_name not in prof_sel and mp_val.get("requires_openai_auth") is not True:
                            continue
                        msg = _check_codex_base_url(
                            mp_val.get("base_url"),
                            source=str(cand),
                            key_label=f"profiles.{pname}.model_providers.{mp_name}.base_url",
                            domains=domains,
                        )
                        if msg:
                            found.append(msg)
        return found

    # Regex fallback for Python < 3.11 or malformed TOML
    if check_proxy_fallback and re.search(
        r'(?:system_proxy_fallback|respect_system_proxy)\s*=\s*true', raw, re.IGNORECASE,
    ):
        found.append(f"{cand} enables system_proxy_fallback/respect_system_proxy")
    for m_url in re.finditer(
        r'^\s*(?:chatgpt_base_url|openai_base_url)\s*=\s*["\']([^"\']+)["\']',
        raw,
        re.MULTILINE | re.IGNORECASE,
    ):
        msg = _check_codex_base_url(m_url.group(1), source=str(cand), key_label="base_url", domains=domains)
        if msg:
            found.append(msg)
    return found


def check_codex_egress_conflicts(
    args: Sequence[str],
    *,
    domains: Sequence[str] = DEFAULT_CODEX_EGRESS_DOMAINS,
    cwd: Path | None = None,
    config_files: Sequence[Path] = (),
) -> list[str]:
    """Return human-readable conflict descriptions when CLI `-c`/`--config`
    overrides, project-level `.codex/config.toml`, or user `config.toml` would
    bypass Codex static egress proxy isolation."""
    conflicts: list[str] = []
    cli_profile: str | None = None
    cli_model_provider: str | None = None
    i = 0
    arg_list = list(args)
    while i < len(arg_list):
        a = arg_list[i]
        val: str | None = None
        if a in ("-p", "--profile") and i + 1 < len(arg_list):
            cli_profile = arg_list[i + 1].strip() or None
            i += 2
            continue
        elif a.startswith("--profile="):
            cli_profile = a.split("=", 1)[1].strip() or None
            i += 1
            continue
        elif a in ("-c", "--config") and i + 1 < len(arg_list):
            val = arg_list[i + 1]
            i += 2
        elif a.startswith("--config="):
            val = a.split("=", 1)[1]
            i += 1
        elif a.startswith("-c") and len(a) > 2:
            val = a[2:]
            i += 1
        else:
            i += 1
            continue
        if not val or "=" not in val:
            continue
        raw_k, raw_v = val.split("=", 1)
        key = raw_k.strip().strip('"').strip("'").lower()
        vclean = raw_v.strip().strip('"').strip("'")
        if key == "profile" and vclean:
            cli_profile = vclean
        elif key == "model_provider" and vclean:
            cli_model_provider = vclean
        if key in ("features.system_proxy_fallback", "features.respect_system_proxy") or key.endswith(
            (".features.system_proxy_fallback", ".features.respect_system_proxy")
        ):
            if vclean.lower() != "false":
                conflicts.append(f"CLI override `{raw_k.strip()}={raw_v.strip()}` would re-enable system proxy fallback")
        elif (
            key in ("chatgpt_base_url", "openai_base_url")
            or key.endswith((".chatgpt_base_url", ".openai_base_url"))
            or (key.startswith("model_providers.") and key.endswith(".base_url"))
            or (".model_providers." in key and key.endswith(".base_url"))
        ):
            parsed = urlsplit(vclean)
            host = (parsed.hostname or "").lower()
            if not host or not host_matches_egress_domains(host, domains):
                conflicts.append(f"CLI override `{raw_k.strip()}={raw_v.strip()}` points outside egress allowlist")

    seen_files: set[Path] = set()
    # User/session config files: `write_codex_egress_config` patches out
    # `system_proxy_fallback` / `respect_system_proxy`, so only non-egress
    # base_url overrides remain bypass conflicts there.
    for cfg_path in config_files:
        if cfg_path.is_file():
            try:
                rp = cfg_path.resolve()
            except OSError:
                rp = cfg_path
            if rp not in seen_files:
                seen_files.add(rp)
                conflicts.extend(_scan_codex_config_toml(
                    cfg_path,
                    domains=domains,
                    check_proxy_fallback=False,
                    cli_profile=cli_profile,
                    cli_model_provider=cli_model_provider,
                ))

    effective_cwd = extract_codex_cd_arg(args) or cwd
    if effective_cwd is not None:
        # Walk up to repo root looking for project-level `.codex/config.toml`
        try:
            cur = effective_cwd.resolve()
        except OSError:
            cur = effective_cwd
        for parent in (cur, *cur.parents):
            cand = parent / ".codex" / "config.toml"
            if cand.is_file():
                try:
                    rp = cand.resolve()
                except OSError:
                    rp = cand
                if rp not in seen_files:
                    seen_files.add(rp)
                    conflicts.extend(_scan_codex_config_toml(
                        cand,
                        domains=domains,
                        check_proxy_fallback=True,
                        cli_profile=cli_profile,
                        cli_model_provider=cli_model_provider,
                    ))
            if (parent / ".git").exists():
                break
    return conflicts


def write_codex_egress_config(
    codex_home: Path,
    source_config: Path | None = None,
    *,
    isolate_shell_proxy: bool = True,
    ambient_proxy_env: Mapping[str, str] | None = None,
) -> Path:
    """Write a session-private `config.toml` under `codex_home` disabling
    Codex's fail-open system proxy fallback and (by default) isolating
    agent-spawned shell commands from `sp-codex`'s local loopback proxy env.

    Never writes through a symlink: if `codex_home/config.toml` is a symlink
    to the user's persistent config, reads the existing text, unlinks the
    symlink, and atomically writes a private `0o600` regular file in `codex_home`.
    """
    dst = codex_home / "config.toml"
    raw = ""
    read_from = source_config if (source_config is not None and source_config.is_file()) else (
        dst if dst.is_file() else None
    )
    if read_from is not None:
        with suppress(OSError):
            raw = read_from.read_text(encoding="utf-8")
    patched = patch_codex_egress_config_toml(
        raw,
        isolate_shell_proxy=isolate_shell_proxy,
        ambient_proxy_env=ambient_proxy_env,
    )
    if dst.is_symlink():
        dst.unlink()
    tmp = dst.with_name(f".config.toml.sp-tmp-{os.getpid()}-{secrets.token_hex(4)}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(patched)
        os.replace(tmp, dst)
    except BaseException:
        with suppress(OSError):
            tmp.unlink()
        raise
    return dst


def is_session_private_codex_config(path: Path) -> bool:
    """True if `path` is a session-private Codex `config.toml` written by
    `write_codex_egress_config` (must never be committed back to user home)."""
    if path.name != "config.toml" or path.is_symlink() or not path.is_file():
        return False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            first = f.readline(128)
    except OSError:
        return False
    return first.strip() == CODEX_EGRESS_CONFIG_MARKER
NO_EGRESS_ENV_VAR = "SUB_POOL_NO_EGRESS"
HARBOR_ENV_VAR = "SUB_POOL_HARBOR"
SYNC_TZ_ENV_VAR = "SUB_POOL_EGRESS_SYNC_TZ"
SYNC_LOCALE_ENV_VAR = "SUB_POOL_EGRESS_SYNC_LOCALE"
AMBIENT_PROXY_SAVED_ENV_VAR = "SUB_POOL_AMBIENT_PROXY_SAVED"
AMBIENT_HTTPS_PROXY_ENV_VAR = "SUB_POOL_AMBIENT_HTTPS_PROXY"
AMBIENT_HTTP_PROXY_ENV_VAR = "SUB_POOL_AMBIENT_HTTP_PROXY"
AMBIENT_ALL_PROXY_ENV_VAR = "SUB_POOL_AMBIENT_ALL_PROXY"
AMBIENT_NO_PROXY_ENV_VAR = "SUB_POOL_AMBIENT_NO_PROXY"
SYNCED_TZ_MARKER_ENV_VAR = "SUB_POOL_EGRESS_SYNCED_TZ"
DISABLE_TELEMETRY_ENV_VAR = "SUB_POOL_EGRESS_DISABLE_TELEMETRY"
INHERIT_SHELL_PROXY_ENV_VAR = "SUB_POOL_EGRESS_INHERIT_SHELL_PROXY"


def should_isolate_codex_shell_proxy(env: Mapping[str, str] | None = None) -> bool:
    """Return True unless `SUB_POOL_EGRESS_INHERIT_SHELL_PROXY` opts out.

    By default, `sp-codex` strips its own loopback sidecar proxy variables from
    agent-spawned shell commands via Codex's `[shell_environment_policy]` while
    restoring any pre-existing host ambient proxy. Codex itself still routes
    100% of its OpenAI traffic through the egress gateway.
    """
    src = os.environ if env is None else env
    val = (src.get(INHERIT_SHELL_PROXY_ENV_VAR) or "").strip().lower()
    return val not in ("1", "true", "yes", "on")


def _detect_local_private_no_proxy_entries() -> tuple[str, ...]:
    """Return this host's hostname and non-public (private/loopback/link-local)
    interface IPs without blocking DNS or emitting network packets.

    Used as a universal `NO_PROXY` safeguard so container/sandbox local service
    traffic (e.g. `172.20.x.x` in Python clients that ignore CIDR entries)
    bypasses the local egress sidecar even for CLIs without shell env isolation.
    Public IPs are never returned.
    """
    entries: list[str] = []
    seen: set[str] = set()

    def _add_token(tok: str) -> None:
        t = (tok or "").strip()
        if not t or any(c.isspace() or c == "," for c in t):
            return
        k = t.lower()
        if k not in seen:
            seen.add(k)
            entries.append(t)

    def _add_private_ip(raw_ip: str) -> None:
        s = (raw_ip or "").split("%", 1)[0].strip()
        if not s:
            return
        try:
            addr = ipaddress.ip_address(s)
        except ValueError:
            return
        if addr.is_private or addr.is_loopback or addr.is_link_local:
            _add_token(str(addr))

    hostname = ""
    try:
        hostname = (socket.gethostname() or "").strip()
    except OSError:
        hostname = ""
    if hostname:
        _add_token(hostname)

    # Kernel route table lookup via UDP connect (sends zero packets on the wire).
    for probe_dest in (
        ("192.0.2.1", 1),
        ("10.255.255.255", 1),
        ("172.16.0.1", 1),
        ("192.168.0.1", 1),
    ):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.connect(probe_dest)
                _add_private_ip(sock.getsockname()[0])
            finally:
                sock.close()
        except OSError:
            pass

    # Parse `/etc/hosts` for container-assigned IP matching `hostname` (zero DNS).
    if hostname:
        hn_lower = hostname.lower()
        with suppress(OSError):
            for line in Path("/etc/hosts").read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.split("#", 1)[0].strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) >= 2 and any(alias.lower() == hn_lower for alias in parts[1:]):
                    _add_private_ip(parts[0])

    return tuple(entries)

_LOCALE_ENV_KEYS: tuple[str, ...] = (
    "LC_ALL",
    "LC_CTYPE",
    "LC_TIME",
    "LC_MESSAGES",
    "LC_NUMERIC",
    "LC_MONETARY",
    "LC_COLLATE",
    "LANG",
    "LANGUAGE",
)
_REGION_FALLBACK_TZ: dict[str, str] = {
    "US": "America/New_York", "CA": "America/Toronto", "MX": "America/Mexico_City",
    "GB": "Europe/London", "UK": "Europe/London", "IE": "Europe/Dublin",
    "DE": "Europe/Berlin", "FR": "Europe/Paris", "NL": "Europe/Amsterdam",
    "SE": "Europe/Stockholm", "CH": "Europe/Zurich", "ES": "Europe/Madrid",
    "IT": "Europe/Rome", "PL": "Europe/Warsaw", "NO": "Europe/Oslo",
    "DK": "Europe/Copenhagen", "FI": "Europe/Helsinki", "AT": "Europe/Vienna",
    "BE": "Europe/Brussels", "PT": "Europe/Lisbon", "CZ": "Europe/Prague",
    "JP": "Asia/Tokyo", "SG": "Asia/Singapore", "KR": "Asia/Seoul",
    "TW": "Asia/Taipei", "VN": "Asia/Ho_Chi_Minh", "TH": "Asia/Bangkok",
    "MY": "Asia/Kuala_Lumpur", "PH": "Asia/Manila", "ID": "Asia/Jakarta",
    "IN": "Asia/Kolkata", "AU": "Australia/Sydney", "NZ": "Pacific/Auckland",
    "BR": "America/Sao_Paulo", "AR": "America/Argentina/Buenos_Aires",
    "CL": "America/Santiago", "CO": "America/Bogota",
    "IL": "Asia/Jerusalem", "AE": "Asia/Dubai", "ZA": "Africa/Johannesburg",
    "TR": "Europe/Istanbul",
}


class EgressRequiredError(RuntimeError):
    """Raised when a leased account requires egress tunneling (required=True)
    but the client disabled egress or received an invalid egress payload."""

_HEADER_TIMEOUT_S = 10.0
_CONNECT_TIMEOUT_S = 15.0
_CLOSE_TIMEOUT_S = 2.0
_HEADER_MAX_BYTES = 16 * 1024
_PIPE_CHUNK_BYTES = 65536
_MIN_POLL_INTERVAL_S = 0.05
_MAX_EGRESS_FILE_BYTES = 64 * 1024

# IANA timezone names belonging to Anthropic-unsupported regions (plus legacy
# tzdata aliases). When a developer's host is set to one of these AND the
# leased account has a bound static egress proxy with `egress.tz`, we
# automatically sync the child process's `TZ` to the proxy's timezone so
# Claude Code's environment matches its exit IP (can still be disabled with
# `SUB_POOL_EGRESS_SYNC_TZ=0`).
UNSUPPORTED_REGION_TIMEZONES: frozenset[str] = frozenset({
    # China Mainland, Hong Kong, Macau
    "asia/shanghai", "asia/chongqing", "asia/chungking", "asia/harbin",
    "asia/kashgar", "asia/urumqi", "asia/hong_kong", "asia/macau", "asia/macao",
    "prc", "hongkong",
    # Russia & Belarus
    "europe/moscow", "europe/kaliningrad", "europe/kirov", "europe/volgograd",
    "europe/astrakhan", "europe/saratov", "europe/ulyanovsk", "europe/samara",
    "asia/yekaterinburg", "asia/omsk", "asia/novosibirsk", "asia/barnaul",
    "asia/tomsk", "asia/novokuznetsk", "asia/krasnoyarsk", "asia/irkutsk",
    "asia/chita", "asia/yakutsk", "asia/khandyga", "asia/vladivostok",
    "asia/ust-nera", "asia/magadan", "asia/sakhalin", "asia/srednekolymsk",
    "asia/kamchatka", "asia/anadyr", "w-su", "europe/minsk",
    # Iran, North Korea, Syria, Cuba, Afghanistan
    "asia/tehran", "iran", "asia/pyongyang", "asia/damascus",
    "america/havana", "cuba", "asia/kabul",
})

# Locale prefixes belonging to Anthropic-unsupported regions. When a developer's
# host uses one of these AND the leased account has a bound egress proxy, we
# normalize LANG/LC_ALL/LANGUAGE to en_US.UTF-8 for the child process so the
# runtime locale does not contradict the proxy's exit country.
UNSUPPORTED_REGION_LOCALES: frozenset[str] = frozenset({
    "zh_cn", "zh_hk", "zh_mo",
    "ru_ru", "be_by",
    "fa_ir", "ko_kp", "ar_sy", "es_cu", "ps_af", "fa_af",
})


def standalone_path() -> Path:
    """Return the path to this self-contained pure-stdlib sidecar script."""
    return Path(__file__).resolve()


def standalone_source() -> str:
    """Return the full source of this self-contained pure-stdlib sidecar script.

    Callers (such as sandbox runners) can inject this single file into any
    Python 3.8+ container and run it directly without installing
    ``sub-pool-client``.
    """
    return standalone_path().read_text(encoding="utf-8")


def is_running_in_container() -> bool:
    """True inside Docker / Podman / Kubernetes containers (even when
    SUB_POOL_HARBOR is not explicitly exported)."""
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return True
    try:
        with open("/proc/1/cgroup", encoding="utf-8", errors="replace") as f:
            cg = f.read()
        if re.search(r"docker|kubepods|containerd|lxc|libpod", cg):
            return True
    except OSError:
        pass
    return False


def is_unsupported_region_locale(raw: str) -> bool:
    """True when a POSIX locale string (e.g. `zh_CN.UTF-8`, `zh_Hans_CN`, `zh_CN:zh`)
    names an Anthropic-unsupported region."""
    s = (raw or "").strip()
    if not s:
        return False
    for part in s.split(":"):
        token = part.split(".", 1)[0].split("@", 1)[0].strip().replace("-", "_").lower()
        if not token:
            continue
        if token in UNSUPPORTED_REGION_LOCALES:
            return True
        # Handle BCP-47 script tags like zh_hans_cn, zh_hant_hk, zh_hans
        pieces = token.split("_")
        if len(pieces) >= 3 and f"{pieces[0]}_{pieces[-1]}" in UNSUPPORTED_REGION_LOCALES:
            return True
        if token in ("zh", "zh_hans", "ru", "be", "fa"):
            return True
    return False


def should_sync_locale(env: Mapping[str, str] | None = None) -> bool:
    """True when the child's locale should be normalized to `en_US.UTF-8`:
    - Explicit `SUB_POOL_EGRESS_SYNC_LOCALE=0/false/no/off` always opts out.
    - Explicit `SUB_POOL_EGRESS_SYNC_LOCALE=1/true/yes/on` always opts in.
    - Hosts whose `LANG`, `LC_ALL`, `LC_CTYPE`, `LC_TIME`, `LC_MESSAGES`,
      `LC_NUMERIC`, `LC_MONETARY`, `LC_COLLATE`, or `LANGUAGE` is in an
      unsupported-region locale (e.g. `zh_CN.UTF-8`, `ru_RU.UTF-8`) default to on.
    """
    src = os.environ if env is None else env
    explicit = (src.get(SYNC_LOCALE_ENV_VAR) or "").strip().lower()
    if explicit in ("0", "false", "no", "off"):
        return False
    if explicit in ("1", "true", "yes", "on"):
        return True
    return any(
        is_unsupported_region_locale(src.get(k) or "")
        for k in _LOCALE_ENV_KEYS
    )


def detect_local_timezone(env: Mapping[str, str] | None = None) -> str:
    """Best-effort IANA timezone name for the current host/process."""
    src = os.environ if env is None else env
    raw_tz = (src.get("TZ") or "").strip()
    if raw_tz:
        cleaned = raw_tz.lstrip(":").strip()
        if cleaned:
            return cleaned
    # macOS (/var/db/timezone/.../zoneinfo/<Area/Loc>) and Linux (/usr/share/zoneinfo/<Area/Loc>)
    try:
        resolved = os.path.realpath("/etc/localtime")
        marker = "zoneinfo/"
        idx = resolved.find(marker)
        if idx >= 0:
            zone = resolved[idx + len(marker):].strip("/")
            if zone and zone not in ("posixrules", "Factory"):
                return zone
    except OSError:
        pass
    # Debian / Ubuntu containers where /etc/localtime is copied rather than symlinked
    try:
        with open("/etc/timezone", encoding="utf-8") as f:
            zone = f.read().strip()
            if zone:
                return zone
    except OSError:
        pass
    return ""


def is_unsupported_region_timezone(tz: str) -> bool:
    norm = (tz or "").strip().lstrip(":").strip().lower()
    if not norm:
        return False
    # Handle explicit tzdata prefixes like "posix/Asia/Shanghai" or "right/Asia/Shanghai"
    for prefix in ("posix/", "right/"):
        if norm.startswith(prefix):
            norm = norm[len(prefix):]
    return norm in UNSUPPORTED_REGION_TIMEZONES


def egress_disabled_by_env(env: Mapping[str, str] | None = None) -> bool:
    src = os.environ if env is None else env
    raw = (src.get(NO_EGRESS_ENV_VAR) or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def is_sp_local_egress_proxy(proxy_url: str | None) -> bool:
    """True when `proxy_url` matches a loopback `LocalEgressProxy` URL
    (`http://sp:<token>@127.0.0.1:<port>` or `localhost` / `[::1]`) created by
    an enclosing `sp-claude` or `sp-egress-sidecar` process."""
    raw = (proxy_url or "").strip()
    if not raw:
        return False
    try:
        parts = urlsplit(raw)
    except ValueError:
        return False
    if (parts.scheme or "").lower() != "http":
        return False
    if (parts.hostname or "").lower().strip("[]") not in ("127.0.0.1", "localhost", "::1"):
        return False
    if not parts.port:
        return False
    return parts.username == "sp" and bool(parts.password)


is_sub_pool_loopback_proxy_url = is_sp_local_egress_proxy


def strip_nested_egress_proxy_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of `env` with any enclosing `sp-claude` loopback
    `LocalEgressProxy` stripped and the host's real ambient proxy restored.

    When an outer `sp-claude` invokes a nested `sp-claude -p` (or `sp-codex`),
    the inner process would otherwise inherit `HTTPS_PROXY=http://sp:...@127.0.0.1:N`
    and chain through (or leak onto) the outer session's proxy and account IP.
    """
    out = dict(env)
    saved = out.get(AMBIENT_PROXY_SAVED_ENV_VAR) == "1"
    has_outer_proxy = any(
        is_sp_local_egress_proxy(out.get(k))
        for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
    )
    if not saved and not has_outer_proxy:
        return out

    amb_https = (out.get(AMBIENT_HTTPS_PROXY_ENV_VAR) or "").strip()
    amb_http = (out.get(AMBIENT_HTTP_PROXY_ENV_VAR) or "").strip()
    amb_all = (out.get(AMBIENT_ALL_PROXY_ENV_VAR) or "").strip()
    amb_no_proxy = (out.get(AMBIENT_NO_PROXY_ENV_VAR) or "").strip()

    for k in (
        AMBIENT_PROXY_SAVED_ENV_VAR,
        AMBIENT_HTTPS_PROXY_ENV_VAR,
        AMBIENT_HTTP_PROXY_ENV_VAR,
        AMBIENT_ALL_PROXY_ENV_VAR,
        AMBIENT_NO_PROXY_ENV_VAR,
    ):
        out.pop(k, None)

    for k in ("HTTPS_PROXY", "https_proxy"):
        if saved or is_sp_local_egress_proxy(out.get(k)):
            if amb_https and not is_sp_local_egress_proxy(amb_https):
                out[k] = amb_https
            else:
                out.pop(k, None)
    for k in ("HTTP_PROXY", "http_proxy"):
        if saved or is_sp_local_egress_proxy(out.get(k)):
            if amb_http and not is_sp_local_egress_proxy(amb_http):
                out[k] = amb_http
            else:
                out.pop(k, None)
    for k in ("ALL_PROXY", "all_proxy"):
        if saved or is_sp_local_egress_proxy(out.get(k)):
            if amb_all and not is_sp_local_egress_proxy(amb_all):
                out[k] = amb_all
            else:
                out.pop(k, None)
    if saved:
        for k in ("NO_PROXY", "no_proxy"):
            if amb_no_proxy:
                out[k] = amb_no_proxy
            else:
                out.pop(k, None)
    return out


strip_parent_sub_pool_proxy_env = strip_nested_egress_proxy_env


def require_egress_or_raise(
    egress: Any,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Decide whether a local egress proxy MUST start for `egress`.

    Returns True when a valid egress payload should be used, False when the
    account has no required egress binding, and raises `EgressRequiredError`
    (fail-closed) when `egress.required` is True yet `SUB_POOL_NO_EGRESS=1`
    is set or the payload is invalid/incomplete.
    """
    if egress is None:
        return False
    is_required = isinstance(egress, Mapping) and egress.get("required") is True
    disabled = egress_disabled_by_env(env)
    valid = is_valid_egress_payload(egress)
    if is_required:
        if disabled:
            raise EgressRequiredError(
                "This leased account requires the sub-pool egress gateway "
                "(egress.required=true); unset SUB_POOL_NO_EGRESS to proceed."
            )
        if not valid:
            raise EgressRequiredError(
                "This leased account requires the sub-pool egress gateway "
                "(egress.required=true) but the server returned an incomplete egress payload."
            )
        return True
    if disabled or not valid:
        return False
    return True


def should_sync_tz(env: Mapping[str, str] | None = None) -> bool:
    """True when the child's `TZ` should match the bound proxy's `egress.tz`:
    - Explicit `SUB_POOL_EGRESS_SYNC_TZ=0/false/no/off` always opts out.
    - Explicit `SUB_POOL_EGRESS_SYNC_TZ=1/true/yes/on` always opts in.
    - Nested sessions whose parent synced TZ (`SUB_POOL_EGRESS_SYNCED_TZ=1`)
      re-sync to their own leased account's `egress.tz`.
    - Harbor sandboxes (`SUB_POOL_HARBOR=1`) default to on.
    - Containers (`/.dockerenv`, `/run/.containerenv`, cgroup) default to on.
    - Hosts whose local timezone is in an unsupported region (e.g.
      `Asia/Shanghai`, `Asia/Hong_Kong`, `Europe/Moscow`) default to on.
    """
    src = os.environ if env is None else env
    explicit = (src.get(SYNC_TZ_ENV_VAR) or "").strip().lower()
    if explicit in ("0", "false", "no", "off"):
        return False
    if explicit in ("1", "true", "yes", "on"):
        return True
    if (src.get(SYNCED_TZ_MARKER_ENV_VAR) or "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    harbor = (src.get(HARBOR_ENV_VAR) or "").strip().lower()
    if harbor not in ("", "0", "false", "no", "off"):
        return True
    if is_running_in_container():
        return True
    return is_unsupported_region_timezone(detect_local_timezone(src))


def strip_egress_from_no_proxy(
    existing: str | None,
    domains: Sequence[str],
) -> str:
    """Remove `*`, catch-all / public-overlapping CIDRs (`0.0.0.0/0`,
    `0.0.0.0/1`, `128.0.0.0/1`, `::/0`, `::/1`), scheme-prefixed hosts, and any
    `NO_PROXY` entry that would let the child bypass the local egress proxy for
    allowlisted domains."""
    kept: list[str] = []
    for raw in (existing or "").split(","):
        t = raw.strip()
        if not t or t == "*":
            continue
        cleaned = t.lower()
        # Strip optional URL scheme prefix (e.g. `http://api.anthropic.com`).
        if "://" in cleaned:
            cleaned = cleaned.split("://", 1)[1].split("/", 1)[0]
        # Drop CIDRs that overlap public/global IP space (including catch-all
        # `0.0.0.0/0`, `::/0`, and split-default VPN CIDRs `0.0.0.0/1`, `128.0.0.0/1`).
        if "/" in cleaned:
            try:
                net = ipaddress.ip_network(cleaned, strict=False)
                if (
                    net.prefixlen == 0
                    or (not net.is_private and not net.is_loopback and not net.is_link_local)
                ):
                    continue
                # Valid private/loopback/link-local CIDR (including IPv6 like fc00::/7)
                # — preserve verbatim without mangling colons.
                kept.append(t)
                continue
            except ValueError:
                pass
        # Strip `:port` only for bracketed IPv6 (`[::1]:8080`) or host:port
        # (single colon); never mangle bare IPv6 literals.
        if cleaned.startswith("["):
            end_b = cleaned.find("]")
            if end_b != -1:
                cleaned = cleaned[1:end_b]
        elif cleaned.count(":") == 1:
            cleaned = cleaned.split(":", 1)[0]
        cleaned = cleaned.strip("[]").lstrip("*").lstrip(".").rstrip(".")
        if not cleaned:
            continue
        if host_matches_egress_domains(cleaned, domains) or any(
            host_in_no_proxy(d, cleaned) or host_in_no_proxy(d, t) for d in domains
        ):
            continue
        kept.append(t)
    return ",".join(kept)


def merge_no_proxy(
    existing: str | None,
    extra: Sequence[str] = DEFAULT_NO_PROXY_ENTRIES,
) -> str:
    items: list[str] = []
    seen: set[str] = set()
    for token in (existing or "").split(","):
        t = token.strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            items.append(t)
    for token in extra:
        t = token.strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            items.append(t)
    return ",".join(items)


def host_in_no_proxy(host: str, no_proxy: str | None) -> bool:
    h = (host or "").strip().lower().rstrip(".").strip("[]")
    if not h or not no_proxy:
        return False
    for raw in no_proxy.split(","):
        entry = raw.strip().lower()
        if not entry:
            continue
        if entry == "*":
            return True
        # Strip optional :port suffix on non-IPv6 entries
        if ":" in entry and not entry.startswith("["):
            entry = entry.split(":", 1)[0]
        entry = entry.strip("[]").rstrip(".")
        if entry.startswith("*."):
            entry = entry[1:]
        if entry.startswith("."):
            if h == entry[1:] or h.endswith(entry):
                return True
        elif h == entry or h.endswith("." + entry):
            return True
    return False


_DNS_HOST_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$"
)


def host_matches_egress_domains(host: str, domains: Sequence[str]) -> bool:
    h = (host or "").strip().lower().rstrip(".")
    if not h or len(h) > 253 or not _DNS_HOST_RE.match(h):
        return False
    try:
        ipaddress.ip_address(h.strip("[]"))
        return False
    except ValueError:
        pass
    for d in domains:
        suffix = (d or "").strip().lower().lstrip("*.").rstrip(".")
        if not suffix:
            continue
        if h == suffix or h.endswith("." + suffix):
            return True
    return False


def _parse_authority(authority: str, default_port: int | None = None) -> tuple[str, int] | None:
    s = authority.strip()
    if not s or "/" in s or any(ch.isspace() for ch in s):
        return None
    if s.startswith("["):
        end = s.find("]")
        if end < 0:
            return None
        host = s[1:end]
        rest = s[end + 1:]
        if not rest:
            if default_port is None:
                return None
            return host, default_port
        if not rest.startswith(":") or not rest[1:].isdigit():
            return None
        port = int(rest[1:])
    elif ":" in s:
        host, port_s = s.rsplit(":", 1)
        if not host or not port_s.isdigit():
            return None
        port = int(port_s)
    else:
        if default_port is None:
            return None
        host, port = s, default_port
    if not host or not (1 <= port <= 65535):
        return None
    return host, port


async def _start_tls_legacy(
    writer: asyncio.StreamWriter,
    ssl_ctx: ssl.SSLContext,
    *,
    server_hostname: str,
    timeout: float,
) -> None:
    """Python 3.8–3.10 `loop.start_tls` upgrade for an existing `StreamWriter`.

    Do NOT call `reader.set_transport(new_transport)`: StreamReader already has
    its transport set and raises AssertionError("Transport already set").
    """
    loop = asyncio.get_running_loop()
    protocol = writer._protocol  # type: ignore[attr-defined]
    transport = writer.transport
    new_transport = await asyncio.wait_for(
        loop.start_tls(transport, protocol, ssl_ctx, server_hostname=server_hostname),
        timeout=timeout,
    )
    writer._transport = new_transport  # type: ignore[attr-defined]
    protocol._transport = new_transport  # type: ignore[attr-defined]
    protocol._over_ssl = True  # type: ignore[attr-defined]


async def _start_tls_compat(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    ssl_ctx: ssl.SSLContext,
    *,
    server_hostname: str,
    timeout: float,
) -> None:
    """Upgrade an existing TCP `StreamWriter` to TLS on Python 3.8+."""
    del reader  # unused; StreamReader keeps reading via protocol callbacks
    if hasattr(writer, "start_tls"):
        await asyncio.wait_for(
            writer.start_tls(ssl_ctx, server_hostname=server_hostname),
            timeout=timeout,
        )
        return
    await _start_tls_legacy(
        writer, ssl_ctx, server_hostname=server_hostname, timeout=timeout,
    )


async def _read_http_head(reader: asyncio.StreamReader) -> bytes:
    buf = bytearray()
    while True:
        chunk = await asyncio.wait_for(reader.read(4096), timeout=_HEADER_TIMEOUT_S)
        if not chunk:
            break
        buf.extend(chunk)
        if b"\r\n\r\n" in buf:
            break
        if len(buf) > _HEADER_MAX_BYTES:
            raise ValueError("HTTP headers too large")
    return bytes(buf)


async def _send_error(
    writer: asyncio.StreamWriter, status: int, reason: str, body: str = "",
) -> None:
    payload = body.encode("utf-8")
    extra = 'Proxy-Authenticate: Basic realm="sub-pool-local"\r\n' if status == 407 else ""
    head = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"{extra}"
        f"Content-Type: text/plain; charset=utf-8\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii")
    with suppress(Exception):
        writer.write(head + payload)
        await writer.drain()


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            chunk = await reader.read(_PIPE_CHUNK_BYTES)
            if not chunk:
                break
            writer.write(chunk)
            await writer.drain()
    except (ConnectionError, OSError, asyncio.CancelledError):
        pass
    finally:
        with suppress(Exception):
            if writer.can_write_eof():
                writer.write_eof()


async def _relay_bidirectional(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    up_reader: asyncio.StreamReader,
    up_writer: asyncio.StreamWriter,
    *,
    drain_grace_s: float = 2.0,
) -> None:
    """Pipe bytes in both directions without hanging on TLS half-close.

    TLS `StreamWriter`s do not support TCP `write_eof()`, so when one peer
    closes, the other direction's `read()` would otherwise block until TCP
    keepalive timeout. Once one side hits EOF, give the reverse direction a
    brief drain window and then cancel it.
    """
    t_up = asyncio.create_task(_pipe(client_reader, up_writer))
    t_dn = asyncio.create_task(_pipe(up_reader, client_writer))
    try:
        done, pending = await asyncio.wait(
            (t_up, t_dn), return_when=asyncio.FIRST_COMPLETED,
        )
        if pending:
            with suppress(asyncio.TimeoutError, TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=drain_grace_s,
                )
            for t in pending:
                if not t.done():
                    t.cancel()
            with suppress(Exception):
                await asyncio.gather(*pending, return_exceptions=True)
        for t in done:
            with suppress(Exception):
                t.result()
    finally:
        for t in (t_up, t_dn):
            if not t.done():
                t.cancel()


async def _http_proxy_connect(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    target_host: str,
    target_port: int,
    *,
    auth_header: str | None = None,
) -> None:
    lines = [
        f"CONNECT {target_host}:{target_port} HTTP/1.1",
        f"Host: {target_host}:{target_port}",
    ]
    if auth_header:
        lines.append(f"Proxy-Authorization: {auth_header}")
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
    await asyncio.wait_for(writer.drain(), timeout=_CONNECT_TIMEOUT_S)

    head = bytearray()
    while b"\r\n\r\n" not in head:
        chunk = await asyncio.wait_for(reader.read(4096), timeout=_CONNECT_TIMEOUT_S)
        if not chunk:
            raise ConnectionError("upstream proxy closed before CONNECT response")
        head.extend(chunk)
        if len(head) > _HEADER_MAX_BYTES:
            raise ConnectionError("upstream proxy response headers too large")
    sep = head.index(b"\r\n\r\n")
    status_line = head[:sep].split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
    parts = status_line.split(None, 2)
    if len(parts) < 2 or not parts[1].isdigit() or int(parts[1]) != 200:
        code = parts[1] if len(parts) >= 2 else "?"
        raise ConnectionError(f"upstream proxy rejected CONNECT ({code})")
    trailing = bytes(head[sep + 4:])
    if trailing:
        reader._buffer[:0] = trailing  # type: ignore[attr-defined]


def _basic_auth_header(username: str | None, password: str | None) -> str | None:
    if username is None and password is None:
        return None
    raw = f"{username or ''}:{password or ''}".encode("utf-8")
    return "Basic " + base64.b64encode(raw).decode("ascii")


def _parse_egress_config(egress: Mapping[str, Any]) -> tuple[str, str, tuple[str, ...], str, str]:
    gateway_url = str(egress.get("gateway_url") or "").strip().rstrip("/")
    token = str(egress.get("token") or "").strip()
    raw_domains = egress.get("domains")
    if isinstance(raw_domains, (list, tuple)) and raw_domains:
        domains = tuple(
            str(d).strip().lower().lstrip("*.").rstrip(".")
            for d in raw_domains
            if str(d).strip()
        )
    else:
        domains = DEFAULT_EGRESS_DOMAINS
    tz = str(egress.get("tz") or "").strip()
    region = str(egress.get("region") or "").strip()
    return gateway_url, token, domains or DEFAULT_EGRESS_DOMAINS, tz, region


def is_valid_egress_payload(egress: Any) -> bool:
    if not isinstance(egress, Mapping):
        return False
    gw = str(egress.get("gateway_url") or "").strip()
    tok = str(egress.get("token") or "").strip()
    return bool(gw and tok)


def parse_egress_file_data(raw_obj: Any) -> tuple[str, Mapping[str, Any] | None]:
    """Parse a JSON value loaded from ``--egress-file``.

    Returns ``("egress", payload_dict)`` or ``("passthrough", None)``.
    Raises ``ValueError`` for malformed, incomplete, or ``null`` payloads so
    an accidental ``null`` write never silently disables fail-closed routing.

    Accepted shapes:
    - Direct ``egress`` object from ``/lease`` or ``/health``:
      ``{"gateway_url": "...", "token": "...", ...}``
    - Explicit passthrough: ``{"passthrough": true}``
    - Wrapper object containing ``"egress"``:
      ``{"egress": {"gateway_url": "...", "token": "..."}}`` or
      ``{"egress": {"passthrough": true}}``
    """
    if not isinstance(raw_obj, Mapping):
        raise ValueError("egress file must contain a JSON object")
    if raw_obj.get("passthrough") is True:
        return "passthrough", None
    if is_valid_egress_payload(raw_obj):
        return "egress", raw_obj
    if "egress" in raw_obj and not raw_obj.get("gateway_url"):
        inner = raw_obj.get("egress")
        if isinstance(inner, Mapping) and inner.get("passthrough") is True:
            return "passthrough", None
        if is_valid_egress_payload(inner):
            return "egress", inner
    raise ValueError("egress payload must include gateway_url and token (or explicit passthrough=true)")


def _format_url_host(host: str) -> str:
    h = (host or "").strip()
    if ":" in h and not h.startswith("["):
        return f"[{h}]"
    return h


def _is_http_proxy_url(raw: str) -> bool:
    if not raw:
        return False
    try:
        return (urlsplit(raw).scheme or "").lower() in ("http", "https")
    except ValueError:
        return False


_CACHED_UTF8_LOCALE: str | None = None


def _list_installed_locales() -> set[str] | None:
    """`locale -a`, normalized (`en_us.utf-8`), or None when it can't run."""
    try:
        import subprocess
        res = subprocess.run(
            ["locale", "-a"], capture_output=True, text=True, timeout=1.5, check=False,
        )
    except Exception:  # noqa: BLE001 — no binary (musl/distroless), timeout
        return None
    if res.returncode != 0:
        return None
    return {
        line.strip().lower().replace("utf8", "utf-8")
        for line in res.stdout.splitlines() if line.strip()
    }


def detect_safe_utf8_locale() -> str:
    """Return an installed neutral UTF-8 locale (`en_US.UTF-8`, else `C.UTF-8`),
    or `""` if neither is installed (avoiding `setlocale` warnings and broken
    ASCII fallback on minimal Debian slim / Alpine containers).

    Cached per process. Only a positive en_US check may skip `locale -a`: stock
    Debian/Ubuntu/Fedora keep en_US.UTF-8 inside `/usr/lib/locale/locale-archive`
    yet also ship a `C.utf8/` directory, so a `C.utf8/` hit alone proves nothing
    about en_US. `LocalEgressProxy.start()` warms this off the event loop."""
    global _CACHED_UTF8_LOCALE
    if _CACHED_UTF8_LOCALE is not None:
        return _CACHED_UTF8_LOCALE
    found = ""
    if sys.platform == "darwin":
        found = "en_US.UTF-8"
    elif os.path.isdir("/usr/lib/locale/en_US.utf8") or os.path.isdir("/usr/lib/locale/en_US.UTF-8"):
        found = "en_US.UTF-8"
    else:
        avail = _list_installed_locales()
        if avail is not None:
            if "en_us.utf-8" in avail:
                found = "en_US.UTF-8"
            elif "c.utf-8" in avail:
                found = "C.UTF-8"
        elif os.path.isdir("/usr/lib/locale/C.UTF-8") or os.path.isdir("/usr/lib/locale/C.utf8"):
            found = "C.UTF-8"
    _CACHED_UTF8_LOCALE = found
    return found


class LocalEgressProxy:
    """Per-session loopback split-routing proxy.

    Usage:
        proxy = LocalEgressProxy(lease["egress"], ambient_env=os.environ)
        await proxy.start()
        env.update(proxy.env_overrides(env, sync_tz=should_sync_tz(env)))
        ...
        proxy.update_egress(health["egress"])
        ...
        await proxy.aclose()
    """

    def __init__(
        self,
        egress: Mapping[str, Any] | None,
        *,
        ambient_env: Mapping[str, str] | None = None,
        ssl_context: ssl.SSLContext | None = None,
        passthrough: bool = False,
        quiet_tunnel_errors: bool = False,
        on_tunnel_error: Callable[[str, int, Exception], None] | None = None,
    ) -> None:
        src = strip_nested_egress_proxy_env(os.environ if ambient_env is None else ambient_env)
        raw_all = (src.get("ALL_PROXY") or src.get("all_proxy") or "").strip()
        http_all = raw_all if _is_http_proxy_url(raw_all) else ""
        self._ambient_all_proxy = raw_all
        self._ambient_https_proxy = (
            src.get("HTTPS_PROXY") or src.get("https_proxy") or http_all or ""
        ).strip()
        self._ambient_http_proxy = (
            src.get("HTTP_PROXY") or src.get("http_proxy") or http_all or ""
        ).strip()
        no_proxy_seen: set[str] = set()
        no_proxy_items: list[str] = []
        for raw_np in (src.get("NO_PROXY"), src.get("no_proxy")):
            if not raw_np:
                continue
            for item in raw_np.split(","):
                tok = item.strip()
                if not tok:
                    continue
                key = tok.lower()
                if key not in no_proxy_seen:
                    no_proxy_seen.add(key)
                    no_proxy_items.append(tok)
        self._ambient_no_proxy = ",".join(no_proxy_items)
        self._ssl_context = ssl_context
        self._quiet_tunnel_errors = bool(quiet_tunnel_errors)
        self._on_tunnel_error = on_tunnel_error
        self._local_secret = secrets.token_urlsafe(24)
        self._expected_auth = "Basic " + base64.b64encode(
            f"sp:{self._local_secret}".encode("utf-8"),
        ).decode("ascii")

        if passthrough:
            self._gateway_url = ""
            self._token = ""
            self._domains = DEFAULT_EGRESS_DOMAINS
            self._tz = ""
            self._region = ""
            self._passthrough = True
        else:
            if not isinstance(egress, Mapping):
                raise ValueError("egress payload must include gateway_url and token")
            gw, tok, domains, tz, region = _parse_egress_config(egress)
            if not gw or not tok:
                raise ValueError("egress payload must include gateway_url and token")
            self._gateway_url = gw
            self._token = tok
            self._domains = domains
            self._tz = tz
            self._region = region
            self._passthrough = False

        self._server: asyncio.AbstractServer | None = None
        self._host: str = "127.0.0.1"
        self._port: int = 0
        self._tasks: set[asyncio.Task[Any]] = set()
        self._egress_tasks: set[asyncio.Task[Any]] = set()

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def proxy_url(self) -> str:
        return f"http://sp:{self._local_secret}@{_format_url_host(self._host)}:{self._port}"

    @property
    def tz(self) -> str:
        return self._tz

    @property
    def region(self) -> str:
        return self._region

    @property
    def domains(self) -> tuple[str, ...]:
        return self._domains

    @property
    def passthrough(self) -> bool:
        return self._passthrough

    def reset_egress_tunnels(self) -> int:
        """Cancel all active tunnels routed to allowlisted egress domains so a
        mid-session account swap cannot reuse an old keep-alive TCP/H2 tunnel
        on the previous account's static ISP proxy."""
        cancelled = 0
        for t in list(self._egress_tasks):
            if not t.done():
                t.cancel()
                cancelled += 1
        return cancelled

    @staticmethod
    def _token_identity(tok: str) -> tuple[Any, Any] | None:
        """Extract unverified `(aid, lid)` claims from an egress token body so
        `update_egress` detects account/lease swaps even on the same gateway URL."""
        if not tok or "." not in tok:
            return None
        body = tok.split(".", 1)[0]
        pad = "=" * (-len(body) % 4)
        try:
            raw = base64.urlsafe_b64decode((body + pad).encode("ascii"))
            obj = json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(obj, dict):
            return None
        return (obj.get("aid"), obj.get("lid"))

    def update_egress(
        self,
        egress: Mapping[str, Any] | None,
        *,
        close_tunnels: bool = False,
    ) -> None:
        """Hot-update `token` (and gateway metadata) without restarting
        the local loopback port or child process. Set `close_tunnels=True`
        when swapping to a different account/proxy to sever keep-alive tunnels."""
        if not is_valid_egress_payload(egress):
            return
        assert egress is not None
        was_passthrough = self._passthrough
        prev_gw = self._gateway_url
        prev_ident = self._token_identity(self._token)
        gw, tok, domains, tz, region = _parse_egress_config(egress)
        new_ident = self._token_identity(tok)
        self._gateway_url = gw
        self._token = tok
        self._domains = domains
        self._passthrough = False
        if tz:
            self._tz = tz
        if region:
            self._region = region
        # Always sever existing allowlisted-domain tunnels when transitioning
        # from direct passthrough -> proxied, switching gateway origins, OR
        # changing `(account_id, lease_id)` (e.g. standalone sidecar SIGHUP
        # reload across an account swap sharing the same gateway URL), while
        # preserving open streams on routine same-lease token renewals.
        identity_changed = (
            prev_ident is not None
            and new_ident is not None
            and prev_ident != new_ident
        )
        if close_tunnels or was_passthrough or (prev_gw and prev_gw != gw) or identity_changed:
            self.reset_egress_tunnels()

    def set_passthrough(self, enabled: bool, *, close_tunnels: bool = False) -> None:
        """Switch to direct/ambient passthrough (e.g. when an account is
        unbound from its egress proxy mid-session)."""
        self._passthrough = bool(enabled)
        if close_tunnels:
            self.reset_egress_tunnels()

    def env_overrides(
        self,
        existing_env: Mapping[str, str],
        *,
        sync_tz: bool = False,
        sync_locale: bool = False,
        disable_telemetry: bool | None = None,
    ) -> dict[str, str]:
        if not self._port:
            raise RuntimeError("LocalEgressProxy.start() must be called before env_overrides()")
        clean_existing = strip_nested_egress_proxy_env(existing_env)
        no_proxy_parts = [p for p in (clean_existing.get("NO_PROXY"), clean_existing.get("no_proxy")) if p]
        raw_no_proxy = ",".join(no_proxy_parts)
        has_ambient_proxy = bool(
            self._ambient_https_proxy or self._ambient_http_proxy or self._ambient_all_proxy
        )
        default_extra: list[str] = list(DEFAULT_NO_PROXY_ENTRIES)
        if not has_ambient_proxy:
            default_extra.extend(DEFAULT_PRIVATE_NO_PROXY_ENTRIES)
        local_safe = strip_egress_from_no_proxy(
            ",".join(_detect_local_private_no_proxy_entries()),
            self._domains,
        )
        if local_safe:
            default_extra.extend(t for t in local_safe.split(",") if t)
        no_proxy = merge_no_proxy(
            strip_egress_from_no_proxy(raw_no_proxy, self._domains),
            extra=default_extra,
        )
        out = {
            "HTTPS_PROXY": self.proxy_url,
            "https_proxy": self.proxy_url,
            "HTTP_PROXY": self.proxy_url,
            "http_proxy": self.proxy_url,
            "ALL_PROXY": "",
            "all_proxy": "",
            "NO_PROXY": no_proxy,
            "no_proxy": no_proxy,
            AMBIENT_PROXY_SAVED_ENV_VAR: "1",
            AMBIENT_HTTPS_PROXY_ENV_VAR: self._ambient_https_proxy,
            AMBIENT_HTTP_PROXY_ENV_VAR: self._ambient_http_proxy,
            AMBIENT_ALL_PROXY_ENV_VAR: self._ambient_all_proxy,
            AMBIENT_NO_PROXY_ENV_VAR: self._ambient_no_proxy,
        }
        if sync_tz:
            effective_tz = self._tz or _REGION_FALLBACK_TZ.get((self._region or "").upper(), "") or "UTC"
            out["TZ"] = effective_tz
            out[SYNCED_TZ_MARKER_ENV_VAR] = "1"
        if sync_locale:
            safe_locale = detect_safe_utf8_locale()
            if safe_locale:
                out["LC_ALL"] = safe_locale
                out["LANG"] = safe_locale
                if existing_env.get("LANGUAGE"):
                    out["LANGUAGE"] = "en_US:en" if safe_locale.startswith("en_") else "C"
                for lc_key in (
                    "LC_CTYPE", "LC_TIME", "LC_MESSAGES", "LC_NUMERIC", "LC_MONETARY", "LC_COLLATE",
                ):
                    if existing_env.get(lc_key):
                        out[lc_key] = safe_locale
        # Telemetry stays ENABLED by default and is routed through the account's
        # static ISP egress proxy (DEFAULT_EGRESS_DOMAINS includes Datadog,
        # Sentry, Statsig) with per-lease isolated CLAUDE_CONFIG_DIR — avoiding
        # the "inference with zero telemetry" relay-pool fingerprint (Iron Rule 4).
        # Callers can still opt in via SUB_POOL_EGRESS_DISABLE_TELEMETRY=1.
        if disable_telemetry is None:
            raw_dt = (existing_env.get(DISABLE_TELEMETRY_ENV_VAR) or "").strip().lower()
            disable_telemetry = (not self._passthrough) and raw_dt in ("1", "true", "yes", "on")
        if disable_telemetry:
            out.setdefault("DISABLE_TELEMETRY", existing_env.get("DISABLE_TELEMETRY") or "1")
            out.setdefault("DISABLE_ERROR_REPORTING", existing_env.get("DISABLE_ERROR_REPORTING") or "1")
        return out

    async def start(self, *, host: str = "127.0.0.1", port: int = 0) -> str:
        if self._server is not None:
            return self.proxy_url
        # `env_overrides` (sync, on the loop) may need it: detect in a thread.
        if _CACHED_UTF8_LOCALE is None:
            await asyncio.to_thread(detect_safe_utf8_locale)
        self._server = await asyncio.start_server(
            self._on_client,
            host=host,
            port=port,
            backlog=128,
        )
        assert self._server.sockets
        sockname = self._server.sockets[0].getsockname()
        self._host = host
        self._port = int(sockname[1])
        return self.proxy_url

    async def aclose(self, *, timeout: float = _CLOSE_TIMEOUT_S) -> None:
        server = self._server
        self._server = None
        if server is not None:
            server.close()
        deadline = time.monotonic() + max(0.0, float(timeout))
        tasks = list(self._tasks)
        for t in tasks:
            t.cancel()
        if tasks:
            remaining = max(0.0, deadline - time.monotonic())
            with suppress(asyncio.TimeoutError, TimeoutError, Exception):
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=remaining,
                )
        if server is not None:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                await asyncio.wait_for(server.wait_closed(), timeout=remaining)
            except (asyncio.TimeoutError, TimeoutError):
                if hasattr(server, "abort_clients"):
                    with suppress(Exception):
                        server.abort_clients()
            except Exception:  # noqa: BLE001
                pass

    def _on_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._server is None:
            writer.close()
            return
        task = asyncio.create_task(self._handle_client(reader, writer))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _is_self_proxy(self, proxy_url: str) -> bool:
        if not proxy_url:
            return False
        if is_sp_local_egress_proxy(proxy_url):
            return True
        if not self._port:
            return False
        parts = urlsplit(proxy_url)
        return (parts.hostname or "") in ("127.0.0.1", "localhost", "::1", self._host) and parts.port == self._port

    async def _open_via_ambient_http_proxy(
        self,
        ambient_url: str,
        target_host: str,
        target_port: int,
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        parts = urlsplit(ambient_url)
        scheme = (parts.scheme or "").lower()
        phost = (parts.hostname or "").strip()
        pport = parts.port or (443 if scheme == "https" else 80)
        if scheme not in ("http", "https") or not phost:
            raise ConnectionError("unsupported ambient proxy scheme")
        ssl_ctx = (self._ssl_context or ssl.create_default_context()) if scheme == "https" else None
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(
                phost,
                pport,
                ssl=ssl_ctx,
                server_hostname=phost if scheme == "https" else None,
            ),
            timeout=_CONNECT_TIMEOUT_S,
        )
        try:
            u = unquote(parts.username) if parts.username is not None else None
            p = unquote(parts.password) if parts.password is not None else None
            await _http_proxy_connect(
                reader, writer, target_host, target_port,
                auth_header=_basic_auth_header(u, p),
            )
            return reader, writer
        except BaseException:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
            raise

    async def _open_gateway_tunnel(
        self, target_host: str, target_port: int,
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Connect to `self._gateway_url` (optionally through ambient HTTPS_PROXY)
        and issue `CONNECT <target_host>:<target_port>` with Bearer `egress_token`."""
        parts = urlsplit(self._gateway_url)
        scheme = (parts.scheme or "").lower()
        gw_host = (parts.hostname or "").strip()
        gw_port = parts.port or (443 if scheme == "https" else 80)
        if scheme not in ("https", "http") or not gw_host:
            raise ConnectionError(f"invalid egress gateway URL: {self._gateway_url!r}")

        use_ambient = (
            bool(self._ambient_https_proxy)
            and not self._is_self_proxy(self._ambient_https_proxy)
            and not host_in_no_proxy(gw_host, self._ambient_no_proxy)
            and urlsplit(self._ambient_https_proxy).scheme.lower() in ("http", "https")
        )
        ssl_ctx = (self._ssl_context or ssl.create_default_context()) if scheme == "https" else None

        if use_ambient:
            reader, writer = await self._open_via_ambient_http_proxy(
                self._ambient_https_proxy, gw_host, gw_port,
            )
            if ssl_ctx is not None:
                try:
                    await _start_tls_compat(
                        reader, writer, ssl_ctx,
                        server_hostname=gw_host,
                        timeout=_CONNECT_TIMEOUT_S,
                    )
                except BaseException:
                    writer.close()
                    with suppress(Exception):
                        await writer.wait_closed()
                    raise
        else:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(
                    gw_host,
                    gw_port,
                    ssl=ssl_ctx,
                    server_hostname=gw_host if ssl_ctx is not None else None,
                ),
                timeout=_CONNECT_TIMEOUT_S,
            )

        try:
            await _http_proxy_connect(
                reader,
                writer,
                target_host,
                target_port,
                auth_header=f"Bearer {self._token}",
            )
            return reader, writer
        except BaseException:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
            raise

    async def _open_non_egress_connect(
        self, target_host: str, target_port: int,
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        ambient = self._ambient_https_proxy or self._ambient_http_proxy
        if (
            ambient
            and not self._is_self_proxy(ambient)
            and not host_in_no_proxy(target_host, self._ambient_no_proxy)
            and urlsplit(ambient).scheme.lower() in ("http", "https")
        ):
            return await self._open_via_ambient_http_proxy(ambient, target_host, target_port)
        return await asyncio.wait_for(
            asyncio.open_connection(target_host, target_port),
            timeout=_CONNECT_TIMEOUT_S,
        )

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
    ) -> None:
        up_writer: asyncio.StreamWriter | None = None
        try:
            try:
                raw = await _read_http_head(reader)
            except (asyncio.TimeoutError, TimeoutError, ValueError, OSError):
                await _send_error(writer, 400, "Bad Request")
                return
            if not raw or b"\r\n\r\n" not in raw:
                return
            sep = raw.index(b"\r\n\r\n")
            head_bytes = raw[:sep]
            trailing = raw[sep + 4:]
            lines = head_bytes.decode("latin-1", errors="replace").split("\r\n")
            req_line = lines[0].split()
            if len(req_line) < 3:
                await _send_error(writer, 400, "Bad Request")
                return
            method, target, version = req_line[0].upper(), req_line[1], req_line[2]

            headers: list[tuple[str, str]] = []
            proxy_auth = ""
            host_hdr = ""
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    kl = k.strip().lower()
                    vs = v.strip()
                    if kl == "proxy-authorization":
                        proxy_auth = vs
                        continue
                    if kl == "proxy-connection":
                        continue
                    if kl == "host":
                        host_hdr = vs
                    headers.append((k.strip(), vs))

            if not proxy_auth or not hmac.compare_digest(proxy_auth, self._expected_auth):
                await _send_error(writer, 407, "Proxy Authentication Required")
                return

            if method == "CONNECT":
                parsed = _parse_authority(target)
                if parsed is None:
                    await _send_error(writer, 400, "Bad Request", "invalid CONNECT target")
                    return
                target_host, target_port = parsed
                cur_task = asyncio.current_task()
                # Register allowlisted-domain tunnels BEFORE opening upstream
                # (including passthrough and in-flight handshakes) so a mid-swap
                # `reset_egress_tunnels()` cancels both active and connecting streams.
                is_egress_tunnel = host_matches_egress_domains(target_host, self._domains)
                if is_egress_tunnel and cur_task is not None:
                    self._egress_tasks.add(cur_task)
                try:
                    if not self._passthrough and is_egress_tunnel:
                        # STRICT FAIL-CLOSED: never fall back to local direct egress.
                        try:
                            up_reader, up_writer = await self._open_gateway_tunnel(
                                target_host, target_port,
                            )
                        except Exception as exc:  # noqa: BLE001
                            if self._on_tunnel_error is not None:
                                with suppress(Exception):
                                    self._on_tunnel_error(target_host, target_port, exc)
                            if self._quiet_tunnel_errors:
                                log.debug(
                                    "egress tunnel failed (fail-closed) for %s:%d: %s",
                                    target_host, target_port, exc,
                                )
                            else:
                                log.warning(
                                    "egress tunnel failed (fail-closed) for %s:%d: %s",
                                    target_host, target_port, exc,
                                )
                            await _send_error(
                                writer, 502, "Bad Gateway",
                                "sub-pool egress gateway unavailable (fail-closed)",
                            )
                            return
                    else:
                        try:
                            up_reader, up_writer = await self._open_non_egress_connect(
                                target_host, target_port,
                            )
                        except Exception as exc:  # noqa: BLE001
                            await _send_error(writer, 502, "Bad Gateway", f"upstream connect failed: {exc}")
                            return

                    writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    await writer.drain()
                    if trailing:
                        up_writer.write(trailing)
                        await up_writer.drain()
                    await _relay_bidirectional(reader, writer, up_reader, up_writer)
                finally:
                    if cur_task is not None:
                        self._egress_tasks.discard(cur_task)
                return

            # Plain HTTP request (e.g. `curl http://...` inside Bash)
            parts = urlsplit(target)
            if parts.scheme.lower() == "http" and parts.hostname:
                target_host = parts.hostname
                target_port = parts.port or 80
                origin_path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
            else:
                parsed = _parse_authority(host_hdr, default_port=80)
                if parsed is None:
                    await _send_error(writer, 400, "Bad Request")
                    return
                target_host, target_port = parsed
                origin_path = target

            if not self._passthrough and host_matches_egress_domains(target_host, self._domains):
                # Never forward plaintext HTTP to Anthropic domains.
                await _send_error(
                    writer, 502, "Bad Gateway",
                    "plaintext HTTP to Anthropic domains is blocked (fail-closed)",
                )
                return

            ambient_http = self._ambient_http_proxy
            use_ambient_http = (
                bool(ambient_http)
                and not self._is_self_proxy(ambient_http)
                and not host_in_no_proxy(target_host, self._ambient_no_proxy)
                and urlsplit(ambient_http).scheme.lower() in ("http", "https")
            )
            try:
                if use_ambient_http:
                    ap = urlsplit(ambient_http)
                    ahost = ap.hostname or ""
                    aport = ap.port or (443 if ap.scheme.lower() == "https" else 80)
                    ssl_ctx = (
                        (self._ssl_context or ssl.create_default_context())
                        if ap.scheme.lower() == "https" else None
                    )
                    up_reader, up_writer = await asyncio.wait_for(
                        asyncio.open_connection(
                            ahost, aport, ssl=ssl_ctx,
                            server_hostname=ahost if ssl_ctx is not None else None,
                        ),
                        timeout=_CONNECT_TIMEOUT_S,
                    )
                    u = unquote(ap.username) if ap.username is not None else None
                    p = unquote(ap.password) if ap.password is not None else None
                    ahdr = _basic_auth_header(u, p)
                    fwd_headers = list(headers)
                    if ahdr:
                        fwd_headers.append(("Proxy-Authorization", ahdr))
                    fwd_target = target
                else:
                    up_reader, up_writer = await asyncio.wait_for(
                        asyncio.open_connection(target_host, target_port),
                        timeout=_CONNECT_TIMEOUT_S,
                    )
                    fwd_headers = list(headers)
                    fwd_target = origin_path
            except Exception as exc:  # noqa: BLE001
                await _send_error(writer, 502, "Bad Gateway", f"upstream HTTP failed: {exc}")
                return

            req_out = [f"{method} {fwd_target} {version}"]
            for k, v in fwd_headers:
                if k.lower() == "connection":
                    continue
                req_out.append(f"{k}: {v}")
            req_out.append("Connection: close")
            up_writer.write(("\r\n".join(req_out) + "\r\n\r\n").encode("latin-1"))
            if trailing:
                up_writer.write(trailing)
            await up_writer.drain()
            await _relay_bidirectional(reader, writer, up_reader, up_writer)
        except Exception as exc:  # noqa: BLE001
            log.debug("local egress proxy error: %s", exc)
        finally:
            if up_writer is not None:
                up_writer.close()
            writer.close()
            if up_writer is not None:
                with suppress(Exception):
                    await up_writer.wait_closed()
            with suppress(Exception):
                await writer.wait_closed()


def _atomic_write_json_0600(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if hasattr(os, "fchmod"):
                os.fchmod(f.fileno(), 0o600)
            f.write(json.dumps(payload, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def _read_egress_file_bytes(path: Path) -> bytes:
    with path.open("rb") as f:
        data = f.read(_MAX_EGRESS_FILE_BYTES + 1)
    if len(data) > _MAX_EGRESS_FILE_BYTES:
        raise ValueError(f"egress file exceeds {_MAX_EGRESS_FILE_BYTES} bytes")
    return data


def _load_egress_bytes(raw_bytes: bytes) -> tuple[str, Mapping[str, Any] | None]:
    data = json.loads(raw_bytes.decode("utf-8"))
    return parse_egress_file_data(data)


def _resolve_sync_flag(mode: str, auto_fn: Any, env: Mapping[str, str]) -> bool:
    m = (mode or "auto").strip().lower()
    if m == "on":
        return True
    if m == "off":
        return False
    return bool(auto_fn(env))


async def _wait_for_initial_egress(
    path: Path,
    *,
    wait_timeout: float,
    poll_interval: float,
) -> tuple[str, Mapping[str, Any] | None, bytes]:
    deadline = time.monotonic() + max(0.0, wait_timeout)
    last_err: Exception | None = None
    while True:
        try:
            raw_bytes = _read_egress_file_bytes(path)
            mode, payload = _load_egress_bytes(raw_bytes)
            return mode, payload, raw_bytes
        except (OSError, ValueError) as exc:
            last_err = exc
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            assert last_err is not None
            raise last_err
        await asyncio.sleep(min(poll_interval, remaining))


async def run_sidecar(
    *,
    egress_file: Path,
    ready_file: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
    poll_interval: float = 2.0,
    wait_timeout: float = 0.0,
    sync_tz: str = "auto",
    sync_locale: str = "auto",
    ambient_env: Mapping[str, str] | None = None,
    ssl_context: ssl.SSLContext | None = None,
    stdout_stream: Any = None,
    parent_pid: int | None = None,
) -> int:
    """Run the file-backed egress sidecar until SIGTERM/SIGINT or parent exit."""
    env_src = os.environ if ambient_env is None else ambient_env
    interval = max(_MIN_POLL_INTERVAL_S, float(poll_interval))

    def _parent_alive() -> bool:
        if parent_pid is None or parent_pid <= 0:
            return True
        try:
            os.kill(parent_pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    try:
        mode, initial_payload, last_raw = await _wait_for_initial_egress(
            egress_file,
            wait_timeout=wait_timeout,
            poll_interval=min(interval, 0.2),
        )
    except Exception as exc:  # noqa: BLE001
        log.error("failed to load egress file %s: %s", egress_file, exc)
        return 2

    if mode == "passthrough":
        proxy = LocalEgressProxy(
            None, ambient_env=env_src, ssl_context=ssl_context, passthrough=True,
        )
    else:
        proxy = LocalEgressProxy(
            initial_payload, ambient_env=env_src, ssl_context=ssl_context,
        )

    await proxy.start(host=host, port=port)
    stop_event = asyncio.Event()
    reload_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    installed_signals: list[int] = []

    def _on_stop() -> None:
        stop_event.set()

    def _on_reload() -> None:
        reload_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _on_stop)
            installed_signals.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    if hasattr(signal, "SIGHUP"):
        try:
            loop.add_signal_handler(signal.SIGHUP, _on_reload)
            installed_signals.append(signal.SIGHUP)
        except (NotImplementedError, RuntimeError, ValueError):
            pass

    try:
        env_map = proxy.env_overrides(
            env_src,
            sync_tz=_resolve_sync_flag(sync_tz, should_sync_tz, env_src),
            sync_locale=_resolve_sync_flag(sync_locale, should_sync_locale, env_src),
        )
        ready_payload: dict[str, Any] = {
            "version": SIDECAR_PROTOCOL_VERSION,
            "pid": os.getpid(),
            "host": proxy.host,
            "port": proxy.port,
            "proxy_url": proxy.proxy_url,
            "passthrough": proxy.passthrough,
            "region": proxy.region,
            "tz": proxy.tz,
            "domains": list(proxy.domains),
            "env": env_map,
        }
        if ready_file is not None:
            _atomic_write_json_0600(ready_file, ready_payload)
        out = sys.stdout if stdout_stream is None else stdout_stream
        out.write(json.dumps(ready_payload, sort_keys=True) + "\n")
        out.flush()

        def _try_reload(*, force: bool) -> None:
            nonlocal last_raw
            try:
                raw_bytes = _read_egress_file_bytes(egress_file)
            except (OSError, ValueError) as exc:
                log.warning("egress file %s unavailable (%s); keeping previous config", egress_file, exc)
                return
            if not force and raw_bytes == last_raw:
                return
            try:
                new_mode, new_payload = _load_egress_bytes(raw_bytes)
            except ValueError as exc:
                log.warning("invalid egress file %s (%s); keeping previous config", egress_file, exc)
                return
            last_raw = raw_bytes
            if new_mode == "passthrough":
                proxy.set_passthrough(True, close_tunnels=True)
                log.info("egress sidecar switched to passthrough mode")
            else:
                proxy.update_egress(new_payload)
                log.info(
                    "egress sidecar reloaded token (region=%s domains=%d)",
                    proxy.region or "-", len(proxy.domains),
                )

        while not stop_event.is_set():
            if not _parent_alive():
                log.info("parent pid %d exited; shutting down egress sidecar", parent_pid)
                break
            stop_task = asyncio.create_task(stop_event.wait())
            reload_task = asyncio.create_task(reload_event.wait())
            try:
                done, pending = await asyncio.wait(
                    (stop_task, reload_task),
                    timeout=interval,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for t in (stop_task, reload_task):
                    if not t.done():
                        t.cancel()
                with suppress(Exception):
                    await asyncio.gather(stop_task, reload_task, return_exceptions=True)

            if stop_event.is_set():
                break
            forced = reload_event.is_set()
            if forced:
                reload_event.clear()
            _try_reload(force=forced)
    finally:
        for sig in installed_signals:
            with suppress(NotImplementedError, RuntimeError, ValueError):
                loop.remove_signal_handler(sig)
        await proxy.aclose()
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sp-egress-sidecar",
        description=(
            "Run a loopback split-routing egress proxy backed by an auto-reloading "
            "egress JSON file (zero third-party dependencies, Python 3.8+)."
        ),
    )
    parser.add_argument(
        "--egress-file",
        default=None,
        help="Path to JSON file containing the sub-pool egress payload (gateway_url + token).",
    )
    parser.add_argument(
        "--ready-file",
        default=None,
        help="Optional path to atomically write readiness JSON (mode 0600) once listening.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Local bind host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Local bind port (default: 0 for an ephemeral port).",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="Seconds between stat checks on --egress-file (default: 2.0).",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=0.0,
        help="Seconds to wait for --egress-file to appear/become valid at startup (default: 0).",
    )
    parser.add_argument(
        "--sync-tz",
        choices=("auto", "on", "off"),
        default="auto",
        help="Whether to emit TZ matching egress.tz in readiness env (default: auto).",
    )
    parser.add_argument(
        "--sync-locale",
        choices=("auto", "on", "off"),
        default="auto",
        help="Whether to normalize unsupported-region locale in readiness env (default: auto).",
    )
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=None,
        help="Optional parent PID watchdog; exit cleanly if this PID disappears.",
    )
    parser.add_argument(
        "--dump-script",
        action="store_true",
        help="Print this self-contained pure-stdlib script to stdout and exit.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose info logging on stderr.",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Only log errors on stderr.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.dump_script:
        sys.stdout.write(standalone_source())
        sys.stdout.flush()
        return 0

    if not args.egress_file:
        parser.error("--egress-file is required (unless --dump-script is passed)")

    level = logging.WARNING
    if args.verbose:
        level = logging.INFO
    elif args.quiet:
        level = logging.ERROR
    logging.basicConfig(
        level=level,
        format="%(asctime)s [egress-sidecar] %(levelname)s: %(message)s",
        stream=sys.stderr,
    )

    try:
        rc = asyncio.run(
            run_sidecar(
                egress_file=Path(args.egress_file),
                ready_file=Path(args.ready_file) if args.ready_file else None,
                host=args.host,
                port=args.port,
                poll_interval=args.poll_interval,
                wait_timeout=args.wait_timeout,
                sync_tz=args.sync_tz,
                sync_locale=args.sync_locale,
                parent_pid=args.parent_pid,
            ),
        )
    except KeyboardInterrupt:
        return 0
    return rc


__all__ = [
    "DEFAULT_EGRESS_DOMAINS",
    "DEFAULT_NO_PROXY_ENTRIES",
    "DEFAULT_PRIVATE_NO_PROXY_ENTRIES",
    "DISABLE_TELEMETRY_ENV_VAR",
    "EgressRequiredError",
    "HARBOR_ENV_VAR",
    "INHERIT_SHELL_PROXY_ENV_VAR",
    "NO_EGRESS_ENV_VAR",
    "SIDECAR_PROTOCOL_VERSION",
    "SYNC_LOCALE_ENV_VAR",
    "SYNC_TZ_ENV_VAR",
    "SYNCED_TZ_MARKER_ENV_VAR",
    "UNSUPPORTED_REGION_LOCALES",
    "UNSUPPORTED_REGION_TIMEZONES",
    "LocalEgressProxy",
    "detect_local_timezone",
    "egress_disabled_by_env",
    "host_in_no_proxy",
    "host_matches_egress_domains",
    "is_running_in_container",
    "is_sub_pool_loopback_proxy_url",
    "is_unsupported_region_locale",
    "is_unsupported_region_timezone",
    "is_valid_egress_payload",
    "main",
    "merge_no_proxy",
    "parse_egress_file_data",
    "require_egress_or_raise",
    "run_sidecar",
    "should_isolate_codex_shell_proxy",
    "should_sync_locale",
    "should_sync_tz",
    "standalone_path",
    "standalone_source",
    "strip_egress_from_no_proxy",
    "strip_parent_sub_pool_proxy_env",
]


if __name__ == "__main__":
    raise SystemExit(main())
