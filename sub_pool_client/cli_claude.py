"""sp-claude — run the `claude` CLI under a credential leased from sub-pool.

    sp-claude                    # interactive REPL, equivalent to bare `claude`
    sp-claude "prompt"           # one-shot
    sp-claude -- /resume         # arguments after `--` go straight to claude

Setup / introspection:

    sp-claude --setup            # one-time wizard, writes ~/.sub-pool/cli.toml
    sp-claude --status           # print current pool URL + last-used account
    sp-claude --account NAME     # bind to a specific pool account
    sp-claude --claude-bin /path # override `claude` binary location
    sp-claude --verbose          # print swap / refresh events to stderr

Unrecognised arguments pass straight through to `claude`, so anything
the upstream CLI accepts works here unchanged. One of them is also
*read* on the way past: `--model` is forwarded to the pool as the
lease's `required_model`, so accounts whose weekly sub-cap for that
model is already spent get skipped at pick time instead of handing you
an immediate 429. The flag still reaches `claude` untouched.

That read is conservative, not a second argument parser: where the
model can't be determined without knowing claude's option table — after
a `--`, or when `--model` might be the value of the flag before it —
nothing is declared and the lease goes unfiltered, which is simply the
behaviour from before this existed.

While the session is alive the credentials file in `CLAUDE_CONFIG_DIR`
is kept current — token rotations and mid-session account swaps
happen transparently in the background.

When it ends, the lease release reports what the session consumed:
from claude's result lines when stdout is `--output-format json` /
`stream-json`, otherwise from the session's own transcripts (see
`_usage`).
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import click

from sub_pool_client._cli_core import (
    SP_ROOT, run_add_key, run_keys_menu, run_remove_key, run_set_default_key, run_session, run_setup, run_status, run_whoami, run_capacity,
)
from sub_pool_client._cli_provider import CLAUDE


_DOCTOR_TELEMETRY_VARS = (
    "DISABLE_TELEMETRY",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
    "CLAUDE_CODE_ATTRIBUTION_HEADER",
    "DISABLE_ERROR_REPORTING",
)
_TRACE_URL = "https://claude.ai/cdn-cgi/trace"


def _probe_trace(ip_flag: str) -> tuple[str | None, str | None, str | None]:
    """Fetch Cloudflare trace over `-4` or `-6`. Returns `(ip, loc, err)`."""
    try:
        proc = subprocess.run(
            ["curl", ip_flag, "-sS", "--max-time", "5", _TRACE_URL],
            capture_output=True, text=True, check=False, timeout=7,
        )
    except FileNotFoundError:
        return None, None, "curl not found"
    except subprocess.TimeoutExpired:
        return None, None, "timeout"
    except OSError as e:
        return None, None, str(e)
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        return None, None, err[-1] if err else f"exit {proc.returncode}"
    fields: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            fields[k.strip()] = v.strip()
    return fields.get("ip"), fields.get("loc"), None


def _doctor(*, network: bool = False) -> None:
    """Inspect local configuration without opening a lease or printing values."""
    names = (
        *CLAUDE.bypass_env_vars,
        *_DOCTOR_TELEMETRY_VARS,
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    )

    def show(label: str, env: dict) -> None:
        found = sorted({k.upper() for k in env if k.upper() in names and env[k]})
        click.echo(f"{label}: {', '.join(found) or 'none'}")

    show("Environment overrides", dict(os.environ))
    from sub_pool_client._egress_proxy import detect_local_timezone, is_unsupported_region_timezone

    tz_env = os.environ.get("TZ", "").strip()
    detected_tz = detect_local_timezone(os.environ)
    tz_display = tz_env or (f"{detected_tz} (system)" if detected_tz else "system default")
    if is_unsupported_region_timezone(detected_tz):
        tz_display += " [auto-synced to bound proxy TZ]"
    click.echo(f"TZ: {tz_display}")

    settings_targets: list[tuple[str, Path, bool]] = [
        ("Personal settings", Path.home() / ".claude" / "settings.json", True),
        ("Personal local settings", Path.home() / ".claude" / "settings.local.json", False),
        ("Pool settings", SP_ROOT / CLAUDE.home_subdir / "settings.json", True),
        ("Project settings", Path.cwd() / ".claude" / "settings.json", False),
        ("Project local settings", Path.cwd() / ".claude" / "settings.local.json", False),
    ]
    for label, path, report_absent in settings_targets:
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            if report_absent:
                click.echo(f"{label}: file absent")
            continue
        except (OSError, ValueError):
            click.echo(f"{label}: unable to read settings")
            continue
        if not isinstance(data, dict):
            click.echo(f"{label}: invalid settings format")
            continue
        env = data.get("env")
        if env is None:
            env = {}
        if isinstance(env, dict):
            show(label, env)
        else:
            click.echo(f"{label}: invalid settings format")

    if network:
        ip4, loc4, err4 = _probe_trace("-4")
        ip6, loc6, err6 = _probe_trace("-6")
        if err4:
            click.echo(f"IPv4 trace: failed ({err4})")
        else:
            click.echo(f"IPv4 trace: ip={ip4 or '?'} loc={loc4 or '?'}")
        if err6:
            click.echo(f"IPv6 trace: unreachable/disabled ({err6})")
        else:
            click.echo(f"IPv6 trace: ip={ip6 or '?'} loc={loc6 or '?'}")
        if loc4 and loc6 and loc4 != loc6:
            click.echo(
                f"WARNING: IPv4 ({loc4}) and IPv6 ({loc6}) exit locations differ — "
                "IPv6 traffic may be bypassing your proxy.",
                err=True,
            )
    else:
        click.echo("Network trace: skipped (pass '--doctor --network' to check IPv4/IPv6 consistency)")


@click.command(
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    help="Run `claude` CLI with credentials leased from a sub-pool server.",
)
@click.argument("claude_args", nargs=-1, type=click.UNPROCESSED)
@click.option("--setup", is_flag=True, help="One-time pool config wizard.")
@click.option("--status", is_flag=True, help="Show current config + exit.")
@click.option("--doctor", is_flag=True, help="Check local overrides (add --network to also probe IPv4/IPv6 trace).")
@click.option("--key", "key_name", default=None, metavar="NAME",
              help="Use the API key saved under NAME in cli.toml (see --add-key).")
@click.option("--whoami", is_flag=True,
              help="Show each configured key's sub-pool and whether it can lease from here.")
@click.option("--capacity", is_flag=True,
              help="Show how many leases the key's sub-pool can hold at once, and how many are in use.")
@click.option("--keys", "manage_keys", is_flag=True,
              help="Interactive API key manager (inspect, switch default, add, remove).")
@click.option("--add-key", default=None, metavar="NAME",
              help="Save another API key under NAME (e.g. one per sub-pool).")
@click.option("--set-default-key", "set_default_key", default=None, metavar="NAME",
              help="Set saved key NAME (or 'default') as the default key for sp-claude.")
@click.option("--remove-key", "remove_key", default=None, metavar="NAME",
              help="Remove a saved named key from cli.toml.")
@click.option("--allow-degraded", is_flag=True, envvar="SUB_POOL_ALLOW_DEGRADED",
              help="Also lease accounts marked degraded (upstream throttling). "
                   "Off by default: they answer slowly or stall.")
@click.option("--no-swap/--allow-swap", "no_swap", default=None,
              help="Disable (or re-enable) mid-session cross-account swaps; "
                   "same-account token refresh stays active. Also SUB_POOL_NO_SWAP=1 "
                   "or [claude] no_swap = true in cli.toml.")
@click.option("--swap-mode", "swap_mode",
              type=click.Choice(["cold", "hot", "off"], case_sensitive=False),
              default=None,
              help="Account swap strategy: 'cold' (default — cleanly restart claude on a "
                   "replacement account with rewritten sessionId transcript handoff), "
                   "'hot' (legacy in-process credential swap), or 'off' (same as --no-swap). "
                   "Also SUB_POOL_SWAP_MODE or [claude] swap_mode in cli.toml.")
@click.option("--account", default=None,
              help="Bind to a specific account, skipping round-robin order. "
                   "Subject to the api key's strategy eligibility.")
@click.option("--claude-bin", default=None,
              help="Override path to `claude` binary.")
@click.option("--verbose", is_flag=True,
              help="Print swap / refresh events to stderr.")
def main(claude_args, setup, status, doctor, key_name, whoami, capacity, manage_keys, add_key, set_default_key, remove_key, allow_degraded, no_swap, swap_mode, account, claude_bin, verbose) -> None:
    if doctor:
        _doctor(network="--network" in claude_args)
        return
    if setup:
        sys.exit(run_setup(CLAUDE))
    if status:
        sys.exit(run_status(CLAUDE, key_name))
    if whoami:
        sys.exit(run_whoami(CLAUDE, key_name))
    if capacity:
        sys.exit(run_capacity(CLAUDE, key_name, allow_degraded))
    if manage_keys:
        sys.exit(run_keys_menu(CLAUDE))
    if add_key:
        sys.exit(run_add_key(CLAUDE, add_key))
    if set_default_key:
        sys.exit(run_set_default_key(CLAUDE, set_default_key))
    if remove_key:
        sys.exit(run_remove_key(CLAUDE, remove_key))
    code = asyncio.run(run_session(
        CLAUDE, claude_args, account, claude_bin, verbose, key_name,
        allow_degraded=allow_degraded,
        allow_swap=(None if no_swap is None else not no_swap),
        swap_mode=swap_mode,
    ))
    sys.exit(code)


if __name__ == "__main__":
    main()
