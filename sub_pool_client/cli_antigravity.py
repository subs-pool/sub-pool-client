"""sp-antigravity (alias sp-agy) — run Google's `agy` (Antigravity CLI) on a
leased account.

    sp-antigravity                     # interactive, equivalent to bare `agy`
    sp-antigravity -p "fix the bug"    # arguments pass straight through to agy
    sp-antigravity -- --help           # arguments after `--` go straight to agy

Setup / introspection:

    sp-antigravity --setup             # one-time wizard, writes ~/.sub-pool/cli.toml
    sp-antigravity --status            # print current pool URL + last-used account
    sp-antigravity --account NAME      # bind to a specific Antigravity account
    sp-antigravity --agy-bin /path     # override `agy` binary location
    sp-antigravity --verbose           # print lease / quota events to stderr
    sp-antigravity --install-agy       # install agy (Google's release) if missing

No agy yet? The first run offers to install it the way Google's installer
does: its release, checksum-verified, to ~/.local/bin/agy, then `agy install`
to put that on PATH. An agy you already have (PATH or ~/.local/bin) is used
as is.

agy reads its token once at start and never re-reads it, so the account is
supplied through a local HTTPS proxy instead (`_mitm_proxy`): agy runs with a
placeholder token, `HTTPS_PROXY` pointing at the proxy and `AGY_CA_CERT` at a
CA made for this session; the proxy puts the current lease's real token on
the requests agy sends to Google. Rotations and account swaps (quota spent,
token rejected) take effect on the next request without restarting agy.
Your own `HTTPS_PROXY` / `ALL_PROXY`, if set, is where the traffic leaves.

agy keeps its state under `~/.gemini/antigravity-cli`, with no option to move
it, so it runs with HOME set to a per-session stand-in: everything in your
real HOME shows through it, except that directory, which comes from
`~/.sub-pool/antigravity-home` — your own `agy` login and history are left
alone. Google's refresh token never leaves the pool.
"""
from __future__ import annotations

import asyncio
import sys

import click

from sub_pool_client._cli_core import (
    run_add_key,
    run_keys_menu,
    run_remove_key,
    run_set_default_key,
    run_session,
    run_setup,
    run_status,
    run_whoami,
    run_capacity,
)
from sub_pool_client._cli_provider import ANTIGRAVITY


@click.command(
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    help="Run `agy` (Antigravity CLI) with credentials leased from a sub-pool server.",
)
@click.argument("agy_args", nargs=-1, type=click.UNPROCESSED)
@click.option("--setup", is_flag=True, help="One-time pool config wizard.")
@click.option("--status", is_flag=True, help="Show current config + exit.")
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
              help="Set saved key NAME (or 'default') as the default key for sp-antigravity.")
@click.option("--remove-key", "remove_key", default=None, metavar="NAME",
              help="Remove a saved named key from cli.toml.")
@click.option("--allow-degraded", is_flag=True, envvar="SUB_POOL_ALLOW_DEGRADED",
              help="Also lease accounts marked degraded (upstream throttling). "
                   "Off by default: they answer slowly or stall.")
@click.option("--account", default=None,
              help="Bind to a specific Antigravity account, skipping round-robin "
                   "order. Subject to the api key's strategy eligibility.")
@click.option("--agy-bin", default=None, help="Override path to `agy` binary.")
@click.option("--install-agy", is_flag=True,
              help="Install agy from Google's release to ~/.local/bin if it isn't installed, then exit.")
@click.option("--verbose", is_flag=True,
              help="Print lease / quota events to stderr.")
def main(agy_args, setup, status, key_name, whoami, capacity, manage_keys, add_key, set_default_key, remove_key, allow_degraded, account, agy_bin,
         install_agy, verbose) -> None:
    if install_agy:
        from sub_pool_client import _agy_install
        found = _agy_install.find("agy")
        if found:
            # As Google's installer: an existing agy is left alone — it
            # updates itself in the background.
            click.echo(f"agy is already installed at {found}; it updates itself. "
                       "To reinstall, delete it first.", err=True)
            sys.exit(0)
        try:
            _agy_install.install(echo=lambda m: click.echo(m, err=True))
        except _agy_install.AgyInstallError as e:
            click.echo(f"[sp-antigravity] {e}", err=True)
            sys.exit(1)
        sys.exit(0)
    if setup:
        sys.exit(run_setup(ANTIGRAVITY))
    if status:
        sys.exit(run_status(ANTIGRAVITY, key_name))
    if whoami:
        sys.exit(run_whoami(ANTIGRAVITY, key_name))
    if capacity:
        sys.exit(run_capacity(ANTIGRAVITY, key_name, allow_degraded))
    if manage_keys:
        sys.exit(run_keys_menu(ANTIGRAVITY))
    if add_key:
        sys.exit(run_add_key(ANTIGRAVITY, add_key))
    if set_default_key:
        sys.exit(run_set_default_key(ANTIGRAVITY, set_default_key))
    if remove_key:
        sys.exit(run_remove_key(ANTIGRAVITY, remove_key))
    code = asyncio.run(run_session(
        ANTIGRAVITY, agy_args, account, agy_bin, verbose, key_name, allow_degraded=allow_degraded,
    ))
    sys.exit(code)


if __name__ == "__main__":
    main()
