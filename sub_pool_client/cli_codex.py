"""sp-codex — run the `codex` CLI under a credential leased from sub-pool.

    sp-codex                     # interactive REPL, equivalent to bare `codex`
    sp-codex exec "prompt"       # one-shot; args after the binary are
                                 # passed through unchanged
    sp-codex -- /help            # arguments after `--` go straight to codex

Setup / introspection:

    sp-codex --setup             # one-time wizard, writes ~/.sub-pool/cli.toml
    sp-codex --status            # print current pool URL + last-used account
    sp-codex --account NAME      # bind to a specific Codex account
    sp-codex --codex-bin /path   # override `codex` binary location
    sp-codex --verbose           # print swap / refresh events to stderr

While the session is alive `$CODEX_HOME/auth.json` is kept current —
token rotations and mid-session account swaps happen transparently in
the background, so the leased account stays in rotation across long
runs.

When it ends, the lease release reports the session's token usage,
read back from codex's rollout files (see `_usage.CodexRollouts`).
"""
from __future__ import annotations

import asyncio
import sys

import click

from sub_pool_client._cli_core import (
    run_add_key, run_keys_menu, run_remove_key, run_set_default_key, run_session, run_setup, run_status, run_whoami, run_capacity,
)
from sub_pool_client._cli_provider import CODEX


@click.command(
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    help="Run `codex` CLI with credentials leased from a sub-pool server.",
)
@click.argument("codex_args", nargs=-1, type=click.UNPROCESSED)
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
              help="Set saved key NAME (or 'default') as the default key for sp-codex.")
@click.option("--remove-key", "remove_key", default=None, metavar="NAME",
              help="Remove a saved named key from cli.toml.")
@click.option("--allow-degraded", is_flag=True, envvar="SUB_POOL_ALLOW_DEGRADED",
              help="Also lease accounts marked degraded (upstream throttling). "
                   "Off by default: they answer slowly or stall.")
@click.option("--account", default=None,
              help="Bind to a specific Codex account, skipping round-robin "
                   "order. Subject to the api key's strategy eligibility.")
@click.option("--codex-bin", default=None,
              help="Override path to `codex` binary.")
@click.option("--verbose", is_flag=True,
              help="Print swap / refresh events to stderr.")
def main(codex_args, setup, status, key_name, whoami, capacity, manage_keys, add_key, set_default_key, remove_key, allow_degraded, account, codex_bin, verbose) -> None:
    if setup:
        sys.exit(run_setup(CODEX))
    if status:
        sys.exit(run_status(CODEX, key_name))
    if whoami:
        sys.exit(run_whoami(CODEX, key_name))
    if capacity:
        sys.exit(run_capacity(CODEX, key_name, allow_degraded))
    if manage_keys:
        sys.exit(run_keys_menu(CODEX))
    if add_key:
        sys.exit(run_add_key(CODEX, add_key))
    if set_default_key:
        sys.exit(run_set_default_key(CODEX, set_default_key))
    if remove_key:
        sys.exit(run_remove_key(CODEX, remove_key))
    code = asyncio.run(run_session(
        CODEX, codex_args, account, codex_bin, verbose, key_name, allow_degraded=allow_degraded,
    ))
    sys.exit(code)


if __name__ == "__main__":
    main()
