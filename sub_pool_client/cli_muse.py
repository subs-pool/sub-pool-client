"""sp-muse — run Meta's `muse` CLI under a credential leased from sub-pool.

    sp-muse                      # interactive TUI, equivalent to bare `muse`
    sp-muse exec "fix the bug"   # arguments pass straight through to muse
    sp-muse -- --help            # arguments after `--` go straight to muse

Setup / introspection:

    sp-muse --setup              # one-time wizard, writes ~/.sub-pool/cli.toml
    sp-muse --status             # print current pool URL + last-used account
    sp-muse --account NAME       # bind to a specific Muse account
    sp-muse --muse-bin /path     # override `muse` binary location
    sp-muse --verbose            # print lease / quota events to stderr

muse takes its key from `META_API_KEY`, fixed for the child's lifetime, so
the account swap the other wrappers do by rewriting a credential file is
done with a loopback proxy instead (`_api_proxy`): muse runs with
`--base-url http://127.0.0.1:<port>/v1` and a random per-session secret as
its key, and the proxy forwards each request with the CURRENT lease's real
api_key. When upstream answers 429 "Subscription quota exhausted", the proxy
reports it (the pool cools the account until the reset time), swaps to
another account and replays the request — muse never sees the 429 unless no
account is left. The health watcher's swaps take effect the same way.

Pass your own `--base-url` and none of that happens: the real key goes in
`META_API_KEY`, the session stays on one account, and quota 429s are only
picked up from stderr on non-interactive runs. Meta's login token never
leaves the pool either way.
"""
from __future__ import annotations

import asyncio
import sys

import click

from sub_pool_client._cli_core import (
    run_add_key, run_keys_menu, run_remove_key, run_set_default_key, run_session, run_setup, run_status, run_whoami, run_capacity,
)
from sub_pool_client._cli_provider import MUSE


@click.command(
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    help="Run `muse` CLI with credentials leased from a sub-pool server.",
)
@click.argument("muse_args", nargs=-1, type=click.UNPROCESSED)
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
              help="Set saved key NAME (or 'default') as the default key for sp-muse.")
@click.option("--remove-key", "remove_key", default=None, metavar="NAME",
              help="Remove a saved named key from cli.toml.")
@click.option("--allow-degraded", is_flag=True, envvar="SUB_POOL_ALLOW_DEGRADED",
              help="Also lease accounts marked degraded (upstream throttling). "
                   "Off by default: they answer slowly or stall.")
@click.option("--account", default=None,
              help="Bind to a specific Muse account, skipping round-robin "
                   "order. Subject to the api key's strategy eligibility.")
@click.option("--muse-bin", default=None,
              help="Override path to `muse` binary.")
@click.option("--verbose", is_flag=True,
              help="Print lease / quota events to stderr.")
def main(muse_args, setup, status, key_name, whoami, capacity, manage_keys, add_key, set_default_key, remove_key, allow_degraded, account, muse_bin, verbose) -> None:
    if setup:
        sys.exit(run_setup(MUSE))
    if status:
        sys.exit(run_status(MUSE, key_name))
    if whoami:
        sys.exit(run_whoami(MUSE, key_name))
    if capacity:
        sys.exit(run_capacity(MUSE, key_name, allow_degraded))
    if manage_keys:
        sys.exit(run_keys_menu(MUSE))
    if add_key:
        sys.exit(run_add_key(MUSE, add_key))
    if set_default_key:
        sys.exit(run_set_default_key(MUSE, set_default_key))
    if remove_key:
        sys.exit(run_remove_key(MUSE, remove_key))
    code = asyncio.run(run_session(
        MUSE, muse_args, account, muse_bin, verbose, key_name, allow_degraded=allow_degraded,
    ))
    sys.exit(code)


if __name__ == "__main__":
    main()
