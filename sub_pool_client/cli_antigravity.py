"""sp-antigravity — run Google's `agy` (Antigravity CLI) on a leased account.

    sp-antigravity                     # interactive, equivalent to bare `agy`
    sp-antigravity -p "fix the bug"    # arguments pass straight through to agy
    sp-antigravity -- --help           # arguments after `--` go straight to agy

Setup / introspection:

    sp-antigravity --setup             # one-time wizard, writes ~/.sub-pool/cli.toml
    sp-antigravity --status            # print current pool URL + last-used account
    sp-antigravity --account NAME      # bind to a specific Antigravity account
    sp-antigravity --agy-bin /path     # override `agy` binary location
    sp-antigravity --verbose           # print lease / quota events to stderr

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
    run_session,
    run_setup,
    run_status,
    run_whoami,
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
@click.option("--add-key", default=None, metavar="NAME",
              help="Save another API key under NAME (e.g. one per sub-pool).")
@click.option("--account", default=None,
              help="Bind to a specific Antigravity account, skipping round-robin "
                   "order. Subject to the api key's strategy eligibility.")
@click.option("--agy-bin", default=None, help="Override path to `agy` binary.")
@click.option("--verbose", is_flag=True,
              help="Print lease / quota events to stderr.")
def main(agy_args, setup, status, key_name, whoami, add_key, account, agy_bin, verbose) -> None:
    if setup:
        sys.exit(run_setup(ANTIGRAVITY))
    if status:
        sys.exit(run_status(ANTIGRAVITY, key_name))
    if whoami:
        sys.exit(run_whoami(ANTIGRAVITY, key_name))
    if add_key:
        sys.exit(run_add_key(ANTIGRAVITY, add_key))
    code = asyncio.run(run_session(
        ANTIGRAVITY, agy_args, account, agy_bin, verbose, key_name,
    ))
    sys.exit(code)


if __name__ == "__main__":
    main()
