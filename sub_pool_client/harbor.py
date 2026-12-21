"""Harbor agents that run Claude Code / Codex / Antigravity CLI on a live
sub-pool lease.

    harbor run -d <dataset> \\
        --agent-import-path sub_pool_client.harbor:SubpoolClaudeCode \\
        --ak subpool_key=home            # optional: a named key from cli.toml

Harbor's own agents take a static token or API key; sub-pool tokens are
short-lived. These install `sub-pool-client` inside the trial sandbox and put
a wrapper in front of the native binary, so `sp-claude` / `sp-codex` /
`sp-antigravity` own the lease, token refreshes and account swaps for the
agent's whole run.

The pool URL and key reach the sandbox through Harbor's agent env (`--ae`),
which Harbor redacts in its logs; see `_harbor_common.pool_env` for where they
come from when not passed. Requires the `harbor` package (you run Harbor
anyway); `import sub_pool_client` itself never needs it.

Agent kwargs (`--ak name=value`):
    subpool_key                   a key name from the host's ~/.sub-pool/cli.toml
    subpool_client_version        sub-pool-client to install in the sandbox:
                                  default = this client's version, or "latest"
    subpool_client_hashes         the sha256 of its files the sandbox may install
                                  (comma-separated); default: all PyPI lists
    subpool_client_exclude_newer  RFC 3339 cutoff for its dependencies, which
                                  are bounded by time, not hashed; default:
                                  just after those files' last upload
    subpool_index_url             an https index to install from instead of PyPI

On a shared host, set in its environment, where Harbor flags can't reach:
SUB_POOL_HARBOR_AE_ONLY=1, so the pool URL and key come from `--ae` alone;
and any of SUB_POOL_HARBOR_CLIENT_VERSION, _CLIENT_HASHES,
_CLIENT_EXCLUDE_NEWER and SUB_POOL_HARBOR_INDEX_URL, each of which takes the
place of its kwarg and refuses it. Given a version, hashes and a cutoff, the
host reads nothing from PyPI.
"""
from __future__ import annotations

import os
import shlex
from collections.abc import Mapping
from typing import Any

try:
    from harbor.agents.installed.antigravity_cli import AntigravityCli
    from harbor.agents.installed.base import NonZeroAgentExitCodeError
    from harbor.agents.installed.claude_code import ClaudeCode
    from harbor.agents.installed.codex import Codex
    from harbor.environments.base import BaseEnvironment
except ImportError as e:  # pragma: no cover - exercised only without harbor
    raise ImportError(
        "sub_pool_client.harbor needs the `harbor` package: pip install harbor"
    ) from e

from sub_pool_client._harbor_common import (
    AGY_RUNS,
    AGY_SWAP,
    AGY_WRAPPER_MARK,
    APT_HTTPS,
    CLAUDE_DIRECT,
    CLAUDE_RUNS,
    CLAUDE_SWAP,
    CLAUDE_WRAPPER_MARK,
    CLIENT_SETTINGS,
    CODEX_CHECK,
    CODEX_FIND,
    CODEX_RUNS,
    CODEX_SWAP,
    CODEX_WRAPPER_MARK,
    MUSL,
    NVM,
    client_pin,
    install_command,
    pool_env,
    wrapped_check,
)

__all__ = ["SubpoolAntigravity", "SubpoolClaudeCode", "SubpoolCodex"]

_OWN_KWARGS = ("subpool_key", *(kwarg for kwarg, _ in CLIENT_SETTINGS.values()))


class _OnSubpool:
    """What the agents share: the pool credentials in the agent's env, no
    model credentials from the host's, sub-pool-client in the sandbox,
    Harbor's system packages despite apt sources the sandbox can't reach,
    and no run without the wrapper."""

    # Shell printing the path the parent's run() invokes, and the mark of
    # sub-pool's wrapper there.
    _SUBPOOL_RUNS: str
    _SUBPOOL_MARK: str
    # Model credentials, and the switches that choose them, the parent would
    # read from the host's environment and carry into the sandbox. The lease
    # is the credential: these count only when passed with `--ae`.
    _HOST_CREDENTIALS: frozenset[str]

    @classmethod
    def parse_options(cls, kwargs: dict[str, Any] | None = None, env: Any = None) -> Any:
        # Harbor checks `--ak` against the agent's options and refuses names
        # it doesn't know; ours are taken in __init__.
        kwargs = {k: v for k, v in (kwargs or {}).items() if k not in _OWN_KWARGS}
        return super().parse_options(kwargs, env)  # type: ignore[misc]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        extra_env = pool_env(kwargs.pop("extra_env", None), kwargs.pop("subpool_key", None))
        self._subpool_client = client_pin(kwargs)
        super().__init__(*args, extra_env=extra_env, **kwargs)

    def _env_sources(self) -> tuple[Mapping[str, str], ...]:
        # What the parent's _get_env reads: the host's environment without ours.
        return tuple({k: v for k, v in s.items() if k not in self._HOST_CREDENTIALS}
                     if s is os.environ else s for s in super()._env_sources())  # type: ignore[misc]

    @classmethod
    def resolve_model_connection_for_execution(cls, model_name: Any, resolve_env: Any,
                                               **options: Any) -> Any:
        # The model connection: `resolve_env` looks in `--ae` (explicit_env)
        # before the host, so one of ours found outside `--ae` is the host's.
        explicit = options.get("explicit_env") or {}

        def resolve(*names: str) -> tuple[str, str] | None:
            found = resolve_env(*names)
            if found and found[0] in cls._HOST_CREDENTIALS and found[0] not in explicit:
                return None
            return found
        return super().resolve_model_connection_for_execution(  # type: ignore[misc]
            model_name, resolve, **options)

    async def run(self, instruction: str, environment: BaseEnvironment, context: Any) -> None:
        # Without the install (`skip_install`, an image without the wrapper)
        # the native binary would run with no lease: refuse instead.
        check = await environment.exec(
            command=wrapped_check(self._SUBPOOL_RUNS, self._SUBPOOL_MARK))
        if check.return_code:
            raise RuntimeError(
                f"{self.name()}: sub-pool's wrapper is not in place in the sandbox "
                "(was the agent's install skipped?), so the agent would run without "
                "a lease. Let the install run, or build the image with it.")
        await super().run(instruction, environment, context)  # type: ignore[misc]

    async def ensure_system_dependencies(
        self, environment: BaseEnvironment, dependencies: tuple[str, ...],
    ) -> None:
        try:
            await super().ensure_system_dependencies(environment, dependencies)  # type: ignore[misc]
        except NonZeroAgentExitCodeError:
            apt = await environment.exec(command="command -v apt-get >/dev/null 2>&1",
                                         user="root")
            if apt.return_code:
                raise
            packages = dict.fromkeys(
                p for d in dependencies for p in self.SYSTEM_PACKAGES[d].packages["apt-get"])
            self.logger.warning("apt-get update failed: installing over https "
                                "from the indexes it could fetch")
            await self.exec_as_root(
                environment,
                command=APT_HTTPS + "apt-get update || true; "
                f"apt-get install -y {shlex.join(packages)}",
                env={"DEBIAN_FRONTEND": "noninteractive"},
            )

    async def _install_subpool_client(self, environment: BaseEnvironment) -> None:
        await self.exec_as_root(environment, command=install_command(self._subpool_client))


def _last_line(result: Any) -> str:
    """The last line a command printed."""
    return (result.stdout or "").strip().splitlines()[-1]


class SubpoolClaudeCode(_OnSubpool, ClaudeCode):
    """Claude Code backed by a live sub-pool subscription-account lease."""

    _SUBPOOL_RUNS, _SUBPOOL_MARK = CLAUDE_RUNS, CLAUDE_WRAPPER_MARK
    _HOST_CREDENTIALS = frozenset({
        "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_FORCE_OAUTH", "CLAUDE_CODE_USE_BEDROCK",
        "AWS_BEARER_TOKEN_BEDROCK", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    })
    _INSTALL_VERSION_COMMAND = (
        'export PATH="$HOME/.local/bin:$PATH"; '
        f"if test -x {CLAUDE_DIRECT}; then {CLAUDE_DIRECT} --version; "
        "else claude --version; fi"
    )

    @staticmethod
    def name() -> str:
        return "subpool-claude-code"

    def get_version_command(self) -> str | None:
        return self._INSTALL_VERSION_COMMAND

    async def install(self, environment: BaseEnvironment) -> None:
        # Claude Code itself is installed exactly as Harbor's own agent does.
        await super().install(environment)
        await self._install_subpool_client(environment)
        await self.exec_as_agent(environment, command=CLAUDE_SWAP)


class SubpoolCodex(_OnSubpool, Codex):
    """Codex backed by a live sub-pool subscription-account lease."""

    _SUBPOOL_RUNS, _SUBPOOL_MARK = CODEX_RUNS, CODEX_WRAPPER_MARK
    _HOST_CREDENTIALS = frozenset({
        "OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL",
        # Harbor would upload the host's own ~/.codex/auth.json.
        "CODEX_AUTH_JSON_PATH", "CODEX_FORCE_AUTH_JSON",
    })
    _INSTALL_VERSION_COMMAND = NVM + "codex --version"

    @staticmethod
    def name() -> str:
        return "subpool-codex"

    def get_version_command(self) -> str | None:
        return self._INSTALL_VERSION_COMMAND

    async def ensure_system_dependencies(
        self, environment: BaseEnvironment, dependencies: tuple[str, ...],
    ) -> None:
        # On glibc images Harbor brings node with nvm: an image whose package
        # manager can't install the system's nodejs and npm still gets codex.
        if (await environment.exec(command=MUSL, user="root")).return_code:
            dependencies = tuple(d for d in dependencies if d not in ("nodejs", "npm"))
        await super().ensure_system_dependencies(environment, dependencies)

    async def install(self, environment: BaseEnvironment) -> None:
        await super().install(environment)
        await self._install_subpool_client(environment)
        codex = _last_line(await self.exec_as_agent(environment, command=CODEX_FIND))
        swapped = await self.exec_as_root(environment, command=CODEX_SWAP,
                                          env={"CODEX": codex})
        await self.exec_as_agent(environment, command=CODEX_CHECK,
                                 env={"DIRECT": _last_line(swapped)})


class SubpoolAntigravity(_OnSubpool, AntigravityCli):
    """Antigravity CLI (agy) backed by a live sub-pool lease.

    The lease is the credential: no Gemini API key is required or passed on,
    and no `modelProvider` is written, so agy signs in with the token file
    sp-antigravity gives it (a placeholder its local proxy swaps for the
    lease's token)."""

    _SUBPOOL_RUNS, _SUBPOOL_MARK = AGY_RUNS, AGY_WRAPPER_MARK
    _HOST_CREDENTIALS = frozenset({
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GEMINI_BASE_URL",
        "AGY_ADC_AUTH", "AGY_LLM_GATEWAY_URL", "AGY_LLM_GATEWAY_API_KEY",
    })
    # Through the wrapper `agy models` takes a lease before it lists anything.
    _MODEL_LIST_TIMEOUT_SEC = 60

    @staticmethod
    def name() -> str:
        return "subpool-antigravity-cli"

    @classmethod
    def check_model_credentials(cls, connection: Any, *, kwargs: Any, env: Any,
                                explicit_env: Any = None) -> None:
        return None

    def _resolve_api_key(self) -> str:
        return ""

    @property
    def extra_env(self) -> dict[str, str]:
        # On every agent exec, the install's too: agy can't update itself
        # over the wrapper in the background.
        return {**super().extra_env, "AGY_CLI_DISABLE_AUTO_UPDATE": "true"}

    def _build_settings_config(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        config = super()._build_settings_config(*args, **kwargs)
        config.pop("modelProvider", None)
        return config

    async def install(self, environment: BaseEnvironment) -> None:
        # agy itself is installed exactly as Harbor's own agent does.
        await super().install(environment)
        await self._install_subpool_client(environment)
        await self.exec_as_agent(environment, command=AGY_SWAP)
