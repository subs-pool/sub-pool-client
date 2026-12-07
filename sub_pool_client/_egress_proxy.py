"""Per-session local loopback split-routing HTTP CONNECT proxy for clients.

Routes Anthropic/Claude domains strictly through the `sub-pool` egress gateway
(fail-closed: never falls back to direct local egress) while sending all other
developer traffic (`github.com`, `registry.npmjs.org`, `pypi.org`, internal
services) directly or through the host's pre-existing proxy.

Uses Python standard library only (`asyncio`, `ssl`) so `sub-pool-client` gains
zero new runtime dependencies.
"""
from __future__ import annotations

import asyncio
import base64
from contextlib import suppress
import hmac
import ipaddress
import logging
import os
import re
import secrets
import ssl
from typing import Any, Mapping, Sequence
from urllib.parse import unquote, urlsplit

log = logging.getLogger(__name__)

DEFAULT_EGRESS_DOMAINS: tuple[str, ...] = (
    "anthropic.com",
    "claude.ai",
    "claude.com",
    "datadoghq.com",
)
DEFAULT_NO_PROXY_ENTRIES: tuple[str, ...] = (
    "localhost",
    "127.0.0.1",
    "::1",
    ".local",
)
NO_EGRESS_ENV_VAR = "SUB_POOL_NO_EGRESS"
HARBOR_ENV_VAR = "SUB_POOL_HARBOR"
SYNC_TZ_ENV_VAR = "SUB_POOL_EGRESS_SYNC_TZ"
SYNC_LOCALE_ENV_VAR = "SUB_POOL_EGRESS_SYNC_LOCALE"

_HEADER_TIMEOUT_S = 10.0
_CONNECT_TIMEOUT_S = 15.0
_HEADER_MAX_BYTES = 16 * 1024
_PIPE_CHUNK_BYTES = 65536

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
    """True when a POSIX locale string (e.g. `zh_CN.UTF-8`, `zh_CN:zh`) names
    an Anthropic-unsupported region."""
    s = (raw or "").strip()
    if not s:
        return False
    for part in s.split(":"):
        token = part.split(".", 1)[0].split("@", 1)[0].strip().replace("-", "_").lower()
        if token in UNSUPPORTED_REGION_LOCALES:
            return True
    return False


def should_sync_locale(env: Mapping[str, str] | None = None) -> bool:
    """True when the child's locale should be normalized to `en_US.UTF-8`:
    - Explicit `SUB_POOL_EGRESS_SYNC_LOCALE=0/false/no/off` always opts out.
    - Explicit `SUB_POOL_EGRESS_SYNC_LOCALE=1/true/yes/on` always opts in.
    - Hosts whose `LANG`, `LC_ALL`, or `LANGUAGE` is in an unsupported-region
      locale (e.g. `zh_CN.UTF-8`, `ru_RU.UTF-8`) default to on.
    """
    src = os.environ if env is None else env
    explicit = (src.get(SYNC_LOCALE_ENV_VAR) or "").strip().lower()
    if explicit in ("0", "false", "no", "off"):
        return False
    if explicit in ("1", "true", "yes", "on"):
        return True
    return any(
        is_unsupported_region_locale(src.get(k) or "")
        for k in ("LC_ALL", "LANG", "LANGUAGE")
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


def should_sync_tz(env: Mapping[str, str] | None = None) -> bool:
    """True when the child's `TZ` should match the bound proxy's `egress.tz`:
    - Explicit `SUB_POOL_EGRESS_SYNC_TZ=0/false/no/off` always opts out.
    - Explicit `SUB_POOL_EGRESS_SYNC_TZ=1/true/yes/on` always opts in.
    - Harbor sandboxes (`SUB_POOL_HARBOR=1`) default to on.
    - Hosts whose local timezone is in an unsupported region (e.g.
      `Asia/Shanghai`, `Asia/Hong_Kong`, `Europe/Moscow`) default to on.
    """
    src = os.environ if env is None else env
    explicit = (src.get(SYNC_TZ_ENV_VAR) or "").strip().lower()
    if explicit in ("0", "false", "no", "off"):
        return False
    if explicit in ("1", "true", "yes", "on"):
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
    """Remove `*` and any `NO_PROXY` entry that would let the child bypass the
    local egress proxy for allowlisted Anthropic domains."""
    kept: list[str] = []
    for raw in (existing or "").split(","):
        t = raw.strip()
        if not t or t == "*":
            continue
        cleaned = t.lower()
        if ":" in cleaned and not cleaned.startswith("["):
            cleaned = cleaned.split(":", 1)[0]
        cleaned = cleaned.strip("[]").lstrip(".").rstrip(".")
        if not cleaned:
            continue
        if host_matches_egress_domains(cleaned, domains) or any(
            host_in_no_proxy(d, t) for d in domains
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
    done, pending = await asyncio.wait(
        (t_up, t_dn), return_when=asyncio.FIRST_COMPLETED,
    )
    if pending:
        with suppress(asyncio.TimeoutError):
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
        egress: Mapping[str, Any],
        *,
        ambient_env: Mapping[str, str] | None = None,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        src = os.environ if ambient_env is None else ambient_env
        self._ambient_https_proxy = (src.get("HTTPS_PROXY") or src.get("https_proxy") or "").strip()
        self._ambient_http_proxy = (src.get("HTTP_PROXY") or src.get("http_proxy") or "").strip()
        self._ambient_no_proxy = (src.get("NO_PROXY") or src.get("no_proxy") or "").strip()
        self._ssl_context = ssl_context
        self._local_secret = secrets.token_urlsafe(24)
        self._expected_auth = "Basic " + base64.b64encode(
            f"sp:{self._local_secret}".encode("utf-8"),
        ).decode("ascii")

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
        self._port: int = 0
        self._tasks: set[asyncio.Task] = set()

    @property
    def port(self) -> int:
        return self._port

    @property
    def proxy_url(self) -> str:
        return f"http://sp:{self._local_secret}@127.0.0.1:{self._port}"

    @property
    def tz(self) -> str:
        return self._tz

    @property
    def region(self) -> str:
        return self._region

    def update_egress(self, egress: Mapping[str, Any] | None) -> None:
        """Hot-update `egress_token` (and gateway metadata) without restarting
        the local loopback port or child `claude` process."""
        if not is_valid_egress_payload(egress):
            return
        assert egress is not None
        gw, tok, domains, tz, region = _parse_egress_config(egress)
        self._gateway_url = gw
        self._token = tok
        self._domains = domains
        self._passthrough = False
        if tz:
            self._tz = tz
        if region:
            self._region = region

    def set_passthrough(self, enabled: bool) -> None:
        """Switch to direct/ambient passthrough (used only when legacy hot-swap
        moves from a proxied account onto an unbound account so the still-running
        child does not keep failing with 407 on the released lease's token)."""
        self._passthrough = bool(enabled)

    def env_overrides(
        self,
        existing_env: Mapping[str, str],
        *,
        sync_tz: bool = False,
        sync_locale: bool = False,
    ) -> dict[str, str]:
        if not self._port:
            raise RuntimeError("LocalEgressProxy.start() must be called before env_overrides()")
        raw_no_proxy = existing_env.get("NO_PROXY") or existing_env.get("no_proxy")
        no_proxy = merge_no_proxy(strip_egress_from_no_proxy(raw_no_proxy, self._domains))
        out = {
            "HTTPS_PROXY": self.proxy_url,
            "https_proxy": self.proxy_url,
            "HTTP_PROXY": self.proxy_url,
            "http_proxy": self.proxy_url,
            "ALL_PROXY": "",
            "all_proxy": "",
            "NO_PROXY": no_proxy,
            "no_proxy": no_proxy,
        }
        if sync_tz and self._tz:
            out["TZ"] = self._tz
        if sync_locale:
            out["LANG"] = "en_US.UTF-8"
            if existing_env.get("LC_ALL"):
                out["LC_ALL"] = "en_US.UTF-8"
            if existing_env.get("LANGUAGE"):
                out["LANGUAGE"] = "en_US:en"
        return out

    async def start(self) -> str:
        if self._server is not None:
            return self.proxy_url
        self._server = await asyncio.start_server(
            self._on_client,
            host="127.0.0.1",
            port=0,
            backlog=128,
        )
        assert self._server.sockets
        self._port = int(self._server.sockets[0].getsockname()[1])
        return self.proxy_url

    async def aclose(self) -> None:
        if self._server is not None:
            self._server.close()
            with suppress(Exception):
                await self._server.wait_closed()
            self._server = None
        for t in list(self._tasks):
            t.cancel()
        if self._tasks:
            with suppress(Exception):
                await asyncio.gather(*self._tasks, return_exceptions=True)

    def _on_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self._handle_client(reader, writer))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _is_self_proxy(self, proxy_url: str) -> bool:
        if not proxy_url or not self._port:
            return False
        parts = urlsplit(proxy_url)
        return (parts.hostname or "") in ("127.0.0.1", "localhost") and parts.port == self._port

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
                    await asyncio.wait_for(
                        writer.start_tls(ssl_ctx, server_hostname=gw_host),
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
            except (TimeoutError, ValueError, OSError):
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
                if not self._passthrough and host_matches_egress_domains(target_host, self._domains):
                    # STRICT FAIL-CLOSED: never fall back to local direct egress.
                    try:
                        up_reader, up_writer = await self._open_gateway_tunnel(
                            target_host, target_port,
                        )
                    except Exception as exc:  # noqa: BLE001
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

            if host_matches_egress_domains(target_host, self._domains):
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
                with suppress(Exception):
                    await up_writer.wait_closed()
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
