"""Loading media from links, and remembering which values came from a public link.

When an image or video arrives at an ORS node unchanged from a public https link,
OpenRouter is given that link instead of a re-encoded or re-uploaded copy.
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import socket
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

import aiohttp
from aiohttp.abc import AbstractResolver

from .. import client

LINK_ATTRIBUTE = "ors_link"
MAX_BYTES = {"image": 50 * 1024 * 1024, "video": 2 * 1024 * 1024 * 1024}
MAX_REDIRECTS = 5
_TIMEOUT = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=120)
_DRIVE_PATTERNS = (re.compile(r"/file/d/([A-Za-z0-9_-]+)"), re.compile(r"/d/([A-Za-z0-9_-]+)"))
_TYPE_EXTENSIONS = {
    "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif", "image/bmp": "bmp", "image/tiff": "tiff",
    "video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov", "video/x-matroska": "mkv", "video/x-msvideo": "avi",
}


class LinkError(client.OpenRouterError):
    """A link that could not be loaded. The message is safe to show on the node."""


def _test_mode() -> bool:
    return client.base_url() != client.OFFICIAL_BASE_URL


def direct_url(link: str) -> str:
    """Turn Google Drive and Dropbox share pages into direct download links."""
    parsed = urlparse(link.strip())
    host = (parsed.hostname or "").lower()
    if host in ("drive.google.com", "docs.google.com"):
        file_id = parse_qs(parsed.query).get("id", [None])[0]
        for pattern in _DRIVE_PATTERNS:
            match = pattern.search(parsed.path)
            if match:
                file_id = match.group(1)
                break
        if file_id:
            return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    if host.endswith("dropbox.com") and host != "dl.dropboxusercontent.com":
        query = parse_qs(parsed.query, keep_blank_values=True)
        query.pop("raw", None)
        query["dl"] = ["1"]
        return urlunparse(parsed._replace(query=urlencode(query, doseq=True)))
    return link.strip()


def blocked_address(address: str) -> bool:
    """True for addresses on the local machine or a private network."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if _test_mode() and ip.is_loopback:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified


def check_url(link: str) -> None:
    """Refuse anything that isn't a plain web link to a public address."""
    parsed = urlparse(link)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise LinkError("Use an http or https link.")
    if parsed.username or parsed.password:
        raise LinkError("Links with a username or password are not supported.")
    host = parsed.hostname.lower()
    if host == "localhost" and not _test_mode():
        raise LinkError("Links to this computer or your local network are not allowed.")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        return
    if blocked_address(str(literal)):
        raise LinkError("Links to this computer or your local network are not allowed.")


class _PublicResolver(AbstractResolver):
    """Resolves names but refuses private addresses, so a hostname that points at your
    network is refused when the connection is made, not just when the link is checked."""

    def __init__(self) -> None:
        self._inner = aiohttp.ThreadedResolver()

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_INET):
        results = await self._inner.resolve(host, port, family)
        allowed = [r for r in results if not blocked_address(r["host"])]
        if not allowed:
            raise OSError(f"{host} points to a private address")
        return allowed

    async def close(self) -> None:
        await self._inner.close()


def link_of(value) -> str | None:
    """The public link an unchanged value came from, if any."""
    link = getattr(value, LINK_ATTRIBUTE, None)
    if not isinstance(link, str):
        return None
    if link.startswith("https://"):
        return link
    if _test_mode() and urlparse(link).hostname in ("127.0.0.1", "localhost"):
        return link
    return None


def tag(value, link: str):
    """Remember where a value came from. Edited copies are new objects without the tag."""
    try:
        setattr(value, LINK_ATTRIBUTE, link)
    except (AttributeError, TypeError):
        pass
    return value


def cache_directory() -> str:
    from ..host import folder_paths

    directory = os.path.join(folder_paths.get_input_directory(), "openrouter_links")
    os.makedirs(directory, exist_ok=True)
    return directory


def _cache_key(link: str) -> str:
    return hashlib.sha256(link.encode()).hexdigest()[:24]


def cached_file(link: str) -> str | None:
    directory = cache_directory()
    prefix = _cache_key(link) + "."
    for name in os.listdir(directory):
        if name.startswith(prefix) and not name.endswith(".part"):
            return os.path.join(directory, name)
    return None


def _extension(content_type: str, final_url: str, disposition: str) -> str:
    known = _TYPE_EXTENSIONS.get(content_type)
    if known:
        return known
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', disposition or "")
    for candidate in (match.group(1) if match else "", urlparse(final_url).path):
        extension = os.path.splitext(candidate)[1].lower().lstrip(".")
        if extension and len(extension) <= 5:
            return extension
    return "bin"


def _usable_type(kind: str, content_type: str) -> bool:
    if content_type.startswith(f"{kind}/"):
        return True
    return content_type in ("application/octet-stream", "binary/octet-stream", "")


async def download(link: str, kind: str) -> tuple[str, str]:
    """Download a link once. Returns (local path, the direct link to tag outputs with)."""
    link = direct_url(link)
    check_url(link)
    existing = cached_file(link)
    if existing:
        return existing, link

    connector = aiohttp.TCPConnector(resolver=_PublicResolver())
    headers = {"User-Agent": client.USER_AGENT}
    url = link
    try:
        async with aiohttp.ClientSession(timeout=_TIMEOUT, connector=connector, headers=headers) as session:
            for _ in range(MAX_REDIRECTS + 1):
                client.check_interrupt()
                async with session.get(url, allow_redirects=False) as response:
                    if response.status in (301, 302, 303, 307, 308):
                        location = response.headers.get("Location")
                        if not location:
                            raise LinkError("The link redirected without saying where to.")
                        url = urljoin(url, location)
                        check_url(url)
                        continue
                    if response.status >= 400:
                        raise LinkError(f"The link returned an error ({response.status}).")
                    content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
                    if not _usable_type(kind, content_type):
                        raise LinkError(f"The link is not an {kind} file (it is {content_type or 'unknown'}). Use a direct link to the file.")
                    size = response.content_length
                    if size is not None and size > MAX_BYTES[kind]:
                        raise LinkError(f"The file is too large ({size / 2**20:.0f} MB). The limit is {MAX_BYTES[kind] / 2**20:.0f} MB.")
                    extension = _extension(content_type, url, response.headers.get("Content-Disposition", ""))
                    target = os.path.join(cache_directory(), f"{_cache_key(link)}.{extension}")
                    partial = target + ".part"
                    received = 0
                    try:
                        with open(partial, "wb") as f:
                            async for chunk in response.content.iter_chunked(1 << 20):
                                client.check_interrupt()
                                received += len(chunk)
                                if received > MAX_BYTES[kind]:
                                    raise LinkError(f"The file is larger than the {MAX_BYTES[kind] / 2**20:.0f} MB limit.")
                                f.write(chunk)
                        os.replace(partial, target)
                    finally:
                        if os.path.exists(partial):
                            os.unlink(partial)
                    return target, link
            raise LinkError("The link redirected too many times.")
    except LinkError:
        raise
    except (aiohttp.ClientError, OSError, TimeoutError) as e:
        if "private address" in str(e):
            raise LinkError("Links to this computer or your local network are not allowed.") from e
        raise LinkError(f"Could not download the link: {type(e).__name__}.") from e
