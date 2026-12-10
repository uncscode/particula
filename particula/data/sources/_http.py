"""HTTPS transport with origin-scoped credentials and atomic downloads."""

import hashlib
import json
from collections.abc import Callable
from contextlib import contextmanager
from http.client import HTTPException
from http.cookiejar import CookieJar
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import (
    HTTPCookieProcessor,
    HTTPRedirectHandler,
    Request,
    build_opener,
)

from particula.data.sources.provenance import _record


class DownloadError(RuntimeError):
    """The provider request or file transfer failed."""


def https_host(url: str) -> str:
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.port not in (443, None)
    ):
        raise DownloadError(
            "Expected a provider HTTPS URL on the standard port."
        )
    return parts.hostname


class _Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = https_host(newurl)
        origin = https_host(req.full_url)
        if origin == "adc.arm.gov" and target != origin:
            raise DownloadError(
                "ARM redirected away from its archive endpoint."
            )
        redirect = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirect is not None and req.get_method() == "HEAD":
            redirect.method = "HEAD"
        if redirect is not None and target == origin:
            for key in ("Authorization", "Private-token"):
                if value := req.get_header(key):
                    redirect.add_unredirected_header(key, value)
        return redirect


@contextmanager
def response(url: str, *, headers=None, payload=None, method=None):
    https_host(url)
    body = None if payload is None else json.dumps(payload).encode()
    req = Request(url, data=body, method=method)  # noqa: S310
    if body is not None:
        req.add_header("Content-Type", "application/json")
    for name, value in (headers or {}).items():
        req.add_unredirected_header(name, value)
    try:
        opener = build_opener(_Redirect(), HTTPCookieProcessor(CookieJar()))
        with opener.open(req, timeout=60) as stream:
            yield stream
    except HTTPError as exc:
        code = exc.code
        exc.close()
        advice = (
            " Check the token, account permissions and dataset terms."
            if code in (401, 403)
            else ""
        )
        raise DownloadError(f"Provider returned HTTP {code}.{advice}") from None
    except (URLError, HTTPException, TimeoutError, ConnectionError):
        raise DownloadError(
            "The provider connection was interrupted."
        ) from None


def json_response(url: str, **kwargs) -> dict:
    with response(url, **kwargs) as stream:
        try:
            data = json.load(stream)
        except (ValueError, UnicodeError):
            raise DownloadError(
                "Expected provider JSON. Check account access."
            ) from None
    if not isinstance(data, dict):
        raise DownloadError("Unexpected provider response.")
    return data


def _check_data_response(content_type: str, first: bytes) -> None:
    if (
        not first
        or content_type in ("text/html", "application/json")
        or first.lstrip()
        .lower()
        .startswith(
            (b"<!doctype html", b"<html", b"this data file is not available")
        )
    ):
        raise DownloadError(
            "Expected a data file. Check availability and access."
        )


def _check_range(stream, expected: str | None) -> None:
    if expected is not None and (
        stream.status != 206 or stream.headers.get("Content-Range") != expected
    ):
        raise DownloadError("Provider returned an unexpected byte range.")


def download(
    url: str,
    target: Path,
    *,
    source: dict,
    headers=None,
    size=None,
    record_etag=False,
    expected_content_range: str | None = None,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
    inspect_file: Callable[[Path, str], dict] | None = None,
) -> Path:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with response(url, headers=headers) as stream:
        _check_range(stream, expected_content_range)
        content_type = stream.headers.get_content_type()
        first = stream.read(65536)
        # A checksum-pinned original can itself be JSON, HTML or empty.
        if expected_md5 is None and expected_sha256 is None:
            _check_data_response(content_type, first)
        with NamedTemporaryFile(dir=target.parent, delete=False) as out:
            partial = Path(out.name)
            try:
                digest = hashlib.sha256(first)
                provider_digest = (
                    hashlib.md5(first, usedforsecurity=False)
                    if expected_md5 is not None
                    else None
                )
                out.write(first)
                while chunk := stream.read(1024 * 1024):
                    out.write(chunk)
                    digest.update(chunk)
                    if provider_digest is not None:
                        provider_digest.update(chunk)
                if (
                    provider_digest
                    and provider_digest.hexdigest() != expected_md5
                ):
                    raise DownloadError("Provider MD5 checksum mismatch.")
                for expected in (size, stream.headers.get("Content-Length")):
                    if expected is not None and out.tell() != int(expected):
                        raise DownloadError(
                            "Incomplete download. Retry the request."
                        )
                count = out.tell()
                out.close()
                if record_etag and (etag := stream.headers.get("ETag")):
                    source = {**source, "http_etag": etag}
                sha256 = digest.hexdigest()
                if expected_sha256 is not None and sha256 != expected_sha256:
                    raise DownloadError(f"SHA-256 mismatch for {target.name}")
                if inspect_file is not None:
                    source = {**source, **inspect_file(partial, sha256)}
                _record(target, partial, sha256, count, source)
                partial.replace(target)
            finally:
                out.close()
                partial.unlink(missing_ok=True)
    return target
