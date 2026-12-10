"""Whether an experiment's bundle can be published: no secret left in it.

Every file is scanned whole (never split only by lines) for the secrets the
plan named—including multiline, JSON-escaped, percent-encoded, base64, and
hex-encoded forms—and for credential shapes such as Bearer/Basic tokens, PEM
private keys, Hugging Face ``hf_`` tokens, ``sk-`` keys, AWS/GitHub/Slack
tokens, JWTs, and URL userinfo. Gzipped files are scanned after bounded
decompression; unreadable or oversized compressed files fail closed as hits.
A hit names the file and line, never the value. A bundle with any hit is not
publishable.
"""

from __future__ import annotations

import base64
import gzip
import io
import re
import urllib.parse
from bisect import bisect_right
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..scrub import _spellings

TOKEN_SHAPES = {
    "bearer": re.compile(rb"(?i)Bearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    "huggingface_token": re.compile(rb"\bhf_[A-Za-z0-9]{20,}"),
    "sk_key": re.compile(rb"\bsk-[A-Za-z0-9_-]{20,}"),
}

_TEXT_SHAPES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bearer", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("basic_auth", re.compile(r"(?i)\bBasic\s+[A-Za-z0-9+/=]{12,}")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("sk_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?"
            r"(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)"
        ),
    ),
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,})"),
    ),
    ("slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    (
        "jwt",
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
        ),
    ),
    ("url_credentials", re.compile(r"https?://[^\s/:@\"'<>]+:[^\s/@\"'<>]+@")),
)

_JSON_ESCAPE_RE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|([\"\\/bfnrt]))")
_JSON_UNESCAPE = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_BASE64_RUN_RE = re.compile(r"(?<![A-Za-z0-9+/_=-])([A-Za-z0-9+/_-]{24,}={0,2})")
_GZIP_MAGIC = b"\x1f\x8b"
_MAX_GZIP_SCAN_BYTES = 64 * 1024 * 1024
MIN_SECRET_LENGTH = 4
_MIN_HEX_SECRET_LENGTH = 8


def sanitize_bundle(
    directory: Path, secret_values: Iterable[str] = ()
) -> dict[str, Any]:
    """Scan every file under ``directory``; the report says if it is publishable."""
    raw_secrets = [s for s in secret_values if len(s) >= MIN_SECRET_LENGTH]
    patterns = _compile_secret_patterns(raw_secrets)
    hits: list[dict[str, Any]] = []
    scanned = 0
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        scanned += 1
        hits.extend(_file_hits(path, directory, raw_secrets, patterns))
    return {
        "publishable": not hits,
        "files_scanned": scanned,
        "secrets_checked": len(raw_secrets),
        "hits": hits,
    }


def _compile_secret_patterns(secrets: list[str]) -> list[re.Pattern[str]]:
    patterns: list[re.Pattern[str]] = []
    for secret in secrets:
        patterns.append(_spellings(secret))
        if len(secret) >= _MIN_HEX_SECRET_LENGTH:
            hex_form = secret.encode("utf-8", "surrogatepass").hex()
            patterns.append(re.compile(re.escape(hex_form), re.IGNORECASE))
    return patterns


def _file_hits(
    path: Path,
    root: Path,
    secrets: list[str],
    patterns: list[re.Pattern[str]],
) -> list[dict[str, Any]]:
    rel = _name(path, root)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return [{"file": rel, "line": None, "kind": f"unreadable: {exc}"}]

    if raw.startswith(_GZIP_MAGIC):
        return _gzip_hits(rel, raw, secrets, patterns)
    return _scan_bytes(rel, raw, secrets, patterns)


def _gzip_hits(
    rel: str,
    raw: bytes,
    secrets: list[str],
    patterns: list[re.Pattern[str]],
) -> list[dict[str, Any]]:
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as handle:
            inflated = handle.read(_MAX_GZIP_SCAN_BYTES + 1)
    except (OSError, EOFError, gzip.BadGzipFile) as exc:
        return [{"file": rel, "line": None, "kind": f"unscannable_gzip: {exc}"}]
    if len(inflated) > _MAX_GZIP_SCAN_BYTES:
        return [{"file": rel, "line": None, "kind": "unscannable_gzip: exceeds limit"}]
    return _scan_bytes(rel, inflated, secrets, patterns)


def _scan_bytes(
    rel: str,
    raw: bytes,
    secrets: list[str],
    patterns: list[re.Pattern[str]],
) -> list[dict[str, Any]]:
    text = raw.decode("utf-8", errors="replace")
    line_starts = _line_starts(text)
    seen: set[tuple[int | None, str]] = set()
    hits: list[dict[str, Any]] = []

    def record(line: int | None, kind: str) -> None:
        key = (line, kind)
        if key not in seen:
            seen.add(key)
            hits.append({"file": rel, "line": line, "kind": kind})

    _scan_text_variants(text, line_starts, secrets, patterns, record)
    _scan_base64_blobs(text, line_starts, secrets, record)
    return hits


def _scan_text_variants(
    text: str,
    line_starts: list[int],
    secrets: list[str],
    patterns: list[re.Pattern[str]],
    record: Any,
) -> None:
    for pattern in patterns:
        for match in pattern.finditer(text):
            record(_line_for(line_starts, match.start()), "secret_value")

    for kind, shape in _TEXT_SHAPES:
        for match in shape.finditer(text):
            record(_line_for(line_starts, match.start()), kind)

    _scan_transformed_lines(text, secrets, record)


def _scan_transformed_lines(text: str, secrets: list[str], record: Any) -> None:
    # Catch credentials transformed by JSON escaping (\n, \uXXXX) or URL encoding (%XX).
    for number, line in enumerate(text.splitlines(), start=1):
        decoded = _decode_transforms(line)
        if decoded == line:
            continue
        for secret in secrets:
            if secret in decoded:
                record(number, "secret_value")
        for kind, shape in _TEXT_SHAPES:
            if shape.search(decoded):
                record(number, kind)


def _scan_base64_blobs(
    text: str,
    line_starts: list[int],
    secrets: list[str],
    record: Any,
) -> None:
    for match in _BASE64_RUN_RE.finditer(text):
        decoded = _try_b64decode(match.group(1))
        if not decoded:
            continue
        line = _line_for(line_starts, match.start())
        for secret in secrets:
            if secret in decoded:
                record(line, "secret_value")
        for kind, shape in _TEXT_SHAPES:
            if shape.search(decoded):
                record(line, kind)


def _decode_transforms(text: str) -> str:
    if "\\" in text:
        text = _JSON_ESCAPE_RE.sub(_unescape_json_match, text)
    if "%" in text:
        text = urllib.parse.unquote(text)
    return text


def _unescape_json_match(match: re.Match[str]) -> str:
    hex_digits = match.group(1)
    if hex_digits is not None:
        return chr(int(hex_digits, 16))
    return _JSON_UNESCAPE[match.group(2)]


def _try_b64decode(token: str) -> str | None:
    padded = token + ("=" * (-len(token) % 4))
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            raw = decoder(padded.encode("ascii"))
            decoded = raw.decode("utf-8")
        except Exception:
            continue
        if decoded and all(ch.isprintable() or ch in "\r\n\t" for ch in decoded):
            return decoded
    return None


def _line_starts(text: str) -> list[int]:
    starts = [0]
    index = text.find("\n")
    while index >= 0:
        starts.append(index + 1)
        index = text.find("\n", index + 1)
    return starts


def _line_for(line_starts: list[int], offset: int) -> int:
    return bisect_right(line_starts, offset)


def _name(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


__all__ = ["TOKEN_SHAPES", "sanitize_bundle"]
