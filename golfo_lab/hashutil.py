"""Cryptographic hashing, canonical JSON, manifests, and atomic persistence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest for ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Stream a file from disk and return its lowercase SHA-256 digest."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical_json(obj: Any, *, indent: int | None = None) -> bytes:
    """Serialize ``obj`` to deterministic UTF-8 JSON, rejecting NaN/Infinity."""
    separators = None if indent is not None else (",", ":")
    text = json.dumps(
        obj,
        sort_keys=True,
        allow_nan=False,
        indent=indent,
        separators=separators,
        ensure_ascii=False,
    )
    return (text + "\n").encode("utf-8")


def canonical_digest(obj: Any) -> str:
    """Return the SHA-256 digest of the canonical compact JSON form of ``obj``."""
    return sha256_bytes(canonical_json(obj))


def write_json_atomic(path: Path, obj: Any, *, indent: int = 2) -> None:
    """Atomically write ``obj`` as UTF-8 JSON (rejecting NaN/Infinity)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(canonical_json(obj, indent=indent))
    tmp.replace(target)


def persist_immutable(path: Path, data: bytes) -> bool:
    """Write ``data`` to ``path`` if absent; fail if an existing file differs.

    Returns ``True`` if the file was newly written, ``False`` if it already
    existed with byte-identical contents.
    """
    target = Path(path)
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite modified sealed artifact: {target}")
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(target)
    return True


def format_manifest(files: Mapping[str, bytes]) -> bytes:
    """Format a sorted ``sha256sum``-compatible manifest for in-memory files."""
    lines = [f"{sha256_bytes(data)}  {name}\n" for name, data in sorted(files.items())]
    return "".join(lines).encode("utf-8")


def parse_manifest(data: bytes) -> dict[str, str]:
    """Parse a ``sha256sum`` manifest back into ``{path: sha256}``."""
    entries: dict[str, str] = {}
    for lineno, raw in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        if "  " not in raw:
            raise ValueError(f"Malformed manifest line {lineno}: {raw!r}")
        digest, name = raw.split("  ", 1)
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid SHA-256 digest on line {lineno}: {digest!r}")
        if name in entries:
            raise ValueError(f"Duplicate manifest entry: {name!r}")
        entries[name] = digest
    return entries
