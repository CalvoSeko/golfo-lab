"""AST dependency closure and deterministic, exam-firewalled bundle packing."""

from __future__ import annotations

import ast
import gzip
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
from typing import Any, Iterable, Mapping, Sequence

from .hashutil import format_manifest, parse_manifest, persist_immutable, sha256_bytes


DEFAULT_MAX_FILE_BYTES = 2_000_000
DEFAULT_TEXT_EXTENSIONS = (".py", ".sh", ".md", ".json", ".yaml", ".yml", ".txt", ".toml")


def normalize_archive_path(name: str) -> str:
    """Validate and normalize an archive path to safe POSIX form."""
    if not name or "\x00" in name:
        raise ValueError(f"Invalid archive member name: {name!r}")
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or normalized.startswith("./"):
        raise ValueError(f"Archive path must be relative without leading slash/dot: {name!r}")
    parts = PurePosixPath(normalized).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return "/".join(parts)


def read_safe_file(path: Path, *, max_bytes: int = DEFAULT_MAX_FILE_BYTES) -> bytes:
    """Read a regular non-symlink file below ``max_bytes``."""
    target = Path(path)
    if not target.exists() or target.is_symlink() or not target.is_file():
        raise ValueError(f"Missing, non-file, or symlink input: {target}")
    size = target.stat().st_size
    if size >= max_bytes:
        raise ValueError(f"Input exceeds max_bytes ({size} >= {max_bytes}): {target}")
    return target.read_bytes()


def find_local_dependencies(
    source_bytes: bytes,
    package_prefix: str,
    *,
    current_module: str | None = None,
) -> list[str]:
    """Return local submodule names under ``package_prefix`` imported by ``source_bytes``.

    Inspects function-local and conditional imports via ``ast.walk`` without
    executing any module code.
    """
    tree = ast.parse(source_bytes)
    found: list[str] = []
    seen: set[str] = set()
    prefix_dot = package_prefix + "."

    current_pkg_parts: list[str] = []
    if current_module:
        parts = current_module.split(".")
        current_pkg_parts = parts[:-1]

    def add(mod: str) -> None:
        if mod and mod not in seen:
            seen.add(mod)
            found.append(mod)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level > 0:
                if node.level == 1:
                    base_parts = list(current_pkg_parts)
                else:
                    drop = node.level - 1
                    if drop > len(current_pkg_parts):
                        continue
                    base_parts = current_pkg_parts[:-drop]
                if module:
                    add(".".join(base_parts + module.split(".")))
                else:
                    for alias in node.names:
                        if alias.name != "*":
                            add(".".join(base_parts + [alias.name]))
            elif module == package_prefix:
                for alias in node.names:
                    if alias.name != "*":
                        add(alias.name)
            elif module.startswith(prefix_dot):
                add(module[len(prefix_dot):])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(prefix_dot):
                    add(alias.name[len(prefix_dot):])
    return found


def _resolve_module_file(package_root: Path, submodule: str) -> tuple[str, Path] | None:
    parts = submodule.split(".")
    if not all(part.isidentifier() for part in parts):
        raise ValueError(f"Unexpected module identifier: {submodule!r}")
    file_path = package_root.joinpath(*parts[:-1], parts[-1] + ".py")
    if file_path.is_file():
        return "/".join(parts) + ".py", file_path
    init_path = package_root.joinpath(*parts, "__init__.py")
    if init_path.is_file():
        return "/".join(parts) + "/__init__.py", init_path
    return None


def collect_bundle(
    root: Path,
    *,
    entry_modules: Sequence[str] = (),
    package_prefix: str | None = None,
    extra_files: Mapping[str, Path] | None = None,
    inline_files: Mapping[str, bytes] | None = None,
    pinned_hashes: Mapping[str, str] | None = None,
    forbidden_prefixes: Sequence[str] = ("evals/",),
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    normalize_lf_extensions: Sequence[str] = DEFAULT_TEXT_EXTENSIONS,
    check_syntax: bool = True,
) -> dict[str, bytes]:
    """Collect a reproducible, exam-firewalled dictionary of ``{archive_path: bytes}``."""
    repo_root = Path(root).resolve()
    files: dict[str, bytes] = {}

    def maybe_normalize(name: str, data: bytes) -> bytes:
        if any(name.endswith(ext) for ext in normalize_lf_extensions):
            return data.replace(b"\r\n", b"\n")
        return data

    def add_entry(raw_name: str, data: bytes) -> None:
        name = normalize_archive_path(raw_name)
        if name == "inputs.sha256":
            raise ValueError("inputs.sha256 is generated automatically and cannot be added manually")
        for prefix in forbidden_prefixes:
            norm_prefix = prefix.replace("\\", "/")
            if name == norm_prefix.rstrip("/") or name.startswith(norm_prefix):
                raise ValueError(f"Forbidden asset blocked from bundle: {name!r} (rule {prefix!r})")
        files[name] = maybe_normalize(name, data)

    if extra_files:
        for archive_name, src_path in extra_files.items():
            resolved = Path(src_path)
            if not resolved.is_absolute():
                resolved = repo_root / resolved
            add_entry(archive_name, read_safe_file(resolved, max_bytes=max_file_bytes))

    if inline_files:
        for archive_name, payload in inline_files.items():
            if len(payload) >= max_file_bytes:
                raise ValueError(f"Inline file exceeds max_bytes: {archive_name}")
            add_entry(archive_name, payload)

    if entry_modules:
        if not package_prefix:
            raise ValueError("package_prefix is required when entry_modules are specified")
        pkg_parts = package_prefix.split(".")
        if not all(part.isidentifier() for part in pkg_parts):
            raise ValueError(f"Invalid package_prefix: {package_prefix!r}")
        pkg_rel = "/".join(pkg_parts)
        pkg_root = repo_root.joinpath(*pkg_parts)
        if not pkg_root.is_dir():
            raise ValueError(f"Package directory not found: {pkg_root}")

        # Include intermediate __init__.py files if present so imports work cleanly.
        for depth in range(1, len(pkg_parts) + 1):
            init_file = repo_root.joinpath(*pkg_parts[:depth], "__init__.py")
            if init_file.is_file():
                rel = "/".join(pkg_parts[:depth]) + "/__init__.py"
                if rel not in files:
                    add_entry(rel, read_safe_file(init_file, max_bytes=max_file_bytes))

        pending = list(entry_modules)
        visited: set[str] = set()
        while pending:
            mod = pending.pop()
            if mod in visited:
                continue
            visited.add(mod)
            resolved_mod = _resolve_module_file(pkg_root, mod)
            if resolved_mod is None:
                raise ValueError(f"Local module {package_prefix}.{mod} not found under {pkg_root}")
            rel_subpath, path = resolved_mod
            archive_name = f"{pkg_rel}/{rel_subpath}"
            blob = read_safe_file(path, max_bytes=max_file_bytes)
            add_entry(archive_name, blob)
            for dep in find_local_dependencies(blob, package_prefix, current_module=mod):
                if dep not in visited:
                    # Only queue dependencies that resolve to files inside package_root;
                    # attribute imports like `from .panel import Document` resolve to `panel`.
                    if _resolve_module_file(pkg_root, dep) is not None:
                        pending.append(dep)
                    elif "." in dep:
                        parent_mod = dep.rsplit(".", 1)[0]
                        if parent_mod not in visited and _resolve_module_file(pkg_root, parent_mod) is not None:
                            pending.append(parent_mod)

    if pinned_hashes:
        for raw_name, expected_hex in pinned_hashes.items():
            name = normalize_archive_path(raw_name)
            if name not in files:
                raise ValueError(f"Pinned file missing from bundle: {name!r}")
            actual = sha256_bytes(files[name])
            if actual != expected_hex:
                raise ValueError(
                    f"SHA-256 mismatch for {name!r}: expected {expected_hex}, got {actual}"
                )

    if check_syntax:
        for name, data in files.items():
            if name.endswith(".py"):
                ast.parse(data, filename=name)

    return files


def pack_bundle(
    files: Mapping[str, bytes],
    *,
    executable_names: Sequence[str] = ("run.sh",),
) -> tuple[bytes, bytes]:
    """Create a deterministic ``.tar.gz`` archive and its ``inputs.sha256`` manifest."""
    normalized = {normalize_archive_path(k): v for k, v in files.items()}
    if "inputs.sha256" in normalized:
        raise ValueError("files must not already contain inputs.sha256")
    manifest_bytes = format_manifest(normalized)
    all_entries = {**normalized, "inputs.sha256": manifest_bytes}

    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for name, data in sorted(all_entries.items()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.mode = 0o700 if (name in executable_names or name.endswith(".sh")) else 0o600
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue(), manifest_bytes


def write_bundle(
    out_dir: Path,
    files: Mapping[str, bytes],
    *,
    archive_name: str = "input.tar.gz",
    manifest_name: str = "inputs.sha256",
    executable_names: Sequence[str] = ("run.sh",),
    immutable: bool = True,
) -> dict[str, Any]:
    """Pack and persist ``input.tar.gz`` + ``inputs.sha256`` into ``out_dir``."""
    archive_bytes, manifest_bytes = pack_bundle(files, executable_names=executable_names)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for filename, data in ((archive_name, archive_bytes), (manifest_name, manifest_bytes)):
        target = out / filename
        if immutable:
            persist_immutable(target, data)
        else:
            target.write_bytes(data)
    return {
        "file_count": len(files),
        "archive_bytes": len(archive_bytes),
        "archive_sha256": sha256_bytes(archive_bytes),
        "manifest_sha256": sha256_bytes(manifest_bytes),
    }


def verify_bundle(
    bundle_path: Path,
    *,
    expected_sha256: str | None = None,
    forbidden_prefixes: Sequence[str] = (),
    check_syntax: bool = True,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> dict[str, Any]:
    """Verify archive SHA-256, internal ``inputs.sha256``, member safety, and Python syntax."""
    path = Path(bundle_path)
    raw = path.read_bytes()
    actual_sha = sha256_bytes(raw)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"Bundle SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}")

    extracted: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                raise ValueError(f"Non-regular archive member rejected: {member.name!r}")
            name = normalize_archive_path(member.name)
            if name in extracted:
                raise ValueError(f"Duplicate archive member: {name!r}")
            if member.size >= max_file_bytes:
                raise ValueError(f"Member exceeds max_file_bytes: {name!r} ({member.size})")
            stream = tf.extractfile(member)
            if stream is None:
                raise ValueError(f"Unreadable member: {name!r}")
            extracted[name] = stream.read()

    if "inputs.sha256" not in extracted:
        raise ValueError("Bundle is missing inputs.sha256 manifest")
    manifest_raw = extracted.pop("inputs.sha256")
    manifest_map = parse_manifest(manifest_raw)

    if set(manifest_map.keys()) != set(extracted.keys()):
        missing = sorted(set(manifest_map) - set(extracted))
        extra = sorted(set(extracted) - set(manifest_map))
        raise ValueError(f"Manifest file set mismatch (missing={missing}, extra={extra})")

    for name, data in sorted(extracted.items()):
        for prefix in forbidden_prefixes:
            norm_prefix = prefix.replace("\\", "/")
            if name == norm_prefix.rstrip("/") or name.startswith(norm_prefix):
                raise ValueError(f"Forbidden member present in bundle: {name!r}")
        digest = sha256_bytes(data)
        if digest != manifest_map[name]:
            raise ValueError(f"Member digest mismatch for {name!r}: expected {manifest_map[name]}, got {digest}")
        if check_syntax and name.endswith(".py"):
            ast.parse(data, filename=name)

    return {
        "file_count": len(extracted),
        "archive_bytes": len(raw),
        "archive_sha256": actual_sha,
        "manifest_sha256": sha256_bytes(manifest_raw),
        "files": sorted(extracted.keys()),
    }


def load_pack_config(config_path: Path) -> dict[str, Any]:
    """Load a declarative JSON pack configuration."""
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Pack config must be a JSON object")
    return data
