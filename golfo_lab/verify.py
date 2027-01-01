"""Strict allowlist artifact importer and independent score recomputation."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
import re
import tarfile
from typing import Any, Iterable, Mapping, Sequence

from .hashutil import sha256_bytes
from .pack import normalize_archive_path


@dataclass(frozen=True)
class ImportPolicy:
    """Security and size limits for ingesting untrusted remote result archives."""

    allowed_files: frozenset[str] = field(default_factory=frozenset)
    allowed_patterns: tuple[str, ...] = ()
    max_archive_bytes: int = 10_000_000
    max_member_bytes: int = 3_500_000
    max_files: int = 64
    append_only_files: frozenset[str] = field(default_factory=frozenset)
    strip_prefix: str = ""

    def matches(self, name: str) -> bool:
        if name in self.allowed_files:
            return True
        return any(re.fullmatch(pattern, name) is not None for pattern in self.allowed_patterns)


def read_verified_archive(
    archive_path: Path,
    policy: ImportPolicy,
    *,
    expected_sha256: str | None = None,
) -> tuple[dict[str, bytes], str]:
    """Read an untrusted ``.tar`` or ``.tar.gz`` archive under strict allowlist rules.

    Rejects symlinks, non-regular entries, path traversal, duplicate members,
    oversized archives/members, and any path not explicitly allowed by ``policy``.
    """
    path = Path(archive_path)
    raw = path.read_bytes()
    if len(raw) > policy.max_archive_bytes:
        raise ValueError(
            f"Archive exceeds max_archive_bytes ({len(raw)} > {policy.max_archive_bytes})"
        )
    digest = sha256_bytes(raw)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Archive SHA-256 mismatch: expected {expected_sha256}, got {digest}")

    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                raise ValueError(f"Non-regular archive member rejected: {member.name!r}")
            raw_name = member.name.removeprefix("./")
            if policy.strip_prefix and raw_name.startswith(policy.strip_prefix):
                raw_name = raw_name[len(policy.strip_prefix):]
            name = normalize_archive_path(raw_name)
            if not policy.matches(name):
                raise ValueError(f"Unexpected file rejected by allowlist: {name!r}")
            if name in files:
                raise ValueError(f"Duplicate archive member: {name!r}")
            if len(files) >= policy.max_files:
                raise ValueError(f"Archive exceeds max_files ({policy.max_files})")
            if not 0 <= member.size <= policy.max_member_bytes:
                raise ValueError(
                    f"Member {name!r} exceeds max_member_bytes ({member.size} > {policy.max_member_bytes})"
                )
            stream = tf.extractfile(member)
            if stream is None:
                raise ValueError(f"Could not read member {name!r}")
            files[name] = stream.read()

    if not files:
        raise ValueError("Archive contained no allowed files")
    return files, digest


def commit_verified_files(
    dest_dir: Path,
    files: Mapping[str, bytes],
    *,
    append_only_files: Iterable[str] = (),
) -> list[Path]:
    """Transactionally write verified files to ``dest_dir``, refusing silent overwrites.

    Checks all destination files before writing any bytes. Existing files with
    different bytes cause a ``ValueError`` unless listed in ``append_only_files``
    and the new content strictly extends the existing prefix.
    """
    root = Path(dest_dir).resolve()
    append_set = set(append_only_files)
    resolved_targets: list[tuple[Path, bytes]] = []

    for rel_name, data in sorted(files.items()):
        clean = normalize_archive_path(rel_name)
        target = (root / clean).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Destination escapes root directory: {rel_name!r}")
        if target.exists():
            existing = target.read_bytes()
            if existing != data:
                if clean in append_set and data.startswith(existing):
                    pass
                else:
                    raise ValueError(f"Refusing to overwrite modified file: {target}")
        resolved_targets.append((target, data))

    written: list[Path] = []
    for target, data in resolved_targets:
        if target.exists() and target.read_bytes() == data:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(target)
        written.append(target)
    return written


def verify_probe_checks(
    checks: Mapping[str, Mapping[str, float]],
    *,
    required_arms: Iterable[str] | None = None,
    max_causal: float = 5e-4,
    max_norm: float = 1e-4,
    max_batch: float = 1e-4,
    min_changed_for: Iterable[str] = (),
    min_changed_value: float = 1e-6,
) -> None:
    """Assert causality, probability normalization, and batch-invariance diagnostics."""
    if required_arms is not None:
        missing = sorted(set(required_arms) - set(checks.keys()))
        if missing:
            raise ValueError(f"Missing diagnostic checks for arms: {missing}")
    changed_set = set(min_changed_for)
    for arm, probe in checks.items():
        for metric, limit in (("causal", max_causal), ("norm", max_norm), ("batch", max_batch)):
            if metric not in probe:
                raise ValueError(f"Probe {metric!r} missing for arm {arm!r}")
            val = probe[metric]
            if not math.isfinite(val) or val < 0 or val >= limit:
                raise ValueError(f"Probe {metric!r} failed for {arm!r}: {val} (limit < {limit})")
        if arm in changed_set:
            changed = probe.get("changed")
            if changed is None or not math.isfinite(changed) or changed <= min_changed_value:
                raise ValueError(
                    f"Intervention probe 'changed' too small for {arm!r}: {changed} (need > {min_changed_value})"
                )


def verify_scored_rows(
    rows: Sequence[Mapping[str, Any]],
    expected_metadata: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str],
    group_weights: Mapping[str, float],
    prior_excluded: Iterable[str] = (),
    digest_key: str = "digest",
    group_key: str = "lang",
    denominator_key: str = "nbytes",
    arm_column_suffix: str = "",
    scale: float = 1.0 / math.log(2.0),
    reported: Mapping[str, Mapping[str, Any]] | None = None,
    tol: float = 1e-10,
) -> dict[str, dict[str, Any]]:
    """Independently verify row alignment, exclusion, finiteness, and weighted ratios.

    Computes for each arm and group:
        group_score = scale * sum(row[arm + suffix]) / sum(row[denominator_key])
        weighted = sum(weight * group_score)
    and asserts agreement within ``tol`` against ``reported`` if supplied.
    """
    if len(rows) != len(expected_metadata):
        raise ValueError(f"Row count mismatch: got {len(rows)}, expected {len(expected_metadata)}")

    prior = set(prior_excluded)
    seen: set[str] = set()
    for idx, (row, meta) in enumerate(zip(rows, expected_metadata)):
        for key, expected_val in meta.items():
            if row.get(key) != expected_val:
                raise ValueError(
                    f"Row {idx} metadata mismatch on {key!r}: got {row.get(key)!r}, expected {expected_val!r}"
                )
        digest = row[digest_key]
        if digest in seen:
            raise ValueError(f"Duplicate digest in scored rows: {digest}")
        if digest in prior:
            raise ValueError(f"Scored row overlaps excluded digest set: {digest}")
        seen.add(digest)

    recomputed: dict[str, dict[str, Any]] = {}
    for arm in arms:
        col = arm + arm_column_suffix
        by_group: dict[str, float] = {}
        weighted = 0.0
        for group, weight in group_weights.items():
            subset = [r for r in rows if r[group_key] == group]
            if not subset:
                raise ValueError(f"No rows found for group {group!r}")
            num = 0.0
            den = 0.0
            for r in subset:
                v = r[col]
                d = r[denominator_key]
                if not math.isfinite(v) or v < 0:
                    raise ValueError(f"Invalid score {v!r} for arm {arm!r} on digest {r[digest_key]}")
                if not math.isfinite(d) or d <= 0:
                    raise ValueError(f"Invalid denominator {d!r} on digest {r[digest_key]}")
                num += float(v)
                den += float(d)
            g_score = (num / den) * scale
            by_group[group] = g_score
            weighted += weight * g_score
        recomputed[arm] = {"weighted": weighted, "by_group": by_group}

        if reported is not None and arm in reported:
            rep = reported[arm]
            rep_weighted = rep.get("weighted_bpb", rep.get("weighted"))
            if rep_weighted is not None and abs(weighted - rep_weighted) >= tol:
                raise ValueError(
                    f"Recomputed weighted score mismatch for {arm!r}: {weighted} vs {rep_weighted}"
                )
            rep_groups = rep.get("by_language", rep.get("by_group"))
            if isinstance(rep_groups, Mapping):
                for group, val in by_group.items():
                    if group in rep_groups and abs(val - rep_groups[group]) >= tol:
                        raise ValueError(
                            f"Recomputed group score mismatch for {arm!r}/{group}: {val} vs {rep_groups[group]}"
                        )

    return recomputed


def import_archive(
    archive_path: Path,
    dest_dir: Path,
    policy: ImportPolicy,
    *,
    expected_sha256: str | None = None,
    scores_file: str | None = None,
    expected_metadata_path: Path | None = None,
    excluded_path: Path | None = None,
    arms: Sequence[str] = (),
    group_weights: Mapping[str, float] | None = None,
    arm_column_suffix: str = "",
    scale: float = 1.0 / math.log(2.0),
    check_probes: bool = False,
) -> dict[str, Any]:
    """Verify an untrusted archive, optionally recompute scores, then commit atomically."""
    files, archive_sha = read_verified_archive(archive_path, policy, expected_sha256=expected_sha256)

    recomputed: dict[str, dict[str, Any]] | None = None
    if scores_file is not None:
        if scores_file not in files:
            raise ValueError(f"Expected scores file {scores_file!r} not in archive")
        payload = json.loads(files[scores_file].decode("utf-8"))
        if check_probes and "checks" in payload:
            verify_probe_checks(payload["checks"], required_arms=arms or None)
        if expected_metadata_path is not None and group_weights is not None:
            expected_meta = json.loads(Path(expected_metadata_path).read_text(encoding="utf-8"))
            prior = (
                json.loads(Path(excluded_path).read_text(encoding="utf-8"))
                if excluded_path is not None
                else ()
            )
            recomputed = verify_scored_rows(
                payload["rows"],
                expected_meta,
                arms=arms,
                group_weights=group_weights,
                prior_excluded=prior,
                arm_column_suffix=arm_column_suffix,
                scale=scale,
                reported=payload,
            )

    written = commit_verified_files(dest_dir, files, append_only_files=policy.append_only_files)
    return {
        "archive_sha256": archive_sha,
        "verified_files": sorted(files.keys()),
        "written_files": [p.name for p in written],
        "recomputed": recomputed,
    }
