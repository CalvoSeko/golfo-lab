"""Leak-free, deterministic stratified panel locking and cumulative digest exclusion."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .hashutil import canonical_json, persist_immutable, sha256_bytes


@dataclass(frozen=True)
class LockResult:
    """Summary of a locked evaluation panel."""

    expected: list[dict[str, Any]]
    prior_excluded: list[str]
    dropped_from_training: int
    panel_counts: dict[str, int]
    expected_sha256: str
    excluded_sha256: str


def load_digests(paths: Sequence[Path], *, digest_key: str = "digest") -> set[str]:
    """Load content digests from one or more ``excluded.json`` or ``expected.json`` files."""
    seen: set[str] = set()
    for path in paths:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"Expected a JSON list in {path}")
        for entry in raw:
            if isinstance(entry, str):
                seen.add(entry)
            elif isinstance(entry, Mapping) and isinstance(entry.get(digest_key), str):
                seen.add(entry[digest_key])
            else:
                raise ValueError(f"Unsupported digest entry in {path}: {entry!r}")
    return seen


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load candidate metadata records from a JSON list or JSONL file."""
    target = Path(path)
    text = target.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
            raise ValueError(f"Expected list of objects in {target}")
        return data
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"Line {lineno} in {target} is not a JSON object")
        records.append(item)
    return records


def systematic_stratified_sample(
    candidates: Iterable[Mapping[str, Any]],
    *,
    strata_keys: Sequence[str],
    quota: int,
    excluded: Iterable[str] = (),
    digest_key: str = "digest",
    order_key: str | None = None,
    strata_order: Mapping[str, Sequence[Any]] | None = None,
    metadata_fields: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Select ``quota`` items per stratum via midpoint systematic sampling.

    Selection depends only on candidate order and strata, never on model loss
    or random seeds, so panels are identical across platforms and Python builds.
    """
    if quota <= 0:
        raise ValueError("quota must be positive")
    if not strata_keys:
        raise ValueError("strata_keys must be non-empty")

    blocked = set(excluded)
    buckets: dict[tuple[Any, ...], list[tuple[Any, int, Mapping[str, Any]]]] = defaultdict(list)
    seen_candidates: set[str] = set()

    for idx, item in enumerate(candidates):
        digest = item.get(digest_key)
        if not isinstance(digest, str) or not digest:
            raise ValueError(f"Candidate {idx} is missing string field {digest_key!r}")
        if digest in blocked or digest in seen_candidates:
            continue
        seen_candidates.add(digest)
        stratum = tuple(item[k] for k in strata_keys)
        sort_val = item[order_key] if order_key is not None else idx
        buckets[stratum].append((sort_val, idx, item))

    if strata_order is not None:
        ordered_strata = _cartesian_strata(strata_keys, strata_order)
    else:
        ordered_strata = sorted(buckets.keys())

    if not ordered_strata:
        raise ValueError("No candidate strata available after exclusion")

    selected: list[dict[str, Any]] = []
    chosen_digests: set[str] = set()
    for stratum in ordered_strata:
        cell = buckets.get(stratum, [])
        if len(cell) < quota:
            raise ValueError(
                f"Insufficient candidates for stratum {stratum!r}: need {quota}, found {len(cell)}"
            )
        cell.sort(key=lambda entry: (entry[0], entry[1]))
        n = len(cell)
        for j in range(quota):
            pick = cell[(2 * j + 1) * n // (2 * quota)][2]
            digest = pick[digest_key]
            if digest in chosen_digests or digest in blocked:
                raise ValueError(f"Duplicate or excluded digest selected: {digest}")
            chosen_digests.add(digest)
            if metadata_fields is not None:
                record = {k: pick[k] for k in metadata_fields}
            else:
                record = dict(pick)
            selected.append(record)

    return selected


def _cartesian_strata(
    strata_keys: Sequence[str], strata_order: Mapping[str, Sequence[Any]]
) -> list[tuple[Any, ...]]:
    grid: list[tuple[Any, ...]] = [()]
    for key in strata_keys:
        if key not in strata_order:
            raise ValueError(f"Missing stratum order for key {key!r}")
        grid = [prefix + (val,) for prefix in grid for val in strata_order[key]]
    return grid


def lock_panels(
    pools: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    strata_keys: Sequence[str],
    quota: int | Mapping[str, int],
    prior_excluded: Iterable[str] = (),
    train_digests: Iterable[str] = (),
    expected_prior_count: int | None = None,
    digest_key: str = "digest",
    order_key: str | None = None,
    strata_order: Mapping[str, Sequence[Any]] | None = None,
    metadata_fields: Sequence[str] | None = None,
    pool_field: str | None = "panel",
    out_dir: Path | None = None,
    immutable: bool = True,
) -> LockResult:
    """Lock one or more disjoint stratified pools and optionally seal to disk.

    ``excluded.json`` stores the sorted prior-excluded digest set (including
    training-prefix overlaps) before this round's panels are consumed, matching
    the verifier contract ``len(selected_digests - prior_excluded) == len(expected)``.
    The next round should pass both ``excluded.json`` and ``expected.json`` to
    ``load_digests`` so panels never repeat across rounds.
    """
    prior = set(prior_excluded)
    if expected_prior_count is not None and len(prior) != expected_prior_count:
        raise ValueError(
            f"Expected {expected_prior_count} prior excluded digests, found {len(prior)}"
        )

    train_set = set(train_digests)
    pool_lists = {name: list(items) for name, items in pools.items()}
    candidate_digests = {
        item[digest_key] for items in pool_lists.values() for item in items if digest_key in item
    }
    train_overlap = candidate_digests & train_set
    blocked = set(prior) | train_overlap

    expected: list[dict[str, Any]] = []
    panel_counts: dict[str, int] = {}
    for pool_name, items in pool_lists.items():
        pool_quota = quota[pool_name] if isinstance(quota, Mapping) else quota
        picked = systematic_stratified_sample(
            items,
            strata_keys=strata_keys,
            quota=pool_quota,
            excluded=blocked,
            digest_key=digest_key,
            order_key=order_key,
            strata_order=strata_order,
            metadata_fields=metadata_fields,
        )
        for rec in picked:
            if pool_field is not None and pool_field not in rec:
                rec = dict(rec)
                rec[pool_field] = pool_name
            expected.append(rec)
            blocked.add(rec[digest_key])
        panel_counts[pool_name] = len(picked)

    prior_sorted = sorted(prior)
    expected_bytes = canonical_json(expected, indent=2)
    excluded_bytes = canonical_json(prior_sorted, indent=2)
    result = LockResult(
        expected=expected,
        prior_excluded=prior_sorted,
        dropped_from_training=len(train_overlap),
        panel_counts=panel_counts,
        expected_sha256=sha256_bytes(expected_bytes),
        excluded_sha256=sha256_bytes(excluded_bytes),
    )

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        manifest_bytes = canonical_json(
            {
                "dropped_from_training": result.dropped_from_training,
                "excluded_count": len(prior_sorted),
                "excluded_sha256": result.excluded_sha256,
                "expected_count": len(expected),
                "expected_sha256": result.expected_sha256,
                "panel_counts": panel_counts,
                "strata_keys": list(strata_keys),
            },
            indent=2,
        )
        for name, payload in (
            ("expected.json", expected_bytes),
            ("excluded.json", excluded_bytes),
            ("lock.json", manifest_bytes),
        ):
            target = out / name
            if immutable:
                persist_immutable(target, payload)
            else:
                target.write_bytes(payload)

    return result


def verify_lock(
    expected_path: Path,
    excluded_path: Path,
    *,
    digest_key: str = "digest",
    strata_keys: Sequence[str] | None = None,
    expected_count: int | None = None,
    expected_prior_count: int | None = None,
) -> dict[str, Any]:
    """Verify uniqueness, disjointness, and stratum balance of a locked panel."""
    expected = json.loads(Path(expected_path).read_text(encoding="utf-8"))
    excluded = json.loads(Path(excluded_path).read_text(encoding="utf-8"))
    if not isinstance(expected, list) or not isinstance(excluded, list):
        raise ValueError("expected.json and excluded.json must both be JSON lists")

    prior = set(excluded)
    if len(prior) != len(excluded):
        raise ValueError("excluded.json contains duplicate digests")
    if expected_prior_count is not None and len(prior) != expected_prior_count:
        raise ValueError(
            f"Expected {expected_prior_count} prior excluded digests, found {len(prior)}"
        )

    digests = [row[digest_key] for row in expected]
    if len(set(digests)) != len(digests):
        raise ValueError("expected.json contains duplicate digests")
    overlap = set(digests) & prior
    if overlap:
        raise ValueError(f"Leakage detected: {len(overlap)} expected digests appear in excluded.json")
    if expected_count is not None and len(expected) != expected_count:
        raise ValueError(f"Expected {expected_count} locked items, found {len(expected)}")

    strata_counts: dict[str, int] = {}
    if strata_keys:
        counts: dict[tuple[Any, ...], int] = defaultdict(int)
        for row in expected:
            counts[tuple(row[k] for k in strata_keys)] += 1
        strata_counts = {"/".join(str(x) for x in k): v for k, v in sorted(counts.items())}

    return {
        "expected_count": len(expected),
        "excluded_count": len(prior),
        "next_excluded_count": len(prior) + len(digests),
        "strata_counts": strata_counts,
        "expected_sha256": sha256_bytes(Path(expected_path).read_bytes()),
        "excluded_sha256": sha256_bytes(Path(excluded_path).read_bytes()),
    }
