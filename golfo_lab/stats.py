"""Paired stratified bootstrap confidence intervals and preregistered promotion gates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import random
from typing import Any, Mapping, Sequence


try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional acceleration
    _np = None


@dataclass(frozen=True)
class PromotionRule:
    """Preregistered decision rule frozen before inspecting evaluation results."""

    primary_arm: str
    references: Mapping[str, float]
    lower_is_better: bool = True
    require_ci_excludes_zero: bool = True
    required_all_slices: tuple[str, ...] = ()
    primary_reference: str | None = None
    primary_min_groups_improved: int | None = None
    primary_no_regression_slices: tuple[str, ...] = ()
    alpha: float = 0.05
    draws: int = 10_000
    seed: int = 101


def weighted_ratio_score(
    rows: Sequence[Mapping[str, Any]],
    *,
    value_key: str,
    group_weights: Mapping[str, float],
    group_key: str = "lang",
    denominator_key: str | None = "nbytes",
    scale: float = 1.0 / math.log(2.0),
) -> dict[str, Any]:
    """Compute per-group and weighted aggregate ratio (or mean) over ``rows``."""
    by_group: dict[str, float] = {}
    weighted = 0.0
    for group, weight in group_weights.items():
        subset = [r for r in rows if r[group_key] == group]
        if not subset:
            raise ValueError(f"Missing rows for group {group!r}")
        num = sum(float(r[value_key]) for r in subset)
        den = (
            sum(float(r[denominator_key]) for r in subset)
            if denominator_key is not None
            else float(len(subset))
        )
        if den <= 0:
            raise ValueError(f"Non-positive denominator for group {group!r}")
        score = (num / den) * scale
        by_group[group] = score
        weighted += weight * score
    return {"weighted": weighted, "by_group": by_group, "count": len(rows)}


def paired_stratified_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    contrasts: Mapping[str, Mapping[str, float]],
    *,
    group_weights: Mapping[str, float],
    group_key: str = "lang",
    strata_keys: Sequence[str] = ("source",),
    denominator_key: str | None = "nbytes",
    scale: float = 1.0 / math.log(2.0),
    draws: int = 10_000,
    seed: int = 101,
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Compute paired stratified bootstrap CIs for arbitrary linear arm contrasts.

    Each contrast maps column names to linear coefficients, e.g.:
      - pairwise difference: ``{"candidate_full": 1.0, "base_full": -1.0}``
      - 2x2 interaction: ``{"copy32": 1.0, "plain32": -1.0, "copy64": -1.0, "plain64": 1.0}``

    Within every ``(group, *strata_keys)`` cell, the exact same resampled row
    indices are applied to every contrast simultaneously.
    """
    if draws <= 0:
        raise ValueError("draws must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if not contrasts:
        raise ValueError("contrasts must be non-empty")

    names = list(contrasts.keys())
    exprs = [contrasts[n] for n in names]
    n_expr = len(names)

    # Group rows by (group_val, sub_stratum_tuple)
    cells_by_group: dict[Any, dict[tuple[Any, ...], list[Mapping[str, Any]]]] = {
        g: defaultdict(list) for g in group_weights
    }
    for row in rows:
        g = row[group_key]
        if g not in cells_by_group:
            continue
        sub = tuple(row[k] for k in strata_keys)
        cells_by_group[g][sub].append(row)

    for g, cells in cells_by_group.items():
        if not cells:
            raise ValueError(f"No rows available for group {g!r}")

    q_lo, q_hi = alpha / 2.0, 1.0 - alpha / 2.0

    if _np is not None:
        return _bootstrap_numpy(
            cells_by_group, names, exprs, group_weights, denominator_key, scale, draws, seed, q_lo, q_hi
        )
    return _bootstrap_stdlib(
        cells_by_group, names, exprs, group_weights, denominator_key, scale, draws, seed, q_lo, q_hi
    )


def _bootstrap_numpy(
    cells_by_group: Mapping[Any, Mapping[tuple[Any, ...], list[Mapping[str, Any]]]],
    names: list[str],
    exprs: list[Mapping[str, float]],
    group_weights: Mapping[str, float],
    denominator_key: str | None,
    scale: float,
    draws: int,
    seed: int,
    q_lo: float,
    q_hi: float,
) -> dict[str, dict[str, Any]]:
    rng = _np.random.default_rng(seed)
    n_expr = len(names)
    point = _np.zeros(n_expr, dtype=_np.float64)
    boots = _np.zeros((draws, n_expr), dtype=_np.float64)
    by_group: dict[Any, Any] = {}

    for group, weight in group_weights.items():
        obs = _np.zeros(n_expr + 1, dtype=_np.float64)
        acc = _np.zeros((draws, n_expr + 1), dtype=_np.float64)
        for sub in sorted(cells_by_group[group].keys()):
            items = cells_by_group[group][sub]
            mat = _np.asarray(
                [
                    [float(r[denominator_key]) if denominator_key is not None else 1.0]
                    + [sum(float(r[k]) * float(v) for k, v in expr.items()) for expr in exprs]
                    for r in items
                ],
                dtype=_np.float64,
            )
            obs += mat.sum(axis=0)
            idx = rng.integers(len(items), size=(draws, len(items)))
            acc += mat[idx].sum(axis=1)
        g_point = (obs[1:] / obs[0]) * scale
        by_group[group] = g_point
        point += weight * g_point
        boots += weight * (acc[:, 1:] / acc[:, 0:1]) * scale

    bounds = _np.quantile(boots, [q_lo, q_hi], axis=0)
    return {
        name: {
            "point": float(point[i]),
            "interval": [float(bounds[0, i]), float(bounds[1, i])],
            "by_group": {str(g): float(by_group[g][i]) for g in group_weights},
        }
        for i, name in enumerate(names)
    }


def _quantile_sorted(values: list[float], q: float) -> float:
    pos = q * (len(values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def _bootstrap_stdlib(
    cells_by_group: Mapping[Any, Mapping[tuple[Any, ...], list[Mapping[str, Any]]]],
    names: list[str],
    exprs: list[Mapping[str, float]],
    group_weights: Mapping[str, float],
    denominator_key: str | None,
    scale: float,
    draws: int,
    seed: int,
    q_lo: float,
    q_hi: float,
) -> dict[str, dict[str, Any]]:
    rng = random.Random(seed)
    n_expr = len(names)
    point = [0.0] * n_expr
    boots = [[0.0] * draws for _ in range(n_expr)]
    by_group: dict[Any, list[float]] = {}

    for group, weight in group_weights.items():
        obs_den = 0.0
        obs_num = [0.0] * n_expr
        draw_den = [0.0] * draws
        draw_num = [[0.0] * draws for _ in range(n_expr)]
        for sub in sorted(cells_by_group[group].keys()):
            items = cells_by_group[group][sub]
            dens = [float(r[denominator_key]) if denominator_key is not None else 1.0 for r in items]
            nums = [
                [sum(float(r[k]) * float(v) for k, v in expr.items()) for r in items]
                for expr in exprs
            ]
            n = len(items)
            obs_den += sum(dens)
            for e in range(n_expr):
                obs_num[e] += sum(nums[e])
            for d in range(draws):
                picks = [rng.randrange(n) for _ in range(n)]
                draw_den[d] += sum(dens[p] for p in picks)
                for e in range(n_expr):
                    vals = nums[e]
                    draw_num[e][d] += sum(vals[p] for p in picks)

        g_point = [(obs_num[e] / obs_den) * scale for e in range(n_expr)]
        by_group[group] = g_point
        for e in range(n_expr):
            point[e] += weight * g_point[e]
            b_e = boots[e]
            dn_e = draw_num[e]
            for d in range(draws):
                b_e[d] += weight * (dn_e[d] / draw_den[d]) * scale

    out: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(names):
        sorted_draws = sorted(boots[i])
        out[name] = {
            "point": point[i],
            "interval": [_quantile_sorted(sorted_draws, q_lo), _quantile_sorted(sorted_draws, q_hi)],
            "by_group": {str(g): by_group[g][i] for g in group_weights},
        }
    return out


def evaluate_gate(
    rows: Sequence[Mapping[str, Any]],
    rule: PromotionRule,
    *,
    arms: Sequence[str],
    group_weights: Mapping[str, float],
    group_key: str = "lang",
    strata_keys: Sequence[str] = ("source",),
    denominator_key: str | None = "nbytes",
    arm_column_suffix: str = "",
    scale: float = 1.0 / math.log(2.0),
    slices: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Evaluate a preregistered promotion rule on per-document scored rows."""
    all_slices: dict[str, list[int]] = {"all": list(range(len(rows)))}
    if slices:
        for name, indices in slices.items():
            all_slices[name] = list(indices)

    scores: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in arms:
        col = arm + arm_column_suffix
        scores[arm] = {}
        for slice_name, indices in all_slices.items():
            subset = [rows[i] for i in indices]
            scores[arm][slice_name] = weighted_ratio_score(
                subset,
                value_key=col,
                group_weights=group_weights,
                group_key=group_key,
                denominator_key=denominator_key,
                scale=scale,
            )

    primary_col = rule.primary_arm + arm_column_suffix
    contrast_spec = {
        ref: {primary_col: 1.0, ref + arm_column_suffix: -1.0} for ref in rule.references
    }
    boot = paired_stratified_bootstrap(
        rows,
        contrast_spec,
        group_weights=group_weights,
        group_key=group_key,
        strata_keys=strata_keys,
        denominator_key=denominator_key,
        scale=scale,
        draws=rule.draws,
        seed=rule.seed,
        alpha=rule.alpha,
    )

    primary_ref = rule.primary_reference or next(iter(rule.references))
    sign = -1.0 if rule.lower_is_better else 1.0
    comparisons: dict[str, dict[str, Any]] = {}

    for ref, min_gain in rule.references.items():
        deltas = {
            s: scores[rule.primary_arm][s]["weighted"] - scores[ref][s]["weighted"]
            for s in all_slices
        }
        lo, hi = boot[ref]["interval"]
        groups_improved = sum(
            (scores[rule.primary_arm]["all"]["by_group"][g] - scores[ref]["all"]["by_group"][g]) * sign > 0
            for g in group_weights
        )

        # Positive signed_delta means improvement in the desired direction.
        passed = (deltas["all"] * sign) >= min_gain
        if rule.require_ci_excludes_zero:
            passed = passed and ((hi < 0) if rule.lower_is_better else (lo > 0))
        for s_name in rule.required_all_slices:
            if s_name not in deltas:
                raise ValueError(f"Required slice {s_name!r} missing from slices")
            passed = passed and ((deltas[s_name] * sign) > 0)
        if ref == primary_ref:
            if rule.primary_min_groups_improved is not None:
                passed = passed and (groups_improved >= rule.primary_min_groups_improved)
            for s_name in rule.primary_no_regression_slices:
                if s_name not in deltas:
                    raise ValueError(f"No-regression slice {s_name!r} missing from slices")
                passed = passed and ((deltas[s_name] * sign) >= 0)

        comparisons[ref] = {
            "delta": deltas,
            "interval": [lo, hi],
            "groups_improved": groups_improved,
            "required_gain": min_gain,
            "qualifies": bool(passed),
        }

    advance = all(entry["qualifies"] for entry in comparisons.values())
    return {
        "advance": advance,
        "primary_arm": rule.primary_arm,
        "lower_is_better": rule.lower_is_better,
        "draws": rule.draws,
        "seed": rule.seed,
        "alpha": rule.alpha,
        "scores": scores,
        "comparisons": comparisons,
    }


def render_gate_report(
    analysis: Mapping[str, Any],
    *,
    title: str = "Paired Experiment Report",
    metric_label: str = "Weighted BPB",
    arm_labels: Mapping[str, str] | None = None,
    group_labels: Mapping[str, str] | None = None,
) -> str:
    """Render a concise Markdown report from the output of ``evaluate_gate``."""
    labels = arm_labels or {}
    glabels = group_labels or {}
    scores = analysis["scores"]
    comps = analysis["comparisons"]
    primary = analysis["primary_arm"]
    groups = list(next(iter(scores.values()))["all"]["by_group"].keys())
    extra_slices = [s for s in next(iter(scores.values())).keys() if s != "all"]

    def arm_name(k: str) -> str:
        return labels.get(k, k)

    verdict = (
        f"**Advance `{arm_name(primary)}`.** All preregistered promotion criteria passed."
        if analysis["advance"]
        else f"**Hold reference.** `{arm_name(primary)}` did not meet all preregistered criteria."
    )
    lines = [f"# {title}", "", verdict, ""]

    header = ["Arm", metric_label] + [glabels.get(g, g) for g in groups]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|")
    for arm, slice_map in scores.items():
        all_s = slice_map["all"]
        vals = [f"{all_s['weighted']:.6f}"] + [f"{all_s['by_group'][g]:.6f}" for g in groups]
        lines.append("| " + arm_name(arm) + " | " + " | ".join(vals) + " |")

    lines.extend(
        [
            "",
            f"## Paired contrasts for {arm_name(primary)}",
            "",
            f"Intervals use {analysis['draws']:,} paired stratified bootstrap draws "
            f"(seed {analysis['seed']}, alpha={analysis['alpha']}).",
            "",
        ]
    )
    c_header = ["Reference", "Change", "Paired CI", "Groups improved"] + extra_slices + ["Passed"]
    lines.append("| " + " | ".join(c_header) + " |")
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(c_header) - 2) + ["---"]) + "|")
    for ref, entry in comps.items():
        lo, hi = entry["interval"]
        d = entry["delta"]
        row = [
            arm_name(ref),
            f"{d['all']:+.6f}",
            f"[{lo:+.6f}, {hi:+.6f}]",
            f"{entry['groups_improved']}/{len(groups)}",
        ]
        row.extend(f"{d[s]:+.6f}" for s in extra_slices)
        row.append("Yes" if entry["qualifies"] else "No")
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines) + "\n"
