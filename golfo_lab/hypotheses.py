"""Plan one frozen-copy intervention from development probes and the campaign ledger."""
from __future__ import annotations

from copy import deepcopy
from http.client import HTTPConnection
import json
import math
from typing import Any, Sequence

from .hashutil import canonical_digest
from .ledger import check_ledger


SCHEMA = "golfo-lab/copy64-v1"
BASE = dict(factor=1, second=1, odds=1.0, unmatched=1.0, paired=1.0)
DISTANCES = ("1-8", "9-64", "65+")
LABELS = {
    "unmatched": "copy odds when the last token has no previous continuation",
    "odds": "copy odds across all contexts",
    "factor": "the weight on continuations of the last token",
    "second": "the extra weight on continuations of a two-token match",
    "paired": "copy odds after a two-token match",
}
GATE = {
    "primary_arm": "candidate", "arms": ["control", "candidate"],
    "references": {"control": 0.0}, "lower_is_better": True,
    "require_ci_excludes_zero": True, "primary_min_groups_improved": 3,
    "group_weights": {"es": .4, "ca": .2, "gl": .2, "eu": .2},
    "group_key": "lang", "strata_keys": ["source"], "denominator_key": "nbytes",
    "alpha": .05, "draws": 10000, "seed": 202,
}


def _number(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _snapshot(data: dict) -> dict:
    """Whitelist only the distance probe. Older studies omit diagnostics.split."""
    if not isinstance(data, dict):
        raise ValueError("Expected a development metrics object")
    probe = data.get("diagnostics", data)
    if not isinstance(probe, dict):
        raise ValueError("Missing development probes")
    split = probe.get("split", data.get("split"))
    scores = data.get("scores")
    if split is None and "diagnostics" in data and isinstance(scores, dict) and "dev" in scores:
        split = "dev"
    if split != "dev" or data.get("split", "dev") != "dev":
        raise ValueError("Only development probes are eligible")
    if any(item.get("arm", "copy64") != "copy64" for item in (probe, data)):
        raise ValueError("Expected probes from the copy64 arm")
    groups = probe.get("by_distance")
    if not isinstance(groups, dict) or "novel" not in groups or not any(k in groups for k in DISTANCES):
        raise ValueError("Need novel and repeated token probes from copy64")
    result = {}
    for key in ("novel", *DISTANCES):
        if key not in groups:
            continue
        row = groups[key]
        if (not isinstance(row, dict) or type(row.get("count")) is not int or row["count"] < 1
                or not _number(row.get("bits_saved"))):
            raise ValueError(f"Invalid development probe for {key}")
        result[key] = {"count": row["count"], "bits_saved": row["bits_saved"]}
    return result


def _summarize(probes: Sequence[dict]) -> dict:
    if not probes:
        raise ValueError("Supply at least one development probe")
    snapshots = [_snapshot(data) for data in probes]
    hashes = sorted(canonical_digest(s) for s in snapshots)
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate development probe")
    votes = {"tradeoff": 0, "net_cost": 0, "distant": 0}
    for snap in snapshots:
        def saved(keys):
            return math.fsum(snap[k]["bits_saved"] * snap[k]["count"] for k in keys if k in snap)

        repeats = saved(DISTANCES)
        votes["tradeoff"] += int(snap["novel"]["bits_saved"] < 0 < repeats)
        votes["net_cost"] += int(saved(snap) < 0)
        votes["distant"] += int(snap.get("65+", {}).get("bits_saved", 0) > 0)
    means = {}
    for k in ("novel", *DISTANCES):
        rows = [s[k] for s in snapshots if k in s]
        if rows:
            count = sum(r["count"] for r in rows)
            means[k] = dict(count=count, bits_saved=math.fsum(r["bits_saved"]*r["count"] for r in rows)/count)
    return dict(snapshots=len(snapshots), digests=hashes, votes=votes, by_distance=means)


def _moves(evidence):
    """Emit a coarse step and a smaller follow-up for each supported direction."""
    votes = evidence["votes"]
    threshold = evidence["snapshots"] / 2
    if votes["tradeoff"] > threshold:
        yield "unmatched", (.5, .8), (
            "Copying costs bits on new tokens but helps repeats. A missing continuation "
            "in the visible prefix may identify cases where less copying helps.")
    if votes["net_cost"] > threshold:
        yield "odds", (.5, .8), "On balance copying costs bits. Test a weaker copy gate everywhere."
    if votes["tradeoff"] > threshold:
        yield "factor", (4, 2), "Reward prior continuations of the last token to concentrate copy mass."
        yield "second", (4, 2), "Test whether matching two tokens improves continuation selection."
    if votes["distant"] > threshold:
        yield "paired", (2., 1.25), (
            "Distant repetitions benefit from copying. Test a two-token prefix match as a "
            "causal cue for increasing the gate, without using the target's distance.")


def _choose_local(model: str, evidence: dict, options: list[dict]) -> int:
    # Send aggregate numbers only. The model cannot create parameters or commands.
    prompt = ("Select one intervention for this frozen copy predictor. Return JSON "
              'of the form {"index":0} using a zero-based index. '
              + json.dumps(dict(evidence=evidence["by_distance"], options=[o["candidate"] for o in options]), allow_nan=False))
    body = json.dumps(dict(model=model, prompt=prompt, stream=False, format="json",
                           options=dict(temperature=0, seed=202)))
    conn = HTTPConnection("127.0.0.1", 11434, timeout=120)
    try:
        conn.request("POST", "/api/generate", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"Local model returned HTTP {response.status}")
        choice = json.loads(json.loads(response.read(65536))["response"])
        if (not isinstance(choice, dict) or set(choice) != {"index"} or type(choice["index"]) is not int
                or not 0 <= choice["index"] < len(options)):
            raise ValueError("Expected one admissible proposal index")
        return choice["index"]
    finally:
        conn.close()


def propose_next(entries: Sequence[dict], probes: Sequence[dict], *, model: str | None = None,
                 promotion_rule: dict | None = None) -> dict:
    """Return one falsifiable experiment or an explicit stop. Never run or append it."""
    summary = check_ledger(entries)
    evidence = _summarize(probes)
    control, parent = BASE.copy(), None
    seen = {canonical_digest(control)}
    questions = set()
    history = []
    harmful = set()
    for row in entries:
        decision = row["decision"]
        if decision == "aborted":
            continue
        questions.add(row["question"].strip().casefold())
        link = row.get("hypothesis")
        if not link or link.get("schema") != SCHEMA:
            continue
        rule = link["candidate"]
        if (set(rule) != set(BASE) or any(type(rule[k]) is not type(v) or not 0 < rule[k] <= 64
                                           for k, v in BASE.items())):
            raise ValueError("Invalid copy64 parameters in ledger")
        seen.add(canonical_digest(rule))
        interval = row.get("ci_95")
        history.append(dict(run_id=row["run_id"], decision=decision, candidate=rule,
                            delta=row.get("delta"), ci_95=interval))
        # A clearly harmful change gets no smaller retry against this control.
        if (decision == "rejected" and interval and interval[0] > 0
                and row.get("metric_name", "weighted_bpb") == "weighted_bpb"):
            harmful.add((link.get("parent_run"), link.get("field")))
        if decision == "promoted":
            control, parent = rule.copy(), row["run_id"]

    context = dict(schema=SCHEMA, ledger_sha256=canonical_digest(entries),
                   prior_excluded=summary["cumulative_excluded_items"], history=history,
                   parent_run=parent, control=control, evidence=evidence)
    options = []
    for field, steps, reason in _moves(evidence):
        if control[field] != BASE[field] or (parent, field) in harmful:
            continue  # isolate one new change per comparison
        for value in steps:
            candidate = dict(control, **{field: value})
            question = (f"Does changing {LABELS[field]} from {control[field]:g} to {value:g} "
                        f"lower weighted BPB versus {parent or 'copy64'}?")
            if canonical_digest(candidate) not in seen and question.casefold() not in questions:
                options.append(dict(candidate=candidate, field=field, question=question, rationale=reason))
                break
    if not options:
        return dict(context, status="stop", reason="No untried intervention supported by a majority of probes.")
    index = _choose_local(model, evidence, options) if model else 0
    payload = dict(context, **options[index], status="proposed", model=model,
                   prediction="Lower weighted BPB on the same frozen checkpoint and paired documents.",
                   falsification=("Reject if any preregistered promotion condition fails." if promotion_rule else
                                  "Reject unless the paired 95% interval is below zero and at least three languages improve."),
                   protocol="Lock a fresh panel excluding all prior and probe documents. Hold the model, tokenizer, "
                            "window and any Lean-certified switching rate fixed. Score both rules on identical targets.",
                   promotion_rule=deepcopy(promotion_rule or GATE))
    return dict(payload, proposal_sha256=canonical_digest(payload))


def proposal_link(proposal: dict) -> dict:
    """Bind the rule and exact sealed plan to a ledger entry without copying probe data."""
    if not isinstance(proposal, dict):
        raise ValueError("Expected a proposal object")
    payload = dict(proposal)
    checksum = payload.pop("proposal_sha256", None)
    if (payload.get("schema") != SCHEMA or payload.get("status") != "proposed"
            or canonical_digest(payload) != checksum):
        raise ValueError("Invalid or changed proposal")
    return dict(schema=SCHEMA, candidate=payload["candidate"], field=payload["field"],
                parent_run=payload["parent_run"], proposal_sha256=checksum)
