"""Generic Lean 4 proof-gate certification with axiom and source-immutability checks."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Callable, Sequence

from .hashutil import sha256_file


STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


def parse_certified_output(
    output: str,
    *,
    theorems: Sequence[str],
    accept_prefix: str = "ACCEPT ",
    allowed_axioms: frozenset[str] = STANDARD_AXIOMS,
) -> list[str]:
    """Verify ``#print axioms`` lines for ``theorems`` and extract admitted candidates."""
    if "sorry" in output:
        raise ValueError("Proof output contains unverified 'sorry'")

    lines = output.splitlines()
    for theorem in theorems:
        matches = [s for s in lines if s.startswith(f"'{theorem}' ")]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous axiom check for theorem {theorem!r}")
        line = matches[0]
        if line.endswith(" does not depend on any axioms"):
            continue
        dep_match = re.fullmatch(r"'.+' depends on axioms: \[(.+)\]", line)
        if not dep_match:
            raise ValueError(f"Unrecognized axiom check line for {theorem!r}: {line!r}")
        used = {item.strip() for item in dep_match.group(1).split(",") if item.strip()}
        untrusted = used - allowed_axioms
        if untrusted:
            raise ValueError(f"Unverified axioms in {theorem!r}: {sorted(untrusted)}")

    return [line.removeprefix(accept_prefix).strip() for line in lines if line.startswith(accept_prefix)]


def certify_lean(
    entry_file: Path,
    *,
    support_files: Sequence[Path] = (),
    theorems: Sequence[str],
    out_dir: Path | None = None,
    accept_prefix: str = "ACCEPT ",
    allowed_axioms: frozenset[str] = STANDARD_AXIOMS,
    lean_binary: str = "lean",
    validator: Callable[[list[str]], Any] | None = None,
) -> dict[str, Any]:
    """Compile support Lean 4 modules, run ``entry_file``, and verify axioms & digests.

    Ensures source files are byte-identical before and after invocation so the
    proof gate cannot be silently altered mid-run.
    """
    entry = Path(entry_file).resolve()
    supports = [Path(p).resolve() for p in support_files]
    all_sources = [*supports, entry]

    def snapshot_hashes() -> dict[str, str]:
        return {p.name: sha256_file(p) for p in all_sources}

    before = snapshot_hashes()
    tmp_parent = Path(out_dir) if out_dir is not None else None
    if tmp_parent is not None:
        tmp_parent.mkdir(parents=True, exist_ok=True)

    diagnostics: list[str] = []
    with tempfile.TemporaryDirectory(dir=tmp_parent) as build_dir:
        env = dict(os.environ, LEAN_PATH=str(Path(build_dir).resolve()))

        def run_lean(*args: str) -> str:
            proc = subprocess.run(
                [lean_binary, *args],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
            )
            if proc.returncode != 0:
                raise RuntimeError(proc.stdout.strip() or f"lean exited with code {proc.returncode}")
            return proc.stdout.strip()

        lean_version = run_lean("--version")
        for sup in supports:
            olean = Path(build_dir) / (sup.stem + ".olean")
            out = run_lean("-o", str(olean), str(sup))
            if out:
                diagnostics.extend(out.splitlines())

        entry_out = run_lean("--run", str(entry))
        if entry_out:
            diagnostics.extend(entry_out.splitlines())

    if snapshot_hashes() != before:
        raise ValueError("Lean source files changed during certification")

    admitted = parse_certified_output(
        entry_out,
        theorems=theorems,
        accept_prefix=accept_prefix,
        allowed_axioms=allowed_axioms,
    )
    if validator is not None:
        validator(admitted)

    return {
        "lean_version": lean_version,
        "sources": before,
        "theorems": list(theorems),
        "admitted": admitted,
        "diagnostics": diagnostics,
    }
