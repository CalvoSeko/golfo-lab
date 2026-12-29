"""Comprueba las pruebas locales con Lean antes de admitir tasas de cambio."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
SOURCES = ("Mezcla.lean", "Buscar.lean")
GRID = [2**k for k in range(6, 14)]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def admitted(output):
    """Falla si la lista emitida o las dependencias de las pruebas han cambiado."""
    axioms = {"propext", "Classical.choice", "Quot.sound"}
    for theorem in ("posteriorFloor", "suffixBound", "twelveBits", "rollingBound", "acceptedList"):
        lines = [s for s in output.splitlines() if s.startswith(f"'Buscar.{theorem}' ")]
        if len(lines) != 1:
            raise ValueError(f"Falta la comprobación de {theorem}")
        if lines[0].endswith(" does not depend on any axioms"):
            continue
        deps = re.fullmatch(r"'.+' depends on axioms: \[(.+)\]", lines[0])
        if not deps or not set(deps[1].split(", ")) <= axioms:
            raise ValueError(f"Axiomas sin verificar en {theorem}")
    rates = [int(s.removeprefix("ACCEPT ")) for s in output.splitlines() if s.startswith("ACCEPT ")]
    if not rates or rates != [d for d in GRID if d**1001 <= 4096 * (d-1)**1000]:
        raise ValueError("Lean y el control entero no coinciden")
    return rates


def certify(out):
    def sources():
        return {name: sha(HERE / name) for name in SOURCES}

    before = sources()
    with tempfile.TemporaryDirectory(dir=out) as build:
        def run(*args):
            result = subprocess.run(["lean", *args], env=dict(os.environ, LEAN_PATH=str(Path(build).resolve())),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
            if result.returncode or "sorry" in result.stdout:
                raise RuntimeError(result.stdout)
            return result.stdout.strip()

        version = run("--version")
        base = run("-o", str(Path(build) / "Mezcla.olean"), str(HERE / SOURCES[0]))
        search = run("--run", str(HERE / SOURCES[1]))
    if before != sources():
        raise ValueError("Cambió el código Lean durante la comprobación")
    return dict(lean=version, sources=before, grid=GRID, denominators=admitted(search),
                max_bits=12, max_length=1000, diagnostics=(base + "\n" + search).splitlines())
