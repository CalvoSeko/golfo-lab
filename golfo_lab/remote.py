"""Hardened remote bash bootstrap generator for guarded GPU runs."""

from __future__ import annotations

from dataclasses import dataclass, field
import shlex
from typing import Sequence


@dataclass(frozen=True)
class BootstrapSpec:
    """Declarative specification for a hardened remote run script."""

    command: str
    out_dir: str = "resultados/run"
    lock_file: str = "suite.lock"
    guard_status_file: str = "guard.status"
    guard_max_age_seconds: int = 110
    guard_max_bytes: int = 9_500_000_000
    guard_min_remaining_seconds: int = 300
    timeout_reserve_seconds: int = 300
    kill_after_seconds: int = 20
    python_path_prefix: str = "/venv/main/bin"
    runtime_dir: str = "runtime"
    dependencies: Sequence[str] = field(default_factory=tuple)
    no_deps_packages: Sequence[str] = field(default_factory=tuple)
    pre_checks: Sequence[str] = field(default_factory=tuple)
    post_checks: Sequence[str] = field(default_factory=tuple)
    require_bf16_gpu: bool = True
    strip_env_vars: Sequence[str] = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "CONTAINER_API_KEY")


def render_bootstrap_script(spec: BootstrapSpec) -> str:
    """Render a deterministic, LF-only hardened bash runner wired to ``guard.status``.

    Key invariants enforced by the generated script:
    - ``set -euo pipefail`` and ``umask 077``
    - Unsets provider / hub secrets so the workload never sees ``CONTAINER_API_KEY``
    - Acquires an exclusive ``flock`` so duplicate launches fail fast
    - Checks ``guard_ok`` before setup, before execution, and after execution
    - Computes ``timeout`` dynamically from the guard deadline minus reserve
    """
    lines: list[str] = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "umask 077",
        'cd "$(dirname "$0")"',
    ]
    if spec.python_path_prefix:
        lines.append(f'export PATH="{spec.python_path_prefix}:$PATH"')
    lines.extend(
        [
            "export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false",
            "export PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True",
            "export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DOWNLOAD_TIMEOUT=120",
        ]
    )
    if spec.strip_env_vars:
        lines.append("unset " + " ".join(spec.strip_env_vars))
    lines.append('export HF_HOME="$PWD/cache"')
    lines.extend(
        [
            "guard_ok() {",
            f"  read -r updated limit bytes < {shlex.quote(spec.guard_status_file)}",
            f"  if (( $(date +%s) - updated > {spec.guard_max_age_seconds} "
            f"|| bytes > {spec.guard_max_bytes} "
            f"|| limit - $(date +%s) < {spec.guard_min_remaining_seconds} )); then",
            '    echo "Guard stale or reserve reached" >&2',
            "    exit 3",
            "  fi",
            "}",
            "guard_ok",
            f"out={shlex.quote(spec.out_dir)}",
            'mkdir -p "$out"',
            f"exec 9>{shlex.quote(spec.lock_file)}",
            "flock -n 9 || exit 4",
        ]
    )

    if spec.require_bf16_gpu:
        lines.extend(
            [
                "python - <<'PY'",
                "import torch",
                "print(torch.__version__, torch.cuda.get_device_name())",
                "assert torch.cuda.device_count() >= 1 and torch.cuda.is_bf16_supported()",
                "PY",
            ]
        )

    if spec.dependencies or spec.no_deps_packages:
        rt = shlex.quote(spec.runtime_dir)
        lines.append(f"if ! test -e {rt}/.ready; then")
        if spec.dependencies:
            quoted_deps = " ".join(shlex.quote(d) for d in spec.dependencies)
            lines.extend(
                [
                    f"  deps=({quoted_deps})",
                    "  if command -v uv >/dev/null; then",
                    f'    uv pip install --python "$(command -v python)" --no-cache --quiet --target "$PWD/{spec.runtime_dir}" "${{deps[@]}}"',
                    "  else",
                    f'    python -m pip install --target "$PWD/{spec.runtime_dir}" --no-cache-dir --quiet "${{deps[@]}}"',
                    "  fi",
                ]
            )
        if spec.no_deps_packages:
            quoted_nd = " ".join(shlex.quote(d) for d in spec.no_deps_packages)
            lines.extend(
                [
                    f"  nodeps=({quoted_nd})",
                    "  if command -v uv >/dev/null; then",
                    f'    uv pip install --python "$(command -v python)" --no-cache --no-deps --quiet --target "$PWD/{spec.runtime_dir}" "${{nodeps[@]}}"',
                    "  else",
                    f'    python -m pip install --no-cache-dir --no-deps --quiet --target "$PWD/{spec.runtime_dir}" "${{nodeps[@]}}"',
                    "  fi",
                ]
            )
        lines.extend(
            [
                f'  touch "$PWD/{spec.runtime_dir}/.ready"',
                "fi",
                f'export PYTHONPATH="$PWD/{spec.runtime_dir}:$PWD"',
            ]
        )
    else:
        lines.append('export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"')

    for check in spec.pre_checks:
        lines.append(check)

    lines.extend(
        [
            "guard_ok",
            f"remaining=$(( limit - $(date +%s) - {spec.timeout_reserve_seconds} ))",
            'if (( remaining <= 0 )); then echo "Insufficient time remaining" >&2; exit 3; fi',
            'echo "START $(date -u +%FT%TZ) $remaining"',
            f'timeout --kill-after={spec.kill_after_seconds} "$remaining" {spec.command}',
            "guard_ok",
        ]
    )

    for check in spec.post_checks:
        lines.append(check)

    lines.append('echo "DONE $(date -u +%FT%TZ)"')
    return "\n".join(lines) + "\n"
