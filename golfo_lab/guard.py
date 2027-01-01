"""Time and network-transfer self-destruct watchdog for ephemeral GPU instances.

Uses only the Python standard library so it can run directly inside bare cloud
containers without installing dependencies.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Callable, Protocol
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener


class GuardError(RuntimeError):
    """Raised when a guard preflight, heartbeat check, or teardown fails."""


@dataclass(frozen=True)
class HeartbeatStatus:
    """Parsed contents of a ``guard.status`` heartbeat file."""

    updated_epoch: int
    deadline_epoch: int
    transfer_bytes: int
    age_seconds: float
    remaining_seconds: float


@dataclass(frozen=True)
class GuardConfig:
    """Runtime limits for an ephemeral instance watchdog."""

    instance_id: int
    deadline_epoch: int | None
    max_transfer_bytes: int = 10_000_000_000
    max_delay_seconds: int = 6 * 3600
    poll_interval_seconds: float = 15.0
    status_path: Path = Path("guard.status")
    destroy_retries: int = 40
    destroy_retry_delay_seconds: float = 20.0


class InstanceProvider(Protocol):
    """Cloud backend interface for verifying and destroying a single instance."""

    def verify(self, instance_id: int) -> None:
        """Verify credentials and confirm ``instance_id`` is self-manageable."""

    def destroy(self, instance_id: int) -> tuple[int, dict]:
        """Request instance teardown; return ``(http_status, response_body)``."""


class _NoRedirect(HTTPRedirectHandler):
    """Never follow HTTP redirects so bearer tokens cannot leak off-origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class VastProvider:
    """Self-management provider for Vast.ai instances using container-scoped credentials."""

    def __init__(
        self,
        *,
        api_base: str = "https://console.vast.ai/api/v0/instances",
        env: dict[str, str] | None = None,
        timeout_seconds: float = 12.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.env = os.environ if env is None else env
        self.timeout_seconds = timeout_seconds

    def _request(self, method: str, instance_id: int) -> tuple[int, dict]:
        if self.env.get("CONTAINER_ID") != str(instance_id) or not self.env.get("CONTAINER_API_KEY"):
            raise GuardError("Expected container identity (CONTAINER_ID / CONTAINER_API_KEY) unavailable")
        url = f"{self.api_base}/{instance_id}/"
        req = Request(
            url,
            method=method,
            headers={"Authorization": "Bearer " + self.env["CONTAINER_API_KEY"]},
        )
        try:
            with build_opener(_NoRedirect()).open(req, timeout=self.timeout_seconds) as res:
                return res.status, json.load(res)
        except HTTPError as exc:
            return exc.code, {}
        except Exception:
            return 0, {}

    def verify(self, instance_id: int) -> None:
        if instance_id <= 0 or self.env.get("CONTAINER_ID") != str(instance_id):
            raise GuardError(f"Container ID mismatch for instance {instance_id}")
        status, data = self._request("GET", instance_id)
        record = data.get("instances") or data.get("instance") or data
        if isinstance(record, list):
            record = record[0] if len(record) == 1 else {}
        if status != 200 or not isinstance(record, dict) or str(record.get("id")) != str(instance_id):
            raise GuardError(f"Could not verify self-management API (HTTP {status})")

    def destroy(self, instance_id: int) -> tuple[int, dict]:
        return self._request("DELETE", instance_id)


class DryRunProvider:
    """No-op provider for local dry runs and integration testing."""

    def __init__(self) -> None:
        self.verified_ids: list[int] = []
        self.destroyed_ids: list[int] = []

    def verify(self, instance_id: int) -> None:
        if instance_id <= 0:
            raise GuardError("Instance ID must be positive")
        self.verified_ids.append(instance_id)

    def destroy(self, instance_id: int) -> tuple[int, dict]:
        self.destroyed_ids.append(instance_id)
        return 200, {"success": True, "dry_run": True}


def read_linux_net_bytes(proc_net_dev: Path = Path("/proc/net/dev")) -> int:
    """Sum rx+tx bytes across all non-loopback network interfaces on Linux."""
    total = 0
    for row in Path(proc_net_dev).read_text(encoding="utf-8").splitlines()[2:]:
        if ":" not in row:
            continue
        name, counters = row.split(":", 1)
        if name.strip() != "lo":
            fields = counters.split()
            total += int(fields[0]) + int(fields[8])
    return total


def write_heartbeat(path: Path, updated_epoch: int, deadline_epoch: int, transfer_bytes: int) -> None:
    """Atomically write the three-field ``guard.status`` heartbeat line."""
    target = Path(path)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(f"{updated_epoch} {deadline_epoch} {transfer_bytes}\n", encoding="utf-8")
    tmp.replace(target)


def check_heartbeat(
    status_path: Path,
    *,
    max_age_seconds: float = 110.0,
    max_bytes: int | None = None,
    min_remaining_seconds: float = 600.0,
    now: float | None = None,
) -> HeartbeatStatus:
    """Validate that an active guard heartbeat is fresh and within safety reserves."""
    target = Path(status_path)
    if not target.is_file():
        raise GuardError(f"Guard heartbeat missing: {target}")
    parts = target.read_text(encoding="utf-8").strip().split()
    if len(parts) != 3:
        raise GuardError(f"Malformed guard heartbeat in {target}: {parts!r}")
    updated, deadline, transferred = (int(parts[0]), int(parts[1]), int(parts[2]))
    current = time.time() if now is None else now
    age = current - updated
    remaining = deadline - current

    if age > max_age_seconds:
        raise GuardError(f"Guard heartbeat stale ({age:.1f}s > {max_age_seconds:.1f}s)")
    if max_bytes is not None and transferred > max_bytes:
        raise GuardError(f"Transfer reserve reached ({transferred} > {max_bytes} bytes)")
    if remaining < min_remaining_seconds:
        raise GuardError(
            f"Deadline reserve reached ({remaining:.1f}s < {min_remaining_seconds:.1f}s)"
        )
    return HeartbeatStatus(
        updated_epoch=updated,
        deadline_epoch=deadline,
        transfer_bytes=transferred,
        age_seconds=age,
        remaining_seconds=remaining,
    )


def run_guard(
    config: GuardConfig,
    provider: InstanceProvider,
    *,
    destroy_now: bool = False,
    transfer_meter: Callable[[], int] = read_linux_net_bytes,
    clock: Callable[[], float] = time.time,
    mono_clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = lambda msg: print(msg, flush=True),
) -> str:
    """Arm the watchdog, emit periodic heartbeats, and guarantee teardown on limit.

    Returns the reason teardown was triggered: ``"destroy-now"``, ``"deadline"``,
    ``"transfer-limit"``, or ``"meter-error"``.
    """
    if config.instance_id <= 0:
        raise GuardError("Instance ID must be positive")

    reason = "destroy-now"
    if not destroy_now:
        if config.deadline_epoch is None:
            raise GuardError("deadline_epoch is required unless destroy_now=True")
        now_wall = clock()
        delay = config.deadline_epoch - now_wall
        if not 0 < delay <= config.max_delay_seconds:
            raise GuardError(
                f"Invalid deadline delay {delay:.1f}s (must be in (0, {config.max_delay_seconds}])"
            )
        tstop = mono_clock() + delay
        provider.verify(config.instance_id)
        iso_deadline = datetime.fromtimestamp(config.deadline_epoch, timezone.utc).isoformat()
        log(f"ARMED {config.instance_id} {iso_deadline}")

        initial = transfer_meter()
        reason = "deadline"
        while clock() < config.deadline_epoch and mono_clock() < tstop:
            try:
                total = max(0, transfer_meter() - initial)
            except OSError:
                log("Transfer meter unavailable; triggering teardown")
                reason = "meter-error"
                break
            write_heartbeat(config.status_path, int(clock()), config.deadline_epoch, total)
            if total > config.max_transfer_bytes:
                log(f"Transfer limit reached ({total} > {config.max_transfer_bytes} bytes)")
                reason = "transfer-limit"
                break
            sleeper(config.poll_interval_seconds)

    for _ in range(config.destroy_retries):
        code, body = provider.destroy(config.instance_id)
        log(f"Cleanup request {config.instance_id} HTTP {code}")
        if code == 404 or (200 <= code < 300 and body.get("success", True)):
            return reason
        sleeper(config.destroy_retry_delay_seconds)

    raise GuardError("Cleanup failed after all retries; check provider console immediately")


def _parse_bytes(text: str) -> int:
    s = text.strip().upper()
    multipliers = {"GB": 1_000_000_000, "G": 1_000_000_000, "MB": 1_000_000, "M": 1_000_000, "KB": 1_000, "K": 1_000}
    for suffix, mult in multipliers.items():
        if s.endswith(suffix):
            return int(float(s[: -len(suffix)]) * mult)
    return int(s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ephemeral GPU time and transfer self-destruct guard.")
    parser.add_argument("instance", type=int, help="Numeric container/instance ID")
    parser.add_argument("when", help="UTC UNIX deadline timestamp, '+<minutes>m', or 'destroy-now'")
    parser.add_argument("--max-bytes", default="10GB", help="Max cumulative rx+tx bytes (default: 10GB)")
    parser.add_argument("--max-hours", type=float, default=6.0, help="Hard sanity ceiling on duration in hours")
    parser.add_argument("--poll-seconds", type=float, default=15.0, help="Heartbeat interval in seconds")
    parser.add_argument("--status-file", type=Path, default=Path("guard.status"))
    parser.add_argument("--provider", choices=("vast", "dry-run"), default="vast")
    args = parser.parse_args(argv)

    destroy_now = args.when == "destroy-now"
    deadline: int | None = None
    if not destroy_now:
        if args.when.startswith("+") and args.when.endswith("m"):
            deadline = int(time.time() + float(args.when[1:-1]) * 60.0)
        else:
            deadline = int(args.when)

    cfg = GuardConfig(
        instance_id=args.instance,
        deadline_epoch=deadline,
        max_transfer_bytes=_parse_bytes(args.max_bytes),
        max_delay_seconds=int(args.max_hours * 3600),
        poll_interval_seconds=args.poll_seconds,
        status_path=args.status_file,
    )
    provider: InstanceProvider = VastProvider() if args.provider == "vast" else DryRunProvider()
    meter = read_linux_net_bytes if args.provider == "vast" else (lambda: 0)
    try:
        run_guard(cfg, provider, destroy_now=destroy_now, transfer_meter=meter)
    except GuardError as exc:
        raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
