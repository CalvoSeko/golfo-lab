"""Tests for the GPU self-destruct guard and remote bootstrap generator."""

from pathlib import Path
import tempfile
import unittest

from golfo_lab.guard import (
    DryRunProvider,
    GuardConfig,
    GuardError,
    VastProvider,
    _NoRedirect,
    check_heartbeat,
    read_linux_net_bytes,
    run_guard,
    write_heartbeat,
)
from golfo_lab.remote import BootstrapSpec, render_bootstrap_script


class _FlakyProvider:
    def __init__(self, fail_verify: bool = False, delete_codes=(500, 200)):
        self.fail_verify = fail_verify
        self.delete_codes = list(delete_codes)
        self.deletes = 0

    def verify(self, instance_id: int) -> None:
        if self.fail_verify:
            raise GuardError("Auth rejected")

    def destroy(self, instance_id: int) -> tuple[int, dict]:
        self.deletes += 1
        code = self.delete_codes.pop(0) if self.delete_codes else 500
        return code, {"success": code == 200}


class GuardAndRemoteTests(unittest.TestCase):
    def test_deadline_and_heartbeat_and_retries(self):
        now = [1_700_000_000.0]
        mono = [100.0]
        net = [1_000]

        def sleep_fn(sec: float) -> None:
            now[0] += sec
            mono[0] += sec
            net[0] += 500

        with tempfile.TemporaryDirectory() as tmp:
            status_path = Path(tmp) / "guard.status"
            provider = _FlakyProvider(delete_codes=[503, 200])
            cfg = GuardConfig(
                instance_id=42,
                deadline_epoch=int(now[0] + 30),
                max_transfer_bytes=10_000,
                poll_interval_seconds=15.0,
                status_path=status_path,
                destroy_retries=5,
                destroy_retry_delay_seconds=1.0,
            )
            reason = run_guard(
                cfg,
                provider,
                transfer_meter=lambda: net[0],
                clock=lambda: now[0],
                mono_clock=lambda: mono[0],
                sleeper=sleep_fn,
                log=lambda _: None,
            )
            self.assertEqual(reason, "deadline")
            self.assertEqual(provider.deletes, 2)
            self.assertTrue(status_path.is_file())

    def test_transfer_cap_and_meter_error_trigger_teardown(self):
        with tempfile.TemporaryDirectory() as tmp:
            status_path = Path(tmp) / "guard.status"
            provider = DryRunProvider()
            ticks = iter([1000, 1000 + 2500])
            cfg = GuardConfig(
                instance_id=7,
                deadline_epoch=2000,
                max_transfer_bytes=2000,
                status_path=status_path,
            )
            reason = run_guard(
                cfg,
                provider,
                transfer_meter=lambda: next(ticks),
                clock=lambda: 1000.0,
                mono_clock=lambda: 10.0,
                sleeper=lambda _: None,
                log=lambda _: None,
            )
            self.assertEqual(reason, "transfer-limit")
            self.assertEqual(provider.destroyed_ids, [7])

            provider2 = DryRunProvider()
            calls = [0]

            def bad_meter():
                calls[0] += 1
                if calls[0] == 1:
                    return 0
                raise OSError("proc unavailable")

            reason2 = run_guard(
                cfg,
                provider2,
                transfer_meter=bad_meter,
                clock=lambda: 1000.0,
                mono_clock=lambda: 10.0,
                sleeper=lambda _: None,
                log=lambda _: None,
            )
            self.assertEqual(reason2, "meter-error")
            self.assertEqual(provider2.destroyed_ids, [7])

    def test_preflight_failure_aborts_before_arming(self):
        cfg = GuardConfig(instance_id=9, deadline_epoch=2000)
        with self.assertRaises(GuardError):
            run_guard(
                cfg,
                _FlakyProvider(fail_verify=True),
                transfer_meter=lambda: 0,
                clock=lambda: 1000.0,
                mono_clock=lambda: 0.0,
                sleeper=lambda _: None,
                log=lambda _: None,
            )

    def test_check_heartbeat_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "guard.status"
            write_heartbeat(p, 1000, 2000, 500)
            ok = check_heartbeat(p, max_age_seconds=100, max_bytes=1000, min_remaining_seconds=600, now=1050)
            self.assertEqual(ok.transfer_bytes, 500)

            with self.assertRaisesRegex(GuardError, "stale"):
                check_heartbeat(p, max_age_seconds=10, now=1050)
            with self.assertRaisesRegex(GuardError, "Transfer reserve"):
                check_heartbeat(p, max_bytes=400, now=1050)
            with self.assertRaisesRegex(GuardError, "Deadline reserve"):
                check_heartbeat(p, min_remaining_seconds=1000, now=1050)

    def test_linux_net_dev_parsing_and_no_redirect(self):
        sample = (
            "Inter-|   Receive |  Transmit\n"
            " face |bytes packets errs drop fifo frame compressed multicast|bytes packets errs drop fifo colls carrier compressed\n"
            "    lo: 999999 10 0 0 0 0 0 0 999999 10 0 0 0 0 0 0\n"
            "  eth0: 1200 10 0 0 0 0 0 0 3400 10 0 0 0 0 0 0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "dev"
            proc.write_text(sample, encoding="utf-8")
            self.assertEqual(read_linux_net_bytes(proc), 4600)

        self.assertIsNone(_NoRedirect().redirect_request(None, None, 302, "", {}, "https://evil.example"))
        with self.assertRaises(GuardError):
            VastProvider(env={}).verify(123)

    def test_render_bootstrap_script_invariants(self):
        script = render_bootstrap_script(
            BootstrapSpec(
                command="python -B -u -m mypkg.run",
                out_dir="resultados/demo",
                guard_max_bytes=8_000_000_000,
                dependencies=("numpy>=2,<3",),
                pre_checks=("python -B -m unittest -q",),
                require_bf16_gpu=False,
            )
        )
        self.assertNotIn("\r\n", script)
        self.assertIn("set -euo pipefail", script)
        self.assertIn("umask 077", script)
        self.assertIn("unset HF_TOKEN HUGGING_FACE_HUB_TOKEN CONTAINER_API_KEY", script)
        self.assertIn("flock -n 9", script)
        self.assertIn("guard_ok", script)
        self.assertIn("timeout --kill-after=20", script)


if __name__ == "__main__":
    unittest.main()
