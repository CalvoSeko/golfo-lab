"""End-to-end CLI tests covering lock, pack, bootstrap, guard, verify, stats, ledger, and doctor."""

import io
import json
import math
from pathlib import Path
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout

from golfo_lab.cli import main as cli_main, scan_privacy_findings
from golfo_lab.guard import write_heartbeat


def _run_cli(*argv: str) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = cli_main(list(argv))
    return code, buf.getvalue()


class CliEndToEndTests(unittest.TestCase):
    def test_full_cli_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Create synthetic candidate pool JSONL
            pool_path = root / "pool.jsonl"
            records = []
            for lang in ("es", "ca", "gl", "eu"):
                for src in ("web", "wiki"):
                    for i in range(6):
                        records.append(
                            {
                                "digest": f"doc-{lang}-{src}-{i}",
                                "lang": lang,
                                "source": src,
                                "nbytes": 500 + i * 20,
                                "tokens": 120 + i,
                            }
                        )
            pool_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            # 2. Lock panel via CLI
            lock_dir = root / "lock-01"
            code, out = _run_cli(
                "lock",
                "--pool", f"a={pool_path}",
                "--strata", "lang", "source",
                "--quota", "2",
                "--out", str(lock_dir),
            )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["expected_count"], 16)

            code, out = _run_cli("lock-verify", str(lock_dir / "expected.json"), str(lock_dir / "excluded.json"), "--expect-count", "16")
            self.assertEqual(code, 0)

            # 3. Bootstrap + Pack + Pack-verify via CLI
            pkg = root / "demo_pkg"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "run.py").write_text("VALUE = 42\n", encoding="utf-8")
            run_sh = root / "run.sh"
            code, _ = _run_cli("bootstrap", "--command", "python -m demo_pkg.run", "--allow-cpu", "--output", str(run_sh))
            self.assertEqual(code, 0)

            pack_cfg = root / "pack.json"
            pack_cfg.write_text(
                json.dumps(
                    {
                        "root": str(root),
                        "package_prefix": "demo_pkg",
                        "entry_modules": ["run"],
                        "extra_files": {
                            "run.sh": "run.sh",
                            "expected.json": "lock-01/expected.json",
                            "excluded.json": "lock-01/excluded.json",
                        },
                        "forbidden_prefixes": ["evals/"],
                    }
                ),
                encoding="utf-8",
            )
            bundle_dir = root / "bundle"
            code, out = _run_cli("pack", "--config", str(pack_cfg), "--out", str(bundle_dir))
            self.assertEqual(code, 0)
            bundle_sha = json.loads(out)["archive_sha256"]

            code, out = _run_cli("pack-verify", str(bundle_dir / "input.tar.gz"), "--sha256", bundle_sha, "--forbid", "evals/")
            self.assertEqual(code, 0)

            # 4. Guard dry-run + heartbeat check
            code, _ = _run_cli("guard", "99", "destroy-now", "--provider", "dry-run")
            self.assertEqual(code, 0)
            hb = root / "guard.status"
            import time
            now = int(time.time())
            write_heartbeat(hb, now, now + 3600, 1024)
            code, out = _run_cli("guard-check", str(hb), "--max-bytes", "1000000")
            self.assertEqual(code, 0)

            # 5. Simulate remote scored archive -> verify -> stats -> ledger
            expected = json.loads((lock_dir / "expected.json").read_text(encoding="utf-8"))
            weights = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
            rows = []
            for r in expected:
                nb = r["nbytes"]
                rows.append(
                    {
                        **r,
                        "base_full": 1.00 * nb * math.log(2.0),
                        "cand_full": 0.995 * nb * math.log(2.0),
                    }
                )
            scores_obj = {
                "rows": rows,
                "base": {"weighted_bpb": 1.0, "by_language": {l: 1.0 for l in weights}},
                "cand": {"weighted_bpb": 0.995, "by_language": {l: 0.995 for l in weights}},
                "checks": {
                    "base": {"causal": 0.0, "norm": 0.0, "batch": 0.0},
                    "cand": {"causal": 0.0, "norm": 0.0, "batch": 0.0},
                },
            }
            result_tar = root / "complete.tar"
            with tarfile.open(result_tar, "w") as tf:
                blob = json.dumps(scores_obj).encode("utf-8")
                ti = tarfile.TarInfo("scores.json")
                ti.size = len(blob)
                tf.addfile(ti, io.BytesIO(blob))

            measured = root / "measured"
            code, out = _run_cli(
                "verify",
                str(result_tar),
                "--dest", str(measured),
                "--allow", "scores.json",
                "--scores-file", "scores.json",
                "--expected", str(lock_dir / "expected.json"),
                "--excluded", str(lock_dir / "excluded.json"),
                "--arm", "base",
                "--arm", "cand",
                "--group-weights", json.dumps(weights),
                "--suffix", "_full",
                "--bits",
                "--check-probes",
            )
            self.assertEqual(code, 0)
            result_sha = json.loads(out)["archive_sha256"]

            rule_path = root / "rule.json"
            rule_path.write_text(
                json.dumps(
                    {
                        "title": "CLI Demo Gate",
                        "primary_arm": "cand",
                        "arms": ["base", "cand"],
                        "references": {"base": 0.001},
                        "group_weights": weights,
                        "strata_keys": ["source"],
                        "arm_column_suffix": "_full",
                        "draws": 500,
                        "seed": 101,
                    }
                ),
                encoding="utf-8",
            )
            analysis_json = root / "analysis.json"
            report_md = root / "report.md"
            code, _ = _run_cli(
                "stats",
                str(measured / "scores.json"),
                "--rule", str(rule_path),
                "--json-out", str(analysis_json),
                "--report-out", str(report_md),
            )
            self.assertEqual(code, 0)
            analysis = json.loads(analysis_json.read_text(encoding="utf-8"))
            self.assertTrue(analysis["advance"])

            ledger_path = root / "ledger.jsonl"
            code, _ = _run_cli(
                "ledger", "record", str(ledger_path),
                "--run-id", "cli-01",
                "--question", "End-to-end check",
                "--decision", "promoted",
                "--bundle-sha256", bundle_sha,
                "--result-sha256", result_sha,
                "--panel-items", "16",
                "--delta", "-0.005",
                "--ci", "-0.005", "-0.005",
                "--cost-usd", "0.05",
            )
            self.assertEqual(code, 0)
            code, md_out = _run_cli("ledger", "render", str(ledger_path))
            self.assertEqual(code, 0)
            self.assertIn("cli-01", md_out)

    def test_doctor_privacy_scanner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "clean.py").write_text("x = 1\n", encoding="utf-8")
            self.assertEqual(scan_privacy_findings(root), [])

            synthetic_path = "C:" + "\\Users\\" + "alice\\secret"
            synthetic_token = "hf" + "_" + "1234567890abcdef123456"
            (root / "leaky.md").write_text(
                f"path: {synthetic_path}\ntoken: {synthetic_token}\n",
                encoding="utf-8",
            )
            findings = scan_privacy_findings(root)
            kinds = {f["kind"] for f in findings}
            self.assertIn("windows_user_path", kinds)
            self.assertIn("hf_token", kinds)

    def test_minigolfo_worked_example_demo(self):
        from examples.minigolfo.demo_cycle import run_demo

        with tempfile.TemporaryDirectory() as tmp:
            res = run_demo(Path(tmp))
            self.assertFalse(res["outcomes"]["round-01-weak"]["advance"])
            self.assertTrue(res["outcomes"]["round-02-branch"]["advance"])
            self.assertEqual(res["ledger_summary"]["cumulative_excluded_items"], 128)
            root = Path(tmp)
            config = Path(__file__).resolve().parents[2] / "examples/minigolfo/promotion_rule.json"
            _, output = _run_cli("propose", str(root/"ledger.jsonl"), "--probes", str(root/"probes.json"),
                                 "--rule", str(config), "--out", str(root/"next.json"))
            self.assertEqual(json.loads(output), res["next"])
            with self.assertRaises(ValueError):
                _run_cli("propose", str(root/"ledger.jsonl"), "--probes", str(root/"probes.json"),
                         "--rule", str(root/"probes.json"))
            for name in res["outcomes"]:
                folder = root/name
                _run_cli("stats", str(folder/"measured/scores.json"), "--rule", str(folder/"proposal.json"),
                         "--json-out", str(root/"replayed.json"))
                self.assertEqual((root/"replayed.json").read_bytes(), (folder/"decision.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
