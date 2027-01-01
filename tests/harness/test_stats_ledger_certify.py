"""Tests for paired stratified bootstrap, promotion gates, ledger, and Lean certification."""

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

from golfo_lab.certify import certify_lean, parse_certified_output
from golfo_lab.ledger import LedgerEntry, append_entry, check_ledger, load_ledger, render_ledger_markdown
from golfo_lab.stats import (
    PromotionRule,
    _bootstrap_stdlib,
    evaluate_gate,
    paired_stratified_bootstrap,
    render_gate_report,
)


def _synthetic_rows(cand_delta_bpb: float, n_per_cell: int = 8):
    rows = []
    for panel in ("a", "b"):
        for lang in ("es", "ca", "gl", "eu"):
            for src in ("web", "wiki"):
                for i in range(n_per_cell):
                    nbytes = 400 + i * 25
                    base_bpb = 1.05 + (0.02 if src == "wiki" else 0.0) + 0.002 * i
                    rows.append(
                        {
                            "digest": f"{panel}-{lang}-{src}-{i}",
                            "panel": panel,
                            "lang": lang,
                            "source": src,
                            "nbytes": nbytes,
                            "base_full": base_bpb * nbytes * math.log(2.0),
                            "cand_full": (base_bpb + cand_delta_bpb) * nbytes * math.log(2.0),
                            "placebo_full": (base_bpb + 0.0001) * nbytes * math.log(2.0),
                        }
                    )
    return rows


class StatsLedgerCertifyTests(unittest.TestCase):
    def test_promotion_gate_passes_and_fails_cleanly(self):
        weights = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
        rule = PromotionRule(
            primary_arm="cand",
            references={"base": 0.0005, "placebo": 0.0001},
            required_all_slices=("panel_a", "panel_b"),
            primary_min_groups_improved=3,
            primary_no_regression_slices=("web", "wiki"),
            draws=1000,
            seed=101,
        )

        good_rows = _synthetic_rows(-0.0020)
        slices = {
            "panel_a": [i for i, r in enumerate(good_rows) if r["panel"] == "a"],
            "panel_b": [i for i, r in enumerate(good_rows) if r["panel"] == "b"],
            "web": [i for i, r in enumerate(good_rows) if r["source"] == "web"],
            "wiki": [i for i, r in enumerate(good_rows) if r["source"] == "wiki"],
        }
        res_pass = evaluate_gate(
            good_rows,
            rule,
            arms=("base", "cand", "placebo"),
            group_weights=weights,
            strata_keys=("panel", "source"),
            arm_column_suffix="_full",
            slices=slices,
        )
        self.assertTrue(res_pass["advance"])
        self.assertAlmostEqual(res_pass["comparisons"]["base"]["delta"]["all"], -0.0020, places=6)
        md = render_gate_report(res_pass, title="Synthetic Gate")
        self.assertIn("Advance `cand`", md)

        # Too-small improvement misses the 0.0005 floor against base.
        weak_rows = _synthetic_rows(-0.0002)
        res_fail = evaluate_gate(
            weak_rows,
            rule,
            arms=("base", "cand", "placebo"),
            group_weights=weights,
            strata_keys=("panel", "source"),
            arm_column_suffix="_full",
            slices=slices,
        )
        self.assertFalse(res_fail["advance"])
        self.assertFalse(res_fail["comparisons"]["base"]["qualifies"])

    def test_bootstrap_interaction_and_stdlib_parity(self):
        rows = _synthetic_rows(-0.0030, n_per_cell=4)
        weights = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
        contrasts = {
            "cand_vs_base": {"cand_full": 1.0, "base_full": -1.0},
            "cand_minus_placebo_net": {"cand_full": 1.0, "placebo_full": -1.0},
        }
        boot = paired_stratified_bootstrap(
            rows,
            contrasts,
            group_weights=weights,
            strata_keys=("panel", "source"),
            draws=400,
            seed=7,
        )
        self.assertAlmostEqual(boot["cand_vs_base"]["point"], -0.0030, places=6)

        # Verify pure-stdlib fallback directly produces exact same point estimate.
        cells = {g: {} for g in weights}
        for r in rows:
            cells[r["lang"]].setdefault((r["panel"], r["source"]), []).append(r)
        stdlib_res = _bootstrap_stdlib(
            cells,
            ["cand_vs_base"],
            [{"cand_full": 1.0, "base_full": -1.0}],
            weights,
            "nbytes",
            1.0 / math.log(2.0),
            200,
            7,
            0.025,
            0.975,
        )
        self.assertAlmostEqual(stdlib_res["cand_vs_base"]["point"], -0.0030, places=6)

    def test_ledger_monotonic_exclusion_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.jsonl"
            append_entry(
                ledger,
                LedgerEntry(
                    run_id="r-01",
                    question="Does candidate beat control?",
                    decision="rejected",
                    prior_excluded=0,
                    panel_items=512,
                    delta=-0.0001,
                    ci_95=(-0.0002, 0.00001),
                    cost_usd=0.08,
                ),
            )
            append_entry(
                ledger,
                LedgerEntry(
                    run_id="r-02",
                    question="Does wider candidate pass?",
                    decision="promoted",
                    prior_excluded=512,
                    panel_items=512,
                    delta=-0.0012,
                    ci_95=(-0.0014, -0.0010),
                    cost_usd=0.14,
                ),
            )
            # Duplicate run_id rejected
            with self.assertRaisesRegex(ValueError, "Duplicate run_id"):
                append_entry(
                    ledger,
                    LedgerEntry(run_id="r-02", question="dup", decision="diagnostic"),
                )
            # Non-monotonic exclusion count rejected
            with self.assertRaisesRegex(ValueError, "Non-monotonic"):
                append_entry(
                    ledger,
                    LedgerEntry(
                        run_id="r-03",
                        question="reused docs?",
                        decision="diagnostic",
                        prior_excluded=512,
                        panel_items=256,
                    ),
                )
            entries = load_ledger(ledger)
            summary = check_ledger(entries)
            self.assertEqual(summary["runs"], 2)
            self.assertEqual(summary["cumulative_excluded_items"], 1024)
            self.assertAlmostEqual(summary["total_cost_usd"], 0.22, places=4)
            md = render_ledger_markdown(entries, title="Demo Ledger")
            self.assertIn("`r-01`", md)
            self.assertIn("`r-02`", md)
            self.assertIn("0.22 USD", md)

    def test_lean_output_parser_and_runner_mock(self):
        good_output = (
            "'Demo.bound' does not depend on any axioms\n"
            "'Demo.main' depends on axioms: [propext, Quot.sound]\n"
            "ACCEPT 512\n"
            "ACCEPT 1024\n"
        )
        admitted = parse_certified_output(good_output, theorems=("Demo.bound", "Demo.main"))
        self.assertEqual(admitted, ["512", "1024"])

        with self.assertRaisesRegex(ValueError, "Unverified axioms"):
            parse_certified_output(
                "'Demo.bound' depends on axioms: [CustomUnsafeAxiom]\nACCEPT 512\n",
                theorems=("Demo.bound",),
            )
        with self.assertRaisesRegex(ValueError, "sorry"):
            parse_certified_output(
                "'Demo.bound' depends on axioms: [sorryAx]\nACCEPT 512\n",
                theorems=("Demo.bound",),
            )

        # Test certify_lean end-to-end with a tiny mock executable wrapper.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sup = root / "Base.lean"
            entry = root / "Check.lean"
            sup.write_text("-- base\n", encoding="utf-8")
            entry.write_text("-- entry\n", encoding="utf-8")
            mock_lean = root / ("fake_lean.cmd" if sys.platform == "win32" else "fake_lean.sh")
            if sys.platform == "win32":
                mock_lean.write_text(
                    "@echo off\n"
                    'if "%~1"=="--version" (echo Lean 4.37.1 & exit /b 0)\n'
                    'if "%~1"=="-o" (exit /b 0)\n'
                    'echo \'Check.thm\' does not depend on any axioms\n'
                    "echo ACCEPT 512\n",
                    encoding="utf-8",
                )
            else:
                mock_lean.write_text(
                    "#!/usr/bin/env sh\n"
                    'if [ "$1" = "--version" ]; then echo "Lean 4.37.1"; exit 0; fi\n'
                    'if [ "$1" = "-o" ]; then exit 0; fi\n'
                    'echo "\'Check.thm\' does not depend on any axioms"\n'
                    'echo "ACCEPT 512"\n',
                    encoding="utf-8",
                )
                mock_lean.chmod(0o755)
            cert = certify_lean(
                entry,
                support_files=(sup,),
                theorems=("Check.thm",),
                out_dir=root / "build",
                lean_binary=str(mock_lean),
            )
            self.assertEqual(cert["admitted"], ["512"])
            self.assertEqual(set(cert["sources"].keys()), {"Base.lean", "Check.lean"})


if __name__ == "__main__":
    unittest.main()
