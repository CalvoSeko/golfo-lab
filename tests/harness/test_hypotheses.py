"""Offline checks for the proposal, evidence boundary, ledger feedback and paired gate."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from golfo_lab import LedgerEntry, load_ledger, proposal_link, propose_next
from golfo_lab.cli import main


def probe(novel=-.15, repeat=1.5):
    return {"split": "dev", "by_distance": {"novel": {"count": 90, "bits_saved": novel},
                                            "1-8": {"count": 20, "bits_saved": repeat}}}


def entry(plan, decision, index=1):
    return LedgerEntry(run_id=f"run-{index}", question=plan["question"], decision=decision,
                       hypothesis=proposal_link(plan)).to_dict()


def cli(*args):
    out = io.StringIO()
    with redirect_stdout(out):
        main(list(map(str, args)))
    return out.getvalue()


class Proposals(unittest.TestCase):
    def test_development_only(self):
        old = {"scores": {"dev": {}, "confirm": {"metric": 5}}, "diagnostics": probe()}
        del old["diagnostics"]["split"]
        plan = propose_next([], [old])
        old["scores"]["confirm"] = {"untrusted": "DO NOT COPY"}
        self.assertEqual(propose_next([], [old]), plan)
        self.assertEqual(plan, propose_next([], [probe()]))
        self.assertEqual(plan["field"], "unmatched")
        self.assertNotIn("DO NOT COPY", json.dumps(plan))
        for bad in (dict(probe(), split="confirm"), dict(probe(), arm="plain64"),
                    dict(probe(), split="smoke"), probe(float("nan")), {"scores": {"dev": {}}},
                    {"split": "dev", "by_distance": {}}, dict(old, split="validation")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                propose_next([], [bad])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            propose_next([], [old, probe()])

    def test_probes_change_the_experiment(self):
        self.assertEqual(propose_next([], [probe(repeat=-1)])["field"], "odds")
        far = probe(novel=0)
        far["by_distance"]["65+"] = {"count": 10, "bits_saved": 2.}
        self.assertEqual(propose_next([], [far])["field"], "paired")
        neutral = probe(0, 0)
        self.assertEqual(propose_next([], [neutral, probe()])["status"], "stop")
        group = [probe(), neutral, probe(-.2)]
        self.assertEqual(propose_next([], group), propose_next([], group[::-1]))

    def test_feedback_and_stop(self):
        original = propose_next([], [probe()])
        for status in ("rejected", "pending", "diagnostic"):
            refined = propose_next([entry(original, status)], [probe()])
            self.assertEqual(refined["candidate"]["unmatched"], .8)
            self.assertEqual(refined["control"], original["control"])
        harmful = dict(entry(original, "rejected"), ci_95=[.001, .002], delta=.0015)
        self.assertEqual(propose_next([harmful], [probe()])["field"], "factor")
        retry = propose_next([entry(original, "aborted")], [probe()])
        self.assertEqual(original["candidate"], retry["candidate"])
        advanced = propose_next([entry(original, "promoted")], [probe()])
        self.assertEqual(advanced["control"], original["candidate"])
        self.assertEqual(advanced["parent_run"], "run-1")
        self.assertEqual(advanced["field"], "factor")
        legacy = dict(run_id="old", question=original["question"], decision="rejected")
        self.assertNotEqual(propose_next([legacy], [probe()])["candidate"], original["candidate"])
        with self.assertRaisesRegex(ValueError, "Duplicate run_id"):
            propose_next([legacy, legacy], [probe()])
        ledger = []
        for i in range(6):
            plan = propose_next(ledger, [probe()])
            ledger.append(entry(plan, "rejected", i))
        self.assertEqual(propose_next(ledger, [probe()])["status"], "stop")

    def test_model_only_selects_a_measured_option(self):
        legacy = dict(run_id="old", question="private", decision="diagnostic", notes="private")
        with patch("golfo_lab.hypotheses.HTTPConnection") as conn:
            reply = conn.return_value.getresponse.return_value
            reply.status = 200
            reply.read.return_value = json.dumps({"response": '{"index":1}'})
            plan = propose_next([legacy], [probe()], model="local")
            self.assertEqual(plan["field"], "factor")
            self.assertNotIn("private", conn.return_value.request.call_args.args[2])
            for bad in ('{"index":-1}', '{"index":true}', '{"index":0,"code":"..."}'):
                reply.read.return_value = json.dumps({"response": bad})
                with self.assertRaises(ValueError):
                    propose_next([], [probe()], model="local")

    def test_cli_seal_score_record_and_replan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger, metrics, out = root/"ledger.jsonl", root/"metrics.json", root/"plan.json"
            metrics.write_text(json.dumps(probe()), encoding="utf-8")
            cmd = ["propose", ledger, "--probes", metrics, "--out", out]
            with self.assertRaises(ValueError):
                cli(*cmd)
            ledger.touch()
            first = json.loads(cli(*cmd))
            self.assertEqual(json.loads(cli(*cmd)), first)
            self.assertEqual(ledger.read_bytes(), b"")
            rows = [dict(lang=k, source=source, nbytes=100, candidate=99, control=100)
                    for k in ("es", "gl", "ca", "eu") for source in ("web", "wiki")]
            scores = root/"scores.json"
            scores.write_text(json.dumps(rows), encoding="utf-8")
            cli("stats", scores, "--rule", out, "--json-out", root/"gate.json")
            self.assertTrue(json.loads((root/"gate.json").read_text())["advance"])
            cli("ledger", "record", ledger, "--run-id", "r1", "--decision", "promoted",
                "--proposal", out, "--panel-items", "8")
            self.assertEqual(load_ledger(ledger)[0]["hypothesis"], proposal_link(first))
            second = json.loads(cli(*cmd[:-2]))
            self.assertEqual(second["control"], first["candidate"])
            self.assertEqual(second["prior_excluded"], 8)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                cli(*cmd)
            first["candidate"]["unmatched"] = 99
            out.write_text(json.dumps(first), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                cli("ledger", "record", ledger, "--run-id", "r2", "--decision", "promoted", "--proposal", out)
            self.assertEqual(len(load_ledger(ledger)), 1)
