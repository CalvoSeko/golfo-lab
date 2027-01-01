"""Exercise the documented CPU round without a checkpoint or network access."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from examples.minigolfo.paired_copy import run
from golfo_lab import load_ledger, proposal_link, propose_next


class PairedCopyExample(unittest.TestCase):
    def test_round_links_measurements_to_next_plan(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp) / "paired"
            run(root)

            def read(name):
                return json.loads((root / name).read_text(encoding="utf-8"))

            plan = read("proposal.json")
            rows = read("scores.json")["rows"]
            self.assertEqual(len(rows), 32)
            self.assertEqual(len(read("lock/excluded.json")), 8)
            self.assertEqual([r["digest"] for r in rows],
                             [r["digest"] for r in read("lock/expected.json")])
            self.assertTrue(any(r["candidate"] != r["control"] for r in rows))
            entries = load_ledger(root / "ledger.jsonl")
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["hypothesis"], proposal_link(plan))
            result = read("decision.json")
            self.assertEqual(entries[0]["decision"], "promoted" if result["advance"] else "rejected")
            self.assertEqual(entries[0]["delta"], result["comparisons"]["control"]["delta"]["all"])
            self.assertEqual(read("next.json"), propose_next(entries, [read("probes.json")]))
            with self.assertRaises(FileExistsError):
                run(root)
