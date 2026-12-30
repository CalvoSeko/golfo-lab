"""Exercise the CLI without downloading data, loading a model or opening the exam."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experimentos.copia import official_score as cli


class OfficialScore(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.repo, self.model, self.out = root / "repo", root / "local model,1", root / "scores"
        self.exam = self.repo / "evals/bpb_heldout"
        tokenizer = self.repo / "tokenizer/spanislm-16k-baseline/tokenizer.json"
        for folder in (self.model, tokenizer.parent, *(self.exam / d for d in ("tasks", "tools", "data"))):
            folder.mkdir(parents=True)
        tokenizer.write_bytes(b"{}")
        (self.model / "tokenizer.json").write_bytes(tokenizer.read_bytes())
        (self.model / "config.json").write_bytes(b'{"eos_token_id": 1}')
        self.weights = self.model / "model.safetensors"
        self.weights.write_bytes(b"fixture")
        self.scorer = self.exam / "tools/bpb_ponderado.py"
        self.scorer.touch()
        (self.exam / "tasks/bpb_data.py").touch()
        (self.exam / "tasks/spanislm_bpb_heldout.yaml").touch()
        manifest = {"languages": {}}
        self.values = dict(es=1.234567, ca=1.2, gl=1.3, eu=1.4)
        for lang in self.values:
            (self.exam / f"tasks/spanislm_bpb_{lang}.yaml").touch()
            (self.exam / f"data/bpb_{lang}.jsonl").touch()
            manifest["languages"][lang] = dict(file_sha256=hashlib.sha256(b"").hexdigest())
        (self.exam / "data/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.command = self.enterContext(patch.object(cli.subprocess, "run", side_effect=self.simulate))
        self.argv = ["--repo", str(self.repo), "--model", str(self.model), "--out", str(self.out),
                     "--device", "cpu", "--batch", "3"]
        self.fail_scorer = False

    def simulate(self, cmd, **kwargs):
        self.assertTrue(kwargs["check"])
        self.assertEqual(kwargs["cwd"], self.repo)
        if cmd[1] == str(self.scorer):
            self.assertEqual(Path(cmd[2]), self.raw)
            if self.fail_scorer:
                raise subprocess.CalledProcessError(1, cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="es: 1.2346\nponderado: 1.2738\n")

        def option(key):
            return cmd[cmd.index(key) + 1]

        self.assertEqual(cmd[:4], [sys.executable, "-m", "lm_eval", "run"])
        self.assertEqual(option("--model"), "hf")
        self.assertEqual(json.loads(option("--model_args")), dict(pretrained=str(self.model),
                         prefix_token_id=1, trust_remote_code=True))
        self.assertEqual(option("--tasks"), "spanislm_bpb_heldout")
        self.assertEqual(option("--include_path"), str(self.exam / "tasks"))
        self.assertEqual(option("--device"), "cpu")
        self.assertEqual(option("--batch_size"), "3")
        limit = int(option("--limit")) if "--limit" in cmd else None
        self.raw = Path(option("--output_path")) / "nested/results_test.json"
        self.raw.parent.mkdir()
        values = {f"spanislm_bpb_{k}": {"bits_per_byte,none": v} for k, v in self.values.items()}
        result = {"config": {"limit": limit}, "results": values,
                  "n-samples": {k: {"effective": limit or 20} for k in values}}
        self.raw.write_text(json.dumps(result), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    def test_full_precision_and_idempotence(self):
        cli.main(self.argv)
        saved = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["by_language"], self.values)
        self.assertAlmostEqual(saved["weighted_bpb"], 1.2738268)
        self.assertEqual(self.out / saved["result"], self.raw)
        cli.main(self.argv)
        self.weights.write_bytes(b"other model")
        with self.assertRaises(ValueError):
            cli.main(self.argv)
        self.weights.write_bytes(b"fixture")
        self.raw.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            cli.main(self.argv)
        self.assertEqual(self.command.call_count, 2)

    def test_smoke_is_unscored_and_separate(self):
        cli.main(self.argv + ["--smoke"])
        cli.main(self.argv + ["--smoke"])
        self.assertFalse((self.out / "summary.json").exists())
        self.assertNotIn("weighted_bpb", json.loads((self.out / "smoke.json").read_text(encoding="utf-8")))
        with self.assertRaises(ValueError):
            cli.main(self.argv)
        self.assertEqual(self.command.call_count, 1)

    def test_retry_keeps_rejected_results(self):
        self.fail_scorer = True
        with self.assertRaises(subprocess.CalledProcessError):
            cli.main(self.argv)
        prior = self.raw
        self.assertFalse((self.out / "summary.json").exists())
        self.fail_scorer = False
        cli.main(self.argv)
        self.assertNotEqual(prior, self.raw)
        self.assertTrue(prior.exists())
        self.assertTrue((self.out / "summary.json").exists())

    def test_missing_result_does_not_publish(self):
        self.command.side_effect = lambda *a, **k: None
        with self.assertRaisesRegex(ValueError, "exactly one"):
            cli.main(self.argv)
        self.assertFalse((self.out / "summary.json").exists())
