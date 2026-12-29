import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from experimentos.copia.modeling_estrecha import EstrechaLM, EstrechaConfig
from experimentos.copia.panel import Document, PANELS, aggregate, documents, evaluate, windows
from experimentos.copia.probes import inspect_model
from experimentos.copia.pilot import causal_training
from experimentos.copia.overnight import CONTROL, SCREEN, SEEDS, decide
from experimentos.copia.study import FACTORIAL, HORIZON, digest, make_plan, ref, write_json
from experimentos.copia.study_report import bootstrap, checked_run, contrasts


def tiny():
    torch.manual_seed(101)
    return EstrechaLM(EstrechaConfig(vocab_size=32, hidden_size=16, num_hidden_layers=2,
                      num_attention_heads=2, intermediate_size=32, narrow_layers=1,
                      qk_dim=4, max_position_embeddings=8, copy_dim=4,
                      use_parallel_residual=False, tie_word_embeddings=True,
                      hidden_dropout=0., attention_dropout=0., attn_implementation="sdpa")).eval()


def corpus():
    return [Document(l, s, l+s, 42, 0, [3, 5, 6, 3, 4, 3, 2, 7, 4, 4, 4])
            for l in ("es", "ca", "gl", "eu") for s in ("web", "wiki")]


class Plans(unittest.TestCase):
    def test_frozen_cap(self):
        screen = make_plan("screen", arms=SCREEN, control=CONTROL)
        cap = 256 * screen["arms"]["phrase64"]["step_flops"]
        confirm = make_plan("confirm", 256, SEEDS, SCREEN, CONTROL, "flops", flop_cap=cap)
        self.assertEqual(confirm["flop_cap"], cap)
        for arm in (CONTROL, "induction64", "phrase64", "detach64"):
            self.assertEqual(confirm["arms"][arm]["steps"], 256)
        for cell in confirm["arms"].values():
            remaining = cap - cell["estimates"]["subtotal"]
            self.assertTrue(0 <= remaining < cell["step_flops"])

    def test_schedule_and_prefix(self):
        plan = make_plan("screen")
        self.assertEqual(HORIZON, 3906)
        self.assertEqual(plan["warmup_steps"], 78)
        self.assertEqual(plan["seeds"], [101])
        self.assertEqual(ref.lr_at(0, HORIZON), ref.LR/78)
        for arm, cell in plan["arms"].items():
            self.assertEqual(cell["steps"], 128)
            self.assertEqual(len(cell["cuts"]), 5)
            self.assertEqual(cell["estimates"]["pointer_qk"] > 0, arm.startswith("copy"))
        self.assertEqual(plan["arms"]["plain64"]["parameters"], 97638912)
        self.assertEqual(plan["arms"]["copy32"]["parameters"], 95375680)

    def test_equal_budget(self):
        plan = make_plan("confirm", steps=512)
        self.assertEqual(len(plan["seeds"]), 3)
        cap = plan["arms"]["plain64"]["estimates"]["subtotal"]
        for cell in plan["arms"].values():
            remaining = cap - cell["estimates"]["subtotal"]
            self.assertGreaterEqual(remaining, 0)
            self.assertLess(remaining, cell["step_flops"])
            self.assertLessEqual(cell["steps"] * ref.BATCH, min(k[0] for k in PANELS.values()))
        for params in (dict(steps=513), dict(seeds=[1, 1, 2]), dict(arms=["copy32", "copy64"]),
                       dict(seeds=[2]), dict(micro=3)):
            with self.assertRaises(ValueError):
                make_plan("confirm", **params)

    def test_reject_other_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            folder = out/"plain64-s101"
            folder.mkdir()
            (folder/"complete.json").write_text(json.dumps({"config":{}}))
            with self.assertRaisesRegex(ValueError, "otro plan"):
                checked_run(out, {"arms":{"plain64":{}}}, "plain64", 101, "dev")


class Models(unittest.TestCase):
    def test_implicit_causality(self):
        net = tiny().train()
        x = torch.tensor([[1, 5, 6, 5, 8, 1, 5, 6], [1, 8, 9, 3, 5, 4, 2, 4]])
        def loss_and_grads(rows):
            loss = net.token_losses(rows[:, :-1], rows[:, 1:])[0]
            return loss, torch.autograd.grad(loss.mean(), list(net.parameters()))
        expected, grads = loss_and_grads(x)
        with causal_training(net):
            actual, changed = loss_and_grads(x)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(changed, grads)
            shorter = net.token_losses(x[:, :4], x[:, 1:5])[0]
            torch.testing.assert_close(actual[:, :4], shorter)
        self.assertEqual(net.config._attn_implementation, "sdpa")

    def test_no_copy_training_and_export(self):
        net = tiny()
        base = dict(net.named_parameters())
        net.remove_copy_head()
        self.assertEqual(set(base)-set(dict(net.named_parameters())), {"gate.weight", "sink", "qk.weight"})
        self.assertTrue(all(v is base[k] for k, v in net.named_parameters()))
        ids = torch.tensor([[1, 4, 2, 5, 4, 5]])
        target = ids[:, 1:]
        loss = net.token_losses(ids[:, :-1], target)[0]
        self.assertTrue(loss.requires_grad)
        expected = -net(ids).logits[:, :-1].gather(-1, target[...,None]).squeeze(-1)
        torch.testing.assert_close(loss, expected)
        loss.mean().backward()
        self.assertGreater(net.gpt_neox.embed_in.weight.grad.norm(), 0)
        with tempfile.TemporaryDirectory() as path:
            net.save_pretrained(path)
            other = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=True)
            self.assertFalse(hasattr(other, "qk"))
            torch.testing.assert_close(net(ids).logits, other(ids).logits)

    def test_rolling_and_padding(self):
        net = tiny()
        docs = corpus()[:2]
        docs[1].tokens[:] = [2, 3, 2]
        scores = evaluate(net, docs, 2)
        self.assertIs(type(scores[0]["nll"]), float)
        self.assertEqual(aggregate(scores), aggregate(json.loads(json.dumps(scores))))
        for doc, row in zip(docs, scores):
            jobs = list(windows(doc.tokens, 8))
            self.assertEqual(jobs[0][0][0], 1)
            self.assertEqual([x for ids, n in jobs for x in ids[-n:]], doc.tokens)
            total = 0.
            for ids, n in jobs:
                logits = net(torch.tensor([ids[:-1]])).logits
                total -= sum(float(v.detach()[t]) for v, t in zip(logits[0, -n:], ids[-n:]))
            self.assertAlmostEqual(row["nll"], total, places=4)

    def test_probes_leave_no_hooks(self):
        net = tiny()
        for active in (True, False):
            if not active:
                net.remove_copy_head()
            result = inspect_model(net, corpus())
            self.assertEqual(net.config._attn_implementation, "sdpa")
            self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in net.modules()))
            self.assertEqual(sum(r["count"] for r in result["repeat_calibration"]), 64)
            self.assertEqual(len(result["layers"]), 2)
            for layer in result["layers"]:
                self.assertEqual(len(layer["entropy_bits_by_head"]), 2)
                self.assertTrue(all(0 <= v <= 3 for v in layer["entropy_bits_by_head"]))
            self.assertIn("novel", result["by_distance"])
            self.assertEqual(result["by_distance"]["novel"]["gate"] > 0, active)


class Evaluation(unittest.TestCase):
    def test_promotion(self):
        def rows(nll):
            return [dict(**doc.metadata(), nll=nll) for doc in corpus()]
        pairs = {s:{CONTROL:rows(3.), "induction64":rows(2.)} for s in SEEDS}
        self.assertEqual(decide(pairs, "induction64")["selected"], "induction64")
        pairs[SEEDS[-1]]["induction64"] = rows(3.1)
        self.assertEqual(decide(pairs, "induction64")["selected"], CONTROL)
        pairs[SEEDS[-1]]["induction64"].reverse()
        with self.assertRaises(ValueError):
            decide(pairs, "induction64")

    def test_roundtrip_tolerance_and_corruption(self):
        docs = [d.metadata() for d in corpus()]
        plan = dict(arms={"plain64":{"steps":1, "cuts":[1]}}, panels={"dev":{"documents":docs}})
        rows = [dict(d, nll=123.456) for d in docs]
        saved = aggregate(rows)
        saved["all"]["weighted_bpb"] += 1e-15
        data = dict(config=dict(study=digest(plan), seed=101, arm="plain64"),
                    checks=[dict(step=1, scores={"dev":saved})], history=[dict(step=1)])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out/"plain64-s101"/"step-0001"
            path.mkdir(parents=True)
            write_json(path/"dev.json", rows)
            write_json(path.parent/"complete.json", data)
            checked_run(out, plan, "plain64", 101, "dev")
            rows[0]["nll"] += .001
            write_json(path/"dev.json", rows)
            with self.assertRaisesRegex(ValueError, "pérdidas"):
                checked_run(out, plan, "plain64", 101, "dev")
            write_json(path/"dev.json", rows[::-1])
            with self.assertRaisesRegex(ValueError, "desalineadas"):
                checked_run(out, plan, "plain64", 101, "dev")

    def test_streams_and_missing_overlap(self):
        rows = np.full((100, 1001), 2)
        rows[:, 0] = rows[:, -1] = 1
        langs, sources = ["es"]*100, ["web"]*100
        docs = list(documents(0, rows, langs, sources))
        self.assertEqual(len(docs), 100)
        self.assertTrue(all(len(item[3]) == 999 for item in docs))
        rows[:, -1] = 7
        with self.assertRaisesRegex(ValueError, "solapan"):
            list(documents(0, rows, langs, sources))

    def test_language_weighting_and_interaction(self):
        records = {}
        for arm, factor in zip(FACTORIAL, [2, 1, 3, 1.5]):
            records[arm] = [dict(lang=d.lang, source=d.source, spaces=0,
                                 nll=math.log(2) * factor * (2 if d.lang=="es" else 1),
                                 nbytes=3 if d.source=="wiki" else 1) for d in corpus()]
        values = {a:aggregate(rows)["all"]["weighted_bpb"] for a,rows in records.items()}
        self.assertAlmostEqual(values["plain64"], 1.4)
        effects = contrasts(values, "plain64")
        self.assertAlmostEqual(effects["interaction"], -.35)
        intervals = bootstrap(records, 101, "plain64", draws=10)
        np.testing.assert_allclose(intervals["interaction"], [-.35, -.35])
