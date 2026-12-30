"""No network or GPU is needed for the training pipeline checks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from experimentos.copia.minigolfo import (ARMS, BATCH_TOKENS, CUTS, FINAL_SEED, HORIZON,
                                          accounting, batches, checkpoint, confirmed, restore, save_state)
from experimentos.copia.pilot import LIMIT, make_model, ref
from experimentos.copia.threeway import schedule, SEEDS


class Minigolfo(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_batch_boundaries_and_partial_last_group(self):
        a = np.arange(31*7).reshape(31,7)
        for size in (2,7,10,16):
            path = self.out/f"sample{size}.parquet"
            pq.write_table(pa.table({"tokens":a.tolist()}),path,row_group_size=size)
            data = pq.ParquetFile(path)
            for start in range(7):
                received = torch.cat(list(batches(data,start,7,4,6)))
                np.testing.assert_array_equal(received.numpy(),a[start*4:28])
            self.assertEqual(list(batches(data,7,7,4,6)),[])
            with self.assertRaises(ValueError):
                list(batches(data,3,9,4,6))
            with self.assertRaises(ValueError):
                list(batches(data,0,1,4,7))

    def test_recovery_matches_uninterrupted_adamw(self):
        torch.manual_seed(1800)
        def new():
            net = torch.nn.Sequential(torch.nn.Linear(8,16),torch.nn.Dropout(.2),torch.nn.Linear(16,3))
            return net,torch.optim.AdamW(net.parameters(),lr=.0006)
        def update(model,opt):
            y = model(torch.randn(5,8)).square().mean()
            y.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            return y.item()
        net,opt = new()
        path = self.out/"resume.pt"
        self.assertEqual(restore(path,net,opt,"test",3),[])
        update(net,opt)
        save_state(path,net,opt,"test",[dict(step=1)])
        expected = update(net,opt)
        resumed,opt2 = new()
        self.assertEqual(len(restore(path,resumed,opt2,"test",3)),1)
        self.assertEqual(expected,update(resumed,opt2))
        torch.testing.assert_close(net.state_dict(),resumed.state_dict(),rtol=0,atol=0)
        torch.testing.assert_close(opt.state_dict(),opt2.state_dict(),rtol=0,atol=0)
        with self.assertRaises(ValueError):
            restore(path,*new(),"different",3)

    def test_interrupted_write_preserves_previous_state(self):
        net = torch.nn.Linear(2,1)
        opt = torch.optim.AdamW(net.parameters())
        path = self.out/"resume.pt"
        save_state(path,net,opt,{},[dict(step=1)])
        original = path.read_bytes()
        with patch("torch.save",side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                save_state(path,net,opt,{},[dict(step=1),dict(step=2)])
        self.assertEqual(path.read_bytes(),original)

    def test_checkpoint_reuse_verifies_hashes(self):
        with patch.dict(ref.MODEL,layers=2,width=48,heads=12,mlp=96):
            model = make_model()
            key = dict(arm="copy64",seed=101)
            step = min(CUTS)
            args = (self.out,model,"copy64",step,key,
                    [{"step":i+1,"tokens":(i+1)*BATCH_TOKENS} for i in range(step)])
            checkpoint(*args)
            checkpoint(*args)
            (self.out/CUTS[step]/"config.json").write_text("{}",encoding="utf-8")
            with self.assertRaises(ValueError):
                checkpoint(*args)

    def test_protocol(self):
        self.assertEqual(HORIZON*BATCH_TOKENS,499968000)
        self.assertEqual(list(CUTS),[391,976,1953,2930,3906])
        self.assertNotIn(FINAL_SEED,SEEDS)
        self.assertEqual(set(schedule()),{(s,k) for k in ARMS for s in SEEDS})
        for arm in ARMS:
            cost = accounting(arm,HORIZON)
            self.assertLess(cost["subtotal"],LIMIT)
            self.assertGreater(cost["including_ordinary_attention"],cost["subtotal"])
            self.assertEqual(cost["subtotal"],cost["dense_6nd"]+cost["pointer_qk"])
        with self.assertRaises(FileNotFoundError):
            confirmed(self.out)
