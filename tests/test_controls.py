import json
from pathlib import Path
import tempfile
import unittest
import torch

from cop_mamba.training.controls import ARMS, control_config
from cop_mamba.models.magnitude import ScalarGain
from scripts.run_mosi_controls import plan, summarize


class ControlTests(unittest.TestCase):
    def test_variants(self):
        self.assertEqual(len(set(plan())), 15)
        self.assertEqual({arm for arm, seed in plan()}, set(ARMS))
        self.assertEqual(control_config("E4", 42)["training"]["context_mode"], "self")
        self.assertEqual(control_config("E5", 42)["training"]["context_seed"], 42)
        self.assertTrue(control_config("E6", 42)["model"]["independent_kv"])
        self.assertEqual(control_config("E7", 42)["model"]["gain_mode"], "scalar")
        self.assertEqual(control_config("E8", 42)["model"]["gain_mode"], "identity")
        with self.assertRaises(ValueError):
            control_config("E1", 42)

    def test_scalar(self):
        head = ScalarGain()
        x = torch.tensor([-2., 0., 1.])
        self.assertTrue(torch.equal(head(x, None), x))
        head(x, None).abs().sum().backward()
        self.assertGreater(head.logit.grad.item(), 0.)
        with torch.no_grad():
            head.logit.fill_(0.5)
        self.assertEqual(head(x, None)[0].item(), -2 * head(x, None)[2].item())
        self.assertTrue(torch.equal(head(x, None).sign(), x.sign()))

    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm, seed in plan():
                d = root / arm / f"seed{seed}"
                d.mkdir(parents=True)
                config = dict(seed=seed, **control_config(arm, seed))
                (d / "config.json").write_text(json.dumps(config))
                metrics = dict(Acc2=.7, F1=.7, Acc7=.3, MAE=.6, Corr=.6)
                r = dict(arm=arm, seed=seed, test=metrics, posthoc=dict(metrics=dict(metrics, MAE=.5)))
                (d / "result.json").write_text(json.dumps(r))
            summarize(root)
            rows = (root / "summary.csv").read_text().splitlines()
            self.assertEqual(len(rows), 7)
            self.assertTrue(rows[-2].startswith("E8_raw,3,70.0"))
            self.assertIn(",0.5,", rows[-1])
