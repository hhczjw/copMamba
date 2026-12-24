"""Fast checks that need neither MOSI files nor a GPU."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from cop_mamba.data.mosi import align
from cop_mamba.metrics import eval_regression
from cop_mamba.presets import load_config
from cop_mamba.models.magnitude import MagnitudeHead
from cop_mamba.training.checkpoints import better, load_weights, save_selected
from cop_mamba.training.engine import configure_optimizer, evaluate, train_epoch
from cop_mamba.training.objective import OrdinalIntensityLoss, same_polarity_rank
from scripts.prepare_audio import pool_50

config = load_config("mosi")


class MiniDataset:
    ids = ["a", "b", "c", "d"]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        x = torch.tensor([i * 0.1, 0.5])
        return dict(
            ids=self.ids[i],
            label=np.float32(i - 1),
            text=x,
            audio=x,
            video=x,
            context_text=x,
            context_audio=x,
            context_video=x,
        )


class MiniModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_encoder = nn.Linear(2, 2)
        self.head = nn.Linear(2, 1)

    def forward(self, text, **kwargs):
        return dict(logits=self.head(self.text_encoder(text)))


class ProtocolTests(unittest.TestCase):
    def test_positive_multiplier(self):
        p = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
        h = torch.randn(5, 384)
        head = MagnitudeHead(384)
        self.assertTrue(torch.equal(head(p, h), p))
        with torch.no_grad():
            head.slope.weight.uniform_(-2, 2)
        out = head(p, h)
        self.assertTrue(torch.equal(p.sign(), out.sign()))
        self.assertTrue(((out.abs() >= p.abs() / 2) & (out.abs() <= p.abs() * 2)).all())

    def test_rank_eligibility(self):
        mixed = torch.tensor([-2.0, 0.0, 1.0, 1.2])
        self.assertEqual(same_polarity_rank(mixed, mixed, 0.5, 0.5).item(), 0)
        y = torch.tensor([-2.0, -1.5, 0.5, 2.0])
        self.assertLess(same_polarity_rank(y, y, 0.5, 0.5), same_polarity_rank(-y, y, 0.5, 0.5))

    def test_checkpoint_ties(self):
        prev = dict(Acc2=0.88, Acc7=0.51, MAE=0.6)
        for key in ("Acc2", "Acc7", "MAE"):
            self.assertTrue(better(key, dict(prev, MAE=0.59), prev))
            self.assertFalse(better(key, dict(prev), prev))
        self.assertFalse(better("Acc2", dict(prev, Acc2=0.87, MAE=0.5), prev))

    def test_metrics(self):
        scores = eval_regression(np.array([1.0, -1.0, -2.0]), np.array([1.0, -1.0, 0.0]))
        self.assertEqual(scores["Acc2"], 1.0)
        self.assertAlmostEqual(scores["Acc7"], 2 / 3)

    def test_alignment_and_pooling(self):
        raw = dict(audio_ids=["b_2", "a_1"], audio=np.array([5.0, 7.0]))
        self.assertEqual(align(["a$_$1", "b$_$2"], raw, "audio").tolist(), [7.0, 5.0])
        with self.assertRaises(ValueError):
            align(["a_1", "c_2"], raw, "audio")
        for length in [1, 7, 50, 299, 500]:
            x = np.arange(length, dtype=np.float32)[:, None]
            output = pool_50(x)
            self.assertEqual(output.shape, (50, 1))
            np.testing.assert_allclose(output.mean(), x.mean(), atol=1e-5)

    def test_training_cycle(self):
        net = MiniModel()
        cfg = dict(config["training"], epochs=2)
        loader = DataLoader(MiniDataset(), batch_size=2)
        loss = OrdinalIntensityLoss(**config["loss"])
        opt, scheduler = configure_optimizer(net, cfg, len(loader))
        before = net.head.weight.detach().clone()
        result = train_epoch(net, loader, loss, opt, scheduler, cfg["grad_clip"], "cpu")
        self.assertEqual(result["updates"], 2)
        self.assertFalse(torch.equal(before, net.head.weight))
        scores, rows = evaluate(net, loader, loss, "cpu")
        self.assertEqual(len(rows), 4)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            save_selected(net, dest, {}, scores, 1, 42, config)
            other = MiniModel()
            for rule in ("Acc2", "Acc7", "MAE"):
                load_weights(other, dest / f"best_{rule}.pt")
                self.assertEqual(evaluate(other, loader, loss, "cpu")[0], scores)


if __name__ == "__main__":
    unittest.main()
