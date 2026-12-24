"""CPU protocol tests with synthetic features. No dataset or GPU weights are needed."""

from argparse import Namespace
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from cop_mamba.binary_metrics import metrics
from cop_mamba.data.lmvd import VideoWindows, read_manifest, duplicate_exclusions
from cop_mamba.data.mosei import MOSEI, make_loader
from cop_mamba.presets import load_config
from cop_mamba.training import lmvd, mosei
from cop_mamba.training.checkpoints import load_weights, write_json
from cop_mamba.training.mosei_safety import decay_guard, guarded_norm
from cop_mamba.training.objective import OrdinalIntensityLoss
from scripts.prepare_lmvd import prepare


class ToyScore(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_encoder = nn.Linear(2, 4)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(4, 1))
        self.layers = nn.ModuleList()
        self.inject = True

    def forward(self, text, **kwargs):
        y = self.head(self.text_encoder(text[:, 0, :2]))
        if self.training and self.inject:
            self.inject = False
            y = y * float("nan")
        return dict(logits=y)


class ToyAV(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)

    def forward(self, audio, visual, lengths):
        return self.fc(torch.stack([audio[:, 0, 0], visual[:, 0, 0]], -1))


class TransferTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / "outputs"
        self.out.mkdir()

    def test_lmvd_windows_and_checkpoints(self):
        root = self.folder
        for m in ("audio", "visual"):
            (root / m).mkdir()
        labels = "index,label,fold\n"
        index = "index,audio_length,visual_length\n"
        for i in range(6):
            sid = str(i).zfill(3)
            labels += f"{sid},{i%2},{('train','valid','test')[i//2]}\n"
            index += f"{sid},5,4\n"
            for name, width, n in (("audio", 768, 5), ("visual", 18, 4)):
                # The last video duplicates the second training video.
                x = np.full((n, width), 1 + (i if i != 5 else 1), np.float32)
                if n == 5:
                    x[-1] = 1e4
                np.save(root / name / f"{sid}.npy", x)
        (root / "labels.csv").write_text(labels)
        (root / "index.csv").write_text(index)
        prepare(root, root / "index.csv", root / "manifest.json")
        manifest = read_manifest(root / "manifest.json")
        self.assertEqual(duplicate_exclusions(manifest), {"005"})
        self.assertEqual(manifest["normalization"][0]["mean"][0], 1.5)
        ds = VideoWindows(manifest, "test", 3)
        self.assertEqual([ds[i]["length"] for i in range(len(ds))], [3, 1, 3, 1])
        self.assertEqual(ds[0]["id"], "004")
        cfg = load_config("lmvd")
        cfg["training"].update(epochs=2, batch_size=2)
        cfg["model"]["tokens"] = 3
        args = Namespace(data_dir=root, seed=42, output=self.out, resume=False, mode="train")
        # An epoch checkpoint must restore the selected epochs, optimizer and crop order.
        torch.manual_seed(33)
        reference = ToyAV()
        lmvd.run(args, cfg, reference, torch.device("cpu"))
        before = (self.out / "history.jsonl").read_bytes()
        torch.manual_seed(33)
        resumed = ToyAV()
        args.output = root / "resume"
        args.output.mkdir()
        native = lmvd.train_epoch

        def stop_after_epoch(*values):
            if values[-2] == 2:
                raise InterruptedError("stop after first checkpoint")
            return native(*values)

        with (
            patch.object(lmvd, "train_epoch", stop_after_epoch),
            self.assertRaises(InterruptedError),
        ):
            lmvd.run(args, cfg, resumed, torch.device("cpu"))
        resumed = ToyAV()
        args.resume = True
        lmvd.run(args, cfg, resumed, torch.device("cpu"))
        self.assertEqual((args.output / "history.jsonl").read_bytes(), before)
        for a, b in zip(reference.parameters(), resumed.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
        args.resume = False
        chosen = json.loads((self.out / "validation.json").read_text())
        self.assertEqual(set(chosen), set(lmvd.RULES))
        for rule in lmvd.RULES:
            net = ToyAV()
            load_weights(net, self.out / f"best_{rule}.pt")
            args.mode = "evaluate"
            args.output = self.out / rule
            args.output.mkdir()
            lmvd.run(args, cfg, net, torch.device("cpu"))
            self.assertEqual(
                json.loads((args.output / "test.json").read_text()), chosen[rule]["test"]
            )
            self.assertEqual(
                json.loads((args.output / "test_sensitivity.json").read_text())["n"], 1
            )

    def test_presets_and_overrides(self):
        for key in ("mosi", "mosei", "mosei_1x2_mae", "lmvd"):
            cfg = load_config(key)
            self.assertEqual(cfg.get("dataset", "mosi"), key.split("_")[0])
            cfg["training"]["epochs"] = 1
            self.assertNotEqual(load_config(key)["training"]["epochs"], 1)
            path = self.out / f"{key}.json"
            path.write_text(json.dumps(cfg))
            self.assertEqual(load_config(path), cfg)

    def test_summary_by_selection(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from scripts.summarize import summarize

        results = {}
        for seed, score in zip((42, 1111, 2024), (0.7, 0.8, 0.9), strict=True):
            test = dict(Acc2=score, F1=score, Acc7=0.5, MAE=0.6, Corr=0.8)
            results[str(seed)] = {"Acc2": {"test": test}, "MAE": {"test": dict(test, MAE=0.4)}}
        buf = StringIO()
        with redirect_stdout(buf):
            summarize(results)
        self.assertIn("|Acc2|80.00 ± 10.00|", buf.getvalue())
        self.assertIn("0.6000 ± 0.0000", buf.getvalue())
        self.assertNotIn("0.4000 ± 0.0000", buf.getvalue())

    def test_lmvd_threshold_and_weighting(self):
        self.assertEqual(metrics([0, 1], [0.5, 0.6])["avg"], 1.0)

        class Fixed(nn.Module):
            def forward(self, a, v, n):
                return torch.tensor([[0.2, 0.8], [0.8, 0.2]]).log()

        batch = dict(
            id=["a", "a"],
            label=torch.tensor([1, 1]),
            length=torch.tensor([3, 1]),
            audio=torch.ones(2),
            visual=torch.ones(2),
        )
        _, rows = lmvd.evaluate(Fixed(), [batch], torch.device("cpu"))
        self.assertAlmostEqual(rows[0]["probability"], 0.65, places=6)
        self.assertEqual(rows[0]["frames"], 4)

    def test_mosei_finite_guards(self):
        events = []
        norm = nn.LayerNorm(3)
        native = guarded_norm(norm, "norm", events.append)
        x = torch.tensor([[1e30, 1.1e30, -1e30]])
        self.assertTrue(torch.isfinite(native(x)).all())
        # Branch protection for a zero inter-chunk term.
        protect = decay_guard(lambda **k: k["da_cs_sum"], events.append)
        value = protect(
            da_cs=torch.tensor([[[-140.0, -1.0]]]),
            da_cs_sum=torch.tensor([[[-1.0]]]),
            Cu_Seqlens=None,
            has_input_state=False,
            d_ossm_state=None,
            d_ov_state=None,
            chunk_size=64,
        )
        self.assertEqual(value.item(), -140.0)
        self.assertEqual(events[-1]["operation"], "single_chunk_reverse_decay")

    def test_mosei_retry_epoch_and_resume(self):
        root = self.folder
        rng = np.random.default_rng(42)
        index = {}
        for s in ("train", "valid", "test"):
            index[s] = [f"{s}_{i}" for i in range(6)]
            for key, shape in (("text", (3, 50)), ("audio", (50, 768)), ("vision", (50, 18))):
                np.save(root / f"{s}_{key}.npy", rng.normal(size=(6, *shape)).astype("float32"))
            np.save(root / f"{s}_labels.npy", np.arange(-3, 3, dtype=np.float32))
        write_json(root / "index.json", index)
        ds = MOSEI(root, "test")
        np.testing.assert_array_equal(ds[0]["context_video"], ds[0]["video"])
        np.testing.assert_array_equal(ds[2]["context_audio"], ds[1]["audio"])
        config = load_config("mosei")
        cfg = config["training"]
        cfg.update(epochs=2, num_workers=0, batch_size=2, rolling_interval=4)
        args = Namespace(output=self.out, seed=42, resume=False)
        write_json(self.out / "config.json", dict(seed=42, **config))
        model = ToyScore()
        objective = OrdinalIntensityLoss(**config["loss"])

        def loader(s):
            return make_loader(root, s, cfg, 42)

        mosei.fit(args, config, model, objective, loader, "cpu")
        log = self.out / "history.jsonl"
        before = log.read_text()
        rows = list(map(json.loads, before.splitlines()))
        self.assertEqual([r["updates"] for r in rows], [3, 6])
        events = (self.out / "precision_recoveries.jsonl").read_text()
        self.assertIn("batch_recovered", events)
        for k in ("Acc2", "Acc7", "MAE"):
            load_weights(ToyScore(), self.out / f"best_{k}.pt")
        args.resume = True
        replay = ToyScore()
        replay.inject = False
        mosei.fit(args, config, replay, objective, loader, "cpu")
        self.assertEqual(log.read_text(), before)
        for a, b in zip(model.parameters(), replay.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
