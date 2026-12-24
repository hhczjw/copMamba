"""MOSI context ablations on in-memory features without training or GPU access."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from cop_mamba.data.mosi import MOSI, context_indices, make_loader


def fake_split(root, name, split):
    # Each row contains its split-specific index. Deliberately reverse external streams.
    ids = [f"v_a$_${i}" for i in range(12)]
    values = np.arange(len(ids), dtype=np.float32) + {"train": 0, "valid": 20, "test": 40}[split]

    def features(height, width):
        return np.broadcast_to(values[:, None, None], (len(ids), height, width))

    if name == "unaligned_50.pkl":
        return dict(
            id=ids,
            regression_labels=values,
            text_bert=features(3, 50),
            context_text=features(3, 50) + 100,
            context_audio=features(50, 768) + 100,
            context_vision=features(50, 18) + 100,
        )
    if name == "mosi_audio_fullspan50.pkl":
        return dict(audio_ids=ids[::-1], audio=features(50, 768)[::-1])
    if name == "split_vision_openface3.pkl":
        return dict(vision_ids=ids[::-1], vision=features(50, 18)[::-1])
    raise AssertionError(name)


class ContextTests(unittest.TestCase):
    def test_mode_contracts(self):
        ids = ["v_a$_$1", "v_b_1", "v_a$_$2", "v_b_2", "v_c_1"]
        np.testing.assert_array_equal(context_indices(ids, "previous", 1), [0, 0, 1, 2, 3])
        np.testing.assert_array_equal(context_indices(ids, "self", 1), np.arange(5))
        np.testing.assert_array_equal(context_indices(ids, "within_video", 1), [2, 3, 0, 1, 4])
        for seed in (42, 1111, 2024):
            indices = context_indices(ids, "random", seed)
            np.testing.assert_array_equal(np.sort(indices), np.arange(5))
            self.assertTrue(np.all(indices != np.arange(5)))
        with self.assertRaises(ValueError):
            context_indices(ids, "typo", 0)
        with self.assertRaises(ValueError):
            context_indices(["unknown"], "within_video", 0)

    @patch("cop_mamba.data.mosi.read_split", new=fake_split)
    def test_cache_and_alignment(self):
        original = MOSI(None, "test")
        for mode in ("previous", "self", "within_video", "random"):
            data = original if mode == "previous" else MOSI(None, "test", mode, 42)
            for i, j in enumerate(data.context_indices):
                row = data[i]
                self.assertEqual(row["label"], 40 + i)
                for field in ("text", "audio", "video"):
                    self.assertEqual(row[field][0, 0], 40 + i)
                    expected = 140 + i if mode == "previous" else 40 + j
                    self.assertEqual(row["context_" + field][0, 0], expected)

    def test_original_uncached(self):
        def uncached(*args):
            return {k: v for k, v in fake_split(*args).items() if not k.startswith("context_")}

        with patch("cop_mamba.data.mosi.read_split", new=uncached):
            data = MOSI(None, "train")
            for i in range(len(data)):
                for field in ("text", "audio", "video"):
                    self.assertEqual(data[i]["context_" + field][0, 0], max(0, i - 1))

    @patch("cop_mamba.data.mosi.read_split", new=fake_split)
    def test_split_specific_seed_and_unchanged_sampling(self):
        cfg = dict(batch_size=4, num_workers=0)
        before_np, before_torch = np.random.get_state(), torch.get_rng_state()
        original = make_loader(None, "train", cfg, 42)
        cfg["context_mode"] = "within_video"
        control = make_loader(None, "train", cfg, 42)
        other = make_loader(None, "test", cfg, 42)
        repeated = make_loader(None, "train", dict(cfg, context_seed=42), 1111)
        self.assertEqual(list(original.sampler), list(control.sampler))
        a = control.dataset.context_indices
        np.testing.assert_array_equal(a, repeated.dataset.context_indices)
        self.assertFalse(np.array_equal(a, other.dataset.context_indices))
        self.assertTrue(torch.equal(before_torch, torch.get_rng_state()))
        for old, new in zip(before_np, np.random.get_state()):
            np.testing.assert_equal(old, new)


if __name__ == "__main__":
    unittest.main()
