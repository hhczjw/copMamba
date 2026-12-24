"""CMU-MOSEI split-local preceding context over ID-aligned memory-mapped features."""

from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .mosi import clip_id

SHAPES = {"text": (3, 50), "audio": (50, 768), "vision": (50, 18), "labels": ()}


class MOSEI(Dataset):
    def __init__(self, root, split):
        root = Path(root)
        splits = json.loads((root / "index.json").read_text())
        ids = [clip_id(k) for s in ("train", "valid", "test") for k in splits[s]]
        if len(set(ids)) != len(ids) or any(not splits[s] for s in ("train", "valid", "test")):
            raise ValueError("Overlapping IDs or empty MOSEI split")
        self.ids = list(map(str, splits[split]))
        self.arrays = {}
        for key, shape in SHAPES.items():
            array = np.load(root / f"{split}_{key}.npy", mmap_mode="c", allow_pickle=False)
            if array.dtype != np.float32 or array.shape != (len(self.ids), *shape):
                raise ValueError(f"Bad {split} {key} features: {array.shape}, {array.dtype}")
            self.arrays[key] = array

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        # Context is defined before shuffling and never crosses a split boundary.
        a = self.arrays
        prev = max(0, i - 1)
        return dict(
            ids=self.ids[i],
            label=a["labels"][i],
            text=a["text"][i],
            audio=a["audio"][i],
            video=a["vision"][i],
            context_text=a["text"][prev],
            context_audio=a["audio"][prev],
            context_video=a["vision"][prev],
        )


def make_loader(root, split, config, seed):
    # DataLoader consumes a base seed even with zero workers. Keep a separate sampler generator.
    train = split == "train"
    loader = DataLoader(
        MOSEI(root, split),
        batch_size=config["batch_size"],
        shuffle=train,
        generator=torch.Generator().manual_seed(seed) if train else None,
        num_workers=config["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )
    if train:
        loader.sampler.generator = torch.Generator().manual_seed(seed)
    return loader
