"""MOSI inputs. Use only trusted pickle files. All three streams follow the text split order."""

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def find_cache(root, name):
    direct = Path(root) / name
    if direct.is_file():
        return direct
    matches = list(Path(root).rglob(name))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one copy of {name} under {root}, found {len(matches)}")
    return matches[0]


def read_split(root, name, split):
    with find_cache(root, name).open("rb") as f:
        return pickle.load(f)[split]


def clip_id(key):
    return str(key).replace("$_$", "_")


def context_indices(ids, mode, seed):
    """Map each clip to a context row within this split, before DataLoader shuffling."""
    rows = np.arange(len(ids))
    if mode == "previous":
        return np.maximum(rows - 1, 0)
    if mode == "self":
        return rows
    if mode == "within_video":
        by_source = {}
        for i, key in enumerate(ids):
            source, _, segment = clip_id(key).rpartition("_")
            if not source or not segment:
                raise ValueError(f"Missing MOSI video or segment ID in {key!r}")
            by_source.setdefault(source, []).append(i)
        groups = by_source.values()
    elif mode == "random":
        groups = [rows]
    else:
        raise ValueError(f"Unknown MOSI context mode {mode!r}")

    rng = np.random.default_rng(seed)
    result = rows.copy()
    for group in groups:
        if len(group) < 2:
            continue  # A singleton has no alternative context in its group.
        # Rejection sampling is uniform over permutations without fixed points.
        while True:
            candidate = rng.permutation(group)
            if np.all(candidate != group):
                result[group] = candidate
                break
    return result


def align(ids, streams, key):
    external = [clip_id(k) for k in streams[f"{key}_ids"]]
    index = {name: i for i, name in enumerate(external)}
    wanted = [clip_id(k) for k in ids]
    features = streams[key]
    if (
        len(index) != len(external)
        or len(features) != len(external)
        or len(set(wanted)) != len(wanted)
    ):
        raise ValueError(f"Duplicate IDs or invalid {key} length")
    if set(wanted) != set(index):
        raise ValueError(f"{key} IDs do not match MOSI split")
    return np.asarray(features, dtype=np.float32)[[index[k] for k in wanted]]


class MOSI(Dataset):
    def __init__(self, root, split, context_mode="previous", context_seed=0):
        raw = read_split(root, "unaligned_50.pkl", split)
        self.ids = list(map(str, raw["id"]))
        self.y = np.asarray(raw["regression_labels"], dtype=np.float32).reshape(-1)
        self.text = np.asarray(raw["text_bert"], dtype=np.float32)
        self.audio = align(self.ids, read_split(root, "mosi_audio_fullspan50.pkl", split), "audio")
        self.video = align(
            self.ids, read_split(root, "split_vision_openface3.pkl", split), "vision"
        )
        n = len(self.ids)
        for arr, shape in (
            (self.text, (n, 3, 50)),
            (self.audio, (n, 50, 768)),
            (self.video, (n, 50, 18)),
            (self.y, (n,)),
        ):
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"{split} expected finite values in {shape}, got {arr.shape}")
        self.context_mode = context_mode
        self.context_seed = context_seed
        # A deterministic split-specific stream independent of optimizer and sampler RNGs.
        split_seed = np.random.SeedSequence(context_seed, spawn_key=tuple(split.encode()))
        self.context_indices = context_indices(self.ids, context_mode, split_seed)
        # Only the original protocol may use precomputed context fields.
        cached = raw if context_mode == "previous" else {}
        self.context_text = np.asarray(cached.get("context_text", raw["text_bert"]))
        self.context_audio = cached.get("context_audio")
        self.context_video = cached.get("context_vision")
        self.has_text_context = "context_text" in cached

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        j = self.context_indices[i]
        return dict(
            ids=self.ids[i],
            label=self.y[i],
            text=self.text[i],
            audio=self.audio[i],
            video=self.video[i],
            context_text=self.context_text[i if self.has_text_context else j],
            context_audio=self.audio[j] if self.context_audio is None else self.context_audio[i],
            context_video=self.video[j] if self.context_video is None else self.context_video[i],
        )


def make_loader(root, split, config, seed):
    loader = DataLoader(
        MOSI(
            root,
            split,
            context_mode=config.get("context_mode", "previous"),
            context_seed=config.get("context_seed", seed),
        ),
        batch_size=config["batch_size"],
        shuffle=split == "train",
        num_workers=config["num_workers"],
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    if split == "train":
        loader.sampler.generator = torch.Generator().manual_seed(seed)
    return loader
