"""Train-only feature normalization, deterministic crops and evaluation windows."""

from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch.utils.data import Dataset


def load_pair(root, row):
    return [np.load(Path(root) / p, mmap_mode="r", allow_pickle=False) for p in row["paths"]]


def observed(x):
    return np.isfinite(x).all(axis=1) & np.any(x != 0, axis=1)


def read_manifest(path):
    path = Path(path)
    data = json.loads(path.read_text())
    root = (path.parent / data["root"]).resolve()
    # Legacy manifests store an absolute path. Prefer co-located files after a move.
    if (path.parent / "labels.csv").is_file() and (path.parent / "audio").is_dir():
        root = path.parent.resolve()
    if data["summary"].get("blocking_issues") or data["normalization_fit_split"] != "train":
        raise ValueError("Check LMVD feature audit and training statistics")
    if hashlib.sha256((root / "labels.csv").read_bytes()).hexdigest() != data["labels_sha256"]:
        raise ValueError("Labels changed after preparation")
    if data["feature_dims"] != [768, 18]:
        raise ValueError("Expected 768 audio and 18 visual channels")
    rows = data["records"]
    if len({r["id"] for r in rows}) != len(rows) or any(r["length"] <= 0 for r in rows):
        raise ValueError("Invalid LMVD IDs or lengths")
    data["root"] = str(root)
    return data


def duplicate_exclusions(manifest):
    """Secondary scores exclude validation/test members of cross-split identical pairs."""
    return {
        r["id"]
        for group in manifest["summary"]["duplicate_pairs"]
        if len({item["split"] for item in group}) > 1
        for r in group
        if r["split"] != "train"
    }


class VideoWindows(Dataset):
    """Train: one crop/video/epoch; eval: every nonoverlapping window, with tail."""

    def __init__(self, manifest, split, window=128, seed=42):
        if window < 1:
            raise ValueError("window must be positive")
        self.manifest, self.split, self.window, self.seed = manifest, split, window, seed
        self.epoch = 0
        self.rows = [r for r in manifest["records"] if r["split"] == split]
        self.entries = [
            (i, start)
            for i, r in enumerate(self.rows)
            for start in ([0] if split == "train" else range(0, r["length"], window))
        ]
        self.stats = [
            (np.asarray(s["mean"], np.float32), np.asarray(s["std"], np.float32))
            for s in manifest["normalization"]
        ]

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        ri, start = self.entries[index]
        row = self.rows[ri]
        if self.split == "train":
            key = f"{self.seed}:{self.epoch}:{row['id']}".encode()
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
            start = int(rng.integers(max(1, row["length"] - self.window + 1)))
        n = min(self.window, row["length"] - start)
        xs, obs = [], []
        for x, (mu, std) in zip(load_pair(self.manifest["root"], row), self.stats):
            x = np.asarray(x[start : start + n], dtype=np.float32)
            if len(x) != n or not np.isfinite(x).all():
                raise ValueError("Features changed or became nonfinite after audit")
            valid = observed(x)
            out = np.zeros((self.window, x.shape[1]), np.float32)
            out[:n] = np.where(valid[:, None], (x - mu) / std, 0)
            xs.append(torch.from_numpy(out))
            o = np.zeros(self.window, bool)
            o[:n] = valid
            obs.append(torch.from_numpy(o))
        return dict(
            audio=xs[0],
            visual=xs[1],
            observed=torch.stack(obs),
            length=n,
            label=row["label"],
            id=row["id"],
            start=start,
        )
