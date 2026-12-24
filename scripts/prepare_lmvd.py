"""Build a portable LMVD manifest for the mapped audio/visual subset."""

import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

DIMS = (768, 18)
MODALITIES = ("audio", "visual")


def records(index):
    """Use the original extraction order, preserving leading zeros in all IDs."""
    if index.suffix == ".json":
        for entry in json.loads(index.read_text())["records"]:
            sid = entry["dataset_id"]
            if sid is None:
                continue
            key = entry["key"]
            info = [
                json.loads((index.parent / "metadata" / f"{key}.{m}.json").read_text())
                for m in MODALITIES
            ]
            if not all(item["state"] == "complete" for item in info):
                raise ValueError(f"Unfinished pair {sid}")
            yield str(sid), [int(item["shape"][0]) for item in info], key
    else:
        with index.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                yield row["index"], [int(row[m + "_length"]) for m in MODALITIES], None


def prepare(root, index, output):
    if output.exists():
        raise FileExistsError(output)
    labels_file = root / "labels.csv"
    with labels_file.open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream))
    labels = {r["index"]: (int(r["label"]), r["fold"]) for r in data}
    if len(data) != len(labels):
        raise ValueError("Duplicate IDs in labels.csv")
    sums = [np.zeros(dim, np.float64) for dim in DIMS]
    squares = [np.zeros_like(x) for x in sums]
    counts = [0, 0]
    groups = collections.defaultdict(list)
    rows, seen = [], set()
    for sid, lengths, key in records(index):
        if sid in seen or not sid.isdigit():
            raise ValueError(f"Invalid or repeated ID {sid}")
        seen.add(sid)
        label, split = labels[sid]
        n = min(lengths)
        if n <= 0 or split not in {"train", "valid", "test"} or label not in (0, 1):
            raise ValueError(f"Invalid row for {sid}")
        paths = [f"{m}/{sid}.npy" for m in MODALITIES]
        hashes = []
        for j, path in enumerate(paths):
            target = root / path
            if not target.is_file() and key is not None:
                # Optional extraction archive. Invalid frames are zero before alignment.
                with np.load(index.parent / MODALITIES[j] / f"{key}.npz", allow_pickle=False) as z:
                    x = z["features"].astype(np.float32)
                    x[~z["valid"].astype(bool)] = 0
                if x.shape != (lengths[j], DIMS[j]):
                    raise ValueError(f"Length mismatch for {sid}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f:
                    np.save(f, x, allow_pickle=False)
            x = np.load(target, mmap_mode="r", allow_pickle=False)[:n]
            if x.shape != (n, DIMS[j]) or not np.isfinite(x).all():
                raise ValueError(f"Invalid feature prefix for {path}")
            hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
            if split == "train":
                x = x.astype(np.float64)
                x = x[np.any(x != 0, axis=1)]
                sums[j] += x.sum(0)
                squares[j] += (x * x).sum(0)
                counts[j] += len(x)
        rows.append(
            dict(
                id=sid,
                label=label,
                split=split,
                paths=paths,
                length=n,
                original_lengths=lengths,
                sha256_prefix_content=hashes,
            )
        )
        groups[tuple(hashes)].append(dict(id=sid, split=split, label=label))
    stats = []
    for total, sq, count in zip(sums, squares, counts, strict=True):
        if not count:
            raise ValueError("Missing observed training frames")
        mu = total / count
        stats.append(
            dict(
                mean=mu.tolist(),
                std=np.sqrt(np.maximum(sq / count - mu * mu, 1e-8)).tolist(),
                frames=count,
            )
        )
    sizes = collections.Counter(r["split"] for r in rows)
    if set(sizes) != {"train", "valid", "test"}:
        raise ValueError("A train, validation and test split are required")
    duplicates = [g for g in groups.values() if len(g) > 1]
    result = dict(
        schema=3,
        dataset="lmvd",
        root=os.path.relpath(root.resolve(), output.parent.resolve()),
        feature_dims=list(DIMS),
        labels_sha256=hashlib.sha256(labels_file.read_bytes()).hexdigest(),
        alignment="depmamba_min",
        alignment_verified=False,
        subject_disjoint_verified=False,
        normalization_fit_split="train",
        normalization=stats,
        records=rows,
        summary=dict(
            samples=len(rows), splits=dict(sizes), blocking_issues=[], duplicate_pairs=duplicates
        ),
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print("Split sizes", dict(sizes), "duplicate feature pairs", len(duplicates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--index", type=Path, required=True, help="Ordered length CSV or extraction manifest.json"
    )
    parser.add_argument("--output", type=Path, help="Defaults to <data-dir>/manifest.json")
    args = parser.parse_args()
    prepare(args.data_dir, args.index, args.output or args.data_dir / "manifest.json")
