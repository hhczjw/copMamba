"""Assemble CMU-MOSEI text, pooled audio and OpenFace caches by clip ID."""

import argparse
import csv
import json
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cop_mamba.data.mosi import align, clip_id
from cop_mamba.data.mosei import SHAPES
from cop_mamba.training.checkpoints import sha256


def load(path):
    with path.open("rb") as f:
        return pickle.load(f)


def prepare(splits, labels, audio, vision, output):
    output.mkdir(parents=True, exist_ok=False)
    with labels.open(encoding="utf-8-sig", newline="") as f:
        reference = {
            (r["mode"], f"{r['video_id']}_{int(r['clip_id'])}"): float(r["label"])
            for r in csv.DictReader(f)
        }
    raw = load(splits)
    index = {}
    for split in ("train", "valid", "test"):
        rows = raw[split]
        index[split] = list(map(str, rows["id"]))
        if any(k in rows for k in ("context_text", "context_audio", "context_vision")):
            raise ValueError("Verify precomputed context before using the preceding-clip protocol")
        y = np.asarray(rows["regression_labels"], dtype=np.float32).reshape(-1)
        np.testing.assert_allclose(
            y, [reference[split, clip_id(sid)] for sid in index[split]], rtol=0, atol=1e-5
        )
        text = np.asarray(rows["text_bert"], np.float32)
        if text.shape != (len(y), 3, 50) or not np.isfinite(text).all() or not np.isfinite(y).all():
            raise ValueError(split)
        np.save(output / f"{split}_labels.npy", y)
        np.save(output / f"{split}_text.npy", text)
    del raw, rows
    all_ids = [clip_id(sid) for ids in index.values() for sid in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Repeated clip IDs across MOSEI splits")
    for k, path in (("vision", vision), ("audio", audio)):
        cache = load(path)
        for split, ids in index.items():
            values = align(ids, cache[split], k)
            if values.shape != (len(ids), *SHAPES[k]) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {split} {k} features")
            np.save(output / f"{split}_{k}.npy", values)
            del values
        del cache
    (output / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")
    files = list(output.glob("*.npy")) + [output / "index.json"]
    audit = dict(
        counts={s: len(ids) for s, ids in index.items()}, sha256={p.name: sha256(p) for p in files}
    )
    (output / "ready.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit["counts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("splits", "labels", "audio", "vision", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(p.parse_args()))
