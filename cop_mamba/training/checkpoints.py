"""Validation-only checkpoint selection. Ties keep the earlier epoch."""

import hashlib
import json
from pathlib import Path
import torch

RULES = ("Acc2", "Acc7", "MAE")


def better(rule, row, previous):
    if previous is None:
        return True
    if rule == "MAE":
        return row["MAE"] < previous["MAE"]
    return (row[rule], -row["MAE"]) > (previous[rule], -previous["MAE"])


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_selected(model, output, selected, valid, epoch, seed, config, *, rules=RULES):
    improved = [r for r in rules if better(r, valid, selected.get(r, {}).get("valid"))]
    if not improved:
        return
    if not all(
        bool(torch.isfinite(t).all()) for t in model.state_dict().values() if t.is_floating_point()
    ):
        raise FloatingPointError("Refusing to save non-finite weights")
    for rule in improved:
        path = output / f"best_{rule}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), epoch=epoch, seed=seed, config=config), tmp)
        tmp.replace(path)
        selected[rule] = dict(epoch=epoch, valid=valid, file=path.name, sha256=sha256(path))
    write_json(output / "validation.json", selected)


def load_weights(model, path, expected=None):
    ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if expected is not None:
        seed, config = expected
        # Legacy runs store either configuration/args or only a state dictionary.
        stored_seed = ckpt.get("seed", ckpt.get("configuration", {}).get("seed"))
        if stored_seed is not None and stored_seed != seed:
            raise ValueError("Evaluation seed differs from the training checkpoint")
        if "config" in ckpt and ckpt["config"] != config:
            raise ValueError("Evaluation configuration differs from the training checkpoint")
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt["state_dict"], strict=True)
