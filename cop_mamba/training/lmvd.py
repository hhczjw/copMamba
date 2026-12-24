"""LMVD binary audio/visual training and frame-weighted video evaluation."""

import contextlib
import hashlib
import json
import random
import torch
from torch.utils.data import DataLoader

from ..binary_metrics import metrics
from ..data.lmvd import VideoWindows, duplicate_exclusions, read_manifest
from .checkpoints import sha256, write_json

RULES = ("avg", "accuracy", "precision", "recall", "f1")


def clip_finite_gradients(model, max_norm=1.0):
    """Compute norm in float64 to avoid overflow of finite float32 gradients."""
    pairs = [(name, p.grad) for name, p in model.named_parameters() if p.grad is not None]
    bad = [name for name, g in pairs if not torch.isfinite(g).all()]
    if bad:
        raise FloatingPointError("Nonfinite gradient tensors: " + ", ".join(bad[:20]))
    norm = torch.stack([g.double().square().sum() for _, g in pairs]).sum().sqrt()
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite float64 gradient norm")
    coef = (max_norm / (norm + 1e-12)).clamp(max=1.0)
    for _, g in pairs:
        g.mul_(coef.to(g.dtype))
    return norm


def move(batch, device):
    return (batch["audio"].to(device), batch["visual"].to(device), batch["length"])


def amp(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    aggregate = {}
    for b in loader:
        with amp(device):
            prob = model(*move(b, device)).float().softmax(-1)[:, 1].cpu().tolist()
        for sid, label, p, n in zip(b["id"], b["label"].tolist(), prob, b["length"].tolist()):
            item = aggregate.setdefault(
                sid, dict(id=sid, label=label, weighted=0.0, frames=0, windows=0)
            )
            if item["label"] != label:
                raise ValueError("Inconsistent per-video label")
            item["weighted"] += p * n
            item["frames"] += n
            item["windows"] += 1
    rows = [
        dict(
            id=x["id"],
            label=x["label"],
            probability=x["weighted"] / x["frames"],
            frames=x["frames"],
            windows=x["windows"],
        )
        for x in aggregate.values()
    ]
    return metrics([r["label"] for r in rows], [r["probability"] for r in rows]), rows


def evaluate_split(model, loader, device, excluded):
    primary, rows = evaluate(model, loader, device)
    if [r["id"] for r in rows] != [r["id"] for r in loader.dataset.rows]:
        raise ValueError("Missing or reordered LMVD videos")
    if any(r["frames"] != ref["length"] for r, ref in zip(rows, loader.dataset.rows, strict=True)):
        raise ValueError("Incomplete LMVD windows")
    clean = [r for r in rows if r["id"] not in excluded]
    sensitivity = (
        metrics([r["label"] for r in clean], [r["probability"] for r in clean]) if clean else None
    )
    return primary, sensitivity, rows


def atomic_save(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def configure(model, cfg, device):
    decay, no_decay = [], []
    for p in model.parameters():
        (no_decay if getattr(p, "_no_weight_decay", False) or p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW(
        [
            dict(params=decay, weight_decay=cfg["weight_decay"]),
            dict(params=no_decay, weight_decay=0.0),
        ],
        lr=cfg["learning_rate"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    pw = cfg["positive_weight"]
    weights = torch.tensor([1.0, pw], device=device) if pw != 1 else None
    return (
        opt,
        sched,
        torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg["label_smoothing"]),
    )


def train_epoch(model, loader, optimizer, loss_fn, device, clip, epoch, out):
    loader.dataset.epoch = epoch
    model.train()
    total = count = 0
    order = hashlib.sha256()
    for step, b in enumerate(loader):
        order.update((json.dumps(list(zip(b["id"], b["start"].tolist()))) + "\n").encode())
        optimizer.zero_grad(set_to_none=True)
        before = torch.get_rng_state()
        cuda_before = torch.cuda.get_rng_state() if device.type == "cuda" else None
        try:
            with amp(device):
                logits = model(*move(b, device))
                loss = loss_fn(logits.float(), b["label"].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite LMVD loss")
            loss.backward()
            norm = clip_finite_gradients(model, clip)
        except FloatingPointError:
            atomic_save(
                out / f"failure_{epoch}_{step}.pt",
                dict(
                    state_dict=model.state_dict(),
                    optimizer_state=optimizer.state_dict(),
                    batch=b,
                    epoch=epoch,
                    step=step,
                    torch_rng=before,
                    cuda_rng=cuda_before,
                ),
            )
            raise
        optimizer.step()
        total += float(loss.detach()) * len(b["id"])
        count += len(b["id"])
    if not count or count != len(loader.dataset):
        raise ValueError("Incomplete LMVD training epoch")
    return dict(
        loss=total / count,
        gradient_norm=float(norm),
        order=order.hexdigest(),
        lr=optimizer.param_groups[0]["lr"],
    )


def run(args, config, model, device):
    cfg, out = config["training"], args.output
    manifest_path = args.data_dir / "manifest.json"
    manifest = read_manifest(manifest_path)
    exclude = duplicate_exclusions(manifest)

    def loader(split):
        gen = None if split == "valid" else torch.Generator().manual_seed(args.seed)
        return DataLoader(
            VideoWindows(manifest, split, config["model"]["tokens"], args.seed),
            batch_size=cfg["batch_size"],
            shuffle=split == "train",
            generator=gen,
            num_workers=0,
        )

    test = loader("test")
    if args.mode == "evaluate":
        scores, sensitivity, rows = evaluate_split(model, test, device, exclude)
        for name, value in (
            ("test", scores),
            ("test_sensitivity", sensitivity),
            ("predictions", rows),
        ):
            write_json(out / f"{name}.json", value)
        print(json.dumps(scores))
        return
    train, valid = loader("train"), loader("valid")
    opt, sched, loss_fn = configure(model, cfg, device)
    selected, start = {}, 1
    fingerprint = sha256(manifest_path)
    if args.resume:
        last = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        if last["manifest"] != fingerprint or last["config"] != config or last["seed"] != args.seed:
            raise ValueError("LMVD resume metadata differs")
        model.load_state_dict(last["state_dict"], strict=True)
        opt.load_state_dict(last["optimizer_state"])
        sched.load_state_dict(last["scheduler_state"])
        train.generator.set_state(last["loader_rng"])
        test.generator.set_state(last["test_rng"])
        random.setstate(last["python_rng"])
        torch.set_rng_state(last["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(last["cuda_rng"])
        selected, start = last["selected"], last["epoch"] + 1
        if start > cfg["epochs"]:
            raise ValueError("Already completed")
        (out / "history.jsonl").write_text(last["history"])
        del last
    for epoch in range(start, cfg["epochs"] + 1):
        row = train_epoch(model, train, opt, loss_fn, device, cfg["grad_clip"], epoch, out)
        scores, vs, valid_rows = evaluate_split(model, valid, device, exclude)
        test_scores, ts, test_rows = evaluate_split(model, test, device, exclude)
        row.update(
            epoch=epoch, valid=scores, test=test_scores, valid_sensitivity=vs, test_sensitivity=ts
        )
        improved = [k for k in RULES if k not in selected or scores[k] > selected[k]["valid"][k]]
        for key in improved:
            path = out / f"best_{key}.pt"
            atomic_save(
                path,
                dict(
                    state_dict=model.state_dict(),
                    model_config=config["model"],
                    config=config,
                    seed=args.seed,
                    epoch=epoch,
                    valid_metrics=scores,
                    selection_metric="valid." + key,
                ),
            )
            selected[key] = dict(
                epoch=epoch,
                file=path.name,
                valid=scores,
                test=test_scores,
                valid_sensitivity=vs,
                test_sensitivity=ts,
                sha256=sha256(path),
            )
        if "avg" in improved:
            write_json(out / "best_valid_predictions.json", valid_rows)
        write_json(out / f"test_predictions_{epoch:03d}.json", test_rows)
        write_json(out / "validation.json", selected)
        with (out / "history.jsonl").open("a") as log:
            log.write(json.dumps(row, allow_nan=False) + "\n")
        sched.step()
        atomic_save(
            out / "last.pt",
            dict(
                state_dict=model.state_dict(),
                config=config,
                seed=args.seed,
                epoch=epoch,
                manifest=fingerprint,
                selected=selected,
                optimizer_state=opt.state_dict(),
                scheduler_state=sched.state_dict(),
                loader_rng=train.generator.get_state(),
                test_rng=test.generator.get_state(),
                python_rng=random.getstate(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                history=(out / "history.jsonl").read_text(),
            ),
        )
        print(
            f"Epoch {epoch}  valid Avg {scores['avg']:.4f}  test Avg {test_scores['avg']:.4f}",
            flush=True,
        )
