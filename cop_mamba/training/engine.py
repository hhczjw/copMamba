"""One training or evaluation pass over the MOSI or MOSEI split."""

import hashlib
import json
import math
import numpy as np
import torch

from ..metrics import eval_regression
from .optimizer import PagedAdamW


def configure_optimizer(model, cfg, steps, optimizer=PagedAdamW):
    text, main = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (text if "text_encoder" in name else main).append(p)
    opt = optimizer(
        [
            dict(params=text, lr=cfg["bert_learning_rate"]),
            dict(params=main, lr=cfg["learning_rate"]),
        ],
        weight_decay=cfg["weight_decay"],
    )
    total = steps * cfg["epochs"]
    warmup = int(total * cfg["warmup_ratio"])

    def factor(step):
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def predict(model, batch, device):
    fields = ("text", "audio", "video", "context_text", "context_audio", "context_video")
    inputs = {k: batch[k].to(device, non_blocking=True) for k in fields}
    y = batch["label"].to(device, non_blocking=True)
    return model(**inputs)["logits"].flatten(), y


def train_epoch(model, loader, objective, opt, scheduler, clip, device, *, on_update=None):
    model.train()
    opt.zero_grad()
    order = hashlib.sha256()
    total = count = rejected = consecutive = updates = 0
    for batch in loader:
        order.update((json.dumps(batch["ids"]) + "\n").encode())
        pred, y = predict(model, batch, device)
        loss = objective(pred, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        except RuntimeError as error:
            if "non-finite" not in str(error):
                raise
            opt.zero_grad(set_to_none=True)
            consecutive += 1
            rejected += 1
            if consecutive >= 8:
                raise FloatingPointError("Eight consecutive non-finite gradient norms") from error
            continue
        consecutive = 0
        opt.step()
        scheduler.step()
        opt.zero_grad()
        updates += 1
        value = loss.item()
        if on_update is not None:
            on_update(updates, value)
        total += value * len(y)
        count += len(y)
    if not updates:
        raise FloatingPointError("No successful updates")
    return dict(
        loss=total / count,
        updates=updates,
        rejected_gradients=rejected,
        order=order.hexdigest(),
        lr=[g["lr"] for g in opt.param_groups],
    )


@torch.no_grad()
def evaluate(model, loader, objective, device):
    model.eval()
    rows = []
    total = 0
    for batch in loader:
        pred, y = predict(model, batch, device)
        loss = objective(pred, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite evaluation loss")
        total += loss.item() * len(y)
        rows.extend(
            dict(id=k, label=t, prediction=p)
            for k, t, p in zip(batch["ids"], y.cpu().tolist(), pred.cpu().tolist(), strict=True)
        )
    if [r["id"] for r in rows] != loader.dataset.ids:
        raise ValueError("Incomplete or reordered evaluation split")
    metrics = eval_regression(
        *[np.asarray([r[k] for r in rows], dtype=np.float32) for k in ("prediction", "label")]
    )
    metrics["Loss"] = total / len(rows)
    return metrics, rows
