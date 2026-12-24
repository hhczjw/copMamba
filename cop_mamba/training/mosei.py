"""Run the MOSEI protocol with GPU AdamW state, step recovery and validation-only selection."""

import hashlib
import json
import math
import time

import torch

from ..reporting import polarity_line
from .checkpoints import write_json, save_selected
from .engine import configure_optimizer, evaluate
from .mosei_safety import guards, prepare
from .mosei_resume import Rolling
from .optimizer import ResidentAdamW


class MOSEITrainer:
    def __init__(self, model, objective, train, device, cfg, out):
        self.device, self.model, self.criterion = device, model, objective
        self.optimizer, self.scheduler = configure_optimizer(model, cfg, len(train), ResidentAdamW)
        self.grad_clip = cfg["grad_clip"]
        self.out = out
        self.global_step = 0
        self.epoch = 0
        prepare(self, out)

    def fail(self, reason, step, ids, rng):
        path = self.out / f"failure_{self.epoch}_{step}_{time.time_ns()}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                reason=reason,
                epoch=self.epoch,
                step=step,
                ids=ids,
                rng=rng,
                model=self.model.state_dict(),
                optimizer=self.optimizer.state_dict(),
                scheduler=self.scheduler.state_dict(),
            ),
            tmp,
        )
        tmp.replace(path)


def fit(args, config, model, objective, loader, device):
    cfg, out = config["training"], args.output
    train, valid, test = map(loader, ("train", "valid", "test"))
    trainer = MOSEITrainer(model, objective, train, device, cfg, out)
    rolling = Rolling(trainer, out, train, cfg["rolling_interval"])
    start, best = rolling.restore() if args.resume else (1, {})
    with guards(model, trainer.record_safe):
        for epoch in range(start, cfg["epochs"] + 1):
            trainer.epoch, trainer.order, trainer.seen = epoch, hashlib.sha256(), 0
            loss = rolling.train_epoch(best)
            scores, _ = evaluate(model, valid, objective, device)
            test_scores, rows = evaluate(model, test, objective, device)
            if not all(math.isfinite(v) for v in [loss, *scores.values(), *test_scores.values()]):
                raise FloatingPointError("Nonfinite MOSEI metrics")
            row = dict(
                epoch=epoch,
                updates=trainer.global_step,
                loss=loss,
                valid=scores,
                test=test_scores,
                order_sha256=trainer.order.hexdigest(),
            )
            with (out / "history.jsonl").open("a") as log:
                log.write(json.dumps(row, allow_nan=False) + "\n")
            save_selected(model, out, best, scores, epoch, args.seed, config)
            for key, selection in best.items():
                if selection["epoch"] == epoch:
                    selection["test"] = test_scores
                    write_json(out / f"test_predictions_at_valid_{key}.json", rows)
            write_json(out / "validation.json", best)
            print(
                f"Epoch {epoch}  valid {polarity_line(scores)}  test {polarity_line(test_scores)}",
                flush=True,
            )
            if epoch - best["MAE"]["epoch"] >= cfg["early_stop"]:
                break
