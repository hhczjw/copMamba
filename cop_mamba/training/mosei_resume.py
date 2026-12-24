"""Two durable generations of MOSEI training state, separate from selected weights."""

import json
import os
import time

import torch

from .checkpoints import sha256 as digest, write_json as write
from .mosei_safety import check_update, restore_rng, rng_state, update


def read(path):
    return json.loads(path.read_text())


def sync_dir(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomically_link(source, dest):
    if dest.exists() and source.samefile(dest):
        return
    tmp = dest.with_name(f".{dest.name}.{time.time_ns()}.tmp")
    os.link(source, tmp)
    tmp.replace(dest)


def selected_files(best):
    for key in best:
        yield f"best_{key}.pt"
        yield f"test_predictions_at_valid_{key}.json"


class Rolling:
    def __init__(self, trainer, folder, loader, interval):
        self.t, self.folder, self.loader = trainer, folder, loader
        self.key = digest(folder / "config.json")
        self.root = folder / "rolling"
        self.anchors = self.root / "anchors"
        self.root.mkdir(parents=True, exist_ok=True)
        self.resume = None
        self.slot = 0
        self.interval = interval

    def save(self, start, cursor, total, best):
        t = self.t
        check_update(t)
        history = self.folder / "history.jsonl"
        payload = dict(
            version=1,
            run=self.key,
            epoch=t.epoch,
            cursor=cursor,
            samples=t.seen,
            total_loss=total,
            order_sha256=t.order.hexdigest(),
            loader_start=start,
            model=t.model.state_dict(),
            optimizer=t.optimizer.state_dict(),
            scheduler=t.scheduler.state_dict(),
            global_step=t.global_step,
            rng=rng_state(),
            best=best,
            history=history.read_text() if history.exists() else "",
        )
        name = f"state_{self.slot}"
        target = self.root / (name + ".pt")
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        meta = dict(
            run=self.key,
            sha256=digest(tmp),
            size=tmp.stat().st_size,
            epoch=t.epoch,
            updates=t.global_step,
            next_batch=cursor,
            saved=time.strftime("%F %T %z"),
        )
        anchor = self.anchors / name
        anchor.mkdir(parents=True, exist_ok=True)
        for f in selected_files(best):
            atomically_link(self.folder / f, anchor / f)
        sync_dir(anchor)
        tmp.replace(target)
        write(target.with_suffix(".json"), meta)
        with target.with_suffix(".json").open("rb") as m:
            os.fsync(m.fileno())
        sync_dir(self.root)
        write(self.folder / "last_good.json", dict(meta, checkpoint=str(target)))
        self.slot = 1 - self.slot

    def restore(self):
        t = self.t
        entries = []
        for path in self.root.glob("state_[01].json"):
            try:
                m = read(path)
                if m["run"] == self.key:
                    entries.append((m["updates"], path, m))
            except (KeyError, OSError, ValueError):
                continue
        for _, path, m in sorted(entries, reverse=True):
            binary, anchor = path.with_suffix(".pt"), self.anchors / path.stem
            if (
                not binary.is_file()
                or binary.stat().st_size != m["size"]
                or digest(binary) != m["sha256"]
            ):
                continue
            state = torch.load(binary, map_location="cpu", weights_only=True, mmap=True)
            if (
                state["run"] != self.key
                or state["version"] != 1
                or state["global_step"] != (state["epoch"] - 1) * len(self.loader) + state["cursor"]
                or state["scheduler"]["last_epoch"] != state["global_step"]
                or any(not (anchor / f).exists() for f in selected_files(state["best"]))
            ):
                continue
            t.model.load_state_dict(state.pop("model"), strict=True)
            t.optimizer.load_state_dict(state.pop("optimizer"))
            t.scheduler.load_state_dict(state.pop("scheduler"))
            t.global_step = state["global_step"]
            check_update(t)
            for f in selected_files(state["best"]):
                atomically_link(anchor / f, self.folder / f)
            history = self.folder / "history.jsonl"
            if history.exists() and history.read_text() != state["history"]:
                atomically_link(
                    history, self.anchors / f"history_before_restore_{time.time_ns()}.jsonl"
                )
            tmp = history.with_suffix(".restoring")
            tmp.write_text(state["history"])
            tmp.replace(history)
            if state["history"]:
                write(
                    self.folder / "latest_epoch.json", json.loads(state["history"].splitlines()[-1])
                )
            self.slot = 1 - int(path.stem[-1])
            self.resume = state
            write(self.folder / "validation.json", state["best"])
            print(f"Restored MOSEI update {t.global_step}", flush=True)
            return state["epoch"], state["best"]
        raise RuntimeError("No verified checkpoint for this MOSEI run")

    def train_epoch(self, best):
        t, loader = self.t, self.loader
        t.model.train()
        t.optimizer.zero_grad()
        state, self.resume = self.resume, None
        if state:
            loader.generator.set_state(state["loader_start"][0])
            loader.sampler.generator.set_state(state["loader_start"][1])
        start = (loader.generator.get_state(), loader.sampler.generator.get_state())
        batches = iter(loader)
        cursor, total = 0, 0.0
        if state:
            cursor, total = state["cursor"], state["total_loss"]
            for _ in range(cursor):
                ids = next(batches)["ids"]
                t.order.update((json.dumps(ids) + "\n").encode())
                t.seen += len(ids)
            if t.seen != state["samples"] or t.order.hexdigest() != state["order_sha256"]:
                raise RuntimeError("Resume sample order differs from checkpoint")
            restore_rng(state["rng"])
        for index, batch in enumerate(batches, cursor):
            t.order.update((json.dumps(batch["ids"]) + "\n").encode())
            t.seen += len(batch["ids"])
            total += update(t, batch, index) * len(batch["ids"])
            if self.interval and t.global_step % self.interval == 0:
                self.save(start, index + 1, total, best)
            if t.global_step in (1, 2, 10) or t.global_step % 100 == 0:
                write(
                    self.folder / "progress.json",
                    dict(epoch=t.epoch, updates=t.global_step, completed_in_epoch=index + 1),
                )
        if t.seen != len(loader.dataset):
            raise RuntimeError("Incomplete MOSEI training epoch")
        return total / t.seen
