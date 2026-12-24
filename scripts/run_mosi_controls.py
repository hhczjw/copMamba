"""One process per assigned GPU. Run only E4-E8 and keep each trial independent."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cop_mamba.reporting import LABELS, POLARITY, SENTIMENT, report_values
from cop_mamba.training.controls import ARMS, SEEDS, control_config


def plan():
    # Start the two structural interventions first, then rotate across seeds.
    return [(arm, seed) for seed in SEEDS for arm in ("E4", "E6", "E5", "E7", "E8")]


def wait_for_capacity():
    """When enabled, check free memory before each job without touching other processes."""
    threshold = int(os.environ.get("COP_MIN_FREE_MIB", 0))
    if not threshold:
        return
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    checks = 0
    while checks < 2:
        free = int(subprocess.check_output(
            ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=30).strip())
        checks = checks + 1 if free >= threshold else 0
        print(time.strftime("%F %T"), "free MiB", free, "capacity checks", checks, flush=True)
        if checks < 2:
            time.sleep(5 if checks else 90)


def read_completed(root, arm, seed):
    directory = root / arm / f"seed{seed}"
    result = directory / "result.json"
    if not result.is_file():
        return None
    cfg = json.loads((directory / "config.json").read_text())
    data = json.loads(result.read_text())
    if cfg != dict(seed=seed, **control_config(arm, seed)) or (data["arm"], data["seed"]) != (arm, seed):
        raise ValueError(f"Mismatched result in {directory}")
    return data


def _write_csv(directory, name, rows):
    if not rows:
        return
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / f".{name}-{os.getpid()}.tmp"
    with tmp.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(directory / name)


def validation_rows(root):
    for arm, seed in plan():
        history = root / arm / f"seed{seed}" / "history.jsonl"
        if not history.exists():
            continue
        with history.open() as f:
            for line in f:
                if not line.endswith("\n"):  # The trainer may still be writing this epoch.
                    break
                item = json.loads(line)
                yield dict(arm=arm, seed=seed, epoch=item["epoch"], **report_values(item["valid"]))


def summarize(root, destination=None):
    destination = root if destination is None else destination
    rows, trials = [], []
    for arm in ARMS:
        group = [read_completed(root, arm, seed) for seed in SEEDS]
        complete = [r for r in group if r is not None]
        if not all(group):
            print(arm, len(complete), "/ 3 complete")
        for name in (("E8_raw", "E8") if arm == "E8" else (arm,)):
            scores = []
            for record in complete:
                metrics = record["posthoc"]["metrics"] if name == "E8" else record["test"]
                values = report_values(metrics)
                scores.append(values)
                trials.append(dict(arm=name, seed=record["seed"], epoch=record.get("epoch"), **values))
            if len(scores) != len(SEEDS):
                continue
            row = {"arm": name, "seeds": len(scores)}
            for key in SENTIMENT:
                v = [s[key] for s in scores]
                missing = any(value is None for value in v)
                row[key] = None if missing else mean(v)
                row[key + "_sd"] = None if missing else stdev(v)
            # Keep the original column names available to older readers.
            for key in ("Acc2", "F1"):
                for suffix in ("", "_sd"):
                    row[key + suffix] = row[key + "_non0" + suffix]
            rows.append(row)
            print(name, " ".join(
                f"{LABELS.get(key, key)} {row[key]:.2f}%" if row[key] is not None
                else f"{LABELS.get(key, key)} —" for key in (*POLARITY, "Acc7")
            ), f"MAE {row['MAE']:.4f}")
    _write_csv(destination, "validation_by_epoch.csv", list(validation_rows(root)))
    _write_csv(destination, "test_by_seed.csv", trials)
    _write_csv(destination, "summary.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    if args.summary:
        return summarize(root)
    if not 0 <= args.worker < args.workers:
        parser.error("worker must be in [0, workers)")
    jobs = [(a, s) for a, s in plan() if a in args.arms and s in args.seeds]
    jobs = jobs[args.worker::args.workers]
    if not args.data_dir:
        parser.error("provide --data-dir")
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(exist_ok=True)
    for arm, seed in jobs:
        if read_completed(root, arm, seed):
            continue
        out = root / arm / f"seed{seed}"
        cmd = [sys.executable, "-B", "-u", "-m", "cop_mamba", "train",
               "--control", arm, "--seed", str(seed), "--data-dir",
               str(args.data_dir.resolve()), "--output", str(out)]
        print(time.strftime("%F %T"), *cmd, flush=True)
        if args.dry_run:
            continue
        if out.exists():
            raise FileExistsError(f"Protecting unfinished run {out}")
        wait_for_capacity()
        if shutil.disk_usage(root).free < 4 * (1 << 30):
            raise RuntimeError("Insufficient space for an atomic checkpoint update")
        with (root / "logs" / f"{arm}_{seed}.log").open("x") as log:
            job = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            print("pid", job.pid, "log", log.name, flush=True)
            status = job.wait()
        if status or not read_completed(root, arm, seed):
            raise RuntimeError(f"{arm} seed {seed} failed with exit {status}. See {log.name}")
    if not args.dry_run:
        summarize(root)


if __name__ == "__main__":
    main()
