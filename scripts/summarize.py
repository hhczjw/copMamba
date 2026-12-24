"""Summarize complete three-seed results from a per-seed JSON file or independent evaluations."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cop_mamba.reporting import LABELS, SENTIMENT as REPORT_METRICS, metric_value

SEEDS = (42, 1111, 2024)
SENTIMENT = ("Acc2", "Acc7", "MAE")
BINARY = ("avg", "accuracy", "precision", "recall", "f1")


def metric_cell(results, rule, key):
    if key is None:
        return "—"
    percent = key not in ("MAE", "Corr")
    values = [metric_value(results[str(seed)][rule]["test"], key) for seed in SEEDS]
    if any(x is None for x in values):
        return "—"
    samples = [x * (100 if percent else 1) for x in values]
    digits = 2 if percent else 4
    return f"{mean(samples):.{digits}f} ± {stdev(samples):.{digits}f}"


def summarize(results, all_rules=False):
    binary = "avg" in results["42"]
    rules = BINARY if binary else SENTIMENT
    # Some archives contain a single checkpoint selection per seed.
    rules = tuple(rule for rule in rules if all(rule in results[str(s)] for s in SEEDS))
    if not rules:
        raise ValueError("No checkpoint selection is available for all three seeds")
    metrics = BINARY if binary else REPORT_METRICS
    headers = [key if key in ("MAE", "Corr") else LABELS.get(key, key) + " (%)" for key in metrics]
    print("|Selection|" + "|".join(headers) + "|")
    print("|---|" + "---:|" * len(metrics))
    for rule in (rules if all_rules else rules[:1]):
        cells = [metric_cell(results, rule, key) for key in metrics]
        print("|" + "|".join([rule] + cells) + "|")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        type=Path,
        help="Run folder or per-seed JSON.",
    )
    parser.add_argument(
        "--all-rules",
        action="store_true",
        help="Include auxiliary validation rules for one dataset",
    )
    parser.add_argument("--dataset", choices=["mosi", "mosei", "lmvd"])
    parser.add_argument(
        "--sensitivity", action="store_true", help="LMVD cross-split duplicate sensitivity"
    )
    args = parser.parse_args()
    path = args.path
    if path.is_file():
        data = json.loads(path.read_text())
        binary = "avg" in data["42"]
        if args.sensitivity and binary:
            for records in data.values():
                for row in records.values():
                    row["test"] = row["test_sensitivity"]
    else:
        configs = [json.loads((path / f"seed{s}" / "config.json").read_text()) for s in SEEDS]
        if any(c.pop("seed") != s for c, s in zip(configs, SEEDS, strict=True)) or not all(
            c == configs[0] for c in configs
        ):
            parser.error(
                "The three runs must have matching configurations and distinct expected seeds"
            )
        dataset = configs[0].get("dataset", "mosi")
        if args.dataset and dataset != args.dataset:
            parser.error("The requested dataset differs from the training runs")
        binary = dataset == "lmvd"
        rules = BINARY if binary else SENTIMENT
        if args.sensitivity and not binary:
            parser.error("Sensitivity evaluation is only available for LMVD")
        report = "test_sensitivity.json" if args.sensitivity else "test.json"
        data = {}
        for s in SEEDS:
            run = path / f"seed{s}"
            data[str(s)] = {}
            for key in rules:
                test = run / f"test_{key}"
                if json.loads((test / "config.json").read_text()) != dict(seed=s, **configs[0]):
                    parser.error(f"Wrong evaluation configuration for {test}")
                data[str(s)][key] = dict(test=json.loads((test / report).read_text()))
    if args.dataset and (args.dataset == "lmvd") != binary:
        parser.error("Incompatible metrics for the selected dataset")
    if args.sensitivity and not binary:
        parser.error("Sensitivity evaluation is only available for LMVD")
    summarize(data, args.all_rules)
