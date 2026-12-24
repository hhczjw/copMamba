"""Train COP-Mamba, evaluate a selected checkpoint or inspect it on CPU."""

import argparse
import json
import os
from pathlib import Path

from .presets import PRESETS, load_config
from .reporting import polarity_line
from .training.controls import ARMS, SEEDS, control_config


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate", "check"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dataset",
        choices=("mosi", "mosei", "lmvd"),
        type=str.lower,
        help="Inferred from --config when provided. Defaults to mosi.",
    )
    parser.add_argument(
        "--config", help="Path to JSON or one of " + ", ".join(PRESETS)
    )
    parser.add_argument("--control", choices=ARMS, help="MOSI ablation with fixed training settings")
    parser.add_argument(
        "--resume", action="store_true", help="Resume MOSEI or LMVD training in --output"
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, help="New run directory")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.mode == "train" and args.checkpoint:
        parser.error("Use --resume to resume an existing run, or evaluate to score weights")
    if args.mode == "evaluate" and not args.checkpoint:
        parser.error("evaluate requires --checkpoint")
    if args.mode != "check" and not args.output:
        parser.error("specify a new --output directory")
    if args.control:
        if args.config or args.dataset not in (None, "mosi") or args.seed not in SEEDS:
            parser.error("Use --control on MOSI with the built-in settings and seed 42, 1111 or 2024")
        config = control_config(args.control, args.seed)
    else:
        try:
            config = load_config(args.config or args.dataset or "mosi")
        except (OSError, json.JSONDecodeError) as error:
            parser.error(f"Cannot read configuration: {error}")
    dataset = config.get("dataset", "mosi")
    if dataset not in ("mosi", "mosei", "lmvd") or (args.dataset and args.dataset != dataset):
        parser.error("Dataset and configuration disagree")
    args.dataset = dataset
    if args.data_dir is None:
        args.data_dir = Path("data") if dataset == "mosi" else Path("data") / dataset
    if args.resume and (args.mode != "train" or dataset == "mosi"):
        parser.error("--resume requires MOSEI or LMVD training")
    if args.output and args.mode != "check":
        if args.resume:
            if json.loads((args.output / "config.json").read_text()) != dict(
                seed=args.seed, **config
            ):
                parser.error("Resume requires the same seed and configuration")
        elif args.output.exists():
            parser.error("Please choose a new output directory or resume")
    return args, config


def main():
    args, config = arguments()
    if args.mode == "check":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.dataset != "lmvd":
        os.environ.setdefault("CUDNN_CONV_WSCAP_DBG", "64")
        os.environ.setdefault("TORCH_CUDNN_V8_API_DISABLED", "1")
        if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
            os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import torch
    from .seed import set_seed
    from .training.checkpoints import load_weights, save_selected, write_json
    from .training.engine import train_epoch, evaluate, configure_optimizer
    from .training.objective import OrdinalIntensityLoss
    from .training.visual_scan import install

    cfg = config["training"]
    if args.mode != "check" and not torch.cuda.is_available():
        raise RuntimeError("Training and evaluation require CUDA and the scan extension.")
    if args.control and args.mode != "check":
        from .training.controls import configure_device, verify_features
        verify_features(args.data_dir)
        configure_device()
    if args.dataset == "lmvd":
        # The AV experiments used the default cuDNN settings.
        import random
        import numpy as np
        from .models.lmvd import LMVDClassifier

        torch.set_num_threads(2)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        model = LMVDClassifier(**config["model"])
    else:
        from .models.network import COPMamba

        if args.dataset == "mosei":
            from .data.mosei import make_loader
        else:
            from .data.mosi import make_loader
        set_seed(args.seed)
        model = COPMamba(**config["model"])
    if args.checkpoint:
        load_weights(
            model,
            args.checkpoint,
            expected=(args.seed, config) if args.mode == "evaluate" else None,
        )
    if args.mode == "check":
        print("Parameters", sum(p.numel() for p in model.parameters()))
        if args.checkpoint:
            print("Strict checkpoint load passed", args.checkpoint.name)
        return
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "config.json", dict(seed=args.seed, **config))
    model.cuda()
    if args.dataset == "lmvd":
        from .training.lmvd import run

        return run(args, config, model, torch.device("cuda"))
    objective = OrdinalIntensityLoss(**config["loss"])

    def loader(split):
        return make_loader(args.data_dir, split, cfg, args.seed)

    if args.mode == "evaluate":
        if args.dataset == "mosei":
            from .training.mosei_safety import guards

            def record(event):
                with (args.output / "precision_recoveries.jsonl").open("a") as f:
                    f.write(json.dumps(event, allow_nan=False) + "\n")

            with guards(model, record):
                metrics, rows = evaluate(model, loader("test"), objective, "cuda")
        else:
            metrics, rows = evaluate(model, loader("test"), objective, "cuda")
        write_json(args.output / "test.json", metrics)
        write_json(args.output / "predictions.json", rows)
        print(json.dumps(metrics))
        return

    if args.dataset == "mosei":
        from .training.mosei import fit

        return fit(args, config, model, objective, loader, "cuda")

    train, valid = loader("train"), loader("valid")
    if args.control:
        from .training.controls import final_evaluation, progress, save_mapping
        from functools import partial
        save_mapping(train, "train", args.output)
        save_mapping(valid, "valid", args.output)
        print("MOSI", args.control, args.seed, "trainable parameters",
              sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    install(model, args.output)
    optimizer, scheduler = configure_optimizer(model, cfg, len(train))
    selected = {}
    lowest_mae = float("inf")
    best_epoch = 0
    with (args.output / "history.jsonl").open("x") as log:
        for epoch in range(1, cfg["epochs"] + 1):
            row = train_epoch(
                model, train, objective, optimizer, scheduler, cfg["grad_clip"], "cuda",
                on_update=partial(progress, epoch) if args.control else None,
            )
            scores, valid_rows = evaluate(model, valid, objective, "cuda")
            row.update(epoch=epoch, valid=scores)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                f"Epoch {epoch}  {polarity_line(scores)}  "
                f"Acc7 {scores['Acc7']:.4f}  MAE {scores['MAE']:.4f}",
                flush=True,
            )
            if args.control:
                save_selected(model, args.output, selected, scores, epoch, args.seed, config,
                              rules=("Acc2",))
                if selected["Acc2"]["epoch"] == epoch:
                    write_json(args.output / "valid_predictions_Acc2.json", valid_rows)
            else:
                save_selected(model, args.output, selected, scores, epoch, args.seed, config)
            if scores["MAE"] < lowest_mae:
                lowest_mae, best_epoch = scores["MAE"], epoch
            if epoch - best_epoch >= cfg["early_stop"]:
                break
    if args.control:
        del train, valid, scheduler, optimizer
        final_evaluation(model, args, config, loader, objective, selected)


if __name__ == "__main__":
    main()
