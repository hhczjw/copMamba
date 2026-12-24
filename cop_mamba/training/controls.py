"""Paired MOSI controls. No baseline training and no changes to the full-model config."""

import json

from ..presets import load_config

REFERENCE_SHA256 = {
    "split_vision_openface3.pkl": "7ed945f1a80acdece6fa71607289ab47b86657c8f591506622bee59e2683f8ba",
    "unaligned_50.pkl": "78e0f8b5ef8ff71558e7307848fc1fa929ecb078203f565ab22b9daab2e02524",
    "mosi_audio_fullspan50.pkl": "3f894594af64866c664c7f9887fe6a8b93ce0bd8cb3831b72211bcf156b64756"
}

ARMS = ("E4", "E5", "E6", "E7", "E8")
SEEDS = (42, 1111, 2024)


def configure_device():
    """Optional allocator ceiling for a shared GPU. CUDA libraries use extra memory."""
    import os
    import torch

    if "COP_MEMORY_MIB" not in os.environ:
        return
    limit = int(os.environ["COP_MEMORY_MIB"]) * (1 << 20)
    device = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(limit / device.total_memory, 0)
    print(f"{device.name}, allocator limit {limit >> 20} MiB", flush=True)


def progress(epoch, update, loss):
    import torch
    if update in (1, 10) or update % 100 == 0:
        peak = torch.cuda.max_memory_allocated() / (1 << 20)
        print(f"epoch={epoch} update={update} loss={loss:.6f} peak_MiB={peak:.0f}", flush=True)


def control_config(arm, seed):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError((arm, seed))
    cfg = load_config("mosi")
    cfg["control"] = arm
    if arm == "E4":
        cfg["training"]["context_mode"] = "self"
    elif arm == "E5":
        cfg["training"].update(context_mode="within_video", context_seed=seed)
    elif arm == "E6":
        cfg["model"]["independent_kv"] = True
    elif arm == "E7":
        cfg["model"]["gain_mode"] = "scalar"
    elif arm == "E8":
        cfg["model"]["gain_mode"] = "identity"
    return cfg


def verify_features(data_dir):
    from ..data.mosi import find_cache
    from .checkpoints import sha256

    for name, digest in REFERENCE_SHA256.items():
        if sha256(find_cache(data_dir, name)) != digest:
            raise ValueError(f"Feature cache differs from the MOSI reference: {name}")


def save_mapping(loader, split, output):
    from .checkpoints import write_json

    ds = loader.dataset
    if len(ds) != {"train": 1284, "valid": 229, "test": 686}[split]:
        raise ValueError(f"Unexpected {split} size")
    if ds.has_text_context or ds.context_audio is not None or ds.context_video is not None:
        raise ValueError("This control protocol requires the original uncached context pairs")
    write_json(output / f"context_{split}.json", dict(
        mode=ds.context_mode, seed=ds.context_seed, ids=ds.ids, indices=ds.context_indices.tolist()
    ))


def final_evaluation(model, args, config, loader, objective, selected):
    """Evaluate the same validation-Acc2 checkpoint for every metric, exactly once."""
    import torch
    from .checkpoints import load_weights, write_json
    from .engine import evaluate
    from .posthoc import fit_and_score

    out = args.output
    best = selected["Acc2"]
    load_weights(model, out / best["file"], expected=(args.seed, config))
    valid_rows = json.loads((out / "valid_predictions_Acc2.json").read_text())
    test = loader("test")
    save_mapping(test, "test", out)
    scores, rows = evaluate(model, test, objective, "cuda")
    write_json(out / "test_predictions_Acc2.json", rows)
    report = dict(arm=config["control"], seed=args.seed, epoch=best["epoch"],
                  parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  checkpoint=best["sha256"], validation=best["valid"], test=scores)
    if config["control"] == "E7":
        report["gain"] = torch.exp2(model.multiplier.logit.detach().tanh()).item()
    if config["control"] == "E8":
        adjustment, adjusted = fit_and_score(valid_rows, rows)
        report["posthoc"] = adjustment
        write_json(out / "adjusted_predictions_Acc2.json", adjusted)
    write_json(out / "result.json", report)
    print(json.dumps(report, allow_nan=False), flush=True)
