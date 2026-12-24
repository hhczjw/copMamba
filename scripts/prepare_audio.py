"""Generate the 50-window MOSI or MOSEI cache from 16 kHz WAVs and an optional six-second prefix cache."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

REVISION = "32331f3123e703528918aa688a9a38232d58c872"
RATE = 16000


def pool_50(frames):
    """Average over 50 equal intervals, sharing fractional edge frames by duration."""
    length, dim = frames.shape
    if length < 1:
        raise ValueError("Audio has no valid encoder frames")
    edges = np.linspace(0, length, 51)
    index = edges.astype(int)
    integral = np.zeros((length + 1, dim), dtype=np.float64)
    np.cumsum(frames, axis=0, dtype=np.float64, out=integral[1:])
    at_edges = integral[index] + (edges - index)[:, None] * frames[np.minimum(index, length - 1)]
    return (np.diff(at_edges, axis=0) * (50 / length)).astype(np.float32)


def frame_count(samples, config):
    for kernel, stride in zip(config.conv_kernel, config.conv_stride, strict=True):
        samples = (samples - kernel) // stride + 1
    return samples


@torch.inference_mode()
def prepare(args):
    import soundfile as sf
    from transformers import Data2VecAudioModel, Wav2Vec2FeatureExtractor

    with args.mosi.open("rb") as f:
        raw = pickle.load(f)
    splits = {
        k: [str(i).replace("$_$", "_") for i in raw[k]["id"]] for k in ("train", "valid", "test")
    }
    del raw
    prefix = {}
    if args.prefix_cache:
        with args.prefix_cache.open("rb") as f:
            prefix = pickle.load(f)
    model = Data2VecAudioModel.from_pretrained(
        "facebook/data2vec-audio-base-960h", revision=REVISION
    ).eval()
    processor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=RATE,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    )

    def encode(signal, **options):
        batch = processor(
            signal, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True, **options
        )
        return model(**batch).last_hidden_state[0].cpu().numpy()

    limit = frame_count(6 * RATE, model.config)
    output = {}
    for split, ids in splits.items():
        cached = prefix.get(split, {})
        mapping = {str(k).replace("$_$", "_"): i for i, k in enumerate(cached.get("audio_ids", []))}
        if args.prefix_cache and (
            set(mapping) != set(ids) or cached["audio"].shape != (len(ids), limit, 768)
        ):
            raise ValueError(f"Prefix cache mismatch in {split}")
        pooled = np.empty((len(ids), 50, 768), np.float32)
        for i, key in enumerate(ids):
            video, segment = key.rsplit("_", 1)
            signal, rate = sf.read(
                args.wav / video / f"{segment}.wav", dtype="float32", always_2d=True
            )
            if rate != RATE:
                raise ValueError(f"Expected 16 kHz WAV for {key}")
            signal = signal.mean(axis=1)
            n = frame_count(len(signal), model.config)
            if args.prefix_dir and (args.prefix_dir / f"{key}.npy").is_file():
                frames = np.load(args.prefix_dir / f"{key}.npy", allow_pickle=False)
            elif args.prefix_cache:
                frames = cached["audio"][mapping[key]]
            else:
                frames = encode(signal, max_length=6 * RATE, padding="max_length", truncation=True)
            if frames.shape != (limit, 768):
                raise ValueError(f"Invalid audio prefix for {key}")
            if n > limit:
                frames = np.concatenate([frames, encode(signal)[limit:]], axis=0)
            if n <= 0 or len(frames) < n:
                raise ValueError(f"Invalid temporal coverage for {key}")
            pooled[i] = pool_50(frames[:n])
        if not np.isfinite(pooled).all():
            raise FloatingPointError(split)
        output[split] = dict(audio=pooled, audio_ids=ids)
        print(split, pooled.shape, flush=True)
    with args.output.open("xb") as f:
        pickle.dump(output, f, protocol=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mosi", "--splits", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--prefix-cache", type=Path)
    src.add_argument(
        "--prefix-dir", type=Path, help="Optional 299-frame NPY caches by normalized ID"
    )
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args())
