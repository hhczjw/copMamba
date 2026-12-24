"""Sample 50 frames per MOSI or MOSEI clip with OpenFace 3 or split precomputed 18-D features."""

import argparse
import pickle
from pathlib import Path
import numpy as np


def extract(video_dir, weights, device):
    import cv2
    import torch
    from tqdm import tqdm

    if __package__:
        from .face_features import load_face_models
    else:
        from face_features import load_face_models
    _, multitask_predictor, _detect_face_in_memory, _crop_face_from_dets = load_face_models(
        weights, device
    )
    results = {}
    paths = sorted(f for f in video_dir.rglob("*") if f.suffix.lower() in {".mp4", ".avi", ".mkv"})
    with torch.no_grad():
        for path in tqdm(paths):
            key = path.stem if path.parent == video_dir else f"{path.parent.name}_{path.stem}"
            if key in results:
                raise ValueError(f"Duplicate clip {key}")
            cap = cv2.VideoCapture(str(path))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            try:
                if not cap.isOpened() or count <= 0:
                    raise ValueError(f"Unreadable video {path}")
                rows = []
                for i in np.linspace(0, count - 1, 50, dtype=int):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ok, bgr = cap.read()
                    if not ok:
                        rows.append(np.zeros(18, dtype=np.float32))
                        continue
                    face = _crop_face_from_dets(*_detect_face_in_memory(bgr))
                    if face is None:
                        rows.append(rows[-1] if rows else np.zeros(18, dtype=np.float32))
                    else:
                        emotions, gaze, au = multitask_predictor.predict(face)
                        rows.append(
                            np.concatenate(
                                [v.cpu().numpy().flatten() for v in (au, gaze, emotions)]
                            )
                        )
                results[key] = np.asarray(rows, dtype=np.float32)
            finally:
                cap.release()
    return results


def split_features(raw, features):
    output = {}
    for split in ("train", "valid", "test"):
        ids = [str(k).replace("$_$", "_") for k in raw[split]["id"]]
        matrix = np.stack([features[k] for k in ids]).astype(np.float32)
        if matrix.shape != (len(ids), 50, 18) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid vision matrix in {split}")
        output[split] = dict(vision=matrix, vision_ids=ids)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mosi", "--splits", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--features", type=Path, help="Precomputed mapping of clip IDs to arrays")
    source.add_argument("--video-dir", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.features:
        with args.features.open("rb") as f:
            features = pickle.load(f)
    else:
        if not args.weights:
            p.error("--video-dir requires --weights")
        features = extract(args.video_dir, args.weights, args.device)
    with args.mosi.open("rb") as f:
        result = split_features(pickle.load(f), features)
    with args.output.open("xb") as f:
        pickle.dump(result, f, protocol=4)
