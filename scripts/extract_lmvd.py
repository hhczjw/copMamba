"""Extract LMVD one-second audio and face features from an explicit, ordered video mapping."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import select
import subprocess

import numpy as np
import torch


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_npz(path, **data):
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **data)
    os.replace(temp, path)


def probe(path):
    p = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=index,codec_type,codec_name,start_time,duration,width,height,sample_rate:format=start_time,duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if p.returncode:
        raise RuntimeError("ffprobe: " + p.stderr[-1500:])
    return json.loads(p.stdout)


class AudioExtractor:
    def __init__(self, device, model_dir):
        from transformers import Data2VecAudioModel, Wav2Vec2FeatureExtractor

        self.device = device
        self.model = (
            Data2VecAudioModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
        )
        self.preprocess = Wav2Vec2FeatureExtractor(
            feature_size=1,
            sampling_rate=16000,
            padding_value=0.0,
            do_normalize=True,
            return_attention_mask=True,
        )
        stride, rf = 1, 1
        for kernel, step in zip(self.model.config.conv_kernel, self.model.config.conv_stride):
            rf += (kernel - 1) * stride
            stride *= step
        self.receptive_field, self.stride = rf, stride

    def extract(self, video, out, key, heartbeat):
        import soundfile as sf

        wav = out / ".tmp" / f"{key}.{os.getpid()}.wav"
        err = out / "logs" / f"{key}.audio_decode.log"
        command = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-copyts",
            "-start_at_zero",
            "-i",
            str(video),
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            "aresample=16000:async=1:first_pts=0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_f32le",
            "-y",
            str(wav),
        ]
        vectors = []
        sizes = []
        try:
            heartbeat(stage="decode_audio", processed_seconds=0)
            with err.open("w") as e:
                result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=e, timeout=7200)
            if result.returncode:
                raise RuntimeError("Audio decode failed: " + err.read_text()[-1500:])
            with sf.SoundFile(wav) as f:
                if f.samplerate != 16000 or f.channels != 1:
                    raise ValueError("Unexpected decoded audio format")
                total_samples = len(f)
                offset = 0
                if total_samples == 0:
                    raise ValueError("Empty decoded waveform")
                while offset < total_samples:
                    # All consecutive six-second chunks, including the final short chunk.
                    x = f.read(6 * 16000, dtype="float32")
                    n = len(x)
                    if not np.isfinite(x).all():
                        raise ValueError("Nonfinite waveform")
                    if n < self.receptive_field:
                        padded = np.pad(x, (0, self.receptive_field - n))
                        inputs = self.preprocess(
                            padded,
                            sampling_rate=16000,
                            return_tensors="pt",
                            return_attention_mask=True,
                        )
                    else:
                        inputs = self.preprocess(
                            x, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
                        )
                    with torch.inference_mode():
                        hidden = (
                            self.model(
                                input_values=inputs.input_values.to(self.device),
                                attention_mask=inputs.attention_mask.to(self.device),
                            )
                            .last_hidden_state[0]
                            .float()
                        )
                    if not torch.isfinite(hidden).all():
                        raise ValueError("Nonfinite Data2Vec output")
                    centers = (
                        torch.arange(len(hidden), device=self.device) * self.stride
                        + self.receptive_field / 2
                    ) / 16000
                    for second in range(math.ceil(n / 16000)):
                        end = min(second + 1, n / 16000)
                        mask = (centers >= second) & (centers < end)
                        if bool(mask.any()):
                            value = hidden[mask].mean(0)
                        else:
                            value = hidden[(centers - (second + end) / 2).abs().argmin()]
                        vectors.append(value.cpu().numpy())
                        sizes.append(min(16000, n - second * 16000))
                    offset += n
                    heartbeat(
                        stage="data2vec",
                        processed_seconds=offset / 16000,
                        total_seconds=total_samples / 16000,
                    )
            values = np.stack(vectors).astype(np.float32)
            starts = np.arange(len(values), dtype=np.float64)
            save_npz(
                out / "audio" / f"{key}.npz",
                features=values,
                start_seconds=starts,
                end_seconds=starts + np.asarray(sizes) / 16000,
                valid=np.ones(len(values), bool),
                sample_counts=np.asarray(sizes, np.int32),
                source_key=np.asarray(key),
            )
            return dict(
                shape=list(values.shape),
                duration_seconds=total_samples / 16000,
                decoder_command=command[:-1] + ["<temporary_waveform>"],
                receptive_field=self.receptive_field,
                stride_samples=self.stride,
                sub_receptive_field_tail_padded=bool(
                    total_samples % (6 * 16000)
                    and total_samples % (6 * 16000) < self.receptive_field
                ),
            )
        finally:
            if wav.exists():
                wav.unlink()  # only this worker's disposable decoded waveform


class VisualExtractor:
    def __init__(self, device, weights):
        if __package__:
            from .face_features import load_face_models
        else:
            from face_features import load_face_models
        self.detector, self.predictor, self.detect, self.crop = load_face_models(weights, device)

    def extract(self, video, out, key, heartbeat):
        size = 640
        frame_bytes = size * size * 3
        vf = (
            "fps=fps=1:start_time=0:round=near:eof_action=pass,"
            "scale=640:640:force_original_aspect_ratio=decrease,pad=640:640:(ow-iw)/2:(oh-ih)/2"
        )
        command = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-copyts",
            "-start_at_zero",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            vf,
            "-filter_threads",
            "1",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        err = out / "logs" / f"{key}.visual_decode.log"
        feats = []
        valid = []
        confidences = []
        face_counts = []
        heartbeat(stage="openface", processed_seconds=0)
        with err.open("w") as e:
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=e, bufsize=0)
            try:
                while True:
                    chunks = []
                    count = 0
                    while count < frame_bytes:
                        ready, _, _ = select.select([proc.stdout], [], [], 180)
                        if not ready:
                            raise TimeoutError("Video decoder produced no frame data for 180s")
                        data = os.read(proc.stdout.fileno(), frame_bytes - count)
                        if not data:
                            break
                        chunks.append(data)
                        count += len(data)
                    if count == 0:
                        break
                    if count != frame_bytes:
                        raise RuntimeError("Truncated raw video frame")
                    frame = np.frombuffer(b"".join(chunks), np.uint8).reshape(size, size, 3)
                    with torch.inference_mode():
                        dets, raw = self.detect(frame)
                        face = self.crop(dets, raw)
                        confidence = float(dets[0, 4]) if len(dets) else 0.0
                        nfaces = (
                            int((dets[:, 4] >= self.detector.vis_threshold).sum())
                            if len(dets)
                            else 0
                        )
                        good = face is not None and face.size > 0
                        if good:
                            emotion, gaze, au = self.predictor.predict(face)
                            vec = np.concatenate(
                                [
                                    au.cpu().numpy().ravel(),
                                    gaze.cpu().numpy().ravel(),
                                    emotion.cpu().numpy().ravel(),
                                ]
                            ).astype(np.float32)
                            if vec.shape != (18,) or not np.isfinite(vec).all():
                                raise ValueError("Invalid OpenFace output")
                        else:
                            vec = np.zeros(18, np.float32)
                    feats.append(vec)
                    valid.append(good)
                    confidences.append(confidence)
                    face_counts.append(nfaces)
                    heartbeat(stage="openface", processed_seconds=len(feats))
                rc = proc.wait(timeout=60)
                if rc:
                    raise RuntimeError("Video decode failed: " + err.read_text()[-1500:])
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                proc.stdout.close()
        if not feats:
            raise ValueError("No decoded video frames")
        values = np.stack(feats)
        starts = np.arange(len(feats), dtype=np.float64)
        save_npz(
            out / "visual" / f"{key}.npz",
            features=values,
            start_seconds=starts,
            target_seconds=starts,
            valid=np.asarray(valid, bool),
            detection_confidence=np.asarray(confidences, np.float32),
            face_count=np.asarray(face_counts, np.int32),
            source_key=np.asarray(key),
        )
        return dict(
            shape=list(values.shape),
            valid_frames=int(sum(valid)),
            valid_fraction=float(np.mean(valid)),
            multi_face_frames=int(np.sum(np.asarray(face_counts) > 1)),
            sampling="one frame near start of each 1-second bin; ffmpeg fps resampling; final partial bin retained",
            decoder_command=command,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mapping", type=Path, required=True, help="CSV with index, video and optional sidecar_wav"
    )
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio-model", type=Path, required=True)
    parser.add_argument("--face-weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    out = args.output.resolve()
    for folder in ("audio", "visual", "logs", "metadata", ".tmp"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    with args.mapping.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["index"] for r in rows}) != len(rows):
        raise ValueError("Supply unique mapped LMVD IDs")
    manifest = []
    for row in rows:
        sid = row["index"]
        if not sid or not sid.isdigit():
            raise ValueError("Expected a numeric LMVD ID")
        manifest.append(dict(dataset_id=sid, key="id_" + sid))
    # This index stores only local IDs in the supplied order. Paths remain in the private mapping.
    index = out / "manifest.json"
    if index.exists() and json.loads(index.read_text())["records"] != manifest:
        raise ValueError("Choose a new output folder for a changed mapping")
    atomic_json(index, dict(records=manifest))
    torch.set_num_threads(2)
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_device(torch.device(args.device))
    for modality in ("audio", "visual"):
        weights = args.audio_model if modality == "audio" else args.face_weights
        extractor = (AudioExtractor if modality == "audio" else VisualExtractor)(
            args.device, weights
        )
        for i, (r, item) in enumerate(zip(rows, manifest, strict=True)):
            key = item["key"]
            path = args.media / r["video"]
            if modality == "audio" and not any(
                s["codec_type"] == "audio" for s in probe(path)["streams"]
            ):
                if not r.get("sidecar_wav"):
                    raise ValueError("Missing audio and sidecar for " + key)
                path = args.media / r["sidecar_wav"]
            artifact = out / modality / f"{key}.npz"
            meta = out / "metadata" / f"{key}.{modality}.json"
            source = dict(
                file=str(path.resolve()),
                size=path.stat().st_size,
                modified=path.stat().st_mtime_ns,
                weights=str(weights.resolve()),
            )
            if meta.is_file() and artifact.is_file():
                prev = json.loads(meta.read_text())
                if source != prev.get("source") or sha(artifact) != prev.get("artifact_sha256"):
                    raise ValueError("Changed input, model path or cache for " + key)
                continue
            info = extractor.extract(path, out, key, lambda **kw: None)
            atomic_json(
                meta, dict(state="complete", source=source, artifact_sha256=sha(artifact), **info)
            )
            print(modality, i + 1, len(rows), info["shape"], flush=True)
        del extractor


if __name__ == "__main__":
    main()
