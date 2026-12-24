"""Built-in model and training configurations. Each call returns an independent copy."""

from copy import deepcopy
import json
from pathlib import Path

PRESETS = {
    "mosi": {
        "model": {
            "roberta_revision": "722cf37b1afa9454edce342e7895e588b6ff1d59",
            "bert_tokenizer_revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
            "seq_len": 50,
            "d_model": 128,
            "dropout": 0.6,
            "ism_depth": 1,
            "ism_d_state": 32,
            "num_layers": 2,
            "d_state": 64,
            "expand": 2,
            "headdim": 32,
            "ngroups": 1,
            "rope_fraction": 0.5,
            "chunk_size": 64
        },
        "loss": {
            "temperature": 0.5,
            "ordinal_weight": 0.25,
            "rank_weight": 0.05,
            "min_gap": 0.5,
            "magnitude_weight": 1.0,
            "boundary_weight": 0.1
        },
        "training": {
            "batch_size": 4,
            "epochs": 120,
            "early_stop": 30,
            "learning_rate": 0.0004,
            "bert_learning_rate": 1e-05,
            "weight_decay": 0.0001,
            "grad_clip": 0.1,
            "warmup_ratio": 0.15,
            "num_workers": 4
        }
    },
    "mosei": {
        "dataset": "mosei",
        "model": {
            "roberta_revision": "722cf37b1afa9454edce342e7895e588b6ff1d59",
            "bert_tokenizer_revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
            "seq_len": 50,
            "d_model": 128,
            "dropout": 0.4,
            "ism_depth": 1,
            "ism_d_state": 32,
            "num_layers": 1,
            "d_state": 64,
            "expand": 2,
            "headdim": 32,
            "ngroups": 1,
            "rope_fraction": 0.5,
            "chunk_size": 64
        },
        "loss": {
            "temperature": 0.5,
            "ordinal_weight": 0.25,
            "rank_weight": 0.05,
            "min_gap": 0.5,
            "magnitude_weight": 1.0,
            "boundary_weight": 0.1
        },
        "training": {
            "batch_size": 4,
            "epochs": 120,
            "early_stop": 30,
            "learning_rate": 0.0001,
            "bert_learning_rate": 1e-05,
            "weight_decay": 0.0001,
            "grad_clip": 0.1,
            "warmup_ratio": 0.15,
            "num_workers": 4,
            "rolling_interval": 500
        }
    },
    "mosei_1x2_mae": {
        "dataset": "mosei",
        "model": {
            "roberta_revision": "722cf37b1afa9454edce342e7895e588b6ff1d59",
            "bert_tokenizer_revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
            "seq_len": 50,
            "d_model": 128,
            "dropout": 0.6,
            "ism_depth": 1,
            "ism_d_state": 32,
            "num_layers": 2,
            "d_state": 64,
            "expand": 2,
            "headdim": 32,
            "ngroups": 1,
            "rope_fraction": 0.5,
            "chunk_size": 64
        },
        "loss": {
            "temperature": 0.5,
            "ordinal_weight": 0.25,
            "rank_weight": 0.05,
            "min_gap": 0.5,
            "magnitude_weight": 1.0,
            "boundary_weight": 0.1
        },
        "training": {
            "batch_size": 4,
            "epochs": 120,
            "early_stop": 30,
            "learning_rate": 0.0001,
            "bert_learning_rate": 1e-05,
            "weight_decay": 0.0001,
            "grad_clip": 0.1,
            "warmup_ratio": 0.15,
            "num_workers": 4,
            "rolling_interval": 500
        }
    },
    "lmvd": {
        "dataset": "lmvd",
        "model": {
            "audio_dim": 768,
            "visual_dim": 18,
            "d_model": 64,
            "d_state": 32,
            "tokens": 128,
            "ism_depth": 2,
            "num_layers": 1,
            "dropout": 0.2,
            "bidirectional": True,
            "modalities": "av"
        },
        "training": {
            "batch_size": 8,
            "epochs": 120,
            "weight_decay": 0.0001,
            "label_smoothing": 0.05,
            "positive_weight": 1.0,
            "grad_clip": 1.0,
            "learning_rate": 4e-05
        }
    }
}


def load_config(name_or_path):
    """Accept a built-in name or a path to a custom JSON configuration."""
    name = str(name_or_path)
    if name in PRESETS:
        return deepcopy(PRESETS[name])
    return json.loads(Path(name).read_text(encoding="utf-8"))
