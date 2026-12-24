"""Native two-stream adaptation; reuse the source project's Mamba-3 kernels."""

import torch
from torch import nn
from torch.nn import functional as F
from .pairwise import PairwiseCrossMamba3Cell
from .ism import ISMEncoder
from .magnitude import MagnitudeHead


class AVCoupledBlock(nn.Module):
    def __init__(self, d_model=64, d_state=32, bidirectional=True, dropout=0.2):
        super().__init__()
        self.bidirectional = bidirectional
        kw = dict(d_model=d_model, d_state=d_state, expand=2, headdim=32, chunk_size=64)
        self.forward_cells = nn.ModuleList([PairwiseCrossMamba3Cell(**kw) for _ in range(2)])
        self.backward_cells = (
            nn.ModuleList([PairwiseCrossMamba3Cell(**kw) for _ in range(2)])
            if bidirectional
            else None
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(2)])
        self.gates = nn.ModuleList([nn.Linear(2 * d_model, d_model) for _ in range(2)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, a, v):
        streams = [a, v]
        out = []
        for i in range(2):
            target, source = streams[i], streams[1 - i]
            cross = self.forward_cells[i](target, source)
            if self.backward_cells is not None:
                backward = self.backward_cells[i](
                    target.flip(1).contiguous(), source.flip(1).contiguous()
                )
                cross = (cross + backward.flip(1)) * 0.5
            gate = torch.sigmoid(self.gates[i](torch.cat([target, cross], -1)))
            out.append(self.norms[i](target + self.dropout(gate * cross)))
        return out


class MarginReadout(nn.Module):
    """Calibrate the two-class logit margin with a positive bounded multiplier."""

    def __init__(self, head):
        super().__init__()
        self.norm, self.classifier = head[0], head[1:]
        with torch.random.fork_rng(devices=[]):
            self.multiplier = MagnitudeHead(self.norm.normalized_shape[0], reserved=0)

    def forward(self, features):
        hidden = self.norm(features)
        base = self.classifier(hidden).float()
        with torch.autocast(device_type=base.device.type, enabled=False):
            margin = base[:, 1] - base[:, 0]
            score = self.multiplier(margin, hidden.float())
            return torch.stack((-0.5 * score, 0.5 * score), -1)


class LMVDClassifier(nn.Module):
    def __init__(
        self,
        audio_dim,
        visual_dim=18,
        d_model=64,
        d_state=32,
        tokens=128,
        ism_depth=2,
        num_layers=1,
        dropout=0.2,
        bidirectional=True,
        modalities="av",
    ):
        super().__init__()
        if modalities not in ("av", "a", "v"):
            raise ValueError(modalities)
        self.tokens, self.modalities = tokens, modalities
        self.projections = nn.ModuleList(
            [nn.Linear(audio_dim, d_model), nn.Linear(visual_dim, d_model)]
        )
        self.encoders = nn.ModuleList(
            [
                (
                    ISMEncoder(
                        d_model=d_model,
                        seq_len=tokens,
                        depth=ism_depth,
                        d_state=d_state,
                        mixer_type="bimamba3",
                        bimamba3_headdim=32,
                        dropout=dropout,
                        use_bssm_gate=True,
                    )
                    if ism_depth
                    else nn.Identity()
                )
                for _ in range(2)
            ]
        )
        self.blocks = nn.ModuleList(
            [
                AVCoupledBlock(d_model, d_state, bidirectional, dropout)
                for _ in range(num_layers if modalities == "av" else 0)
            ]
        )
        width = (2 if modalities == "av" else 1) * d_model
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )
        self.head = MarginReadout(self.head)

    def forward(self, audio, visual, lengths):
        # Remove padding BEFORE either direction/GLCE. Fixed tokens preserve the
        # source ISM's fixed-length global extractor. Short tail windows are stretched.
        lengths = [int(n) for n in lengths]
        if len(lengths) != len(audio) or any(n < 1 or n > audio.shape[1] for n in lengths):
            raise ValueError("Invalid valid-prefix lengths")
        selected = [0, 1] if self.modalities == "av" else [0 if self.modalities == "a" else 1]
        xs = []
        for i in selected:
            x = [audio, visual][i]
            x = torch.stack(
                [
                    F.adaptive_avg_pool1d(x[j, :n].T.unsqueeze(0), self.tokens)[0].T
                    for j, n in enumerate(lengths)
                ]
            )
            xs.append(self.encoders[i](self.projections[i](x)))
        for block in self.blocks:
            xs = block(*xs)
        return self.head(torch.cat([x.mean(1) for x in xs], -1))
