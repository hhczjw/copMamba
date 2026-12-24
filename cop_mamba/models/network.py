"""COP-Mamba with three bidirectional encoders and shared clip/context fusion layers."""

import torch
from torch import nn

from .cross_modal import CoupledMamba3Fork
from .ism import ISMEncoder
from .text import TextPretrainedEncoder
from .magnitude import MagnitudeHead, ScalarGain


class COPMamba(nn.Module):
    def __init__(
        self,
        roberta_revision,
        bert_tokenizer_revision,
        seq_len,
        d_model,
        dropout,
        ism_depth,
        ism_d_state,
        num_layers,
        d_state,
        expand,
        headdim,
        ngroups,
        rope_fraction,
        chunk_size,
        independent_kv=False,
        gain_mode="adaptive",
    ):
        super().__init__()
        if gain_mode not in ("adaptive", "scalar", "identity"):
            raise ValueError(f"Unknown gain_mode {gain_mode}")
        self.text_encoder = TextPretrainedEncoder(roberta_revision, bert_tokenizer_revision)
        self.proj_text = nn.Linear(self.text_encoder.out_dim, d_model)
        self.proj_audio = nn.Linear(768, d_model)
        self.proj_video = nn.Linear(18, d_model)
        # Construction order matters for reproducing each seed.
        ism = dict(
            d_model=d_model,
            seq_len=seq_len,
            depth=ism_depth,
            d_state=ism_d_state,
            d_conv=4,
            expand=2,
            dropout=dropout,
            use_bssm_gate=True,
        )
        self.ism_text = ISMEncoder(**ism)
        self.ism_audio = ISMEncoder(**ism)
        self.ism_video = ISMEncoder(**ism)
        self.layers = nn.ModuleList(
            [
                CoupledMamba3Fork(
                    d_model=d_model,
                    d_state=d_state,
                    expand=expand,
                    headdim=headdim,
                    ngroups=ngroups,
                    rope_fraction=rope_fraction,
                    chunk_size=chunk_size,
                    use_gcmn_gate=True,
                    independent_kv=independent_kv,
                )
                for _ in range(num_layers)
            ]
        )
        width = 3 * d_model
        self.fusion_norm = nn.LayerNorm(width)
        self.head = nn.Sequential(
            nn.Linear(width, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1)
        )
        # Retain the original module layout. Only the fused score is supervised on MOSI.
        self.sub_fc_T = nn.Linear(d_model, 1)
        self.sub_fc_A = nn.Linear(d_model, 1)
        self.sub_fc_V = nn.Linear(d_model, 1)
        if gain_mode == "adaptive":
            with torch.random.fork_rng(devices=[]):
                self.multiplier = MagnitudeHead(width)
        elif gain_mode == "scalar":
            self.multiplier = ScalarGain()
        else:
            self.multiplier = None

    def _interact(self, t, a, v):
        for layer in self.layers:
            a, v, t = layer(a, v, t)
        return t, a, v

    def _encode(self, text, audio, video):
        t = self.proj_text(self.text_encoder(text))
        a = self.proj_audio(audio)
        v = self.proj_video(video)
        t, ct = self.ism_text(t, return_cls=True)
        v, cv = self.ism_video(v, return_cls=True)
        a, ca = self.ism_audio(a, return_cls=True)
        streams = self._interact(t, a, v)
        return tuple(s.mean(dim=1) for s in streams), (ct, ca, cv)

    def forward(self, text, audio, video, context_text, context_audio, context_video):
        main, (ct, _, _) = self._encode(text, audio, video)
        previous, _ = self._encode(context_text, context_audio, context_video)
        # Preserve the archived context path: sub_A and sub_V use pooled context features.
        # Neither auxiliary prediction contributes to the MOSI loss.
        _, ca, cv = previous
        paired = [torch.stack([prev, now], dim=1) for prev, now in zip(previous, main)]
        streams = self._interact(*paired)
        fused = self.fusion_norm(torch.cat([x[:, 1, :] for x in streams], dim=-1))
        score = self.head(fused)
        prediction = score if self.multiplier is None else self.multiplier(score, fused)
        return dict(
            logits=prediction,
            sub_T=self.sub_fc_T(ct),
            sub_A=self.sub_fc_A(ca),
            sub_V=self.sub_fc_V(cv),
        )
