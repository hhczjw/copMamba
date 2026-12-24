"""Signed ordinal learning, within-polarity ranking and absolute intensity supervision."""

import torch
from torch import nn
from torch.nn import functional as F


def same_polarity_rank(p, y, min_gap, temperature, weight=1.0):
    # Exactly one orientation per eligible pair. Zero targets are excluded.
    if p.ndim == 1:
        p, y = p[:, None], y[:, None]
    pairs = (y * y.T > 0) & (y - y.T >= min_gap)
    penalties = F.softplus(-(p - p.T) / temperature)
    return weight * (penalties * pairs).sum() / pairs.sum().clamp_min(1)


class OrdinalIntensityLoss(nn.Module):
    def __init__(
        self, temperature, ordinal_weight, rank_weight, min_gap, magnitude_weight, boundary_weight
    ):
        super().__init__()
        self.temperature = temperature
        self.ordinal_weight = ordinal_weight
        self.rank_weight = rank_weight
        self.min_gap = min_gap
        self.magnitude_weight = magnitude_weight
        self.boundary_weight = boundary_weight

    def forward(self, prediction, label):
        # Separate views retain the archived order of gradient accumulation.
        raw, truth = prediction.reshape(-1), label.reshape(-1)
        p, y = prediction.reshape(-1, 1), label.reshape(-1, 1)
        cuts = p.new_tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
        logits = (p - cuts) / self.temperature
        target = torch.sigmoid((y.clamp(-3, 3) - cuts) / self.temperature).to(p.dtype)
        ordinal = F.binary_cross_entropy_with_logits(logits, target)
        signed = 0.0 + 1.0 * F.smooth_l1_loss(prediction, label, beta=0.5)
        signed = signed + self.ordinal_weight * ordinal
        signed = signed + same_polarity_rank(p, y, self.min_gap, self.temperature, self.rank_weight)
        boundaries = raw.new_tensor([0.5, 1.5, 2.5])
        magnitude = raw.abs()
        passed = (truth.abs().clamp(0, 3).round()[:, None] > boundaries).to(raw.dtype)
        intensity_logits = (magnitude[:, None] - boundaries) / 0.25
        absolute = F.smooth_l1_loss(magnitude, truth.abs(), beta=0.25)
        boundary = F.binary_cross_entropy_with_logits(intensity_logits, passed)
        return signed + (self.magnitude_weight * absolute + self.boundary_weight * boundary)
