"""Positive multiplicative correction. Zero initialization leaves the base score unchanged."""

import math
import torch
from torch import nn


class ScalarGain(nn.Module):
    """One trainable gain, with the same range and initialization as the full head."""

    def __init__(self):
        super().__init__()
        self.logit = nn.Parameter(torch.zeros(()))

    def forward(self, score, fused):
        return score * torch.exp(math.log(2) * torch.tanh(self.logit))


class MagnitudeHead(nn.Module):
    def __init__(self, width, reserved=3):
        super().__init__()
        # Sentiment checkpoints reserve three zero columns. The LMVD readout uses none.
        self.reserved = reserved
        self.slope = nn.Linear(width + 3 + reserved, 1)
        nn.init.zeros_(self.slope.weight)
        nn.init.zeros_(self.slope.bias)

    def forward(self, score, fused):
        p = score.flatten()
        magnitude = p.abs() / 3
        stats = torch.stack((p.sign(), magnitude, magnitude.square()), dim=1)
        scaled = fused.clamp(-5, 5) / math.sqrt(fused.shape[-1])
        design = torch.cat((stats, scaled, fused.new_zeros(len(p), self.reserved)), dim=1)
        factor = torch.exp(math.log(2) * torch.tanh(self.slope(design).flatten()))
        return (p * factor).reshape_as(score)
