"""Residual graph quantile model on top of frozen day-ahead forecasts.

The time axis describes a forecast horizon, not target observations. Every
channel in a day is available at issue time, so mixing hours is legitimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .foundation import LEVELS


@dataclass(frozen=True)
class ModelSpec:
    sites: int
    inputs: int
    width: int = 40
    blocks: int = 3
    heads: int = 2
    exchange: bool = True

    def __post_init__(self):
        if (
            min(self.sites, self.inputs, self.heads) < 1
            or self.width % self.heads
            or not 4 <= self.width <= 512
            or not 1 <= self.blocks <= 6
        ):
            raise ValueError("invalid temporal graph dimensions")


class GraphBlock(nn.Module):
    """Gated dilated temporal filter followed by simultaneous site-to-site messages."""

    def __init__(self, spec: ModelSpec, dilation: int):
        super().__init__()
        d = spec.width
        self.exchange = spec.exchange
        self.heads = spec.heads
        self.norm_time = nn.LayerNorm(d)
        self.time = nn.Conv1d(
            d, d, 3, padding=dilation, dilation=dilation, groups=d, padding_mode="replicate"
        )
        self.gate = nn.Linear(d, 2 * d)
        self.norm_graph = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.edges = nn.Parameter(torch.zeros(spec.heads, spec.sites, spec.sites))
        self.output = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d)
        )

    def mix(self, x: Tensor) -> Tensor:
        b, r, t, d = x.shape
        q, k, v = (
            self.qkv(x)
            .view(b, r, t, 3, self.heads, d // self.heads)
            .permute(3, 0, 2, 4, 1, 5)
            .unbind(0)
        )
        # No hidden regions, missing sites or cross-day keys. The local control
        # uses an identity attention matrix and the same temporal architecture.
        if self.exchange:
            scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]) + self.edges
            updated = scores.softmax(-1) @ v
        else:
            updated = v
        return updated.permute(0, 3, 1, 2, 4).reshape(b, r, t, d)

    def forward(self, x: Tensor) -> Tensor:
        b, r, t, d = x.shape
        local = self.norm_time(x).reshape(b * r, t, d).transpose(1, 2)
        temporal = self.time(local).transpose(1, 2).reshape_as(x)
        x = x + F.glu(self.gate(temporal), dim=-1)
        x = x + self.output(self.mix(self.norm_graph(x)))
        return x + self.ff(x)


def recenter(prior: Tensor, raw: Tensor) -> Tensor:
    """Move the median, then rescale six positive adjacent gaps. No sorting."""
    median = prior[..., 3:4] + 0.16 * torch.tanh(raw[..., :1])
    gaps = prior.diff(dim=-1).clamp_min(0.0005) * torch.exp(1.4 * torch.tanh(raw[..., 1:]))
    left = median - gaps[..., :3].flip(-1).cumsum(-1).flip(-1)
    right = median + gaps[..., 3:].cumsum(-1)
    return torch.cat((left, median, right), dim=-1).clamp_min(0.001)


class Trellis(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec
        d = spec.width
        self.register_buffer("center", torch.zeros(spec.inputs))
        self.register_buffer("spread", torch.ones(spec.inputs))
        self.input = nn.Linear(spec.inputs, d)
        self.site = nn.Parameter(torch.randn(spec.sites, 1, d) * 0.15)
        self.hour = nn.Parameter(torch.randn(1, 24, d) * 0.08)
        self.blocks = nn.Sequential(*(GraphBlock(spec, 2**i) for i in range(spec.blocks)))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(LEVELS)))
        # Before the first update, the model is the frozen prior (apart from
        # a small floor on collapsed gaps). There is no random demand baseline.
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: Tensor, prior: Tensor) -> Tensor:
        if (
            x.ndim != 4
            or x.shape[1:] != (self.spec.sites, 24, self.spec.inputs)
            or prior.shape != (*x.shape[:-1], len(LEVELS))
        ):
            raise ValueError("expected [batch, sites, 24, features] and aligned quantiles")
        features = self.input(((x - self.center) / self.spread).clamp(-12, 12))
        h = self.blocks(features + self.site + self.hour)
        return recenter(prior, self.out(h))


def quantile_loss(forecast: Tensor, y: Tensor, prior: Tensor, peak_weight: float) -> Tensor:
    """Weight high prior loads, never realized test peaks or oracle schedules."""
    levels = forecast.new_tensor(LEVELS)
    error = y.unsqueeze(-1) - forecast
    pinball = torch.maximum(levels * error, (levels - 1) * error).mean(-1)
    n = y.shape[1] * y.shape[2]
    attention = (prior[..., 3].flatten(1) / 0.045).softmax(-1).view_as(y) * n
    return ((1 - peak_weight + peak_weight * attention) * pinball).mean()
