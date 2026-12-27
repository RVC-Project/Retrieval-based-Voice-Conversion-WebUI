import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .mel import HOP, SAMPLE_RATE, MelFrontend
from .network import PitchNetwork
from .period import refine

CHUNK_FRAMES = 1600
F0_MIN, F0_MAX = 32.7, 1975.5


class AstraF0(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel = MelFrontend()
        self.network = PitchNetwork()

        cents = torch.linspace(
            1200 * math.log2(F0_MIN / 10), 1200 * math.log2(F0_MAX / 10), 360
        )
        self.register_buffer("cents", cents, persistent=False)
        self.register_buffer("offsets", torch.arange(-4, 5), persistent=False)

        weights = Path(__file__).resolve().parents[2] / "assets" / "astraf0.pt"
        self.network.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        self.eval()

    def _decode(self, logits):
        prob = logits.float().sigmoid()
        confidence, peak = prob.max(dim=-1)
        indices = peak[..., None] + self.offsets
        bins = indices.clamp(0, self.cents.numel() - 1)
        weights = prob.gather(-1, bins) * (indices == bins)
        cents = (weights * self.cents[bins]).sum(-1) / weights.sum(-1).clamp_min(1e-8)
        return 10 * torch.exp2(cents / 1200), confidence

    def loss(self, logits, f0_hz, valid=None, *, sigma=15.0):
        voiced = (f0_hz >= F0_MIN) & (f0_hz <= F0_MAX)
        target_cents = 1200 * torch.log2(f0_hz.float().clamp_min(1) / 10)
        distance = target_cents[..., None] - self.cents
        targets = torch.exp(-distance.square() / (2 * sigma**2)) * voiced[..., None]
        bce = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none")

        if valid is None:
            valid = torch.ones_like(voiced)
        return (bce.mean(-1) * valid).sum() / valid.sum().clamp_min(1)

    def _predict_chunk(self, audio, period_weight):
        mel = self.mel(audio)
        logits = self.network(mel)
        hz, confidence = self._decode(logits)
        if period_weight:
            hz = refine(audio, hz, period_weight)
        return hz, confidence

    @torch.inference_mode()
    def forward(
        self, audio, sample_rate=SAMPLE_RATE, *, threshold=0.06, period_weight=0.0
    ):
        shape = audio.shape[:-1]
        audio, length = self.mel.prepare(audio, sample_rate)
        context = 344 if period_weight else 296
        parts = []
        for start in range(0, length, CHUNK_FRAMES):
            end = min(start + CHUNK_FRAMES, length)
            left = max(0, start - context)
            chunk = audio[:, left * HOP : (end + context) * HOP]
            tracks = self._predict_chunk(chunk, period_weight)
            parts.append(torch.stack(tracks)[..., start - left : end - left])

        hz, confidence = torch.cat(parts, dim=-1).reshape(2, *shape, length)
        return torch.where(confidence > threshold, hz, 0.0), confidence
