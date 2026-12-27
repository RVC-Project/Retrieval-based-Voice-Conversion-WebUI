import torch
from torch.nn import functional as F


def _correction(frames, hz, window):
    d = hz.device
    lag = (16000 / hz.clamp(75, 800)).round().long()
    start = 120 - lag[:, None] // 2
    a = frames.gather(1, start + torch.arange(800, device=d))
    b = frames.gather(1, start + lag[:, None] - 8 + torch.arange(816, device=d))
    wt = window * a[:, None]
    numerator = torch.bmm(wt, b.unfold(1, 800, 1).transpose(1, 2))
    energy = torch.bmm(
        window.expand(len(hz), -1, -1), b.square().unfold(1, 800, 1).transpose(1, 2)
    )
    energy = energy * (wt * a[:, None]).sum(-1, keepdim=True)
    corr = numerator * energy.clamp_min(1e-15).rsqrt()
    local = torch.arange(-8, 9, device=d) / lag[:, None, None]
    center = (corr - 3 * local.square()).argmax(-1).clamp(1, 15)
    lo, mid, hi = corr.gather(
        -1, center[..., None] + torch.arange(-1, 2, device=d)
    ).unbind(-1)
    offset = 0.5 * ((hi - lo) / (2 * mid - hi - lo).clamp_min(1e-5)).clamp(-1, 1)
    period = lag[:, None] + center - 8 + offset
    delta = 1200 * (16000 / (period * hz[:, None].clamp_min(1))).log2()
    keep = (delta.abs() < 150) & (hz[:, None] >= 75) & (hz[:, None] <= 800)
    return delta * keep * ((mid - 0.7) * 5).clamp(0, 1)


def refine(audio, hz, weight):
    frames = F.pad(audio, (520, 520)).unfold(1, 1040, 160)
    short = F.pad(torch.hann_window(400, device=audio.device), (200, 200))
    long = torch.hann_window(800, device=audio.device)
    shifts = _correction(frames.flatten(0, 1), hz.flatten(), torch.stack((short, long)))

    speed = F.pad((1200 * hz.clamp_min(1).log2()).diff().abs().clamp_max(60), (0, 1))
    motion = F.avg_pool1d(speed[:, None], 101, 1, 50, count_include_pad=False)
    sustained = ((20 - motion) / 8).clamp(0, 1).flatten()
    delta = torch.lerp(0.4 * shifts[:, 0], shifts[:, 1], sustained)
    return hz * torch.exp2(weight * delta.view_as(hz) / 1200)
