from torch import nn
from torch.nn import functional as F


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, (5, 3), stride=(2, 1), padding=(2, 1))
        self.proj = nn.Conv1d(8 * 64, 160, 1)
        self.norm = nn.LayerNorm(160)

    def forward(self, mel):
        x = F.silu(self.conv(mel[:, None]))
        x = self.proj(x.flatten(1, 2))
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class SwiGLU(nn.Module):
    def forward(self, x):
        value, gate = x.chunk(2, dim=-1)
        return value * F.silu(gate)


class LYNXNet2Block(nn.Module):
    def __init__(self, dim=160):
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.depthwise_conv = nn.Conv1d(dim, dim, 31, padding=15, groups=dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            SwiGLU(),
            nn.Linear(dim, 2 * dim),
            SwiGLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        h = self.depthwise_conv(self.norm(x).transpose(1, 2))
        return x + self.ffn(h.transpose(1, 2))


class PitchNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = Stem()
        self.encoder = nn.Sequential(*(LYNXNet2Block() for _ in range(4)))
        self.up = nn.ConvTranspose1d(160, 160, 4, stride=4, groups=160)
        self.full = nn.Sequential(
            LYNXNet2Block(), LYNXNet2Block(), LYNXNet2Block(), nn.LayerNorm(160)
        )
        self.output = nn.Linear(160, 360)

    def forward(self, mel):
        x = self.stem(mel)
        frames = x.size(-1)
        low = F.avg_pool1d(F.pad(x, (0, -frames % 4), mode="replicate"), 4)
        low = self.encoder(low.transpose(1, 2))
        x = x + self.up(low.transpose(1, 2))[..., :frames]
        return self.output(self.full(x.transpose(1, 2)))
