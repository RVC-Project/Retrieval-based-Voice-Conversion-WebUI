import torch
import torchaudio
from torch import nn
from torch.nn import functional as F

SAMPLE_RATE = 16000
HOP = 160
N_FFT = 1024


class MelFrontend(nn.Module):
    def __init__(self):
        super().__init__()
        filters = torchaudio.functional.melscale_fbanks(
            N_FFT // 2 + 1,
            20,
            8000,
            128,
            SAMPLE_RATE,
            norm="slaney",
            mel_scale="slaney",
        )
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        self.register_buffer("filters", filters, persistent=False)

    def prepare(self, audio, sample_rate=SAMPLE_RATE):
        audio = torchaudio.functional.resample(audio.float(), sample_rate, SAMPLE_RATE)
        samples = audio.size(-1)
        length = samples // HOP + 1
        audio = audio.reshape(-1, samples).to(self.window.device)
        if samples <= N_FFT // 2:
            audio = F.pad(audio, (0, N_FFT // 2 + 1 - samples))
        return audio, length

    def forward(self, audio):
        spec = torch.stft(audio, N_FFT, HOP, window=self.window, return_complex=True)
        magnitude = (spec.real.square() + spec.imag.square() + 1e-6).sqrt()
        mel = magnitude.transpose(-2, -1) @ self.filters
        return mel.transpose(-2, -1).clamp_min(1e-5).log()
