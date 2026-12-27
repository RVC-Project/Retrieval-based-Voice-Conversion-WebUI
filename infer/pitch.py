"""AstraF0 adapter shared by training, offline conversion and streaming RVC."""

import logging
import os
from threading import Lock

# On Windows Torchaudio can load the OpenMP runtime used by the CPU kernels.
# Its wait policy is read on load, before the first audio block arrives.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np
import torch

from infer.astraf0 import AstraF0
from infer.astraf0.mel import HOP, SAMPLE_RATE
from tools.cuda_graph import run_cuda_graph

logger = logging.getLogger(__name__)
MEL_MIN = 1127 * np.log(1 + 50 / 700)
MEL_MAX = 1127 * np.log(1 + 1100 / 700)


def interpolate_f0(f0):
    # Fill unvoiced gaps and extend the closest voiced frame at both edges.
    # Leave completely unvoiced clips at zero (including silent stream blocks).
    uv = f0 == 0
    if uv.any() and not uv.all():
        f0[uv] = np.interp(np.flatnonzero(uv), np.flatnonzero(~uv), f0[~uv])
    return f0


def coarse_f0(f0):
    """Quantize only the pitch embedding; the NSF input stays in Hz."""
    mel = 1127 * np.log(1 + f0 / 700)
    bins = (mel - MEL_MIN) * 254 / (MEL_MAX - MEL_MIN) + 1
    return np.rint(np.clip(bins, 1, 255)).astype(np.int64)


class PitchExtractor:
    def __init__(self, device):
        # Use RVC's selected CUDA adapter. DirectML lacks complex STFT kernels.
        device = torch.device(device)
        self.device = (
            device
            if device.type == "cuda" and torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.model = None
        self._cpu = None
        self.lock = Lock()

    def _predict(self, audio):
        # Official 0.1.0 defaults: threshold=0.06, period_weight=0.0.
        hz, _ = self.model(audio, sample_rate=SAMPLE_RATE)
        return hz

    def _run(self, audio, streaming):
        if self.model is None:
            logger.info("Loading AstraF0 on %s", self.device)
            self.model = AstraF0().eval().to(self.device)
            if self.device.type == "cpu":
                try:
                    from infer.astraf0_cpu import AstraF0CPU

                    self._cpu = AstraF0CPU(self.model)
                except Exception as exc:
                    logger.warning(
                        "AstraF0 CPU optimization unavailable; using PyTorch: %s", exc
                    )
        audio = audio.to(device=self.device, dtype=torch.float32).contiguous()
        if self._cpu is not None:
            try:
                hz, _ = self._cpu(audio)
                return hz
            except Exception as exc:
                # Compilation is lazy. Retry this same input with the already
                # loaded model and avoid repeated JIT attempts in the callback.
                self._cpu = None
                logger.warning(
                    "AstraF0 CPU optimization failed; using PyTorch: %s", exc
                )
        if streaming:
            # Only the fixed-size realtime window benefits from graph replay.
            hz = run_cuda_graph(self.model, "astraf0", self._predict, audio)
        else:
            hz = self._predict(audio)
        return hz.cpu().numpy()

    def __call__(self, audio, semitones=0, *, streaming=False):
        """Convert mono 16 kHz audio to one F0 value per complete 10 ms frame."""
        if not torch.is_tensor(audio):
            audio = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        # AstraF0 includes a final centered frame at floor(samples / hop).
        # Interpolate with that context, then drop it so each hop is used once.
        frames = audio.numel() // HOP
        if frames == 0:
            return np.empty(0, dtype=np.float32)
        with self.lock:
            try:
                hz = self._run(audio, streaming)
            except RuntimeError as exc:
                if self.device.type != "cuda":
                    raise
                logger.warning(
                    "AstraF0 on %s failed; retrying on CPU: %s", self.device, exc
                )
                self.device = torch.device("cpu")
                self.model = None
                hz = self._run(audio, False)
        f0 = interpolate_f0(hz)[:frames]
        if semitones:
            f0 *= 2 ** (semitones / 12)
        return f0
