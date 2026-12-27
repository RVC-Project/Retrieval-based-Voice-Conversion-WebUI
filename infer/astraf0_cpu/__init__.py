"""Python inference for the mono, 16 kHz, FP32 AstraF0 0.1.0 used by RVC."""

from contextlib import contextmanager
from threading import Lock

import numba as nb
import numpy as np
import scipy.fft
import scipy.linalg.blas  # Load the BLAS used by Numba before discovering its pool.
import torch
from threadpoolctl import ThreadpoolController

from infer.astraf0.mel import HOP, N_FFT
from infer.astraf0.model import CHUNK_FRAMES

from . import frontend, kernels

# BLAS limits are process-wide. Serialize our scopes across extractors as well
# as calls on a single workspace. No changes to global PyTorch thread counts.
_cpu_lock = Lock()
_blas = ThreadpoolController().select(user_api="blas")
_STRIDE = 4 * CHUNK_FRAMES
_CONTEXT = 296  # period_weight=0; both offsets preserve the pooling phase.


@contextmanager
def _workers():
    with _cpu_lock:
        saved = nb.get_num_threads()
        threads = min(saved, torch.get_num_threads(), 4)
        try:
            nb.set_num_threads(threads)
            if all(pool.get_num_threads() == 1 for pool in _blas.lib_controllers):
                yield threads
            else:
                with _blas.limit(limits=1):
                    yield threads
        finally:
            nb.set_num_threads(saved)


def _tile(rows, threads):
    per_worker = (rows + threads - 1) // threads
    parts = (per_worker + 399) // 400
    return (per_worker + parts - 1) // parts


def _weights(*tensors):
    return tuple(t.detach().contiguous().numpy() for t in tensors)


class AstraF0CPU:
    """Share an evaluated CPU model's weights. Return fresh Hz and confidence arrays."""

    def __init__(self, model):
        if nb.config.DISABLE_JIT:
            raise RuntimeError("AstraF0 CPU kernels require Numba JIT")
        nb.get_num_threads()
        if nb.threading_layer() == "workqueue":
            # This backend can abort the process on concurrent unrelated JIT work.
            raise RuntimeError("AstraF0 CPU kernels require a thread-safe Numba pool")
        self.mel = model.mel
        fb = self.mel.filters.T.contiguous().numpy()
        self.filters = (
            np.argmax(fb > 0, axis=1),
            513 - np.argmax(fb[:, ::-1] > 0, axis=1),
            fb,
        )
        net = model.network
        stem = net.stem
        self.stem = _weights(
            stem.conv.weight[:, 0],
            stem.conv.bias,
            stem.proj.weight[:, :, 0].T,
            stem.proj.bias,
            stem.norm.weight,
            stem.norm.bias,
        )
        self.up = _weights(net.up.weight[:, 0].T, net.up.bias)
        self.head = _weights(
            net.full[3].weight,
            net.full[3].bias,
            net.output.weight.T,
            net.output.bias,
            model.cents,
        )
        params = []
        for layer in (*net.encoder, *net.full[:3]):
            conv = layer.depthwise_conv
            linear = [layer.ffn[i] for i in (0, 2, 4)]
            params.append(
                _weights(
                    conv.weight[:, 0].T,
                    conv.bias,
                    layer.norm.weight,
                    *(p for m in linear for p in (m.weight.T, m.bias)),
                )
            )
        self.params = tuple(np.stack(items) for items in zip(*params))
        self.capacity = 0

    def _reserve(self, n):
        if n > self.capacity:
            size = (n + 63) // 64 * 64
            self.x = np.empty((size, 160), np.float32)
            self.low = np.empty((size // 4, 160), np.float32)
            self.h = np.empty_like(self.x)
            self.norm = np.empty((2, size, 160), np.float32)
            self.scratch = np.empty(size * 512, np.float32)
            self.padded = np.zeros((size + 2, 2, 66), np.float32)
            self.bands = np.empty((size, 128), np.float32)
            self.capacity = size

    def _mel(self, data, threads):
        n = len(data) // HOP + 1
        self._reserve(n)
        if torch.get_num_threads() <= threads:
            spec = torch.stft(
                data, N_FFT, HOP, window=self.mel.window, return_complex=True
            ).T.numpy()
        else:
            # Honor the budget even in an unrestricted PyTorch host. Match
            # centered STFT without changing global thread counts in a callback.
            padded = np.pad(data.numpy(), N_FFT // 2, mode="reflect")
            frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
            spec = scipy.fft.rfft(frames * self.mel.window.numpy(), workers=threads)
        mel = self.bands[:n]
        # Fuse the log on short windows to avoid another pool dispatch. Larger
        # batches benefit from Torch's vector log when its pool fits the budget.
        vector_log = n >= 256 and torch.get_num_threads() <= threads
        frontend.project(spec, *self.filters, mel, vector_log)
        if vector_log:
            torch.from_numpy(mel).log_()
        return mel

    def _network(self, mel, threads):
        n = mel.shape[0]
        padded = self.padded[: n + 2]
        padded[1 : n + 1, 0, 1:65] = mel[:, ::2]
        padded[1 : n + 1, 1, 1:65] = mel[:, 1::2]
        padded[n + 1] = 0
        x, low = self.x[:n], self.low[: (n + 3) // 4]
        norm = self.norm
        gain = self.params[2]
        # Stem tiles own whole four-frame pooling groups. The two resolutions
        # can use different GEMM sizes. Scratch views never overlap in time.
        high = (_tile(n, threads) + 3) // 4 * 4
        small = _tile(len(low), threads)
        features = self.scratch[: 512 * n].reshape(n, 512)
        wide = self.scratch[: 320 * n].reshape(n, 320)
        logits = self.scratch[: 360 * n].reshape(n, 360)
        kernels.stem(padded, features, x, low, norm[0], self.stem, gain[0], high)
        kernels.blocks(low, norm, self.h, wide, self.params, 0, 4, small)
        kernels.upsample(x, low, norm[0], *self.up, gain[4], high)
        kernels.blocks(x, norm, self.h, wide, self.params, 4, 7, high)
        hz = np.empty(n, np.float32)
        confidence = np.empty_like(hz)
        kernels.head(x, logits, hz, confidence, self.head, np.float32(0.06), high)
        return hz, confidence

    @torch.inference_mode()
    def __call__(self, audio):
        """Predict one centered frame per hop, including the final context frame."""
        x, n = self.mel.prepare(audio)
        data = x[0]
        with _workers() as threads:
            if n <= _STRIDE:
                f, c = self._network(self._mel(data, threads), threads)
                return f[:n], c[:n]

            # A larger core amortizes overlapping context. Only the two output
            # tracks grow with clip length; workspace stays bounded.
            hz = np.empty(n, np.float32)
            confidence = np.empty_like(hz)
            for start in range(0, n, _STRIDE):
                end = min(n, start + _STRIDE)
                left = max(0, start - _CONTEXT)
                chunk = data[left * HOP : (end + _CONTEXT) * HOP]
                f, c = self._network(self._mel(chunk, threads), threads)
                hz[start:end] = f[start - left : end - left]
                confidence[start:end] = c[start - left : end - left]
            return hz, confidence
