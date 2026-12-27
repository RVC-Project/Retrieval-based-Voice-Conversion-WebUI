"""Sparse projection onto the original Slaney Mel filters."""

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True, nogil=True)
def project(spec, starts, ends, weights, mel, vector_log):
    for t in prange(spec.shape[0]):
        mag = np.empty(513, np.float32)
        for i in range(513):
            a = spec[t, i]
            mag[i] = np.sqrt(a.real * a.real + a.imag * a.imag + np.float32(1e-6))
        for k in range(128):
            s = np.float32(0)
            for j in range(starts[k], ends[k]):
                s += mag[j] * weights[k, j]
            clamped = max(s, np.float32(1e-5))
            mel[t, k] = clamped if vector_log else np.log(clamped)
