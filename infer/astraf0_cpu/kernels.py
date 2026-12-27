"""FP32 kernels for the fixed 160-channel AstraF0 0.1.0 architecture."""

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _linear(x, weight, out):
    # BLAS packing costs more than the multiply on very short rows.
    if x.shape[0] <= 16:
        for row in range(x.shape[0]):
            np.dot(x[row], weight, out[row])
    else:
        np.dot(x, weight, out)


@njit(cache=True, inline="always", fastmath={"contract"})
def _silu(x):
    # e^-x = 2^k * exp(r), |r| <= log(2)/2. The degree-seven Taylor
    # remainder is below 8e-9 on this interval. Splitting log(2) keeps the
    # subtraction accurate. Clipping affects only saturated sigmoid tails.
    a = min(max(-x, np.float32(-86)), np.float32(86))
    k = np.rint(a * np.float32(1.4426950408889634))
    r = a - k * np.float32(0.693359375) + k * np.float32(0.00021219444005469058)
    power = np.int32((np.int32(k) + 127) << 23).view(np.float32)
    p = np.float32(1 / 720) + np.float32(1 / 5040) * r
    p = np.float32(1 / 120) + p * r
    p = np.float32(1 / 24) + p * r
    p = np.float32(1 / 6) + p * r
    p = np.float32(0.5) + p * r
    p = np.float32(1) + (np.float32(1) + p * r) * r
    return x / (np.float32(1) + power * p)


@njit(cache=True, fastmath={"contract", "reassoc"}, error_model="numpy")
def _layer_norm(x, weight, bias):
    for i in range(x.shape[0]):
        total = 0.0
        for c in range(160):
            total += x[i, c]
        mean = np.float32(total / 160)
        var = 0.0
        for c in range(160):
            delta = x[i, c] - mean
            var += delta * delta
        scale = np.float32(1 / np.sqrt(var / 160 + 1e-5))
        for c in range(160):
            x[i, c] = (x[i, c] - mean) * scale * weight[c] + bias[c]


@njit(cache=True, fastmath={"contract", "reassoc"}, error_model="numpy")
def _rms(x, weight, out):
    for i in range(x.shape[0]):
        total = 0.0
        for k in range(160):
            total += x[i, k] * x[i, k]
        scale = np.float32(1 / np.sqrt(total / 160 + 1.1920928955078125e-7))
        for k in range(160):
            out[i, k] = x[i, k] * scale * weight[k]


@njit(cache=True, fastmath={"contract"}, error_model="numpy")
def _convolve(mel, weight, bias, features, first):
    # Mel even and odd bins are stored separately for the stride-2 convolution.
    for i in range(features.shape[0]):
        for c in range(8):
            for f in range(64):
                features[i, c * 64 + f] = bias[c]
            for dt in range(3):
                t = i + first + dt
                for f in range(64):
                    v = features[i, c * 64 + f]
                    v += weight[c, 0, dt] * mel[t, 0, f]
                    v += weight[c, 1, dt] * mel[t, 1, f]
                    v += weight[c, 2, dt] * mel[t, 0, f + 1]
                    v += weight[c, 3, dt] * mel[t, 1, f + 1]
                    v += weight[c, 4, dt] * mel[t, 0, f + 2]
                    features[i, c * 64 + f] = v
        for k in range(512):
            features[i, k] = _silu(features[i, k])


@njit(cache=True, parallel=True, nogil=True)
def stem(mel, features, x, low, norm, stem_weights, first_gain, step):
    kernel, bias, w, b, gamma, beta = stem_weights
    n = x.shape[0]
    for p in prange((n + step - 1) // step):
        a = p * step
        end = min(n, a + step)
        _convolve(mel, kernel, bias, features[a:end], a)
        _linear(features[a:end], w, x[a:end])
        for i in range(a, end):
            for c in range(160):
                x[i, c] += b[c]
        _layer_norm(x[a:end], gamma, beta)
        # Replicate the last row to complete the final four-frame group.
        for j in range(a // 4, (end + 3) // 4):
            i = 4 * j
            for c in range(160):
                low[j, c] = (
                    x[i, c]
                    + x[min(i + 1, n - 1), c]
                    + x[min(i + 2, n - 1), c]
                    + x[min(i + 3, n - 1), c]
                ) * np.float32(0.25)
        _rms(low[a // 4 : (end + 3) // 4], first_gain, norm[a // 4 : (end + 3) // 4])


@njit(cache=True, fastmath={"contract"})
def _depth(src, dst, start, kernel, bias):
    for i in range(dst.shape[0]):
        t = start + i
        for c in range(160):
            dst[i, c] = bias[c]
        for j in range(max(0, t - 15), min(t + 16, src.shape[0])):
            for c in range(160):
                dst[i, c] += src[j, c] * kernel[j + 15 - t, c]


@njit(cache=True, fastmath={"contract"}, error_model="numpy")
def _gate(h, tmp, w, b):
    _linear(h, w, tmp)
    for i in range(h.shape[0]):
        for k in range(160):
            h[i, k] = (tmp[i, k] + b[k]) * _silu(tmp[i, k + 160] + b[k + 160])


@njit(cache=True, parallel=True, nogil=True)
def blocks(x, norm, h, wide, weights, first, stop, step):
    conv, bias, gain, w1, b1, w2, b2, w3, b3 = weights
    n = x.shape[0]
    for layer in range(first, stop):
        read = (layer - first) % 2
        for p in prange((n + step - 1) // step):
            a = p * step
            end = min(n, a + step)
            _depth(norm[read, :n], h[a:end], a, conv[layer], bias[layer])
            _gate(h[a:end], wide[a:end], w1[layer], b1[layer])
            _gate(h[a:end], wide[a:end], w2[layer], b2[layer])
            linear = norm[1 - read, a:end]
            _linear(h[a:end], w3[layer], linear)
            for i in range(end - a):
                for c in range(160):
                    x[a + i, c] += linear[i, c] + b3[layer, c]
            if layer + 1 < stop:
                _rms(x[a:end], gain[layer + 1], linear)


@njit(cache=True, parallel=True, nogil=True)
def upsample(x, low, norm, up, bias, gain, step):
    n = x.shape[0]
    for p in prange((n + step - 1) // step):
        a = p * step
        end = min(n, a + step)
        for t in range(a, end):
            for c in range(160):
                x[t, c] += low[t // 4, c] * up[t % 4, c] + bias[c]
        _rms(x[a:end], gain, norm[a:end])


@njit(cache=True, fastmath={"contract"}, error_model="numpy")
def _decode(logits, bias, cents, hz, confidence, threshold):
    # Sigmoid is monotone. Only the peak and its +/-4 neighbours contribute
    # to the official weighted cents estimate. Ignore out-of-range bins.
    # Independent lanes allow SIMD without assuming all inputs are finite.
    best = np.empty(24, np.float32)
    for i in range(logits.shape[0]):
        best.fill(-np.inf)
        for base in range(0, 360, 24):
            for lane in range(24):
                j = base + lane
                best[lane] = max(best[lane], logits[i, j] + bias[j])
        top = best.max()
        peak = 0
        for j in range(360):
            if logits[i, j] + bias[j] == top:
                peak = j
                break
        confidence[i] = np.float32(1) / (np.float32(1) + np.exp(-top))
        hz[i] = 0
        if confidence[i] > threshold:
            total = 0.0
            weight = 0.0
            for j in range(max(0, peak - 4), min(360, peak + 5)):
                prob = np.float32(1) / (
                    np.float32(1) + np.exp(-(logits[i, j] + bias[j]))
                )
                total += prob * cents[j]
                weight += prob
            hz[i] = 10 * np.exp2(total / (1200 * weight))


@njit(cache=True, parallel=True, nogil=True)
def head(x, logits, hz, confidence, weights, threshold, step):
    gamma, beta, w, b, cents = weights
    n = x.shape[0]
    for p in prange((n + step - 1) // step):
        a = p * step
        end = min(n, a + step)
        _layer_norm(x[a:end], gamma, beta)
        _linear(x[a:end], w, logits[a:end])
        _decode(logits[a:end], b, cents, hz[a:end], confidence[a:end], threshold)
