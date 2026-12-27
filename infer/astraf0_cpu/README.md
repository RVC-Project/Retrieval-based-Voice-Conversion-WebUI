# AstraF0 CPU inference

`infer.pitch.PitchExtractor` selects this Python backend for 16 kHz mono CPU
inference, including pitch extraction on DirectML systems. It uses the same
[AstraF0 0.1.0 model](../astraf0/README.md) as the CUDA and PyTorch paths.
For a source installation, save the [official checkpoint](https://raw.githubusercontent.com/KdaiP/AstraF0/f1b4d62dc9e71cae825133b83aad1dfa58d81478/astraf0/astraf0.pt)
as `assets/astraf0.pt`. See the upstream [MIT license](../astraf0/LICENSE).
The public RVC adapter owns interpolation, removal of the last centered frame,
transposition and the separate coarse pitch embedding.

* The frontend uses the original centered STFT with reflection and Hann
  window. `frontend.py` evaluates only the nonzero taps of each Slaney filter.
  Hosts with a larger Torch pool use SciPy FFT with a local limit.
* `kernels.py` uses Numba JIT and SciPy BLAS on frame-major FP32 arrays.
  Each block reads a shared normalized input. Workers own distinct output rows
  and finish before the next layer reads them. Small projections use GEMV;
  larger projections use GEMM. SiLU uses range reduction and a polynomial for
  the exponential. The decoder uses the nine bins around the peak.
* `__init__.py` packs the weights once and reuses scratch arrays. The outer
  chunk size is a multiple of the pooling stride, with 296 context frames on
  either side when available. The output tracks belong to the caller.

The model, 0.06 threshold, zero period refinement weight and cache format are
unchanged. FP32 reductions and FFT implementations can round differently,
especially around tied peaks or a voicing threshold. Exact bit parity is not
guaranteed. Recheck the architecture, receptive field and pitch cache version
before updating the upstream model.

RVC sets `OMP_WAIT_POLICY=PASSIVE` by default before importing Torchaudio to
avoid burning CPU between callbacks. Embedders should do this before loading
OpenMP. The CPU backend honors smaller Torch or Numba thread budgets. It
serializes its own calls while temporarily limiting BLAS to one thread per
worker; BLAS limits affect the process during that scope. A missing JIT,
unsupported threading backend or kernel failure falls back to PyTorch.
Numba caches are machine-specific and should stay out of releases.
