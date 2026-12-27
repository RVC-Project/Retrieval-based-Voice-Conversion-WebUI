# AstraF0 0.1.0

Inference code and `astraf0.pt` from [KdaiP/AstraF0](https://github.com/KdaiP/AstraF0/tree/f1b4d62dc9e71cae825133b83aad1dfa58d81478), distributed under the [MIT license](LICENSE). The five Python modules and checkpoint are from the [official 0.1.0 wheel](https://pypi.org/project/AstraF0/0.1.0/). The standalone audio-file CLI is omitted.

The RVC Git repository omits the weights. Download the [official AstraF0 0.1.0 checkpoint](https://raw.githubusercontent.com/KdaiP/AstraF0/f1b4d62dc9e71cae825133b83aad1dfa58d81478/astraf0/astraf0.pt) to `assets/astraf0.pt` if your package does not already include it. The only change to the upstream inference modules is the checkpoint path in `model.py`, resolved relative to the RVC source tree so the caller's working directory does not matter.

RVC decodes audio itself and passes mono 16 kHz tensors through `infer/pitch.py`. This path uses the existing PyTorch and Torchaudio (both >=2.4). It works offline without TorchCodec. When updating the estimator or its inference settings, update the F0 cache identifier in `train/feature_cache.py` as well.

Streaming uses up to one second of past input for context. Each block refreshes the frames from the synthesizer's `skip_head` through the end of the input, including the overlap and alignment search. The final centered frame is used during interpolation and then discarded to keep one output value per complete 160-sample hop.
