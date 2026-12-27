import os
import sys
import traceback
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from train.cli_args import hubert_args
from tools.progress import should_report
from i18n.i18n import I18nAuto


def main(argv=None):
    args = hubert_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from train.feature_cache import FeatureCache, source_wavs

    i18n = I18nAuto()
    exp = Path(args.exp_dir)

    def log(message):
        print(message, flush=True)
        with (exp / "extract_f0_feature.log").open("a", encoding="utf8") as f:
            print(message, file=f)

    wavs = source_wavs(exp)
    if not wavs:
        raise SystemExit(i18n("数据切分没有生成16k音频，已停止后续特征提取和训练"))
    assigned = wavs[args.part :: args.parts]
    todo = []
    for wav in assigned:
        cache = FeatureCache(wav, args.version)
        if args.force or not cache.current():
            todo.append(cache)
    skipped = len(assigned) - len(todo)
    if not todo:
        log(i18n("[HuBERT特征] 无待处理音频，已全部跳过：%s") % skipped)
        return 0

    import soundfile as sf
    import torch
    from configs.config import get_device_dtype_sm
    from infer.hubert import (
        HUBERT_MODEL_PATH,
        extract_hubert_features,
        hubert_audio_requires_normalization,
        load_hubert_model,
    )

    device, half = "cpu", False
    if args.device.startswith(("privateuseone", "dml", "directml")):
        import torch_directml

        device = torch_directml.device(torch_directml.default_device())
    elif args.device.startswith("cuda"):
        index = 0 if args.gpu is not None else (torch.device(args.device).index or 0)
        selected, dtype, _, _ = get_device_dtype_sm(index)
        device, half = str(selected), args.half and dtype == torch.float16
    log(i18n("[HuBERT特征] 正在加载模型：%s") % HUBERT_MODEL_PATH)
    if not (HUBERT_MODEL_PATH / "config.json").is_file():
        log(i18n("[HuBERT特征][失败] 模型不存在：%s") % HUBERT_MODEL_PATH)
        return 1
    model = load_hubert_model(device, half)
    normalize = hubert_audio_requires_normalization()
    log(
        i18n("[HuBERT特征] 设备：%s | 待处理：%s | 已跳过：%s")
        % (device, len(todo), skipped)
    )
    success = failed = 0
    for idx, cache in enumerate(todo):
        name = cache.wav.name
        try:
            cache.begin()
            data, sr = sf.read(cache.wav, dtype="float32")
            if sr != 16000:
                raise ValueError(f"{name}: expected 16000 Hz, got {sr}")
            if len(data) < 400:
                skipped += 1
                log(f"[HuBERT] {name}: <400 samples; skipped")
                continue
            source = torch.from_numpy(data)
            if source.ndim == 2:
                source = source.mean(-1)
            if normalize:
                source = torch.nn.functional.layer_norm(source, source.shape)
            source = source.view(1, -1).to(
                device, dtype=torch.float16 if half else torch.float32
            )
            with torch.no_grad():
                feats = extract_hubert_features(model, source, args.version)
            array = feats.squeeze(0).float().cpu().numpy()
            cache.save(array)
            success += 1
            if should_report(
                idx, len(todo), max(1, (12 + args.parts - 1) // args.parts)
            ):
                log(
                    i18n("[HuBERT特征] 进度：%s/%s | 成功：%s | 失败：%s | %s | %s")
                    % (idx + 1, len(todo), success, failed, name, array.shape)
                )
        except Exception:
            failed += 1
            log(i18n("[HuBERT特征][失败] %s\n%s") % (name, traceback.format_exc()))
    log(
        i18n("[HuBERT特征] 完成 | 成功：%s | 跳过：%s | 失败：%s")
        % (success, skipped, failed)
    )
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
