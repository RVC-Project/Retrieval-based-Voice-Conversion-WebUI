import os
import sys
import traceback
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import soundfile as sf

from i18n.i18n import I18nAuto
from tools.progress import should_report
from train.cli_args import f0_args
from train.feature_cache import FeatureCache, source_wavs


i18n = I18nAuto()


class FeatureInput:
    def __init__(self, exp_dir):
        self.log_path = Path(exp_dir) / "extract_f0_feature.log"

    def log(self, message):
        print(message, flush=True)
        with self.log_path.open("a", encoding="utf8") as f:
            print(message, file=f)

    def compute_f0(self, path):
        x, sr = sf.read(path, dtype="float32")
        if sr != 16000:
            raise ValueError(f"{path}: expected 16000 Hz, got {sr}")
        if x.ndim == 2:
            x = x.mean(axis=1)
        if len(x) < 960:
            self.log(f"[F0] {path}: <60 ms; skipped")
            return None
        f0 = self.extractor(x)
        if not f0.any():
            self.log(i18n("音高全部为0，该音频无意义，跳过：%s") % path)
            return None
        return f0

    def go(self, paths):
        if not paths:
            self.log(i18n("[F0提取] 无待处理音频，已全部跳过"))
            return 0

        import torch
        from configs.config import infer_device
        from infer.pitch import PitchExtractor, coarse_f0

        # Limit CPU thread overhead in this dedicated extraction process.
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.extractor = PitchExtractor(infer_device)
        self.log(f"[AstraF0] {self.extractor.device}")
        success = 0
        skipped = 0
        failed = 0
        self.log(i18n("[F0提取] 待处理：%s") % len(paths))
        for idx, cache in enumerate(paths):
            inp_path = cache.wav
            try:
                cache.begin()
                pitch = self.compute_f0(inp_path)
                if pitch is None:
                    skipped += 1
                    continue
                cache.save(coarse_f0(pitch), pitch)
                success += 1
                if should_report(idx, len(paths), 12):
                    self.log(
                        i18n("[F0提取] 进度：%s/%s | 成功：%s | 跳过：%s | %s")
                        % (
                            idx + 1,
                            len(paths),
                            success,
                            skipped,
                            inp_path.name,
                        )
                    )
            except Exception:
                failed += 1
                self.log(
                    i18n("[F0提取][失败] %s\n%s") % (inp_path, traceback.format_exc())
                )
        self.log(
            i18n("[F0提取] 完成 | 成功：%s | 跳过：%s | 失败：%s")
            % (success, skipped, failed)
        )
        return failed


def main(argv=None):
    args = f0_args(argv)
    wavs = source_wavs(args.exp_dir)
    if not wavs:
        raise SystemExit(i18n("数据切分没有生成16k音频，已停止后续特征提取和训练"))
    caches = (FeatureCache(wav, "f0") for wav in wavs)
    todo = [cache for cache in caches if args.force or not cache.current()]
    return int(FeatureInput(args.exp_dir).go(todo) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
