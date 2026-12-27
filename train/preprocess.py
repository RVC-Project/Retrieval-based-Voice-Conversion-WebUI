import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train.cli_args import preprocess_args
from tools.multispeaker import load_manifest
from tools.progress import should_report
from i18n.i18n import I18nAuto


class PreProcess:
    def __init__(self, sr, exp_dir, per=3.7):
        from scipy import signal
        from train.dataset.slicer2 import Slicer

        self.slicer = Slicer(
            sr=sr,
            threshold=-42,
            min_length=1500,
            min_interval=400,
            hop_size=15,
            max_sil_kept=500,
        )
        self.bh, self.ah = signal.butter(N=5, Wn=48, btype="high", fs=sr)
        self.sr = sr
        self.per = per
        self.overlap = 0.3
        self.exp_dir = Path(exp_dir)
        self.gt_wavs_dir = self.exp_dir / "0_gt_wavs"
        self.wavs16k_dir = self.exp_dir / "1_16k_wavs"
        self.gt_wavs_dir.mkdir(parents=True, exist_ok=True)
        self.wavs16k_dir.mkdir(parents=True, exist_ok=True)
        self.i18n = I18nAuto()

    def log(self, message):
        print(message, flush=True)
        with (self.exp_dir / "preprocess.log").open("a", encoding="utf8") as f:
            print(message, file=f)

    def norm_write(self, audio, name):
        import librosa
        import numpy as np
        from scipy.io import wavfile
        from io import BytesIO
        from train.feature_cache import atomic_output

        peak = np.abs(audio).max(initial=0)
        if not np.isfinite(peak) or peak <= 0 or peak > 2.5:
            self.log(
                self.i18n("[数据切分][跳过] 无效或异常音频片段：%s_%s | 峰值：%s")
                % (*Path(name).stem.rsplit("_", 1), peak)
            )
            return False
        audio = (audio / peak * (0.9 * 0.75)) + 0.25 * audio
        audio16 = librosa.resample(audio, orig_sr=self.sr, target_sr=16000)
        for folder, rate, samples in (
            (self.gt_wavs_dir, self.sr, audio),
            (self.wavs16k_dir, 16000, audio16),
        ):
            # A repeated one-click run should reuse features for unchanged slices.
            path = folder / name
            buffer = BytesIO()
            wavfile.write(buffer, rate, samples.astype(np.float32))
            if path.is_file() and path.read_bytes() == buffer.getvalue():
                continue
            with atomic_output(path) as tmp:
                tmp.write_bytes(buffer.getvalue())
        return True

    def pipeline(self, item):
        from scipy import signal
        from infer.audio import load_audio

        path, key = item
        written = []
        try:
            audio = signal.lfilter(self.bh, self.ah, load_audio(str(path), self.sr))
            idx = 0
            for part in self.slicer.slice(audio):
                start = 0
                while len(part) - start > (self.per + self.overlap) * self.sr:
                    name = f"{key}_{idx}.wav"
                    if self.norm_write(
                        part[start : start + int(self.per * self.sr)], name
                    ):
                        written.append(name)
                    idx += 1
                    start += max(1, int(self.sr * (self.per - self.overlap)))
                # Preserve the historical tail numbering, including 0_1.wav.
                idx += 1
                name = f"{key}_{idx}.wav"
                if self.norm_write(part[start:], name):
                    written.append(name)
                idx += 1
        except Exception:
            self.log(
                self.i18n("[数据切分][失败] %s\n%s") % (path, traceback.format_exc())
            )
        return written


def main(argv=None):
    args = preprocess_args(argv)
    os.environ["RVC_AUDIO_FORCE_CPU"] = "1"
    from train.feature_cache import select_wavs

    pp = PreProcess(args.sr, args.exp_dir, args.seconds)
    pp.log(pp.i18n("[数据切分] 开始"))
    if args.manifest:
        manifest = load_manifest(args.exp_dir, args.manifest)
        items = [(e["path"], e["output_key"]) for e in manifest["entries"]]
        message = "[数据切分] 多说话人待处理：%s | 进程数：%s"
    else:
        files = sorted(p for p in Path(args.input).iterdir() if p.is_file())
        items = [(path, str(i)) for i, path in enumerate(files)]
        message = "[数据切分] 待处理：%s | 进程数：%s"
    total = len(items)
    workers = 1 if args.noparallel else min(args.workers, max(total, 1))
    if os.name == "nt":
        workers = min(workers, 61)
    pp.log(pp.i18n(message) % (total, workers))
    select_wavs(pp.exp_dir, [])
    written = []
    success = 0
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        results = pool.map(pp.pipeline, items) if pool else map(pp.pipeline, items)
        for i, names in enumerate(results):
            written.extend(names)
            success += bool(names)
            if should_report(i, total):
                pp.log(
                    pp.i18n("[数据切分] 进度：%s/%s | %s")
                    % (i + 1, total, Path(items[i][0]).name)
                )
    finally:
        if pool:
            pool.shutdown()
    select_wavs(pp.exp_dir, written)
    pp.log(
        pp.i18n("[数据切分] 子任务完成 | 成功：%s | 失败：%s")
        % (success, total - success)
    )
    pp.log(pp.i18n("[数据切分] 完成"))
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
