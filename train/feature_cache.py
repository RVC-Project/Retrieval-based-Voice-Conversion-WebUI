"""Shared file conventions for extraction, training and indexing."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf

from tools.file_io import read_text

# Only the pitch pair depends on the estimator; HuBERT caches stay valid.
F0_CACHE_ID = "astraf0-0.1.0"


def uses_pitch_filelist(path):
    # A legacy row has WAV | HuBERT | speaker [| name]. New experiments add
    # two pitch columns. Keep the same architecture selection in CLI and WebUI.
    columns = {line.count("|") + 1 for line in read_text(path).splitlines() if line.strip()}
    return not columns.intersection({3, 4}) or any(n >= 5 for n in columns)


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".rvc-", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def select_wavs(exp_dir, names):
    # Keep older experiments on disk, but never mix their slices into a new run.
    write_json(Path(exp_dir) / ".rvc_cache" / "slices.json", sorted(names))


def active_names(root):
    active = root / ".rvc_cache" / "slices.json"
    if active.exists():
        return set(json.loads(active.read_text(encoding="utf-8-sig")))
    return None


def source_wavs(exp_dir):
    root = Path(exp_dir)
    folder = root / "1_16k_wavs"
    if not folder.is_dir():
        return []
    names = active_names(root)
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".wav"
        and (names is None or p.name in names)
    )


def file_stamp(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def read_array(path):
    with open(path, "rb") as stream:
        # These are plain .npy files, never pickle objects or zipped archives.
        data = np.lib.format.read_array(stream, allow_pickle=False)
    if data.dtype.kind not in "iuf" or not data.size:
        raise ValueError(f"Empty or non-numeric feature: {path}")
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite feature: {path}")
    return data


def label_frames(phone, pitch=None, pitchf=None, *, dim=None, frames=None):
    dimensions = (dim,) if dim else (256, 768)
    if phone.ndim != 2 or phone.shape[1] not in dimensions:
        raise ValueError(
            f"Unexpected HuBERT shape {phone.shape}, expected [T,{dim or '256/768'}]"
        )
    # HuBERT uses a 400-sample receptive field and 320-sample stride at 16 kHz.
    # Its last full frame can fall a few 10 ms steps short of the audio boundary.
    length = phone.shape[0] * 2
    if frames is not None and abs(length - frames) > 3:
        raise ValueError(f"Stale HuBERT: {length} frames for {frames} audio frames")
    if pitch is not None:
        check_pitch(pitch, pitchf, frames)
        length = min(length, len(pitch), len(pitchf))
    return min(length, 900)


def check_pitch(coarse, continuous, frames):
    if coarse.ndim != 1 or coarse.shape != continuous.shape:
        raise ValueError(
            f"Inconsistent F0 shapes {coarse.shape} and {continuous.shape}"
        )
    if frames is not None and abs(len(coarse) - frames) > 2:
        raise ValueError(f"Stale F0: {len(coarse)} frames for {frames} audio frames")
    if coarse.min() < 0 or coarse.max() > 255 or continuous.min() < 0:
        raise ValueError("Invalid F0 range")


class FeatureCache:
    """One HuBERT file or one F0 pair. Publish the completion record last."""

    def __init__(self, wav, stage):
        self.wav = Path(wav)
        self.root = self.wav.parent.parent
        self.stage = stage
        self.method = F0_CACHE_ID if stage == "f0" else None
        if stage == "f0":
            self.paths = [
                self.root / sub / (self.wav.name + ".npy")
                for sub in ("2a_f0", "2b-f0nsf")
            ]
        else:
            self.dim = 256 if stage == "v1" else 768
            self.paths = [self.root / f"3_feature{self.dim}" / (self.wav.stem + ".npy")]
        self.record = self.root / ".rvc_cache" / stage / (self.wav.name + ".json")

    def check(self, arrays):
        info = sf.info(self.wav)
        if info.samplerate != 16000:
            raise ValueError(f"Expected a 16 kHz input: {self.wav}")
        frames = info.frames // 160
        if self.stage == "f0":
            check_pitch(*arrays, frames)
        else:
            label_frames(*arrays, dim=self.dim, frames=frames)

    def matches_source(self, *, legacy=False):
        try:
            if self.record.is_file():
                meta = json.loads(self.record.read_text(encoding="utf-8-sig"))
                if not isinstance(meta, dict) or meta.get("source") != file_stamp(
                    self.wav
                ):
                    return False
                if self.method and meta.get("method") != self.method:
                    return False
                if meta.get("outputs") != [file_stamp(p) for p in self.paths]:
                    return False
            elif self.stage == "f0" or not legacy or any(
                p.stat().st_mtime_ns < self.wav.stat().st_mtime_ns for p in self.paths
            ):
                return False
            return True
        except (OSError, ValueError):
            return False

    def current(self, *, legacy=False):
        if not self.matches_source(legacy=legacy):
            return False
        try:
            self.check([read_array(p) for p in self.paths])
            return True
        except (
            OSError,
            EOFError,
            ValueError,
            RuntimeError,
            TypeError,
            OverflowError,
            SyntaxError,
        ):
            return False

    def begin(self):
        self.source = file_stamp(self.wav)
        # Interrupted/failed refreshes must never expose the previous result as current.
        write_json(self.record, {"pending": True})

    def save(self, *arrays):
        if any(not a.size or not np.isfinite(a).all() for a in arrays):
            raise ValueError(f"Invalid feature for {self.wav}")
        self.check(arrays)
        for path, array in zip(self.paths, arrays, strict=True):
            with atomic_output(path) as tmp, tmp.open("wb") as stream:
                np.save(stream, array, allow_pickle=False)
        write_json(
            self.record,
            {
                "source": self.source,
                "method": self.method,
                "outputs": [file_stamp(p) for p in self.paths],
            },
        )


def require_current_features(row, active_sets):
    """A CLI filelist may predate the latest preprocessing or extraction run."""
    path = Path(row[0])
    root = path.parent.parent
    if path.parent.name != "0_gt_wavs":
        return
    if root not in active_sets:
        active_sets[root] = active_names(root)
    names = active_sets[root]
    if names is not None and path.name not in names:
        raise ValueError("Clip no longer in the current preprocessing run")
    wav = root / "1_16k_wavs" / path.name
    version = "v1" if Path(row[1]).parent.name == "3_feature256" else "v2"
    stages = [FeatureCache(wav, version)]
    if len(row) == 5:
        stages.append(FeatureCache(wav, "f0"))
    for stage in stages:
        if stage.record.exists() or (
            wav.is_file() and stage.paths[0] in map(Path, row[1:-1])
        ):
            if stage.matches_source(legacy=True):
                continue
            raise ValueError(
                f"Stale or incomplete extraction ({stage.stage}); regenerate features"
            )


def training_names(exp_dir, version):
    for wav in source_wavs(exp_dir):
        if not (Path(exp_dir) / "0_gt_wavs" / wav.name).is_file():
            continue
        if not FeatureCache(wav, version).current(legacy=True):
            continue
        if not FeatureCache(wav, "f0").current():
            continue
        yield wav.stem
