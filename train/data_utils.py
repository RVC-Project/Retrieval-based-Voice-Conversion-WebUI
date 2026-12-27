from pathlib import Path
import pickle
import logging

logger = logging.getLogger(__name__)

import numpy as np
import soundfile as sf
import torch
import torch.utils.data

from train.mel_processing import spectrogram_torch
from train.feature_cache import (
    atomic_output,
    file_stamp,
    label_frames,
    read_array,
    require_current_features,
)
from train.utils import load_filepaths_and_text, load_wav_to_torch


class _AudioDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        audiopaths_and_text,
        hparams,
        *,
        segment_size=None,
        feature_dim=None,
        training_logger=None,
    ):
        self.audiopaths_and_text = load_filepaths_and_text(audiopaths_and_text)
        self.max_wav_value = hparams.max_wav_value
        self.sampling_rate = hparams.sampling_rate
        self.filter_length = hparams.filter_length
        self.hop_length = hparams.hop_length
        self.win_length = hparams.win_length
        self.min_frames = max(1, (segment_size or self.hop_length) // self.hop_length)
        self.feature_dim = feature_dim
        self._filter(training_logger or logger)

    def _filter(self, log):
        # Bucket by usable frames regardless of WAV encoding. Measure repeated
        # manifest entries once while preserving their training frequency.
        rows, self.lengths = [], []
        measured, active_sets = {}, {}
        for record in self.audiopaths_and_text:
            fields = record[: self.columns]
            key = tuple(fields[:-1])
            if key not in measured:
                try:
                    if len(fields) != self.columns:
                        raise ValueError("Incomplete filelist entry")
                    require_current_features(fields, active_sets)
                    info = sf.info(fields[0])
                    if info.samplerate != self.sampling_rate:
                        raise ValueError(
                            f"Expected {self.sampling_rate} Hz, got {info.samplerate}"
                        )
                    frames = info.frames // self.hop_length
                    labels = [read_array(path) for path in fields[1:-1]]
                    usable = min(
                        frames,
                        label_frames(*labels, frames=frames, dim=self.feature_dim),
                    )
                    if (
                        usable < self.min_frames
                        or info.frames <= (self.filter_length - self.hop_length) // 2
                    ):
                        raise ValueError(
                            f"Too short: {usable} usable frames, need {self.min_frames}"
                        )
                    measured[key] = usable
                except (
                    ValueError,
                    OSError,
                    RuntimeError,
                    EOFError,
                    TypeError,
                    OverflowError,
                    SyntaxError,
                ) as error:
                    log.warning("Skipping %s: %s", fields[0], error)
                    measured[key] = 0
            if measured[key]:
                rows.append(fields)
                self.lengths.append(measured[key])
        if not rows or not any(
            Path(r[0]).stem not in ("mute32k", "mute40k", "mute48k")
            or Path(r[0]).parent.parent.name != "mute"
            for r in rows
        ):
            message = "No usable training clips. Check audio duration, sample rate and regenerate features."
            log.error(message)
            raise ValueError(message)
        self.audiopaths_and_text = rows

    def get_sid(self, sid):
        sid = torch.LongTensor([int(sid)])
        return sid

    def get_audio_text_pair(self, row):
        spec, wav = self.get_audio(row[0])
        labels = self.get_labels(*row[1:-1])
        if torch.is_tensor(labels):
            labels = (labels,)
        length = min(
            spec.size(-1), wav.size(-1) // self.hop_length, *(len(t) for t in labels)
        )
        if length < self.min_frames:
            raise ValueError(f"{row[0]} changed during training: only {length} frames")
        return (
            spec[:, :length],
            wav[:, : length * self.hop_length],
            *(t[:length] for t in labels),
            self.get_sid(row[-1]),
        )

    def get_audio(self, filename):
        audio, sampling_rate = load_wav_to_torch(filename)
        if sampling_rate != self.sampling_rate:
            raise ValueError(
                "{} SR doesn't match target {} SR".format(
                    sampling_rate, self.sampling_rate
                )
            )
        wav = audio.unsqueeze(0)
        path = Path(filename).with_suffix(".spec.pt")
        signature = [
            file_stamp(filename),
            sampling_rate,
            self.filter_length,
            self.hop_length,
            self.win_length,
        ]
        if path.is_file():
            try:
                spec = torch.load(path, map_location="cpu", weights_only=True)
                shape = (self.filter_length // 2 + 1, len(audio) // self.hop_length)
                if (
                    torch.is_tensor(spec)
                    and getattr(spec, "rvc_source", None) == signature
                    and spec.shape == shape
                    and spec.dtype == wav.dtype
                    and torch.isfinite(spec).all()
                ):
                    return spec, wav
            except (
                OSError,
                EOFError,
                ValueError,
                RuntimeError,
                IndexError,
                KeyError,
                pickle.UnpicklingError,
                TypeError,
            ) as error:
                logger.warning("Rebuilding %s: %s", path, error)
        spec = spectrogram_torch(
            wav,
            self.filter_length,
            sampling_rate,
            self.hop_length,
            self.win_length,
            center=False,
        ).squeeze(0)
        # Keep .spec.pt a tensor so existing readers can still slice it directly.
        spec.rvc_source = signature
        try:
            with atomic_output(path) as tmp, tmp.open("wb") as stream:
                torch.save(spec, stream)
        except PermissionError as error:
            # Windows workers can briefly hold the same repeated clip open.
            logger.warning("Using in-memory spectrogram for %s: %s", path, error)
        return spec, wav

    def __getitem__(self, index):
        return self.get_audio_text_pair(self.audiopaths_and_text[index])

    def __len__(self):
        return len(self.audiopaths_and_text)


class TextAudioLoaderMultiNSFsid(_AudioDataset):
    columns = 5

    def get_labels(self, phone, pitch, pitchf):
        features = np.repeat(read_array(phone)[:450], 2, axis=0)
        return (
            torch.from_numpy(features).float(),
            torch.from_numpy(read_array(pitch)[:900]).long(),
            torch.from_numpy(read_array(pitchf)[:900]).float(),
        )


class TextAudioCollateMultiNSFsid:
    """Zero-pads model inputs and targets"""

    def __init__(self, return_ids=False):
        self.return_ids = return_ids

    def __call__(self, batch):
        """Collate's training batch from normalized text and aduio
        PARAMS
        ------
        batch: [text_normalized, spec_normalized, wav_normalized]
        """
        # Right zero-pad all one-hot text sequences to max input length
        _, ids_sorted_decreasing = torch.sort(
            torch.LongTensor([x[0].size(1) for x in batch]), dim=0, descending=True
        )

        max_spec_len = max([x[0].size(1) for x in batch])
        max_wave_len = max([x[1].size(1) for x in batch])
        spec_lengths = torch.LongTensor(len(batch))
        wave_lengths = torch.LongTensor(len(batch))
        spec_padded = torch.FloatTensor(len(batch), batch[0][0].size(0), max_spec_len)
        wave_padded = torch.FloatTensor(len(batch), 1, max_wave_len)
        spec_padded.zero_()
        wave_padded.zero_()

        max_phone_len = max([x[2].size(0) for x in batch])
        phone_lengths = torch.LongTensor(len(batch))
        phone_padded = torch.FloatTensor(
            len(batch), max_phone_len, batch[0][2].shape[1]
        )  # (spec, wav, phone, pitch)
        pitch_padded = torch.LongTensor(len(batch), max_phone_len)
        pitchf_padded = torch.FloatTensor(len(batch), max_phone_len)
        phone_padded.zero_()
        pitch_padded.zero_()
        pitchf_padded.zero_()
        # dv = torch.FloatTensor(len(batch), 256)#gin=256
        sid = torch.LongTensor(len(batch))

        for i in range(len(ids_sorted_decreasing)):
            row = batch[ids_sorted_decreasing[i]]

            spec = row[0]
            spec_padded[i, :, : spec.size(1)] = spec
            spec_lengths[i] = spec.size(1)

            wave = row[1]
            wave_padded[i, :, : wave.size(1)] = wave
            wave_lengths[i] = wave.size(1)

            phone = row[2]
            phone_padded[i, : phone.size(0), :] = phone
            phone_lengths[i] = phone.size(0)

            pitch = row[3]
            pitch_padded[i, : pitch.size(0)] = pitch
            pitchf = row[4]
            pitchf_padded[i, : pitchf.size(0)] = pitchf

            # dv[i] = row[5]
            sid[i] = row[5]

        return (
            phone_padded,
            phone_lengths,
            pitch_padded,
            pitchf_padded,
            spec_padded,
            spec_lengths,
            wave_padded,
            wave_lengths,
            # dv
            sid,
        )


class TextAudioLoader(_AudioDataset):
    columns = 3

    def get_labels(self, phone):
        return torch.from_numpy(np.repeat(read_array(phone)[:450], 2, axis=0)).float()


class TextAudioCollate:
    """Zero-pads model inputs and targets"""

    def __init__(self, return_ids=False):
        self.return_ids = return_ids

    def __call__(self, batch):
        """Collate's training batch from normalized text and aduio
        PARAMS
        ------
        batch: [text_normalized, spec_normalized, wav_normalized]
        """
        # Right zero-pad all one-hot text sequences to max input length
        _, ids_sorted_decreasing = torch.sort(
            torch.LongTensor([x[0].size(1) for x in batch]), dim=0, descending=True
        )

        max_spec_len = max([x[0].size(1) for x in batch])
        max_wave_len = max([x[1].size(1) for x in batch])
        spec_lengths = torch.LongTensor(len(batch))
        wave_lengths = torch.LongTensor(len(batch))
        spec_padded = torch.FloatTensor(len(batch), batch[0][0].size(0), max_spec_len)
        wave_padded = torch.FloatTensor(len(batch), 1, max_wave_len)
        spec_padded.zero_()
        wave_padded.zero_()

        max_phone_len = max([x[2].size(0) for x in batch])
        phone_lengths = torch.LongTensor(len(batch))
        phone_padded = torch.FloatTensor(
            len(batch), max_phone_len, batch[0][2].shape[1]
        )
        phone_padded.zero_()
        sid = torch.LongTensor(len(batch))

        for i in range(len(ids_sorted_decreasing)):
            row = batch[ids_sorted_decreasing[i]]

            spec = row[0]
            spec_padded[i, :, : spec.size(1)] = spec
            spec_lengths[i] = spec.size(1)

            wave = row[1]
            wave_padded[i, :, : wave.size(1)] = wave
            wave_lengths[i] = wave.size(1)

            phone = row[2]
            phone_padded[i, : phone.size(0), :] = phone
            phone_lengths[i] = phone.size(0)

            sid[i] = row[3]

        return (
            phone_padded,
            phone_lengths,
            spec_padded,
            spec_lengths,
            wave_padded,
            wave_lengths,
            sid,
        )


class DistributedBucketSampler(torch.utils.data.distributed.DistributedSampler):
    """
    Maintain similar input lengths in a batch.
    Length groups are specified by boundaries.
    Ex) boundaries = [b1, b2, b3] -> any batch is included either {x | b1 < length(x) <=b2} or {x | b2 < length(x) <= b3}.

    It removes samples which are not included in the boundaries.
    Ex) boundaries = [b1, b2, b3] -> any x s.t. length(x) <= b1 or length(x) > b3 are discarded.
    """

    def __init__(
        self,
        dataset,
        batch_size,
        boundaries,
        num_replicas=None,
        rank=None,
        shuffle=True,
    ):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        self.lengths = dataset.lengths
        self.batch_size = batch_size
        self.boundaries = boundaries

        self.buckets, self.num_samples_per_bucket = self._create_buckets()
        self.total_size = sum(self.num_samples_per_bucket)
        self.num_samples = self.total_size // self.num_replicas

    def _create_buckets(self):
        buckets = [[] for _ in range(len(self.boundaries) - 1)]
        for i in range(len(self.lengths)):
            length = self.lengths[i]
            idx_bucket = self._bisect(length)
            if idx_bucket != -1:
                buckets[idx_bucket].append(i)

        for i in range(len(buckets) - 1, -1, -1):  #
            if len(buckets[i]) == 0:
                buckets.pop(i)
                self.boundaries.pop(i + 1)

        num_samples_per_bucket = []
        for i in range(len(buckets)):
            len_bucket = len(buckets[i])
            total_batch_size = self.num_replicas * self.batch_size
            rem = (
                total_batch_size - (len_bucket % total_batch_size)
            ) % total_batch_size
            num_samples_per_bucket.append(len_bucket + rem)
        return buckets, num_samples_per_bucket

    def __iter__(self):
        # deterministically shuffle based on epoch
        g = torch.Generator()
        g.manual_seed(self.epoch)

        indices = []
        if self.shuffle:
            for bucket in self.buckets:
                indices.append(torch.randperm(len(bucket), generator=g).tolist())
        else:
            for bucket in self.buckets:
                indices.append(list(range(len(bucket))))

        batches = []
        for i in range(len(self.buckets)):
            bucket = self.buckets[i]
            len_bucket = len(bucket)
            ids_bucket = indices[i]
            num_samples_bucket = self.num_samples_per_bucket[i]

            # add extra samples to make it evenly divisible
            rem = num_samples_bucket - len_bucket
            ids_bucket = (
                ids_bucket
                + ids_bucket * (rem // len_bucket)
                + ids_bucket[: (rem % len_bucket)]
            )

            # subsample
            ids_bucket = ids_bucket[self.rank :: self.num_replicas]

            # batching
            for j in range(len(ids_bucket) // self.batch_size):
                batch = [
                    bucket[idx]
                    for idx in ids_bucket[
                        j * self.batch_size : (j + 1) * self.batch_size
                    ]
                ]
                batches.append(batch)

        if self.shuffle:
            batch_ids = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in batch_ids]
        self.batches = batches

        assert len(self.batches) * self.batch_size == self.num_samples
        return iter(self.batches)

    def _bisect(self, x, lo=0, hi=None):
        if hi is None:
            hi = len(self.boundaries) - 1

        if hi > lo:
            mid = (hi + lo) // 2
            if self.boundaries[mid] < x and x <= self.boundaries[mid + 1]:
                return mid
            elif x <= self.boundaries[mid]:
                return self._bisect(x, lo, mid)
            else:
                return self._bisect(x, mid + 1, hi)
        else:
            return -1

    def __len__(self):
        return self.num_samples // self.batch_size
