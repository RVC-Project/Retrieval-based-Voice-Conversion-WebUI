import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import torch
import soundfile as sf
from tools.file_io import read_text
from train.feature_cache import atomic_output, uses_pitch_filelist

MATPLOTLIB_FLAG = False

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
logger = logging


def load_checkpoint_d(checkpoint_path, combd, sbd, optimizer=None, load_opt=1):
    assert os.path.isfile(checkpoint_path)
    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu")

    ##################
    def go(model, bkey):
        saved_state_dict = checkpoint_dict[bkey]
        if hasattr(model, "module"):
            state_dict = model.module.state_dict()
        else:
            state_dict = model.state_dict()
        new_state_dict = {}
        for k, v in state_dict.items():  # 模型需要的shape
            try:
                new_state_dict[k] = saved_state_dict[k]
                if saved_state_dict[k].shape != state_dict[k].shape:
                    logger.warning(
                        "shape-%s-mismatch. need: %s, get: %s",
                        k,
                        state_dict[k].shape,
                        saved_state_dict[k].shape,
                    )  #
                    raise KeyError
            except:
                # logger.info(traceback.format_exc())
                logger.info("%s is not in the checkpoint", k)  # pretrain缺失的
                new_state_dict[k] = v  # 模型自带的随机值
        if hasattr(model, "module"):
            model.module.load_state_dict(new_state_dict, strict=False)
        else:
            model.load_state_dict(new_state_dict, strict=False)
        return model

    go(combd, "combd")
    model = go(sbd, "sbd")
    #############
    logger.info("Loaded model weights")

    iteration = checkpoint_dict["iteration"]
    learning_rate = checkpoint_dict["learning_rate"]
    if (
        optimizer is not None and load_opt == 1
    ):  ###加载不了，如果是空的的话，重新初始化，可能还会影响lr时间表的更新，因此在train文件最外围catch
        #   try:
        optimizer.load_state_dict(checkpoint_dict["optimizer"])
    #   except:
    #     traceback.print_exc()
    logger.info("Loaded checkpoint '{}' (epoch {})".format(checkpoint_path, iteration))
    return model, optimizer, learning_rate, iteration


def resize_speaker_embedding(model, state):
    """Keep existing speaker IDs when changing the number of speaker rows."""
    key = "emb_g.weight"
    saved = state.get(key)
    if saved is None:
        return False
    current = model.state_dict().get(key)
    if (
        current is not None
        and saved.shape != current.shape
        and saved.shape[1:] == current.shape[1:]
    ):
        rows = min(saved.shape[0], current.shape[0])
        state[key] = current.clone()
        state[key][:rows].copy_(saved[:rows])
        return True
    return False


def load_checkpoint(checkpoint_path, model, optimizer=None, load_opt=1):
    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    saved_state_dict = checkpoint_dict["model"]
    target = getattr(model, "module", model)
    embedding_resized = resize_speaker_embedding(target, saved_state_dict)
    target.load_state_dict(saved_state_dict)

    iteration = checkpoint_dict["iteration"]
    learning_rate = checkpoint_dict["learning_rate"]
    if optimizer is not None and load_opt == 1 and not embedding_resized:
        optimizer.load_state_dict(checkpoint_dict["optimizer"])
    logger.info("Loaded checkpoint '{}' (epoch {})".format(checkpoint_path, iteration))
    return model, optimizer, learning_rate, iteration


def save_checkpoint(
    model, optimizer, learning_rate, iteration, checkpoint_path, *, output=None
):
    logger.info(
        "Saving model and optimizer state at epoch {} to {}".format(
            iteration, checkpoint_path
        )
    )
    torch.save(
        {
            "model": getattr(model, "module", model).state_dict(),
            "iteration": iteration,
            "optimizer": optimizer.state_dict(),
            "learning_rate": learning_rate,
        },
        checkpoint_path if output is None else output,
    )


def save_checkpoint_pair(root, step, epoch, learning_rate, generator, discriminator):
    # Write both temporary files first, especially for the two fixed filenames
    # used by "keep latest". A failed torch.save leaves the previous pair intact.
    g_path = Path(root) / f"G_{step}.pth"
    d_path = Path(root) / f"D_{step}.pth"
    with atomic_output(g_path) as g_tmp, atomic_output(d_path) as d_tmp:
        with g_tmp.open("wb") as output:
            save_checkpoint(*generator, learning_rate, epoch, g_path, output=output)
        with d_tmp.open("wb") as output:
            save_checkpoint(*discriminator, learning_rate, epoch, d_path, output=output)


def save_checkpoint_d(combd, sbd, optimizer, learning_rate, iteration, checkpoint_path):
    logger.info(
        "Saving model and optimizer state at epoch {} to {}".format(
            iteration, checkpoint_path
        )
    )
    if hasattr(combd, "module"):
        state_dict_combd = combd.module.state_dict()
    else:
        state_dict_combd = combd.state_dict()
    if hasattr(sbd, "module"):
        state_dict_sbd = sbd.module.state_dict()
    else:
        state_dict_sbd = sbd.state_dict()
    torch.save(
        {
            "combd": state_dict_combd,
            "sbd": state_dict_sbd,
            "iteration": iteration,
            "optimizer": optimizer.state_dict(),
            "learning_rate": learning_rate,
        },
        checkpoint_path,
    )


def summarize(
    writer,
    global_step,
    scalars={},
    histograms={},
    images={},
    audios={},
    audio_sampling_rate=22050,
):
    for k, v in scalars.items():
        writer.add_scalar(k, v, global_step)
    for k, v in histograms.items():
        writer.add_histogram(k, v, global_step)
    for k, v in images.items():
        writer.add_image(k, v, global_step, dataformats="HWC")
    for k, v in audios.items():
        writer.add_audio(k, v, global_step, audio_sampling_rate)


LATEST_CHECKPOINT = 2333333  # Fixed filename used by --if_latest, not a step.


def latest_checkpoint_pair(dir_path):
    # An interrupted save may leave only the new G file. Resume from the
    # newest complete step instead of mixing its weights with an older D.
    root = Path(dir_path)

    def steps(prefix):
        return {
            p.stem[2:]
            for p in root.glob(f"{prefix}_*.pth")
            if p.stem[2:].isdecimal()
        }

    generators, discriminators = steps("G"), steps("D")
    if not generators and not discriminators:
        return None
    common = generators & discriminators
    # Switching between numbered and fixed filenames must not permanently
    # favor G_2333333 over a newer numbered checkpoint. Compare saved epochs.
    fixed = str(LATEST_CHECKPOINT)
    normal = sorted(common - {fixed}, key=int, reverse=True)
    candidates = ([fixed] if fixed in common else []) + normal
    pairs = {}
    opts = dict(map_location="meta", weights_only=True)
    for step in candidates:
        g, d = root / f"G_{step}.pth", root / f"D_{step}.pth"
        # Older torch.save streams cannot be memory-mapped. Read both formats
        # on the meta device so the optimizer tensors aren't kept in RAM.
        epoch = torch.load(g, **opts)["iteration"]
        if epoch == torch.load(d, **opts)["iteration"]:
            pairs[epoch] = (g, d)
            if step != fixed:
                break
    if pairs:
        return pairs[max(pairs)]
    raise FileNotFoundError(
        f"No matching G/D pair in {root}. Restore both files from the same epoch "
        "or start a new experiment."
    )


def figure_to_rgb_array(fig):
    import numpy as np

    fig.canvas.draw()
    if hasattr(fig.canvas, "buffer_rgba"):
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    width, height = fig.canvas.get_width_height()
    return np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(
        height, width, 3
    )


def plot_spectrogram_to_numpy(spectrogram):
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        import matplotlib

        matplotlib.use("Agg")
        MATPLOTLIB_FLAG = True
        mpl_logger = logging.getLogger("matplotlib")
        mpl_logger.setLevel(logging.WARNING)
    import matplotlib.pylab as plt

    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)
    plt.xlabel("Frames")
    plt.ylabel("Channels")
    plt.tight_layout()

    data = figure_to_rgb_array(fig)
    plt.close()
    return data


def plot_alignment_to_numpy(alignment, info=None):
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        import matplotlib

        matplotlib.use("Agg")
        MATPLOTLIB_FLAG = True
        mpl_logger = logging.getLogger("matplotlib")
        mpl_logger.setLevel(logging.WARNING)
    import matplotlib.pylab as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(
        alignment.transpose(), aspect="auto", origin="lower", interpolation="none"
    )
    fig.colorbar(im, ax=ax)
    xlabel = "Decoder timestep"
    if info is not None:
        xlabel += "\n\n" + info
    plt.xlabel(xlabel)
    plt.ylabel("Encoder timestep")
    plt.tight_layout()

    data = figure_to_rgb_array(fig)
    plt.close()
    return data


def load_wav_to_torch(full_path):
    # @LebedevIV (#2847): make both training loaders accept stereo WAVs.
    # soundfile normalizes integer PCM and returns [samples, channels].
    data, sampling_rate = sf.read(full_path, dtype="float32")
    if data.ndim == 2:
        data = data.mean(axis=1)
    return torch.from_numpy(data), sampling_rate


def load_filepaths_and_text(filename, split="|"):
    return [line.strip().split(split) for line in read_text(filename).splitlines() if line.strip()]


def get_hparams(init=True):
    """
    todo:
      结尾七人组：
        保存频率、总epoch                     done
        bs                                    done
        pretrainG、pretrainD                  done
        卡号：os.en["CUDA_VISIBLE_DEVICES"]   done
        if_latest                             done
      模型：if_f0                             done
      采样率：自动选择config                  done
      是否缓存数据集进GPU:if_cache_data_in_gpu done

      -m:
        自动决定training_files路径,改掉train_nsf_load_pretrain.py里的hps.data.training_files    done
      -c不要了
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-se",
        "--save_every_epoch",
        type=int,
        required=True,
        help="checkpoint save frequency (epoch)",
    )
    parser.add_argument(
        "-te", "--total_epoch", type=int, required=True, help="total_epoch"
    )
    parser.add_argument(
        "-pg", "--pretrainG", type=str, default="", help="Pretrained Generator path"
    )
    parser.add_argument(
        "-pd", "--pretrainD", type=str, default="", help="Pretrained Discriminator path"
    )
    parser.add_argument("-g", "--gpus", type=str, default="0", help="split by -")
    parser.add_argument(
        "-bs", "--batch_size", type=int, required=True, help="batch size"
    )
    parser.add_argument(
        "-e", "--experiment_dir", type=str, required=True, help="experiment dir"
    )  # -m
    parser.add_argument(
        "-sr", "--sample_rate", type=str, required=True, help="sample rate, 32k/40k/48k"
    )
    parser.add_argument(
        "-sw",
        "--save_every_weights",
        type=str,
        default="0",
        help="save the extracted model in weights directory when saving checkpoints",
    )
    parser.add_argument(
        "-v", "--version", type=str, required=True, help="model version"
    )
    parser.add_argument(
        "-l",
        "--if_latest",
        type=int,
        required=True,
        help="if only save the latest G/D pth file, 1 or 0",
    )
    parser.add_argument(
        "-c",
        "--if_cache_data_in_gpu",
        type=int,
        required=True,
        help="if caching the dataset in GPU memory, 1 or 0",
    )

    args = parser.parse_args()
    name = args.experiment_dir
    experiment_dir = os.path.join("./logs", args.experiment_dir)

    config_save_path = os.path.join(experiment_dir, "config.json")
    config = json.loads(read_text(config_save_path))

    hparams = HParams(**config)
    hparams.model_dir = hparams.experiment_dir = experiment_dir
    hparams.save_every_epoch = args.save_every_epoch
    hparams.name = name
    hparams.total_epoch = args.total_epoch
    hparams.pretrainG = args.pretrainG
    hparams.pretrainD = args.pretrainD
    hparams.version = args.version
    hparams.gpus = args.gpus
    hparams.train.batch_size = args.batch_size
    hparams.sample_rate = args.sample_rate
    # Older no-pitch experiments have just WAV | HuBERT | speaker [| name].
    # Let their filelist select the matching model architecture on CLI resume.
    hparams.data.training_files = "%s/filelist.txt" % experiment_dir
    hparams.if_f0 = int(uses_pitch_filelist(hparams.data.training_files))
    hparams.if_latest = args.if_latest
    hparams.save_every_weights = args.save_every_weights
    hparams.if_cache_data_in_gpu = args.if_cache_data_in_gpu
    return hparams


def get_hparams_from_dir(model_dir):
    config_save_path = os.path.join(model_dir, "config.json")
    config = json.loads(read_text(config_save_path))

    hparams = HParams(**config)
    hparams.model_dir = model_dir
    return hparams


def get_hparams_from_file(config_path):
    config = json.loads(read_text(config_path))

    hparams = HParams(**config)
    return hparams


def check_git_hash(model_dir):
    source_dir = os.path.dirname(os.path.realpath(__file__))
    if not os.path.exists(os.path.join(source_dir, ".git")):
        logger.warning(
            "{} is not a git repository, therefore hash value comparison will be ignored.".format(
                source_dir
            )
        )
        return

    cur_hash = subprocess.getoutput("git rev-parse HEAD")

    path = os.path.join(model_dir, "githash")
    if os.path.exists(path):
        saved_hash = read_text(path)
        if saved_hash != cur_hash:
            logger.warning(
                "git hash values are different. {}(saved) != {}(current)".format(
                    saved_hash[:8], cur_hash[:8]
                )
            )
    else:
        with open(path, "w", encoding="utf8") as f:
            f.write(cur_hash)


def get_logger(model_dir, filename="train.log"):
    global logger
    logger = logging.getLogger(os.path.basename(model_dir))
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter("%(asctime)s\t%(name)s\t%(levelname)s\t%(message)s")
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    h = logging.FileHandler(os.path.join(model_dir, filename), encoding="utf8")
    h.setLevel(logging.DEBUG)
    h.setFormatter(formatter)
    logger.addHandler(h)
    return logger


class HParams:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if type(v) == dict:
                v = HParams(**v)
            self[k] = v

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def __len__(self):
        return len(self.__dict__)

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        return setattr(self, key, value)

    def __contains__(self, key):
        return key in self.__dict__

    def __repr__(self):
        return self.__dict__.__repr__()
