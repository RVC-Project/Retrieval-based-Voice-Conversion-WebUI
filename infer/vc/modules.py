import traceback
import logging

logger = logging.getLogger(__name__)

import numpy as np
import soundfile as sf
import torch
from io import BytesIO

from infer.audio import load_audio, wav2
from infer.module.commons import has_pitch_embedding
from infer.module.models import (
    SynthesizerTrnMs256NSFsid,
    SynthesizerTrnMs256NSFsid_nono,
    SynthesizerTrnMs768NSFsid,
    SynthesizerTrnMs768NSFsid_nono,
)
from infer.vc.pipeline import Pipeline
from infer.vc.utils import *
from i18n.i18n import I18nAuto
from tools.progress import batch_status, should_report
from tools.cuda_graph import clear_cuda_graph_cache


i18n = I18nAuto()


def inference_status(title, state, detail=""):
    lines = ["【%s】" % i18n(title), "%s：%s" % (i18n("状态"), i18n(state))]
    if detail:
        lines.extend(["", str(detail).strip()])
    return "\n".join(lines)


def normalized_speaker_info(checkpoint, n_spk):
    speaker_info = []
    seen = set()
    for item in checkpoint.get("speaker_info", []):
        try:
            speaker_id = int(item["id"])
            speaker_name = str(item["name"])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            speaker_id < 0
            or speaker_id >= n_spk
            or not speaker_name
            or speaker_id in seen
        ):
            continue
        seen.add(speaker_id)
        speaker_info.append({"id": speaker_id, "name": speaker_name})
    speaker_info.sort(key=lambda item: item["id"])
    return speaker_info


def speaker_selector_updates(checkpoint, n_spk):
    speaker_info = normalized_speaker_info(checkpoint, n_spk)
    if speaker_info:
        choices = [
            i18n("说话人：%s（ID：%s）") % (item["name"], item["id"])
            for item in speaker_info
        ]
        return (
            {
                "visible": False,
                "value": speaker_info[0]["id"],
                "__type__": "update",
            },
            {
                "visible": True,
                "choices": choices,
                "value": choices[0],
                "__type__": "update",
            },
        )
    return (
        {
            "visible": True,
            "maximum": max(n_spk - 1, 0),
            "__type__": "update",
        },
        {"visible": False, "value": None, "__type__": "update"},
    )


class VC:
    def __init__(self, config):
        self.n_spk = None
        self.tgt_sr = None
        self.net_g = None
        self.pipeline = None
        self.cpt = None
        self.version = None
        self.if_f0 = None
        self.hubert_model = None

        self.config = config

    def get_vc(self, sid, *to_return_protect):
        logger.info("%s: %s", i18n("选择模型"), sid)

        def protect_update(index):
            return {
                "visible": self.if_f0 != 0,
                "value": (
                    to_return_protect[index]
                    if index < len(to_return_protect)
                    else (0.5, 0.33)[index]
                ),
                "__type__": "update",
            }

        if sid == "" or sid == []:
            if self.net_g is not None or self.hubert_model is not None:
                logger.info(i18n("清理模型缓存"))
                clear_cuda_graph_cache(self.net_g)
                clear_cuda_graph_cache(self.hubert_model)
                # The pipeline owns the lazily loaded AstraF0 weights.
                self.pipeline = self.hubert_model = self.net_g = self.cpt = None
                self.tgt_sr = self.version = self.n_spk = self.if_f0 = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return (
                {"visible": False, "__type__": "update"},
                {"visible": False, "value": None, "__type__": "update"},
                protect_update(0),
                protect_update(1),
                "",
                "",
            )
        person = f'{os.getenv("weight_root")}/{sid}'
        logger.info("%s: %s", i18n("正在加载模型"), person)

        if self.net_g is not None:
            clear_cuda_graph_cache(self.net_g)

        self.cpt = torch.load(person, map_location="cpu")
        self.tgt_sr = self.cpt["config"][-1]
        self.cpt["config"][-3] = self.cpt["weight"]["emb_g.weight"].shape[0]  # n_spk
        self.if_f0 = has_pitch_embedding(self.cpt["weight"])
        self.version = self.cpt.get("version", "v1")

        synthesizer_class = {
            ("v1", 1): SynthesizerTrnMs256NSFsid,
            ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
            ("v2", 1): SynthesizerTrnMs768NSFsid,
            ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
        }

        self.net_g = synthesizer_class.get(
            (self.version, self.if_f0), SynthesizerTrnMs256NSFsid
        )(*self.cpt["config"], is_half=self.config.is_half)

        del self.net_g.enc_q

        self.net_g.load_state_dict(self.cpt["weight"], strict=False)
        self.net_g.eval().to(self.config.device)
        if self.config.is_half:
            self.net_g = self.net_g.half()
        else:
            self.net_g = self.net_g.float()

        self.pipeline = Pipeline(self.tgt_sr, self.config)
        n_spk = self.cpt["config"][-3]
        speaker_info = normalized_speaker_info(self.cpt, n_spk)
        speaker_slider_update, speaker_dropdown_update = speaker_selector_updates(
            self.cpt, n_spk
        )
        default_speaker_id = speaker_info[0]["id"] if speaker_info else 0
        index = {
            "value": get_index_path_from_model(sid, default_speaker_id),
            "__type__": "update",
        }
        logger.info("%s: %s", i18n("选择索引"), index["value"])

        return (
            (
                speaker_slider_update,
                speaker_dropdown_update,
                protect_update(0),
                protect_update(1),
                index,
                index,
            )
            if to_return_protect
            else speaker_slider_update
        )

    def vc_single(
        self,
        sid,
        input_audio_path,
        f0_up_key,
        file_index,
        index_rate,
        resample_sr,
        rms_mix_rate,
        protect,
        low_vram=False,
    ):
        if input_audio_path is None:
            return inference_status("单次推理", "等待输入", i18n("请上传音频文件")), None
        f0_up_key = int(f0_up_key)
        try:
            audio = load_audio(input_audio_path, 16000, force_cpu=low_vram)
            audio_max = np.abs(audio).max() / 0.95
            if audio_max > 1:
                audio /= audio_max
            times = [0, 0, 0]

            if self.hubert_model is None:
                self.hubert_model = load_hubert(self.config)

            if file_index:
                file_index = (
                    file_index.strip(" ")
                    .strip('"')
                    .strip("\n")
                    .strip('"')
                    .strip(" ")
                    .replace("trained", "added")
                )
            else:
                file_index = ""  # 防止小白写错，自动帮他替换掉

            audio_opt = self.pipeline.pipeline(
                self.hubert_model,
                self.net_g,
                sid,
                audio,
                times,
                f0_up_key,
                file_index,
                index_rate,
                self.if_f0,
                self.tgt_sr,
                resample_sr,
                rms_mix_rate,
                self.version,
                protect,
                low_vram=low_vram,
            )
            if self.tgt_sr != resample_sr >= 16000:
                tgt_sr = resample_sr
            else:
                tgt_sr = self.tgt_sr
            index_info = (
                "%s：%s" % (i18n("索引"), file_index)
                if os.path.exists(file_index)
                else "%s：%s" % (i18n("索引"), i18n("未使用"))
            )
            return (
                inference_status(
                    "单次推理",
                    "成功",
                    "%s\n%s：%s %.2fs | F0 %.2fs | %s %.2fs"
                    % (
                        index_info,
                        i18n("耗时"),
                        i18n("特征"),
                        times[0],
                        times[1],
                        i18n("合成"),
                        times[2],
                    ),
                ),
                (tgt_sr, audio_opt),
            )
        except Exception:
            info = traceback.format_exc()
            logger.warning(info)
            return inference_status("单次推理", "失败", info), (None, None)

    def vc_multi(
        self,
        sid,
        dir_path,
        opt_root,
        paths,
        f0_up_key,
        file_index,
        index_rate,
        resample_sr,
        rms_mix_rate,
        protect,
        format1,
        low_vram=False,
    ):
        try:
            dir_path = (
                (dir_path or "")
                .strip(" ")
                .strip('"')
                .strip("\n")
                .strip('"')
                .strip(" ")
            )  # 防止小白拷路径头尾带了空格和"和回车
            opt_root = (
                (opt_root or "")
                .strip(" ")
                .strip('"')
                .strip("\n")
                .strip('"')
                .strip(" ")
            )
            if not opt_root:
                yield inference_status(
                    "批量推理", "等待输入", i18n("请填写输出文件夹路径")
                )
                return
            os.makedirs(opt_root, exist_ok=True)
            try:
                if dir_path != "":
                    paths = [
                        os.path.join(dir_path, name) for name in os.listdir(dir_path)
                    ]
                else:
                    paths = [path if isinstance(path, str) else path.name for path in (paths or [])]
            except Exception:
                traceback.print_exc()
                paths = [
                    path if isinstance(path, str) else path.name for path in (paths or [])
                ]
            total = len(paths)
            if total == 0:
                yield batch_status(i18n("批量推理"), 0, 0, 0, 0)
                return
            success = 0
            failed = 0
            failures = []
            for idx, path in enumerate(paths):
                item_failed = False
                info, opt = self.vc_single(
                    sid,
                    path,
                    f0_up_key,
                    file_index,
                    index_rate,
                    resample_sr,
                    rms_mix_rate,
                    protect,
                    low_vram=low_vram,
                )
                if opt and opt[0] is not None and opt[1] is not None:
                    try:
                        tgt_sr, audio_opt = opt
                        if format1 in ["wav", "flac"]:
                            sf.write(
                                "%s/%s.%s"
                                % (
                                    opt_root,
                                    os.path.splitext(os.path.basename(path))[0],
                                    format1,
                                ),
                                audio_opt,
                                tgt_sr,
                            )
                        else:
                            path = "%s/%s.%s" % (
                                opt_root,
                                os.path.splitext(os.path.basename(path))[0],
                                format1,
                            )
                            with BytesIO() as wavf:
                                sf.write(wavf, audio_opt, tgt_sr, format="wav")
                                wavf.seek(0, 0)
                                with open(path, "wb") as outf:
                                    wav2(wavf, outf, format1)
                        success += 1
                    except Exception:
                        info = "%s\n%s" % (info, traceback.format_exc())
                        failed += 1
                        item_failed = True
                        failures.append("%s：%s" % (os.path.basename(path), info))
                else:
                    failed += 1
                    item_failed = True
                    failures.append("%s：%s" % (os.path.basename(path), info))
                if should_report(idx, total) or item_failed:
                    yield batch_status(
                        i18n("批量推理"),
                        idx + 1,
                        total,
                        success,
                        failed,
                        os.path.basename(path),
                        failures,
                    )
        except Exception:
            yield inference_status("批量推理", "失败", traceback.format_exc())
