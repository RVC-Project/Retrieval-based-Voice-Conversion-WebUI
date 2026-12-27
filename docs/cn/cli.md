# RVC 命令行训练与离线推理

[English documentation](../en/cli.md)

本文档只介绍 RVC 的训练和离线音色转换。PyMSS/UVR5 音源分离使用另一套 CLI。

## 运行目录

所有命令均在实际安装的项目根目录执行。将下面的占位内容替换为自己的路径：

```powershell
Set-Location "<RVC项目根目录>"
```

选择项目内置 Python 或已经安装好项目依赖的系统 Python。只保留其中一行：

```powershell
$PYTHON = ".\runtime\python.exe"  # 项目内置 Python
# $PYTHON = "python"            # 系统 Python
& $PYTHON --version
```

## 单说话人与多说话人的关系

模型训练核心始终包含说话人 ID 嵌入，因此从模型结构角度看，多说话人训练覆盖单说话人场景。只含一个 ID 的多说话人清单也可以训练。

当前项目仍然保留两套明确的数据约定：

| 项目 | 单说话人 | 多说话人 |
| --- | --- | --- |
| 数据入口 | 目录第一层的音频文件 | 根目录下的 `名称_ID_重复次数` 子目录 |
| 说话人 ID | 训练时统一指定一个 ID | 每条音频由 manifest 指定 ID |
| 小模型元数据 | 不写 `speaker_info` | 写入名称和 ID 的 `speaker_info` |
| 推理控件 | 默认 ID 0，可显式指定其他有效 ID | 显示名称和 ID，默认最小 ID |
| 总特征文件 | `total_fea.npy` | 每人一份 `total_fea_spkid<ID>.npy` |
| added 索引 | 普通索引文件名 | 每人一份 `_spkid<ID>.index` |

只有一个音色时建议使用单说话人模式。需要在同一模型中按名称切换音色时使用多说话人模式。

## 训练流程

训练阶段依次为：数据切分、F0 提取、HuBERT 特征提取、模型训练、索引训练。

请在项目根目录用 `-m` 启动训练模块。这样 Python 能找到 `infer` 等项目包，也能避免将 `train/train.py` 误当成 `train` 包。无需手动设置 `PYTHONPATH`。每个模块都支持 `--help`，旧版位置参数仍可用。

```powershell
& $PYTHON -m train.preprocess --input "训练集目录" --sr 40000 --workers 8 --exp-dir "logs\实验名" --seconds 3.7
& $PYTHON -m train.dataset.extract_f0 --exp-dir "logs\实验名"
& $PYTHON -m train.dataset.extract_hubert_feature --device cuda --gpu 0 --version v2 --exp-dir "logs\实验名" --half true
# 先按下文说明准备 config.json 和 filelist.txt，再训练模型和索引：
& $PYTHON -m train.train -e "实验名" -sr 40k -bs 8 -g 0 -te 200 -se 5 -pg assets\pretrained_v2\f0G40k.pth -pd assets\pretrained_v2\f0D40k.pth -l 0 -c 0 -sw 1 -v v2
& $PYTHON -m train.train_index --experiment "实验名" --version v2 --output "assets\indices" --workers 8 --mode single
```

- 首次切分自动创建实验目录。多说话人用 `--manifest "logs\实验名\multispeaker_manifest.json"` 替换 `--input`。切分后仅使用本次生成的片段，旧片段保留在磁盘上。
- 音高提取使用 AstraF0，自动选择 CUDA 或 CPU。从源码安装时，请按 [模型安装说明](../../README.md#模型与运行目录) 准备 `assets/astraf0.pt`。HuBERT 的设备选项只作用于 HuBERT。
- 提取时自动重建空、损坏或已过期的特征。旧实验没有 `.rvc_cache` 记录时，首次重新提取会刷新缓存。WebUI 的“特征提取”和“一键训练”默认复用有效缓存。换模型或需要全部重算时，在以下两个提取命令末尾分别追加 `--force`。
- 训练按配置的 `segment_size / hop_length` 过滤对齐后不足一段的样本。若没有可用样本，请检查采样率、切分时长和特征提取日志。`config.json`、`filelist.txt` 和多说话人清单均支持带 BOM 的 UTF-8。

### 单说话人数据切分

```powershell
& $PYTHON -m train.preprocess --input "训练集目录" --sr 40000 --workers 8 --exp-dir "logs\实验名" --seconds 3.7
```

`--seconds` 指定切片时长（秒）。如需关闭多进程，追加 `--noparallel`。

### 多说话人 manifest 与数据切分

子目录格式为 `名称_ID_重复次数`，ID 范围为 `0~109`。

```powershell
& $PYTHON -c "from tools.multispeaker import build_manifest_from_root,write_manifest; write_manifest(r'logs\实验名',build_manifest_from_root(r'训练集总目录'))"

& $PYTHON -m train.preprocess --manifest "logs\实验名\multispeaker_manifest.json" --sr 40000 --workers 8 --exp-dir "logs\实验名" --seconds 3.7
```

重复次数只在最终 `filelist.txt` 中重复训练记录，不会重复执行切分、F0 或 HuBERT 特征提取。

### AstraF0

```powershell
& $PYTHON -m train.dataset.extract_f0 --exp-dir "logs\实验名"
```

从 `1_16k_wavs` 读取单声道切片，按 10 ms 步长提取音高，保留 `np.interp` 插值。离散音高（1–255）保存在 `2a_f0`，连续音高（Hz）保存在 `2b-f0nsf`。旧实验需先执行上面的命令，以免复用其他算法生成的音高。全无声切片会跳过。

### HuBERT 特征提取

CUDA：

```powershell
& $PYTHON -m train.dataset.extract_hubert_feature --device cuda --gpu 0 --version v2 --exp-dir "logs\实验名" --half true
```

CPU：

```powershell
& $PYTHON -m train.dataset.extract_hubert_feature --device cpu --version v2 --exp-dir "logs\实验名" --half false
```

DirectML：

```powershell
& $PYTHON -m train.dataset.extract_hubert_feature --device privateuseone:0 --version v2 --exp-dir "logs\实验名" --half false
```

### 准备 `config.json` 和 `filelist.txt`

启动 `-m train.train` 前必须存在：

```text
logs\实验名\config.json
logs\实验名\filelist.txt
```

单说话人带 F0 的每行格式：

```text
wav路径|HuBERT特征路径|粗F0路径|连续F0路径|说话人ID
```

多说话人带 F0 的每行格式：

```text
wav路径|HuBERT特征路径|粗F0路径|连续F0路径|说话人ID|说话人名称
```

训练脚本从文件列表自动识别模型结构。旧无音高实验的文件列表只有 WAV、HuBERT、说话人 ID 和可选名称。多说话人的 `config.json` 还需要：

```json
{
  "model": {
    "spk_embed_dim": 110
  },
  "speaker_info": [
    {"id": 0, "name": "说话人A"},
    {"id": 1, "name": "说话人B"}
  ]
}
```

WebUI 的“训练模型”和“一键训练”会自动生成这两个文件；纯 CLI 流程需要在执行 `-m train.train` 前准备好它们。

续训旧无音高实验时，保留原 `filelist.txt` 和 `config.json`，使用下面的训练命令并省略 `-pg`、`-pd`。训练会读取同一步的 `G_*.pth` 和 `D_*.pth`，从保存轮次的下一轮开始；`-te` 填目标总轮数。在 WebUI 中请为带音高引导的训练换用新实验名。

如果保存时中断，训练会优先使用同一步、同一轮的完整检查点对。只剩单边文件或没有可配对的轮次时，请恢复一对配套文件，或换新实验名重新训练。`-l 1` 使用固定文件名，保存时需预留一对新检查点的临时磁盘空间。

### 模型训练

```powershell
& $PYTHON -m train.train -e "实验名" -sr 40k -bs 8 -g 0 -te 200 -se 5 -pg assets\pretrained_v2\f0G40k.pth -pd assets\pretrained_v2\f0D40k.pth -l 0 -c 0 -sw 1 -v v2
```

常用参数：

| 参数 | 含义 |
| --- | --- |
| `-e` | 实验名，对应 `logs\实验名` |
| `-sr` | `32k`、`40k` 或 `48k` |
| `-bs` | 每张卡的 batch size |
| `-g` | GPU ID，例如 `0` 或 `0-1`；CPU 训练时可省略 |
| `-te` | 总 epoch，最大 1200 |
| `-se` | 保存间隔 epoch |
| `-l` | `1` 只保留最新大 checkpoint |
| `-c` | `1` 缓存训练集到显存 |
| `-sw` | `1` 同时保存推理小模型 |
| `-v` | `v1` 或 `v2` |

### 索引训练

单说话人：

```powershell
& $PYTHON -m train.train_index --experiment "实验名" --version v2 --output "assets\indices" --workers 8 --mode single
```

多说话人：

```powershell
& $PYTHON -m train.train_index --experiment "实验名" --version v2 --output "assets\indices" --workers 8 --mode multi
```

多说话人模式不是把所有人的特征混成一个索引。脚本会按说话人 ID 分组，为每个说话人分别生成 `total_fea_spkid<ID>.npy`、`trained_..._spkid<ID>.index` 和 `added_..._spkid<ID>.index`。因此模型中每个说话人都有自己的一份索引；推理选择说话人后，应使用该 ID 对应的 added 索引。

自动按 manifest 判断：

```powershell
& $PYTHON -m train.train_index --experiment "实验名" --version v2 --output "assets\indices" --workers 8 --mode auto
```

## 离线推理 CLI

入口为 `infer/cli.py`。

查看帮助：

```powershell
& $PYTHON infer\cli.py --help
```

### 查看模型的说话人

```powershell
& $PYTHON infer\cli.py --model "assets\weights\模型.pth" --list-speakers
```

带 `speaker_info` 的多说话人模型会输出 ID 和名称。旧模型或单说话人模型会输出可用 ID 范围。

### 单说话人模型推理

```powershell
& $PYTHON infer\cli.py `
  --model "assets\weights\单说话人.pth" `
  --input "D:\input.wav" `
  --output "D:\output.wav" `
  --pitch 0 `
  --index-rate 0.75
```

单说话人默认使用 ID 0。旧模型含多个未命名 ID 时可通过 `--speaker-id` 指定。

### 多说话人模型推理

省略 `--speaker-id` 时使用 checkpoint 中最小的说话人 ID，并自动匹配该 ID 的 `_spkid<ID>.index`：

```powershell
& $PYTHON infer\cli.py `
  --model "assets\weights\多说话人.pth" `
  --input "D:\input.wav" `
  --output "D:\output.wav" `
  --index-rate 1
```

指定说话人：

```powershell
& $PYTHON infer\cli.py `
  --model "assets\weights\多说话人.pth" `
  --speaker-id 1 `
  --input "D:\input.wav" `
  --output "D:\output.wav" `
  --index-rate 1
```

### 批量推理

目录输入只扫描当前层；加入 `--recursive` 后递归扫描并保留相对目录：

```powershell
& $PYTHON infer\cli.py `
  --model "assets\weights\模型.pth" `
  --speaker-id 0 `
  --input "D:\input_audio" `
  --output "D:\output_audio" `
  --format flac `
  --recursive `
  --overwrite
```

支持的输出格式为 `wav`、`flac`、`mp3` 和 `m4a`。输入扩展名判断不区分大小写。

### 索引规则

- 省略 `--index`：按模型名和说话人 ID 自动匹配 added 索引。
- 指定 `--index`：使用该路径；trained 文件名会转换为对应 added 文件名。
- `--index-rate` 大于 0 且索引不存在：命令以错误退出，不执行静默降级。
- 不使用索引：传入 `--index-rate 0`。

常用推理参数：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--speaker-id` | 单说话人 0；多说话人最小 ID | 推理说话人 |
| `--pitch` | `0` | 半音变调 |
| `--index-rate` | `0.75` | 索引检索占比 |
| `--resample-sr` | `0` | 输出重采样率，0 表示模型采样率 |
| `--rms-mix-rate` | `1.0` | 输出音量包络混合比例 |
| `--protect` | `0.33` | 清辅音和呼吸声保护，范围 0~0.5 |
| `--overwrite` | 关闭 | 覆盖已有输出 |
| `--low-vram` | 关闭 | 单次和批量推理使用 CPU 解码，缩短音高提取和合成分段，保留自动选卡和精度设置。WebUI 隐藏此开关，默认关闭。 |

正常完成返回退出码 0；发生推理失败返回 1；用户中断返回 130。

## WebUI 当前 PyMSS 模型推理 CLI

这里只列出 WebUI“人声伴奏分离&去混响”页面实际提供的 5 个模型。PyMSS 必须以模块方式调用：

```powershell
& $PYTHON -m tools.pymss.cli infer --help
```

WebUI 名称与 CLI 模型名对应如下：

| WebUI 处理方式 | CLI 模型名 |
| --- | --- |
| 去混响 | `dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt` |
| 去混响（激进） | `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` |
| 去伴奏 | `model_bs_roformer_ep_368_sdr_12.9628.ckpt` |
| 去伴奏（激进） | `model_bs_roformer_ep_317_sdr_12.9755.ckpt` |
| 提主旋律 | `model_mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt` |

`--input` 可以是单个音频文件或文件夹，`--output` 必须是输出文件夹。模型文件在 CLI 缓存中不存在时会自动下载。

### 去混响

```powershell
& $PYTHON -m tools.pymss.cli infer `
  "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt" `
  --input "<输入音频或目录>" `
  --output "<输出目录>" `
  --device auto `
  --format flac
```

### 去混响（激进）

```powershell
& $PYTHON -m tools.pymss.cli infer `
  "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt" `
  --input "<输入音频或目录>" `
  --output "<输出目录>" `
  --device auto `
  --format flac
```

### 去伴奏

```powershell
& $PYTHON -m tools.pymss.cli infer `
  "model_bs_roformer_ep_368_sdr_12.9628.ckpt" `
  --input "<输入音频或目录>" `
  --output "<输出目录>" `
  --device auto `
  --format flac
```

### 去伴奏（激进）

```powershell
& $PYTHON -m tools.pymss.cli infer `
  "model_bs_roformer_ep_317_sdr_12.9755.ckpt" `
  --input "<输入音频或目录>" `
  --output "<输出目录>" `
  --device auto `
  --format flac
```

### 提主旋律

```powershell
& $PYTHON -m tools.pymss.cli infer `
  "model_mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt" `
  --input "<输入音频或目录>" `
  --output "<输出目录>" `
  --device auto `
  --format flac
```

目录批处理时加入 `--save-as-folder`，可为每个输入音频建立单独的结果子目录。CUDA 可以将 `--device auto` 换成 `--device cuda --device-id 0`；CPU 可以换成 `--device cpu`。输出格式支持 `wav`、`flac`、`mp3` 和 `m4a`。
