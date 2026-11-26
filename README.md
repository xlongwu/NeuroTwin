# NeuroTwin

> 面向静息态 fMRI 的脑数字孪生模型：以 116 个 AAL ROI 的 64 TR 可见历史预测未来 32 TR 脑活动。

输入为 `[B, 64, 116]`（TR=2 秒，扫描最早 32 TR 固定校准 + 历史窗口 RevIN），主干为历史功能图引导的时空 Transformer（四层 `CausalTemporalAttention`）、多尺度因果卷积历史编码、16/32/64 TR 复合频率状态、动态条件 CPM、未来时距因果卷积与时距依赖振荡主路径，一次前向输出 `[B, 32, 116]`。

## 概览

当前保留两份正式模型与一个分析基准：

| 角色 | 配置 / 权重 | 输出 | 说明 |
|---|---|---|---|
| **P0 点预测（默认）** | `configs/neurotwin.json`；`checkpoints/P0正式模型_20261114/` | `[B,32,116]` | 时距分段损失（长程去 L1、相位不变谱约束）+ 振荡主路径 + staged 选模 |
| **概率长程不确定性** | `configs/neurotwin_probabilistic.json`；`checkpoints/概率分段保真正式_20261116/` | `[B,32,116,3]` | 分位数 0.1/0.5/0.9 + 分段保真 pinball；区间宽度随时距增宽 |
| **去数据增强基准** | `checkpoints/去数据增强基准_20261121/` | `[B,32,116]` | P0 结构、关闭全部数据增强、清洗后固定划分续训；经 `analysis.evaluate --ckpt` 加载 |

固定数据流：校准 → 历史 RevIN → 历史功能图与四层 TFM 编码 → 多尺度历史与 16/32/64 TR 复数状态 → 动态查询 → 条件 CPM → 未来时距因果卷积 → 振荡融合（P0 以 `alpha(h)` 主路径混合，长程以 FFT 锚定振荡为主；概率模型用门控共同平移广播到各分位数，保持区间宽度）→ 一次反 RevIN。P0 三开关（`loss_segmented` / `long_phase_primary` / `selection_protocol=staged`）已写入默认配置。

**当前状态**：P0 与概率分段保真为正式输出协议；联合轨迹为已评估但未采纳的研究代码，权重与结果已归档，不作为正式模型。

## 目录结构

```text
configs/            正式配置（P0 默认 / 概率长程不确定性）
model.py            配置加载、模型构建、SHA256 与权重严格核对
main.py             唯一训练入口（HC 预训练 → MDD 条件微调）
inference_twin.py   原始扫描与字段表推理（TwinSession）
models/             主干模块（TFM、多尺度、相位、图先验、条件编码）
train/              损失、优化器、训练状态、指标与研究脚本
analysis/           评价、概率校准、机制分析与可解释性模块
experiments/        仅保留包声明（历史消融框架已归档）
scripts/            train.sh / pretrain.sh / finetune.sh / joint_pooled_noaug.sh
tests/              pytest 测试
results/            保留的数据分析（评价产物不入库）
checkpoints/        正式权重（按实验目录组织）
废弃方案与文件/     本地归档（gitignore，不入库）
```

## 环境与依赖

- Python 3.11
- PyTorch（CUDA 版；CPU 可加载与推理，训练建议 GPU）
- `numpy`、`pandas`、`scipy`、`scikit-learn`、`matplotlib`、`tensorboard`、`tqdm`

仓库未提供 `requirements.txt`，请按实际环境安装。信号分解相关依赖 `pywt` 为可选；未安装时 `pytest.ini` 会自动排除对应测试。

## 快速开始

```bash
# 1. 准备数据根目录（需包含 AAL116_data/Data/HC|MDD 与条件表，见下节）
export DATA_ROOT=/path/to/Neurotwin_data

# 2. 加载并核对已有正式权重（不训练）

python model.py --mode pretrain --device cpu
python model.py --mode finetune --device cpu
python model.py --mode finetune --device cpu \
  --config configs/neurotwin_probabilistic.json

# 3. 最小推理

python inference_twin.py --raw /path/to/ROISignals_00001.npy \
  --subject_id 00001 --mode finetune --horizon 32 --device cuda:0 \
  --out_npz /tmp/neurotwin_prediction.npz
```

`model.py` 会校验配置指纹、SHA256 与全部参数键，任一不一致直接报错，不静默跳过。

## 数据准备

数据根目录（`--data_root`，默认 `data/`）需包含：

```text
<data_root>/
├── AAL116_data/Data/HC|MDD/    # 每个被试一个 .npz（键 bold），[T,116] 原始 ROI 信号
├── Rest-meta-MDD-V1V2-Merged-HC.xlsx    # HC 条件表（Age/education/Sex）
├── Rest-meta-MDD-V1V2-Merged-MDD.xlsx   # MDD 条件表（八字段）
├── subject_split_pretrain.json          # HC 固定划分（首次运行自动生成并复用）
└── subject_split_finetune.json          # MDD 固定划分（同上）
```

- 若 `AAL116_data/Data/` 不存在，加载器回退到 `Raw/` 下的 `.mat`（键 `ROISignals` 或 `Data`）。
- `Normlize/`、`ROISignals_window/`、`Mask/`、`npz_cache/` 为可选的归一化、窗口缓存与图先验目录；缺失时按代码内既定顺序回退。
- 仓库内默认的 `data/` 只是路径占位，不能替代真实数据目录；两者不等价。
- 划分按 `(Dataset, site)` 组合分层，训练/验证/测试比例为 8:1:1。

## 使用说明

### 训练

```bash
# HC 预训练（新建输出目录，不覆盖已有训练）
DATA_ROOT=/path/to/Neurotwin_data DEVICE=cuda:0 bash scripts/pretrain.sh

# MDD 微调（显式指定所用 HC best）
DATA_ROOT=/path/to/Neurotwin_data DEVICE=cuda:0 \
  HC_WEIGHT=checkpoints/P0正式模型_20261114/HC/pretrain_best.pt \
  bash scripts/finetune.sh
```

`scripts/train.sh` 支持的环境变量：

| 变量 | 作用 |
|---|---|
| `PYTHON` | Python 解释器 |
| `DATA_ROOT` | 数据根目录 |
| `DEVICE` | `cuda:0` / `cpu` |
| `CHECKPOINT_DIR` | 输出根目录 |
| `RESUME_TRAINING_STATE` | 续训状态文件 |
| `INIT_WEIGHT` | 预训练热启动权重 |
| `HC_WEIGHT` | 微调起点（HC best） |
| `EVAL_AFTER_TRAIN` | `False` 时显式传 `--no_eval_after_train`（默认配置本身已关闭自动评价） |
| `SAVE_TRAINING_STATE` | `False` 时不保存续训状态 |

可直接调用 `main.py`；算法参数全部来自 `configs/neurotwin.json`，CLI 默认值与配置一致：

```bash
python main.py --mode finetune --data_root /path/to/Neurotwin_data \
  --pretrained_weight checkpoints/P0正式模型_20261114/HC/pretrain_best.pt \
  --device cuda:0
```

概率臂通过 CLI 门控：`--probabilistic True --probabilistic_fidelity True --long_phase_primary False`。

### LoRA MDD 小样本适配（研究入口）

显式设置 `--lora_rank 8` 后，注意力 Q/K/V/O 投影会加入零初始化低秩旁路；默认 `lora_rank=0` 时模型与旧权重完全兼容。LoRA 参数在冻结主干阶段保持可训练。

```bash
PYTHON=/path/to/python3.11 DATA_ROOT=/path/to/Neurotwin_data DEVICE=cuda:0 \
CHECKPOINT_DIR=checkpoints/MDD_LoRA_r8_新实验 \
HC_WEIGHT=checkpoints/去数据增强基准_20261121/HC/pretrain_best.pt \
bash scripts/finetune.sh --lora_rank 8 --lora_alpha 16 --lora_dropout 0 \
  --cond_dropout_p 0 \
  --augmentation '{"noise_std":0.0,"scale_std":0.0,"channel_drop_prob":0.0,"time_mask_prob":0.0,"max_mask_ratio":0.0}'
```

### 无数据增强 HC+MDD 合训（研究入口）

随机初始化联合轨迹模型，从第一轮起混合 HC 与 MDD 训练窗，共享 `hc3` 性别/年龄/教育三字段条件；`--no_augmentation` 关闭 noise、scale、channel dropout 与 time mask 全部训练期增强。该入口为研究对照，不属于正式 P0/概率输出协议。

```bash
DATA_ROOT=/path/to/Neurotwin_data DEVICE=cuda:0 \
  OUT=checkpoints/HC_MDD联合无增强_20261123 \
  bash scripts/joint_pooled_noaug.sh --epochs 500 --patience 12 --batch-size 96
```

输出目录写入 `运行协议.json`、`joint_best.pt`、逐轮损失、续训状态与自动评价；相同 `OUT` 仅在参数与数据身份一致时可续训，协议变化需换新目录。TensorBoard 日志位于 `OUT/tensorboard`。

### 关键参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `num_rois` | 116 | AAL ROI 数 |
| `context_min` / `context_max` | 64 / 64 | 可见历史长度（固定） |
| `cpm_horizon` | 32 | 预测时距（固定） |
| `calibration_length` | 32 | 扫描前缀校准 TR 数 |
| `tfm_layers` / `tfm_heads` | 4 / 4 | Transformer 层数与头数 |
| `tfm_dim` | 256 | 隐藏维度 |
| `batch_size` | 64 | 批大小 |
| `train_epochs` | 150 | 训练轮数 |
| `lr_init` / `lr_peak` / `lr_final` | 2e-5 / 5e-5 / 1e-5 | 学习率调度 |
| `warmup_epochs` | 3 | 暖启动轮数 |
| `patience` | 12 | 早停耐心值 |
| `ema_decay` | 0.995 | EMA 衰减 |
| `selection_protocol` | `staged` | 分段选模协议 |

完整参数以 `configs/neurotwin.json` 为准。

### 推理 API

```python
import torch
from model import build_model

model, config = build_model(device='cpu', mode='finetune')
# 概率模型：build_model(device='cpu', mode='finetune',
#                      config_path='configs/neurotwin_probabilistic.json')
# history: [B,64,116]，按扫描前 32 TR 固定校准
with torch.no_grad():
    prediction = model.forecast_horizon(history, condition=condition)
    # P0: [B,32,116]；概率: [B,32,116,3]
```

原始扫描推理使用 `inference_twin.py` 的 `TwinSession`；H1 由同一次 H32 前向截取，不存在独立单步预测头。联合轨迹权重（本地归档）可加 `--joint --samples 24`。

## 评估与结果

```bash
# 显式评价验证集（默认只评价测试集）
python -m analysis.evaluate --mode finetune --splits val --device cuda:0 \
  --out_dir results/评价/验证集

# 去数据增强基准测试集评价（权重内嵌配置）
python -m analysis.evaluate --ckpt checkpoints/去数据增强基准_20261121/HC/pretrain_best.pt \
  --out_dir results/评价/去增强_HC --splits test --device cuda:0
python -m analysis.evaluate --ckpt checkpoints/去数据增强基准_20261121/MDD/finetune_best.pt \
  --out_dir results/评价/去增强_MDD --splits test --device cuda:0
```

- 评价数据路径取自权重内嵌配置，运行时不再读 `DATA_ROOT`。
- staged 选模指标（越低越好）：`0.5·MAE_h1_8 + 0.3·MAE_h9_16 + 0.2·(1−PSD_h17_32) + 0.15·(1−PCC_h1_8)`。
- 聚合顺序：先按锚点计算，再被试内平均，最后跨被试等权。
- 可选开关：`--save_arrays`（保存数组）、`--feature_importance`（特征重要性）、`--importance_max_tasks`。
- 评价产物写入 `--out_dir`，默认不入库。

### 权重与状态命名

```text
checkpoints/<实验目录>/
├── HC/
│   ├── pretrain_best.pt      # 验证集 EMA best，默认推理权重
│   ├── pretrain_last.pt      # 最后完整轮
│   └── pretrain_state.pt     # 完整训练状态，用于续训
└── MDD/
    ├── finetune_best.pt
    ├── finetune_last.pt
    └── finetune_state.pt
```

`best` 用于常规推理，`last` / `state` 不用于推理。续训目录若仅有旧名 `base_best.pt` / `finetuned_best.pt` / `training_state.pt`，会明确报错并要求改名，不静默回退。

P0 权重：HC best@150、MDD best@2（staged 选模，22 轮早停）；概率权重：HC/MDD best 均为 150 轮；两者 SHA256 登记在各自配置的 `weights` 节。

## 基础检查

```bash
# 全量测试（pytest.ini 已排除依赖 pywt 的分解模块；归档目录不参与收集）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q

# 按模块抽查
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_model_config.py tests/test_probabilistic_config.py tests/test_probabilistic.py \
  tests/test_tfm.py tests/test_multiscale_phase.py tests/test_long_horizon_phase.py \
  tests/test_forecast_fidelity_loss.py tests/test_train_optim_scheduler.py \
  tests/test_training_scripts_contract.py tests/test_evaluation_report.py

bash -n scripts/train.sh scripts/pretrain.sh scripts/finetune.sh
```

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| `数据目录不存在` / 被试为空 | 未设置真实 `DATA_ROOT`，仓库内 `data/` 只是占位 |
| `权重 SHA256 不匹配` | 权重被移动或替换；用 `--ckpt` 指定路径，但仍需与所选配置一致 |
| `正式配置与权重不一致` | 用错配置（P0 / 概率）；改用匹配的 `--config` |
| 去增强基准加载失败 | 其 SHA256 不属于默认 P0 登记值，用 `analysis.evaluate --ckpt` 按内嵌配置加载 |
| 续训报旧权重名 | 按上述命名规范改名后再续训 |
| GPU 显存不足 | 调小 `--batch_size` / `--eval_batch_size`，或改用 CPU 推理 |
| 测试被跳过 | 未安装 `pywt`，属预期行为 |

## 引用与联系

- 仓库：<https://github.com/xlongwu/NeuroTwin>
- 开发规范与协作约定见 [AGENTS.md](AGENTS.md)。
- 许可证：仓库暂未附带 LICENSE 文件，使用前请联系维护者确认。

## 历史归档

旧文档、旧权重、历史分析与方案计划统一归档于本地 `废弃方案与文件/`（见其中 `归档清单.csv` 与 `说明/归档说明.md`）。该目录经 `.gitignore` 排除、不入库：新克隆环境不含归档，指向归档的链接仅在本地有效，依赖存档配置的测试自动跳过。

主要归档入口：

- 模型结构：`废弃方案与文件/docs/复现说明/多尺度相位模型结构.md`
- 去数据增强实施说明：`废弃方案与文件/docs/复现说明/去数据增强基准实施说明.md`
- 去数据增强测试集评价：`废弃方案与文件/docs/分析结果/去除数据增强测试集评价_20261121.md`
- 权重命名规范：`废弃方案与文件/docs/复现说明/权重命名规范.md`
