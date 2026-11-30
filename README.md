# NeuroTwin

> 面向静息态 fMRI 的脑数字孪生模型：以 116 个 AAL ROI 的 64 TR 可见历史预测未来 32 TR 脑活动。

输入为 `[B,64,116]`（TR=2 秒，扫描最早 32 TR 固定校准 + 历史窗口 RevIN），输出未来 32 TR，即 64 秒。主干为历史功能图引导的时空 Transformer、多尺度因果卷积历史编码、基于 `Δt=TR` 的可学习 Slow-4/Slow-5 复指数高斯小波基底、动态条件 CPM（1 层交叉注意力 Prelude + 3 轮共享时空分解 Loop Core）与时距依赖振荡主路径；概率头输出逐时距低秩空间协方差和平稳 AR(1) 跨时距潜变量。

## 正式方案

本项目唯一保留的训练与推理路线为**无数据增强两阶段概率预测方案**：

1. **HC 预训练**：在 HC 队列上使用人口学三字段条件（`hc3` / `demo`）从头训练。
2. **MDD 条件微调**：从 HC 权重迁移并继承共享人口学统计量，在 MDD 队列上扩展至八字段条件（`mdd8` / `cat`）微调。

固定数据流与训练口径：关闭全部波形级数据增强；校准 → 历史 RevIN → 历史功能图与四层 TFM 编码 → 多尺度历史与可学习小波状态 → 动态查询 → 条件 CPM Prelude（1 层）→ 3 轮共享时空分解 Loop Core（未来因果时间注意力 + 图引导跨 ROI 注意力 + 输入锚定）→ `alpha(h)` 振荡主路径融合 → 逐时距低秩空间协方差头（`r=8` + 平稳 AR(1) 跨时距潜变量）。损失采用七项平滑时距加权保真损失 + Ouro 式循环深监督（`lambda_loop_ds=0.25`）+ FP32 Woodbury 精确高斯 NLL + 固定采样 `S=24` 重参数化 Energy Score / Variogram Score；验证集按 `metric_selection_prob` 联合选模。

| 角色 | 登记状态 | 正式权重 | best 轮次 |
|---|---|---|---|
| **HC 预训练** | 已登记 | `checkpoints/方案A_LoopCore_BS64_20261129/HC/pretrain_best.pt` | 60 |
| **MDD 条件微调** | 已登记 | `checkpoints/方案A_LoopCore_BS64_20261129/MDD/finetune_best.pt` | 40 |

权重路径保留历史训练目录名，权重文件本身未改名或移动；路径、SHA256 与轮次统一登记在 `configs/neurotwin.json`。正式权重和评价产物只保留本地，不随 Git 推送。

## 目录结构

```text
configs/            唯一正式配置（configs/neurotwin.json）
model.py            配置加载、模型构建、SHA256 与权重严格核对
main.py             唯一训练入口（HC 预训练 → MDD 条件微调）
inference_twin.py   原始扫描与字段表推理（TwinSession）
models/             主干、多尺度、相位、图先验、条件与概率模块
train/              保真损失、概率损失、优化器、训练状态与评价指标
analysis/           概率评估、均值评估、机制与病理分析
scripts/             pretrain.sh / finetune.sh / train.sh
tests/              pytest 测试
results/            本地分析产物
checkpoints/        本地模型权重与训练状态
```

## 环境与依赖

- Python 3.11（使用已安装 PyTorch 与科学计算依赖的 Python 3.11 环境）
- PyTorch（CUDA 版；CPU 可加载与推理，训练建议 GPU）
- `numpy`、`pandas`、`scipy`、`scikit-learn`、`matplotlib`、`tensorboard`、`tqdm`、`pytest`

仓库未提供 `requirements.txt`，请按实际环境安装。

## 快速开始

```bash
# 1. 指定数据根目录（configs/neurotwin.json 默认为 data/）
export DATA_ROOT=/path/to/Neurotwin_data

# 2. 严格加载已登记的 MDD 正式权重（配置契约、参数键与 SHA256 均校验）
python model.py --mode finetune --device cpu

# 3. 最小原始扫描推理（显式指定权重与被试 ID）
python inference_twin.py \
  --checkpoint checkpoints/方案A_LoopCore_BS64_20261129/MDD/finetune_best.pt \
  --raw "$DATA_ROOT/AAL116_data/Data/MDD/<被试文件>.npz" \
  --subject_id <被试ID> --mode finetune --horizon 32 --device cuda:0 \
  --data_root "$DATA_ROOT" \
  --out_npz results/neurotwin_prediction.npz
```

`model.py` 任一配置指纹、SHA256 或参数键不一致都会直接报错，不静默跳过。

## 数据准备

数据根目录（`--data_root`，默认 `data/`；本机全量数据路径见 `AGENTS.md`）需包含：

```text
<data_root>/
├── AAL116_data/Data/HC|MDD/             # 每个被试一个 .npz（键 bold），[T,116] 原始 ROI 信号
├── AAL116.xlsx                          # AAL116 图谱与网络映射
├── Rest-meta-MDD-V1V2-Merged-HC.xlsx    # HC 条件表（Age/education/Sex）
├── Rest-meta-MDD-V1V2-Merged-MDD.xlsx   # MDD 条件表（八字段）
├── subject_split_pretrain.json          # HC 固定划分（首次运行自动生成并复用）
└── subject_split_finetune.json          # MDD 固定划分（同上）
```

- 划分按 `(Dataset, site)` 组合分层，训练/验证/测试比例为 8:1:1。
- HC：2201 人，train/val/test = 1766/217/218。
- MDD：2469 人，train/val/test = 1972/246/251。
- 正式 MDD 测试划分哈希：`39f1f4f7aa8c501f`。

## 两阶段训练

```bash
# HC 从头预训练（默认输出 checkpoints/正式概率方案/HC/）
python main.py --mode pretrain --data_root "$DATA_ROOT" --device cuda:0

# MDD 条件微调（默认加载 <checkpoint_dir>/HC/pretrain_best.pt）
python main.py --mode finetune --data_root "$DATA_ROOT" --device cuda:0

# 断点续训
python main.py --mode pretrain --data_root "$DATA_ROOT" \
  --resume checkpoints/正式概率方案/HC/pretrain_state.pt
python main.py --mode finetune --data_root "$DATA_ROOT" \
  --resume checkpoints/正式概率方案/MDD/finetune_state.pt
```

也可使用 `scripts/pretrain.sh` / `scripts/finetune.sh`：

```bash
DATA_ROOT="$DATA_ROOT" DEVICE=cuda:0 bash scripts/pretrain.sh
DATA_ROOT="$DATA_ROOT" DEVICE=cuda:0 bash scripts/finetune.sh
```

`scripts/train.sh` 支持的环境变量：

| 变量 | 作用 |
|---|---|
| `PYTHON` | Python 解释器 |
| `DATA_ROOT` | 数据根目录 |
| `DEVICE` | `cuda:0` / `cpu` |
| `CHECKPOINT_DIR` | 输出根目录 |
| `RESUME` | 续训文件路径（`*_state.pt` / `*_last.pt` / `*_best.pt`） |
| `HC_WEIGHT` | 微调起点（默认自动使用 `<CHECKPOINT_DIR>/HC/pretrain_best.pt`） |
| `EVAL_AFTER_TRAIN` | `False` 时显式传 `--no_eval_after_train` |
| `SAVE_TRAINING_STATE` | `False` 时不保存续训状态 |

### 关键训练参数

| 参数 | HC 预训练 | MDD 条件微调 |
|---|---|---|
| `batch_size` | 64 | 64 |
| `train_epochs` | 60 | 40 |
| `lr_init` | `1e-5` | `1e-5` |
| `lr_peak` | `4e-4` | `1.6e-4` |
| `lr_final` | `1e-5` | `6e-6` |
| `warmup_epochs` | 2 | 1 |
| `unfreeze_warmup_epochs` | 0 | 1 |
| `freeze_backbone_epochs` | 0 | 3 |
| `unfreeze_last_layers` | 4 | 2 |
| `backbone_lr_scale` | 1.0 | 0.15 |
| `cpm_lr_scale` | 1.0 | 0.20 |
| `patience` | 8 | 40 |

完整参数以 `configs/neurotwin.json` 为准。HC 使用全参数训练；MDD 前三轮冻结主干，第四轮解冻最后两层 TFM、整个 CPM、final norm 与 RevIN，并恢复优化器状态。

## 推理 API

```python
import torch
from model import build_model

model, config = build_model(device='cpu', mode='finetune')
history = torch.randn(2, 64, 116)  # [B,K,F]
condition = None  # 实际条件编码推理应使用 TwinSession 或字段条件字典

with torch.no_grad():
    forecast = model.forecast_horizon(history, condition=condition)  # [B,32,116]
    x = history.transpose(1, 2).unsqueeze(2)                        # [B,116,1,64]
    mean, aux = model(x, condition=condition, num_samples=24)
    # mean: [B,116,32]；aux['L']: [B,32,116,8]；aux['sigma']: [B,32,116]
    # aux['samples']: [B,24,116,32]
```

原始扫描推理使用 `inference_twin.py` 的 `TwinSession`；H1 由同一次 H32 前向截取，不存在独立单步预测头。

## 评估与分析入口

| 入口 | 用途 | 默认输出 |
|---|---|---|
| `python -m analysis.prob_eval` | 信号、FC/dFC、频谱、协方差、NLL、Energy Score、Variogram Score 与覆盖率 | `results/正式概率评估/` |
| `python -m analysis.evaluate` | 确定性均值轨迹、逐时距、FC/频谱与基线对照 | `results/正式均值评估/<队列>/` |
| `analysis.next_point_eval` | 均值评价与基线函数库 | 由调用方指定 |
| `analysis.official_inference` | 正式权重严格加载、固定划分校验与推理缓存 | 调用方中间产物目录 |
| `analysis.interpretability` | 输入归因、个体信度与可解释性分析 | `results/正式可解释与病理分析/` |
| `analysis.path_decomposition` | CPM 与振荡路径分解 | `results/正式路径分解/` |

```bash
# 概率统一评估：未指定 --hc_ckpt/--mdd_ckpt 时读取正式权重登记
python -m analysis.prob_eval --data_root "$DATA_ROOT" --out_dir results/正式概率评估

# 均值评估：未指定 --ckpt 时读取对应模式的正式权重登记
python -m analysis.evaluate --mode pretrain --data_root "$DATA_ROOT" \
  --out_dir results/正式均值评估/HC --save_arrays
python -m analysis.evaluate --mode finetune --data_root "$DATA_ROOT" \
  --out_dir results/正式均值评估/MDD --save_arrays

# 从正式均值产物生成固有特性报告与长程上限诊断
python -m analysis.rsfmri_intrinsic_eval --root results/正式均值评估
python -m analysis.long_horizon_ceiling --source_dir results/正式均值评估 \
  --out_dir results/长程上限诊断

# 机制分析默认模型名为“正式概率方案”
python -m analysis.interpretability --device cuda:0 --part attribution \
  --models "正式概率方案" --out_dir results/正式可解释与病理分析
```

- 概率评价数据路径默认取自权重内嵌配置；可通过 `--data_root` 显式覆盖，仍严格校验 `split_hash`。
- 选模指标：`0.50·metric_selection_h32 + 0.25·ES + 0.25·VS + 0.10·NLL`，越低越好。
- 聚合顺序：先按锚点计算，再被试内平均，最后跨被试等权。
- 图片只保留 PDF，表格与图片分开保存，文件命名使用中文；逐被试数组、逐被试指标和缓存放入 `中间产物/`。

## 权重与训练状态命名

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

## 基础检查

```bash
python -m pytest -q
python model.py --mode pretrain --device cpu
python model.py --mode finetune --device cpu
```

## 协作与参考

- 仓库：<https://github.com/xlongwu/NeuroTwin>
- 开发规范与协作约定见 [AGENTS.md](AGENTS.md)。
- 分析产物说明见 [results/README.md](results/README.md)。
