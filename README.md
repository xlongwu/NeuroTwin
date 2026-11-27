# NeuroTwin

> 面向静息态 fMRI 的脑数字孪生模型：以 116 个 AAL ROI 的 64 TR 可见历史预测未来 32 TR 脑活动。

输入为 `[B, 64, 116]`（TR=2 秒，扫描最早 32 TR 固定校准 + 历史窗口 RevIN），主干为历史功能图引导的时空 Transformer（四层 `CausalTemporalAttention`）、多尺度因果卷积历史编码、基于 `Δt=TR` 参数化的可学习 Slow-4/Slow-5 复指数高斯小波基底、动态条件 CPM、未来时距因果卷积与时距依赖振荡主路径，一次前向输出 `[B, 32, 116]`。

## 正式路线（两阶段 B2 概率预测方案）

本项目唯一保留的训练与推理路线为**不采用数据增强的两阶段 B2 概率预测方案**：

1. **阶段一（HC 预训练）**：在 HC 队列上使用人口学三字段条件（`hc3` / `demo`）从头训练，输出 `HC/pretrain_best.pt`。
2. **阶段二（MDD 条件微调）**：从阶段一 HC 权重迁移并继承共享人口学统计量，在 MDD 队列上扩展至八字段条件（`mdd8` / `cat`）微调，输出 `MDD/finetune_best.pt`。

固定数据流与训练口径：关闭全部波形级数据增强；校准 → 历史 RevIN → 历史功能图与四层 TFM 编码 → 多尺度历史与 `Δt=TR` 可学习 Slow-4/Slow-5 复指数高斯小波状态 → 动态查询 → 条件 CPM → 未来时距因果卷积 → `alpha(h)` 振荡主路径融合 → 逐时距低秩空间协方差头（$r=8$ + 平稳 AR(1) 跨时距潜变量）；损失采用 A3 七项平滑时距加权损失 + FP32 Woodbury 精确高斯 NLL + 固定采样 $S=24$ 重参数化 Energy Score / Variogram Score；验证集按 `metric_selection_prob` 联合选模。

| 角色 | 登记状态 | 输出 | 说明 |
|---|---|---|---|
| **HC 预训练** | 待完整数据 B2 训练后登记 | 均值 `[B,32,116]` + `(L, sigma)` / 采样 | 从头预训练，输出 `HC/pretrain_best.pt` |
| **MDD 条件微调** | 待完整数据 B2 训练后登记 | 均值 `[B,32,116]` + `(L, sigma)` / 采样 | 待完整数据 B2 训练后登记正式权重与 SHA256 |

## 目录结构

```text
configs/            唯一正式配置（configs/neurotwin.json）
model.py            配置加载、模型构建、SHA256 与权重严格核对
main.py             唯一训练入口（HC 预训练 → MDD 条件微调，无数据增强）
inference_twin.py   原始扫描与字段表推理（TwinSession）
models/             主干模块（TFM、多尺度、相位、图先验、条件编码）
train/              分段损失、优化器、训练状态与评估指标
analysis/           评价、机制分析与可解释性模块
scripts/            train.sh / pretrain.sh / finetune.sh
tests/              pytest 测试
results/            数据分析产物
checkpoints/        模型权重目录
```

## 环境与依赖

- Python 3.11（当前 Linux 环境可使用 `/home/user/anaconda3/bin/python`）
- PyTorch（CUDA 版；CPU 可加载与推理，训练建议 GPU）
- `numpy`、`pandas`、`scipy`、`scikit-learn`、`matplotlib`、`tensorboard`、`tqdm`

仓库未提供 `requirements.txt`，请按实际环境安装。

## 快速开始

```bash
# 1. 指定数据根目录（configs/neurotwin.json 默认为 data/，Linux 全量数据可设为 /home/user/Neurotwin_data）
export DATA_ROOT=/path/to/Neurotwin_data

# 2. 核对本地 B2 权重配置契约（完整数据正式权重尚未登记时需显式指定 --ckpt 与 --no_verify_hash）
python model.py --mode finetune --ckpt checkpoints/B2两阶段概率方案/MDD/finetune_best.pt --no_verify_hash --device cpu

# 3. 最小推理（显式指定 --checkpoint）
python inference_twin.py --checkpoint checkpoints/B2两阶段概率方案/MDD/finetune_best.pt \
  --raw "$DATA_ROOT/AAL116_data/Data/MDD/<被试文件>.npz" \
  --subject_id <被试ID> --mode finetune --horizon 32 --device cuda:0 \
  --data_root "$DATA_ROOT" \
  --out_npz results/neurotwin_prediction.npz
```

`model.py` 会校验配置指纹、SHA256 与全部参数键；任一不一致直接报错，不静默跳过。

## 数据准备

数据根目录（`--data_root`，默认 `data/`，协作约定全量数据目录为 `/home/user/Neurotwin_data`）需包含：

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

## 使用说明

### 两阶段训练（无数据增强）

```bash
# 阶段一：HC 从头预训练（输出 checkpoints/B2两阶段概率方案/HC/pretrain_best.pt）
python main.py --mode pretrain --data_root /path/to/Neurotwin_data --device cuda:0

# 阶段二：MDD 条件微调（默认加载 checkpoints/B2两阶段概率方案/HC/pretrain_best.pt）
python main.py --mode finetune --data_root /path/to/Neurotwin_data --device cuda:0

# 断点续训：指定已有训练状态（*_state.pt）或权重文件（*_last.pt / *_best.pt），继续训至最大 epoch 或早停
python main.py --mode pretrain --data_root /path/to/Neurotwin_data --resume checkpoints/B2两阶段概率方案/HC/pretrain_state.pt
python main.py --mode finetune --data_root /path/to/Neurotwin_data --resume checkpoints/B2两阶段概率方案/MDD/finetune_last.pt
```

也可使用 `scripts/pretrain.sh` / `scripts/finetune.sh`：

```bash
DATA_ROOT=/path/to/Neurotwin_data DEVICE=cuda:0 bash scripts/pretrain.sh
DATA_ROOT=/path/to/Neurotwin_data DEVICE=cuda:0 bash scripts/finetune.sh
```

`scripts/train.sh` 支持的环境变量：

| 变量 | 作用 |
|---|---|
| `PYTHON` | Python 解释器 |
| `DATA_ROOT` | 数据根目录 |
| `DEVICE` | `cuda:0` / `cpu` |
| `CHECKPOINT_DIR` | 输出根目录 |
| `RESUME` | 断点续训文件路径（`*_state.pt` / `*_last.pt` / `*_best.pt`） |
| `HC_WEIGHT` | 微调起点（默认自动使用 `<CHECKPOINT_DIR>/HC/pretrain_best.pt`） |
| `EVAL_AFTER_TRAIN` | `False` 时显式传 `--no_eval_after_train`（默认配置本身已关闭自动评价） |
| `SAVE_TRAINING_STATE` | `False` 时不保存续训状态 |

### 关键参数

| 参数 | 默认值（`configs/neurotwin.json`） | 含义 |
|---|---|---|
| `num_rois` | 116 | AAL ROI 数 |
| `context_min` / `context_max` | 64 / 64 | 可见历史长度（固定） |
| `cpm_horizon` | 32 | 预测时距（固定） |
| `calibration_length` | 32 | 扫描前缀校准 TR 数 |
| `tfm_layers` / `tfm_heads` | 4 / 4 | Transformer 层数与头数 |
| `tfm_dim` | 256 | 隐藏维度 |
| `batch_size` | 64 | 训练批大小 |
| `train_epochs` | 60（pretrain）/ 40（finetune） | 训练轮数 |
| `lr_init` / `lr_final` | 1e-5 / 1e-5（pretrain）；1e-5 / 6e-6（finetune） | 初始与最终学习率 |
| `lr_peak` | 4e-4（pretrain）/ 1.6e-4（finetune） | 峰值学习率 |
| `warmup_epochs` | 2（pretrain）/ 1（finetune） | 全局线性 warmup 轮数 |
| `unfreeze_warmup_epochs` | 0（pretrain）/ 1（finetune） | MDD 主干解冻后的局部 warmup 轮数 |
| `ema_decay` | 0.99 | EMA 衰减 |
| `patience` | 8 | 早停耐心值 |
| `lambda_fc` / `lambda_freq` / `lambda_dfc` | 0.10 / 0.05 / 0.08 | 64 TR FC、复合频域与滑窗 dFC 初始损失权重 |

完整参数以 `configs/neurotwin.json` 为准。

### 推理 API

```python
import torch
from model import build_model

model, config = build_model(device='cpu', mode='finetune')
# history: [B,64,116]，按扫描前 32 TR 固定校准
with torch.no_grad():
    prediction = model.forecast_horizon(history, condition=condition)  # [B,32,116]
```

原始扫描推理使用 `inference_twin.py` 的 `TwinSession`；H1 由同一次 H32 前向截取，不存在独立单步预测头。

## 评估与权重命名

```bash
# 两阶段信号、功能连接、频谱与概率校准统一评估（输出 表格/、图片/*.pdf、说明/）
python -m analysis.prob_eval \
  --hc_ckpt checkpoints/B2两阶段概率方案/HC/pretrain_best.pt \
  --mdd_ckpt checkpoints/B2两阶段概率方案/MDD/finetune_best.pt \
  --data_root /path/to/Neurotwin_data \
  --out_dir results/B2概率评估
```

- 评价数据路径默认取自权重内嵌配置；跨平台迁移时会自动按当前配置的 `data_root` 解析，也可通过 `--data_root` 显式覆盖（仍严格校验 `split_hash`）。
- 选模指标（`metric_selection_prob`，越低越好）：`0.50·metric_selection_h32 + 0.25·ES + 0.25·VS + 0.10·NLL`。
- 聚合顺序：先按锚点计算，再被试内平均，最后跨被试等权。

权重与训练状态命名：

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
python -m pytest --ignore=tests/test_condition_injection.py -q
python model.py --mode finetune --ckpt checkpoints/B2两阶段概率方案/MDD/finetune_best.pt --no_verify_hash --device cpu
```

## 协作与参考

- 仓库：<https://github.com/xlongwu/NeuroTwin>
- 开发规范与协作约定见 [AGENTS.md](AGENTS.md)。
