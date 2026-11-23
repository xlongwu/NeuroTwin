# NeuroTwin

当前保留**两份并存的正式模型**（P0 点预测 / 概率长程不确定性），共用同一架构（原 V2 多尺度相位协同）：历史功能图引导的时空 Transformer、多尺度历史状态、局部—全局频率状态和带未来时距交互的条件 CPM。输入为116 ROI、64 TR可见历史，一次输出未来32 TR。2026-11-21 起，独立测试集分析基准切换为**去数据增强基准**（P0 架构、关闭全部数据增强、清洗后固定划分续训），P0 与概率权重继续保留。

- **长程P0分段损失与主路径方案**（默认）：点预测与长程统计保真，长程采用时距分段损失（去 L1、相位不变谱约束）与振荡主路径，输出 `[B,116,32]`。
- **概率分段保真分位数回归方案（长程不确定性）**：分位数 (0.1/0.5/0.9) + 分段保真 pinball 损失（长程 H17–32 去拉平中位数的 q50 pinball，改加谱/FC/差分/相关保真），输出 `[B,116,32,3]`，长程给出校准区间（覆盖率≈名义0.8、宽度随时距增宽）且中位数统计保真接近 P0（std_ratio 0.662/0.652），2026-11-16 转正取代纯概率臂，不替换 P0。
- **去数据增强基准（当前分析基准）**：沿用 P0 结构与点预测输出 `[B,116,32]`，`noise_std`、`scale_std`、`channel_drop_prob`、`time_mask_prob` 全部为0；从官方 P0 HC best 热启动并在清洗后固定划分续训。测试集短程 MAE 与统计保真优于官方 P0，但增益混入数据清洗与续训，不能单独归因于关闭增强。

固定流程：扫描前32 TR校准 → 历史RevIN → 历史功能图与四层TFM编码（CausalTemporalAttention），同时提取多尺度历史及16/32/64 TR复数状态 → 动态查询和额外历史记忆 → 条件CPM → 未来时距因果卷积 → 振荡融合（P0 用时距依赖 alpha(h) 主路径混合，长程以FFT锚定振荡为主；概率模型用门控共同平移广播到各分位数，保持区间宽度）→ 一次反RevIN。

正式配置为 [configs/neurotwin.json](configs/neurotwin.json)（P0 点预测，默认）与 [configs/neurotwin_probabilistic.json](configs/neurotwin_probabilistic.json)（概率长程不确定性）。P0 三开关（`loss_segmented`/`long_phase_primary`/`selection_protocol=staged`）已写入默认配方。代码不再提供B/V0/V1结构、旧权重初始化或方案选择开关；未采纳的研究变体（时间Token化 patch 变体、P1-B 半自回归、概率振荡融合）的代码与 CLI 旗标已于 2026-11-16 删除，需要时从 git 历史恢复。

- [模型结构](docs/复现说明/多尺度相位模型结构.md)
- [训练、权重与运行说明](docs/复现说明/去数据增强基准实施说明.md)
- [权重命名规范](docs/复现说明/权重命名规范.md)
- [当前分析基准：去除数据增强测试集评价（2026-11-21）](docs/分析结果/去除数据增强测试集评价_20261121.md)
- [P0 实验总结（本地归档）](废弃方案与文件/results/模型优化/长程P0分段损失与主路径_20261113/说明/实验总结.md)
- [论文实验结果（20261117 四份正式权重重推理；本地归档）](废弃方案与文件/paper_results/说明/论文结果索引.md)
- [正式模型统一测试集评价（P0 + 概率；本地归档）](废弃方案与文件/docs/分析结果/正式模型测试集评价_20261116.md)
- [概率分段保真全量验证（本地归档）](废弃方案与文件/results/模型优化/概率分段保真_全量_20261116/说明/实验总结.md)
- [长程优化方向验证总结（本地归档）](废弃方案与文件/docs/分析结果/长程优化方向验证总结.md)
- [模块索引](models/README.md)

## 使用已有权重

从仓库根目录运行：

```bash
python model.py --mode pretrain --device cpu
python model.py --mode finetune --device cpu
# 概率长程不确定性模型（并存正式配置）
python model.py --mode finetune --device cpu --config configs/neurotwin_probabilistic.json
```

P0 权重目录为 `checkpoints/P0正式模型_20261114/`，概率权重目录为 `checkpoints/概率分段保真正式_20261116/`（纯概率旧权重 `废弃方案与文件/checkpoints/概率预测正式模型_20261115/` 仅作历史存档）。去数据增强基准权重位于 `checkpoints/去数据增强基准_20261121/`，通过 `analysis.evaluate --ckpt` 按权重内嵌配置加载；其 SHA256 不属于默认 P0 配置登记值，`model.py` 的严格哈希核对不适用。默认严格加载所选配置的HC/MDD EMA best，并核对SHA256、配置及全部参数键。P0 的 HC best 为第150轮、MDD best 为第2轮（staged 选模，MDD 22轮早停）；概率模型 HC/MDD best 均为第150轮。已完成测试集评价（见上方链接）。

```python
import torch
from model import build_model

model, config = build_model(device='cpu', mode='finetune')
# 概率模型：build_model(device='cpu', mode='finetune',
#                     config_path='configs/neurotwin_probabilistic.json')
# history: [B,64,116]，按扫描前32 TR固定校准。
# condition：使用该权重训练统计量编码的字段张量。
with torch.no_grad():
    prediction = model.forecast_horizon(history, condition=condition)  # P0 [B,32,116]；概率 [B,32,116,3]
```

原始扫描和字段表推理使用 `inference_twin.py` 的 `TwinSession`；H1由同一次H32前向截取，不存在独立单步预测头。

## 训练与评价

```bash
# HC：从现有V2 HC best热启动，新建输出目录，不覆盖已有训练。
DEVICE=cuda:0 bash scripts/pretrain.sh

# MDD：从当前V2 HC best开始；若要使用新HC，显式传入其实际路径。
DEVICE=cuda:0 bash scripts/finetune.sh

# 显式评价验证集；不会默认自动评价测试集。
python -m analysis.evaluate --mode finetune --splits val --device cuda:0 \
  --out_dir results/模型优化/当前V2验证评价 --save_arrays
```

训练入口 `main.py` 的算法配置只读取默认的 `configs/neurotwin.json`，没有 `MODEL_CONFIG`、`--model_config` 或结构开关（正式概率臂经 `--probabilistic True --long_phase_primary False --probabilistic_fidelity True` 门控）；加载入口 `model.py` 用 `--config` 选择正式配置。两阶段默认使用 `data/subject_split_pretrain.json`、`data/subject_split_finetune.json` 固定划分。训练默认EMA=0.995并记录原始权重/EMA两遍验证，按EMA验证的 staged 分段指标（0.5·MAE_h1_8+0.3·MAE_h9_16+0.2·(1−PSD_h17_32)+0.15·(1−PCC_h1_8)）选择best，训练结束不自动运行测试集。

## 基础检查

```bash
# 全量测试（pytest.ini 已排除 pywt 缺失的两个分解模块；归档目录不参与收集）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q

# 或按模块抽查
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_model_config.py tests/test_probabilistic_config.py tests/test_probabilistic.py \
  tests/test_tfm.py tests/test_multiscale_phase.py \
  tests/test_long_horizon_phase.py tests/test_forecast_fidelity_loss.py \
  tests/test_train_optim_scheduler.py tests/test_training_scripts_contract.py \
  tests/test_evaluation_report.py
bash -n scripts/train.sh scripts/pretrain.sh scripts/finetune.sh
```

历史实验报告保留其原始数字和来源，用于追溯，不再作为可执行的模型配置或旧模型加载入口。无关分析、数据与用户已有改动不参与本次收敛。

旧方案、旧权重、历史分析、专属测试和审查/复现代码统一归档于本地 `废弃方案与文件/`（见其中 归档说明.md 与 归档清单.csv）。该目录经 `.gitignore` 排除、**不入库**：新克隆环境不含归档，指向归档的链接仅在本地有效，依赖存档配置的测试自动跳过。默认 pytest 只收集 `tests/`，不运行归档测试。
