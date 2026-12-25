# NeuroTwin

> 面向静息态 fMRI 的脑数字孪生模型：以 116 个 AAL ROI 的 64 TR 可见历史预测未来 32 TR 脑活动。

输入为 `[B,64,116]`（TR=2 秒，扫描最早 32 TR 固定校准 + 历史窗口 RevIN），输出未来 32 TR，即 64 秒。主干为有符号历史功能图偏置引导的时空 Transformer、多尺度因果卷积历史编码、基于 `Δt=TR` 的可学习 Slow-4/Slow-5 复指数高斯小波基底（含物理谱摘要输出）、动态条件 CPM（1 层交叉注意力 Prelude + 3 轮带时距自适应图门控的共享时空分解 Loop Core）与 `alpha(h)` 振荡主路径融合；概率头输出逐时距低秩空间协方差和条件平稳复 AR(1) 阻尼振子潜变量。

## 正式方案：局域复振子与共享阻尼校准方案（保留基础概率基线）

当前正式定型方案为 **局域复振子与共享阻尼校准方案**（配置名 `neurotwin_local_osc_calibrated`，历史归档代号 `NeuroTwin V9` / `A-E3-Cal`），配置见 [configs/experiments/local_osc_calibrated.json](configs/experiments/local_osc_calibrated.json)，正式说明见 [docs/方案计划/局域复振子与共享阻尼校准正式方案.md](docs/方案计划/局域复振子与共享阻尼校准正式方案.md)。在基础无数据增强两阶段概率预测框架上新增三项冻结组件：

1. **精确两帧联合对数评分（PLS）**：`lambda_pls=0.5`，`use_lcr=false`，拟合 lag `1/2/4`，留出 lag `3/5/8`。
2. **ROI 级局域复阻尼振荡核**：`use_local_osc=true`，`local_freq_init_hz=0.045`（仅增 `116` 个静态频率参数）。
3. **固定训练集参考共享阻尼校准**：`remove_mean_neg`，`alpha=0.0`，按权重强制绑定对应训练集参考（`HC→HC-train`、`MDD→MDD-train`；`validate_shared_damping_binding` 严格校验 SHA256、`split_hash`、`max_rho` 与 `base_rho_z_logits`）。

| 模型方案 / 角色 | 登记状态 | 权重 / 参考路径（本地归档路径） | best 轮次 | SHA256（前 12 位） |
|---|---|---|---:|---|
| **局域复振子校准版 HC 预训练**（主） | 已登记 | `checkpoints/NeuroTwin_V9/HC/pretrain_best.pt` | 60 | `9ed371aa7a1b` |
| **局域复振子校准版 MDD 微调**（主） | 已登记 | `checkpoints/NeuroTwin_V9/MDD/finetune_best.pt` | 40 | `7eddc0e56b1e` |
| **共享阻尼校准参考** | 已登记 | `checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json` | — | `dbd059181fff` |
| **基础概率基线 HC 预训练**（保留） | 保留 | `checkpoints/正式概率方案/HC/pretrain_best.pt` | 60 | 见 `configs/neurotwin.json` |
| **基础概率基线 MDD 微调**（保留） | 保留 | `checkpoints/正式概率方案/MDD/finetune_best.pt` | 40 | 见 `configs/neurotwin.json` |

主权重、复核种子及分析输入在本地单独保存。目录与五模型复评命令见 [局域复振子与共享阻尼校准正式方案](docs/方案计划/局域复振子与共享阻尼校准正式方案.md#五复现命令)。

### 局域复振子校准版 vs 基础概率基线统一独立测试集核心八指标（FP32，S=24，`sample_seed=20261010`）

完整评估表与配对检验见 [results/NeuroTwin_V9_最终验证/统一性能评估/](results/NeuroTwin_V9_最终验证/统一性能评估/)：

| 队列 | 模型 | MAE ↓ | RMSE ↓ | Temporal PCC ↑ | Mean FC64 ↑ | Mean PSD (H1–32) ↑ | Sample PSD (H1–32) ↑ | CRPS ↓ | ES ↓ | VS ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HC** (218) | 基础概率基线 | 0.74843 | 1.02060 | 0.52572 | 0.88233 | 0.54859 | 0.51663 | 0.53397 | 0.66785 | 0.17714 |
| **HC** (218) | **局域复振子校准版** | **0.73970** | **1.01077** | **0.53913** | **0.88460** | **0.55595** | **0.54447** | **0.52746** | **0.65997** | **0.17487** |
| **MDD** (251) | 基础概率基线 | 0.73491 | 1.00517 | 0.53365 | 0.88056 | 0.55392 | 0.52547 | 0.52460 | 0.65773 | 0.17545 |
| **MDD** (251) | **局域复振子校准版** | **0.72748** | **0.99716** | **0.54440** | **0.88259** | **0.55981** | **0.54675** | **0.51888** | **0.65047** | **0.17349** |

> *评估精度说明*：早期 `results/正式概率评估_20261213/` 中的基线指标（如 HC MAE `0.74993` / NLL `0.82155`）由 `analysis/prob_eval.py` 在权重默认的 `amp=True`（FP16）下产生；统一评估（`analysis/unified_prob_benchmark.py`）对所有模型统一使用精确 **FP32**。论文主表统一采用 FP32 统一评估口径。

## 基础概率基线说明

本项目基础概率基线（历史代号 `V8`）为**无数据增强两阶段概率预测方案**：

1. **HC 预训练**：在 HC 队列上使用人口学三字段条件（`hc3` / `demo`）从头训练。
2. **MDD 条件微调**：从 HC 权重迁移并继承共享人口学统计量，在 MDD 队列上扩展至八字段条件（`mdd8` / `cat`）微调。

固定数据流与训练口径：关闭全部波形级数据增强；校准 → 历史 RevIN → 有符号历史功能图偏置与四层 TFM 编码 → 多尺度历史与可学习小波状态/物理谱摘要 → 动态查询 → 条件 CPM Prelude（1 层）→ 3 轮时距自适应图门控共享时空分解 Loop Core（未来因果时间注意力 + 有符号图引导跨 ROI 注意力 + 输入锚定）→ `alpha(h)` 振荡主路径融合 → 逐时距低秩空间协方差头（`r=8` + 小波与临床条件调制的平稳复 AR(1) 阻尼振子，频率上界 `0.15 Hz`）。损失采用均值/协方差双解耦保真损失（均值守短中程 `rec/delta/corr/local_corr/freq_short`，`delta_far_floor=0.05`；同时阻断 `mu/L/sigma` 梯度的 `S_sub=6` 重参数采样轨承载长程 `PSD/BandPower/FC64/dFC`）+ Ouro 式循环深监督（`lambda_loop_ds=0.25`）+ FP32 Woodbury 精确高斯 NLL（`lambda_nll=0.5`）+ 固定采样 `S=24` 重参数化 Energy Score / Variogram Score；验证集按采样轨长程 `metric_selection_prob` 联合选模。

| 角色 | 登记状态 | 正式权重 | best 轮次 |
|---|---|---|---|
| **HC 预训练** | 已登记 | `checkpoints/正式概率方案/HC/pretrain_best.pt` | 60 |
| **MDD 条件微调** | 已登记 | `checkpoints/正式概率方案/MDD/finetune_best.pt` | 40 |

正式权重的路径、SHA256 与轮次统一登记在 `configs/neurotwin.json`；正式权重和评价产物只保留本地，不随 Git 推送。

### 独立测试集基线指标（2026-12-13）

完整评估报表、配对检验表与 PDF 图件见 `results/正式概率评估_20261213/`（`S=24`，`sample_seed=20261010`）：

| 队列 | 被试/锚点 | H1 MAE | MAE (H1–8 / H1–32) | Gaussian NLL | Energy Score | Mahalanobis Ratio | 90% 高斯 / 经验覆盖率 | 空间 Cov 非对角 PCC | `sample_fc64_pcc` | `sample_psd_shape_pcc_h17_32` | `sample_band_slow4_error` | `residual_acf1_error` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HC** | 218 / 1744 | 0.0185 | 0.3624 / 0.7499 | 0.8216 | 0.6690 | 0.9909 | 0.8986 / 0.8341 | 0.9199 | 0.8268 | 0.5236 | 0.2118 | 0.2445 |
| **MDD** | 251 / 2008 | 0.0164 | 0.3483 / 0.7371 | 0.8178 | 0.6598 | 1.0046 | 0.8964 / 0.8314 | 0.9159 | 0.8223 | 0.5432 | 0.2072 | 0.2091 |

## 模型结构（ASCII）

```text
原始输入 x [B, 116, 1, 64] (来自最早 32 TR 固定校准后历史窗口, TR = 2.0 s)
   │
   ▼
BrainRevIN(norm) ──► x_grid [B, 116, 64] & channel_scale [B, 116] (同时缓存 norm_stats)
   │
   ├──────────────────────────────┬───────────────────────────────────────┐
   ▼                              ▼                                       ▼
有符号历史图 & 软结构先验       四层时空编码主干                        历史多尺度与可学习小波分支
FC_signed [B,116,116]          TemporalPatchEmbed(patch=8 → P=8)       MultiScaleEncoder (d=1,2,4,8, C=64)
   │                              │                                       └─► state [B, 116, 256]
   ▼                              ▼                                    LocalGlobalPhaseForecast (modes=13, Δt=TR)
SoftAnatomicalPrior            4 × TFMEncoderBlock                        ├─► phase_features [B, 116, 256]
(|FC_signed|, rank=12,         (CausalTemporalAttn                        ├─► oscillation    [B, 116, 32]
 delta_a=True, Sinkhorn=64)     + SCGuidedROIAttn[β·log(A_eff)+β_sign·FC] ├─► gate           [B, 116, 1]
   │                            + FFN(4×)) → RMSNorm                      └─► spectral_summary [B, 45]
   ▼                              │
A_eff [B, 116, 116]               ▼
   │                           context [B, 116, 8, 256]
   │                              │
   └──────────────┬───────────────┴───────────────┬───────────────────────┘
                  ▼                               ▼
           条件编码与 FiLM                    DynamicForecastAdapter
   hc3/demo 或 mdd8/cat (+Delta MLP)      (context, roi_embed, state, phase_features)
           └─► cond [B, 32]                       │
                  │                               ▼
                  └─────────────► CPMHorizonHead (e^ROI + e^horizon + delta + FiLM)
                                    │
                                    ▼
                           1 × CrossAttn Prelude ──► Z^(0) [B, 116, 32, 256]
                                    │
                                    ▼
                        SpatiotemporalLoopCore (K=3 轮共享注意力/FFN权重)
                        ├─ 每步独立: anchor_proj 门控 + loop_embed + 3×RMSNorm + γ
                        ├─ 未来因果时间注意力 CausalTemporalAttention
                        └─ 有符号图引导空间交互 (β_k·2σ(graph_horizon_logits)·log(A_eff) + β_sign_k·FC_signed)
                                    │
            ┌───────────────────────┴───────────────────────┐
            ▼ (idx = 0, 1 训练期 Ouro 深监督)               ▼ (末步 idx = 2)
   loop_preds (2 路) ──► 融合 + BrainRevIN(denorm)    future_features [B, 116, 32, 256] ──► out_proj
                                                            │                                  │
                                                            ▼                                  ▼
                                                  HorizonLowRankCovHead              cpm_raw [B, 116, 32]
                                                  ├─ factor/diag_proj × scale                  │
                                                  │    └─► L [B,32,116,8], sigma [B,32,116]    │
                                                  └─ [global(256), cond(32), spec(45)]         ▼
                                                       └─► 零初值 CondNet(1.5·tanh)   α(h)·cpm_raw + (1-α(h))·osc + gate·osc
                                                           └─► ρ_z, freq_z(≤0.15Hz), ρ_u       │
                                                                    │                          ▼
                                                                    │              BrainRevIN(denorm) ──► mu [B, 116, 32]
                                                                    └──────────┬───────────────┘
                                                                               ▼
                                                           reparameterized_complex_ar1_sample (2D 平稳复旋转振子)
                                                           ├─► samples          [B, 24, 116, 32]  (用于 ES / VS / 评估)
                                                           └─► samples_fidelity [B,  6, 116, 32]  (阻断 mu/L/sigma 梯度)
```

| 规格项 | 当前正式配置 |
|---|---|
| 输入 / 输出尺寸 | 历史 `[B, 116, 1, 64]`（TR=2.0 s，最早 32 TR 校准） → 均值 `mu [B, 116, 32]` + 采样 `samples [B, 24, 116, 32]` |
| 主干与解码器 | `tfm_dim=256`、`tfm_layers=4`、`tfm_heads=4`、`patch_len=8`、`cpm_layers=1`、`cpm_loop_steps=3`、`loop_ff_ratio=4` |
| 图与多尺度/小波 | `sc_prior_rank=12`、`sc_sinkhorn_iters=64`、`multiscale_channels=64`、`phase_modes=13`（`spectral_summary_dim=45`） |
| 概率协方差头 | `cov_rank=8`、`max_rho=0.98`、`min_sigma=1e-3`、`temporal_freq_max_hz=0.15 Hz`（复 AR(1) 阻尼振子） |
| 参数量与版本 | HC 预训练 **`6,795,892`**；MDD 微调 **`6,806,612`**；权重格式 `ARCH_VERSION=8` |

## 损失函数与选模口径

总训练目标由双解耦保真损失、FP32 Woodbury 精确高斯 NLL、联合概率分布恰当评分（ES / VS）与 Ouro 式循环深监督五项组成：

$$
\mathcal{L} = \lambda_{\text{fid}}\mathcal{L}_{\text{fid}} + \lambda_{\text{nll}}\mathcal{L}_{\text{NLL}} + \lambda_{\text{es}}\mathcal{L}_{\text{ES}} + \lambda_{\text{vs}}\mathcal{L}_{\text{VS}} + \lambda_{\text{loop}}\mathcal{L}_{\text{loop\_ds}},
$$

正式损失超参为 $\lambda_{\text{fid}}=1.0$、$\lambda_{\text{nll}}=0.5$、$\lambda_{\text{es}}=1.0$、$\lambda_{\text{vs}}=1.0$、$\lambda_{\text{loop}}=0.25$（仅在训练期由 2 路中间 `loop_preds` 以线性权重 $1/3, 2/3$ 提供 `mean_only=True, detach_uncertainty=True` 深监督）。

### 双解耦梯度路由分工

| 监督对象 | 接入损失项 | 关键设计细节与权重 |
|---|---|---|
| **均值轨 `mu`** | `rec`、`delta`、`corr`、`local_corr`、`freq_short` + `NLL` + `ES` + `VS` + `loop_ds` | 短中程保真由 Kendall 同方差不确定性自动加权（$\log\sigma^2 \in [-4, 4]$）：`rec` 按 `smooth_rec_weights` 在 H16 后衰减；`delta` 按 `smooth_delta_weights(far_floor=0.05)` 弱化远端单步拉扯；`corr` 限 H1–16；`local_corr` 限 8-TR 窗（步长 4，覆盖 H1–16）；`freq_short` 限 H1–16 复数 rFFT |
| **空间协方差 `(L, sigma)`** | Woodbury `NLL` + `ES` + `VS` | **不接收**采样轨长程保真损失梯度（由 `samples_fidelity` 显式 `.detach()` 隔离），保持精确高斯校准（`Mahalanobis Ratio ≈ 1.00`，`90%` 高斯覆盖率 `≈ 0.90`） |
| **复 AR(1) 核与小波条件** | `samples_fidelity`（`S_sub=6`，同时阻断 `mu/L/sigma` 梯度）承载 `fc`、`dfc`、`freq` 长程项 + `VS_temporal` | `fc` 为 64 TR（历史 32 + 未来 32）拼接 FC MSE + `0.5·(1 - FC_PCC)`；`dfc` 为窗长 8 / 步长 4 滑窗边拓扑 MSE + `0.5·var_l1`；`freq` 长程项为 `2·stat_psd + 2·psd_long(H17–32) + 2·band_relative_power_l1(Slow-5/4/Mid/High)`；在 `mu/L/sigma` 阻断下专职驱动 $(\rho_z, f_z, \rho_u)$、零初值 `temporal_cond_net` 与小波 `freq_logits` |

### 验证集联合选模公式

验证阶段固定使用 `num_samples=24`、`sample_seed=20261010`，长程 PSD / FC / dFC 均取采样轨迹平均值（`sample_*`）：

$$
\begin{aligned}
\text{metric\_selection\_h32} &= 0.40 \cdot \text{MAE}_{1:8} + 0.20 \cdot \text{MAE}_{9:16} + 0.15 \cdot (1 - \text{sample\_PSD\_PCC}_{17:32}) \\
&\quad + 0.10 \cdot (1 - \text{Temporal\_PCC}_{1:8}) + 0.15 \cdot (1 - \text{sample\_FC64\_PCC}) \\
&\quad + 0.10 \cdot (1 - \text{sample\_dFC\_Pattern\_PCC}) + 0.05 \cdot |1 - \text{sample\_dFC\_VarRatio}|, \\
\text{metric\_selection\_prob} &= 0.50 \cdot \text{metric\_selection\_h32} + 0.25 \cdot \text{ES} + 0.25 \cdot \text{VS} + 0.10 \cdot \text{NLL}.
\end{aligned}
$$

以 `metric_selection_prob` 最小选取 EMA best 权重保存。

## 目录结构

```text
configs/            基础概率基线配置（configs/neurotwin.json）与局域复振子校准配置（configs/experiments/local_osc_calibrated.json）
model.py            配置加载（含旧配置路径兼容）、模型构建、SHA256 与权重严格核对
main.py             唯一训练入口（支持基础概率基线与局域复振子方案两阶段训练：HC 预训练 → MDD 条件微调）
inference_twin.py   原始扫描与字段表推理（TwinSession，支持 --config 切换注册权重）
models/             主干、多尺度、相位、图先验、条件、概率与共享阻尼校准模块
train/              保真损失、概率损失、精确 PLS 评分、优化器、训练状态与评价指标
analysis/           概率评估、统一 FP32 基准评测与校准参考生成、均值评估、机制与病理分析
scripts/            pretrain.sh / finetune.sh / train.sh / run_multiseed_replication.sh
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
  --checkpoint checkpoints/正式概率方案/MDD/finetune_best.pt \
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

### 局域复振子与共享阻尼校准方案（正式版）

```bash
# 1. HC 从头预训练（默认输出 checkpoints/NeuroTwin_V9/HC/）
python main.py --config configs/experiments/local_osc_calibrated.json --mode pretrain \
  --data_root "$DATA_ROOT" --device cuda:0

# 2. MDD 条件微调（默认加载 checkpoints/NeuroTwin_V9/HC/pretrain_best.pt）
python main.py --config configs/experiments/local_osc_calibrated.json --mode finetune \
  --data_root "$DATA_ROOT" --device cuda:0

# 3. 基于训练集生成并固化共享阻尼校准参考（禁止使用 val/test）
python -m analysis.shared_damping_train_ref \
  --hc_ckpt checkpoints/NeuroTwin_V9/HC/pretrain_best.pt \
  --mdd_ckpt checkpoints/NeuroTwin_V9/MDD/finetune_best.pt \
  --data_root "$DATA_ROOT" --device cuda:0

# 也可通过脚本入口训练或串行复核多种子（2025/2026）
CONFIG=configs/experiments/local_osc_calibrated.json DATA_ROOT="$DATA_ROOT" DEVICE=cuda:0 bash scripts/pretrain.sh
CONFIG=configs/experiments/local_osc_calibrated.json DATA_ROOT="$DATA_ROOT" DEVICE=cuda:0 bash scripts/finetune.sh
DATA_ROOT="$DATA_ROOT" DEVICE=cuda:0 bash scripts/run_multiseed_replication.sh
```

### 基础概率基线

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
| `CONFIG` | 配置 JSON（未设时默认 `configs/neurotwin.json`；局域复振子校准版设为 `configs/experiments/local_osc_calibrated.json`） |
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

完整参数以 `configs/neurotwin.json` 为准。

### 训练策略与工程约定

- **两阶段迁移与渐进解冻**：
  1. HC 从头全参数训练 60 轮，`patience=8`，保存 `hc3/demo` 条件统计量快照。
  2. MDD 微调仅由 `load_initial_weights` 严格同键复制共享参数并继承 `Sex/Age/education` 统计量，仅随机初始化新增 5 项临床特征编码（`mdd8/cat` + Delta MLP）；第 1–3 轮冻结编码器与 `cpm_head`（`backbone_lr_scale=0.15`、`cpm_lr_scale=0.20`），仅训练条件分支、多尺度/小波预测适配器与概率协方差头；第 4 轮解冻 `blocks` 末 2 层、`cpm_head`、`final_norm` 与 `rev_norm`，并保留已有参数组 AdamW 一/二阶矩状态与执行 1 轮局部线性 warmup。
- **优化器与 `weight_decay` 豁免**：使用 `AdamW(betas=(0.9, 0.95), weight_decay=0.01)` 分 5 组（`encoder`、`cpm`、`condition`、`prediction`、`probabilistic`）加 `loss_uncertainty`；所有 1D 标量/偏置/Norm 权重以及 `.beta_steps`、`.beta_sign`、`.beta_sign_steps`、`.graph_horizon_logits`、`.gamma_*`、`.anchor_gates`、`.loop_embed`、`.loop_cond_scale` 与不确定性 `log_variances` 均免除 weight decay（`0.0`）。
- **调度、数值精度与 EMA**：按 optimizer step 推进的线性 warmup + 相对余弦退火（每组独立退火至各自峰值的 `lr_final / lr_peak`）；开启 CUDA AMP + TF32、`grad_clip=1.0`，验证与正式权重保存使用 `ModelEMA(decay=0.99)`。
- **四路独立随机流隔离**：训练脚本强制核验 `--seed`（`2024`）、`--sampling_seed`（`20261009`）、`--cond_dropout_seed`（`20261008`）与 `--sample_seed`（`20261010`）两两不同，防止数据划分、窗口采样、条件失活与概率重参数共用随机数流。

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
| `python -m analysis.mechanism_audit` | 冻结内部参数、时距置换、跨权重评测、CKA 与跨站点探针 | `results/V8机制与可解释性分析/` |
| `python -m analysis.demographic_counterfactual` | 固定历史的年龄、性别、教育反事实扫描 | `results/V8机制与可解释性分析/` |
| `python -m analysis.horizon_spectral_attribution` | Q1 时距–频带算子分解、置换与系综 DMD/AR(1) 对齐 | `results/V8机制与可解释性分析/` |
| `python -m analysis.trait_state_fingerprint` | Q2 三层级个体指纹、群体均值替换、特质–状态分解与时间尺度层级 | `results/V8机制与可解释性分析/` |
| `python -m analysis.normative_summary_report` | Q3 常模/时间尺度/稳定谱汇总主表 | `results/V8机制与可解释性分析/` |
| `python -m analysis.structured_perturbation_audit` | Q4.1 网络/频带剂量扰动审计与空间组织检验 | `results/V8机制与可解释性分析/` |
| `python -m analysis.normative_shift_perturbation` | Q4.2 面向 HC 常模流形的扰动方向投影 | `results/V8机制与可解释性分析/` |
| `python -m analysis.dynamics_geometry --stage stability` | Q3.2 短程 NPI 响应矩阵稳定谱特征值审计 | `results/V8机制与可解释性分析/表格/` |
| `python -m analysis.plots.plot_interpretability_main` | 冻结模型可解释性分析四张多面板英文 PDF 主图（Times New Roman 加粗 14pt） | `results/V8机制与可解释性分析/图片/` |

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

冻结模型机制与可解释性分析的完整复现命令、结果和边界见 [冻结模型可解释性分析方案](docs/方案计划/冻结模型可解释性分析方案.md) 与 [可解释性分析报告](results/V8机制与可解释性分析/说明/可解释性分析1217报告.md)。

```bash
# 冻结模型可解释性分析（示例：$DATA_ROOT 指向外部 Neurotwin_data 根目录）
python -m analysis.horizon_spectral_attribution --data_root "$DATA_ROOT" \
  --out_dir results/V8机制与可解释性分析 --subjects_per_cell 4 --anchors 0 4
python -m analysis.trait_state_fingerprint --data_root "$DATA_ROOT" \
  --out_dir results/V8机制与可解释性分析 --subjects 48
python -m analysis.structured_perturbation_audit --data_root "$DATA_ROOT" \
  --out_dir results/V8机制与可解释性分析 --subjects_per_cell 3
python -m analysis.normative_shift_perturbation --data_root "$DATA_ROOT" \
  --out_dir results/V8机制与可解释性分析 --subjects_per_cell 3 --pca_rank 32
python -m analysis.normative_summary_report --data_root "$DATA_ROOT" \
  --out_dir results/V8机制与可解释性分析
python -m analysis.plots.plot_interpretability_main --data_root "$DATA_ROOT" \
  --out_dir results/V8机制与可解释性分析
```

- 概率评价数据路径默认取自权重内嵌配置；可通过 `--data_root` 显式覆盖，仍严格校验 `split_hash`。
- 选模指标：`0.50·metric_selection_h32 + 0.25·ES + 0.25·VS + 0.10·NLL`，其中 `metric_selection_h32` 长程 PSD/FC/dFC 项按采样轨统计，越低越好。
- 关键配置超参：`cov_rank=8`、`temporal_freq_max_hz=0.15`、`sample_fidelity_count=6`、`delta_far_floor=0.05`、`lambda_loop_ds=0.25`、`lambda_nll=0.5`、`lambda_es=1.0`、`lambda_vs=1.0`、`num_samples=24`（完整配置见 [configs/neurotwin.json](configs/neurotwin.json)）。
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
python -m pytest tests/test_shared_damping_calibration.py tests/test_temporal_calibration.py tests/test_local_oscillator.py tests/test_temporal_coupling_analysis.py tests/test_training_scripts_contract.py -q
python model.py --mode pretrain --device cpu
python model.py --mode finetune --device cpu
python model.py --config configs/experiments/local_osc_calibrated.json --mode pretrain --device cpu
python model.py --config configs/experiments/local_osc_calibrated.json --mode finetune --device cpu
```

## 协作与参考

- 仓库：<https://github.com/xlongwu/NeuroTwin>
- 开发规范与协作约定见 [AGENTS.md](AGENTS.md)。
- 分析产物说明见 [results/README.md](results/README.md)。
