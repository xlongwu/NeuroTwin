# NeuroTwin V9（A-E3-Cal）正式方案

> **定型日期**：2026-12-23  
> **状态**：正式冻结版本（保留 V8 完整基线与权重，不覆盖历史结果）。  
> **配置**：[configs/experiments/neurotwin_v9.json](../../configs/experiments/neurotwin_v9.json)  
> **完整验证报告**：[V9最终综合分析报告.md](../../results/NeuroTwin_V9_最终验证/说明/V9最终综合分析报告.md)

## 一、正式架构与冻结配置

| 模块 / 参数 | 正式设置 |
|---|---|
| 基础架构 | V8 时空主干 + CPM 均值预测 + 低秩空间协方差（`r=8`）+ 共享复振子 |
| 联合概率训练 | PLS（`lambda_pls=0.5`，`use_lcr=false`，拟合 lag `1/2/4`，留出 lag `3/5/8`） |
| 局域复振荡核 | `use_local_osc=true`，`local_freq_init_hz=0.045`（ROI 级静态参数 `rho_u/freq_u_hz [116]`） |
| 共享阻尼校准 | `remove_mean_neg`，`alpha=0.0`，按权重绑定对应训练集参考（`HC→HC-train`、`MDD→MDD-train`） |
| 训练参数 | HC 60 epochs，MDD 40 epochs，主展示种子 `seed=2024`（复核种子 `2025`、`2026`） |
| 评估协议 | `S=24`，`sample_seed=20261010`，`K=64 → H=32`，`TR=2.0 s`，**FP32** 统一评估 |
| 明确不启用 | LCR、BCSF/CMSD、条件化局域频率、RA-Fusion/RSB-FiLM、H1 额外校准 |

## 二、正式权重与校准参考登记

| 角色 | 路径 | SHA256 | 划分哈希 |
|---|---|---|---|
| HC 预训练（Seed-0 主） | `checkpoints/NeuroTwin_V9/HC/pretrain_best.pt` | `9ed371aa7a1bf7e2af455a9f860e7a884bc7340abc951eb7e120f9ae47d89707` | `6bd4dba9229bcfb5` |
| MDD 微调（Seed-0 主） | `checkpoints/NeuroTwin_V9/MDD/finetune_best.pt` | `7eddc0e56b1e2e4715d7dd45b308a51f2f567c4f5377c8a8475ae1c9468f5c10` | `39f1f4f7aa8c501f` |
| 校准参考（Seed-0） | `checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json` | `dbd059181fffdbabb1229c8e81d8fc8b0f8c31d13c4aeec6f57fd33aed7a4d05` | 绑定 Seed-0 |

V9 参数量：HC `6,796,008`、MDD `6,806,728`（较 V8 仅增 `116` 个静态局域频率参数）。

## 三、V8 历史评估与 V9 统一评估差异核实

早期 `results/正式概率评估_20261213/` 报告的 V8 指标（如 HC `MAE 0.74993` / `NLL 0.82155`）与本次统一评估（HC `MAE 0.74843` / `NLL 0.80928`）存在小幅数值差。经逐批对照确认：条件输入 `cond_z / cond_mask / cond_code` 最大差异均为 `0.0`；差异全部来自 `analysis/prob_eval.py` 沿用 checkpoint 记录的 `amp=True` 在 **FP16 AMP** 下执行前向推理（单批实测 `AMP MAE=0.88973, NLL=0.92571` vs `FP32 MAE=0.88815, NLL=0.91140`），而 `analysis/v9_final_eval.py` 对五模型统一采用精确 **FP32**。论文主表统一使用 FP32 统一评估结果，历史产物保持原样留作溯源。

## 四、四大科学问题最终收敛结论

- **Q1 多时间尺度表征机制**：局域复阻尼核修复实 AR(1) 的 `lag 3–5` 负依赖失配，共享阻尼校准将残差 `ACF1` 误差降低 `44.5%`（HC）/ `46.5%`（MDD），远期采样 `PSD H17–32` 提升至 `0.58625 / 0.59495`（三种子 `0.58652±0.00024` / `0.59513±0.00035`）；3/3 种子 `G_4/G_5/G_8 > 0`。
- **Q2 个体特异性与非平均化**：预测协方差与跨时距协方差 `I_diff ≈ 0.565`，共享主频 `ICC ≈ 0.84–0.89`，校准严格保留条件偏移个体差异。局域频率为静态 ROI 参数，跨日/跨扫描稳定性作为局限保留。
- **Q3 MDD 常模偏离**：核心发现为 `lag2 ΔPLS`（约 4 秒联合依赖偏离；3/3 种子 `r∈[0.1719, 0.1846], p≤0.0005`；Seed-0 七检验族 `q=0.0035`），`lag1 ΔPLS`（`q=0.0207`）与 `OscFreq M6/M2/M3`（`q=0.0091/0.0207/0.0207`）为支持发现；`DMN SVR` 低头动敏感性不足（`q_low_motion=0.0694`，保留原七网络历史 `q=0.0526` 溯源），`OscRho 均值` 无明确组差（`q=0.1570`）。跨种子稳定性不等同于外部独立队列复现。
- **Q4 多尺度扰动响应**：32 站点分层扩样（32 HC + 32 MDD × 8 锚点）证实群体响应组织与 ROI `ΔC_ICC` 小幅改善，但 `9 维` 流形 `ICC≥0.5` 通过数仅 `2–5/66`、`10 维` 仅 `4–8/66`、相位响应 `0%`。论文定位为响应组织及个体化可重复性边界研究，不宣称个体化靶点可靠性，停止 Q4 迭代。

## 五、复现命令

正式推理仅需上表中的两份最佳权重和校准参考。多种子复核按以下目录配对，权重、结果和中间产物均需在本地准备。

- 复核种子目录名为 `Seed-1_2025` 和 `Seed-2_2026`。各自最佳权重位于 `checkpoints/NeuroTwin_V9_多随机种子/<目录名>/` 下的 HC 和 MDD 子目录。
- 各种子使用 `results/NeuroTwin_V9_最终验证/多随机种子验证/中间产物/<目录名>_校准参考/说明/A-E3-Cal_校准参考.json`，不得跨种子替换。
- 五模型复评另需 V8、`checkpoints/Astra消融_E1_PLS/` 的两队列最佳权重及下方 G-E6 数据。Q1–Q4 复核沿用 `results/Astra消融_E3_局域复振子/` 的源表及 E1、E3 的核心特征与常模流形扰动缓存。历史训练断点和日志不参与推理。
- 运行前设置外部数据根目录 DATA_ROOT 和独立输出目录 V9_EVAL_OUT，避免覆盖已归档结果。

```bash
# V9 两阶段训练与固定训练集校准参考生成（可选，复现权重时执行）
python3 main.py --config configs/experiments/neurotwin_v9.json --mode pretrain --data_root "$DATA_ROOT" --device cuda:0
python3 main.py --config configs/experiments/neurotwin_v9.json --mode finetune --data_root "$DATA_ROOT" --device cuda:0
python3 -m analysis.e3_cal_train_ref \
  --e3_hc_ckpt checkpoints/NeuroTwin_V9/HC/pretrain_best.pt \
  --e3_mdd_ckpt checkpoints/NeuroTwin_V9/MDD/finetune_best.pt \
  --data_root "$DATA_ROOT" --device cuda:0
# 多种子复核串行脚本（Seed-1 2025 / Seed-2 2026 + 三种子汇总）
DATA_ROOT="$DATA_ROOT" DEVICE=cuda:0 bash scripts/run_v9_multiseed.sh

# 严格加载与 SHA256 校验（V8 基线 + V9 正式版）
python3 model.py --mode pretrain --device cpu
python3 model.py --mode finetune --device cpu
python3 model.py --config configs/experiments/neurotwin_v9.json --mode pretrain --device cpu
python3 model.py --config configs/experiments/neurotwin_v9.json --mode finetune --device cpu

# V9 统一 FP32 评估（V8、A-E1、A-E3、A-E3-Cal、G-E6）
python3 -m analysis.v9_final_eval \
  --v8_hc checkpoints/正式概率方案/HC/pretrain_best.pt \
  --v8_mdd checkpoints/正式概率方案/MDD/finetune_best.pt \
  --e3_hc checkpoints/NeuroTwin_V9/HC/pretrain_best.pt \
  --e3_mdd checkpoints/NeuroTwin_V9/MDD/finetune_best.pt \
  --cal_ref checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json \
  --ge6_npz results/NeuroTwin_V9_最终验证/统一性能评估/中间产物/G-E6_逐被试指标.npz \
  --out_dir "${V9_EVAL_OUT:?}" \
  --data_root "$DATA_ROOT" --device cuda:1

# V9 正式回归测试
python3 -m pytest tests/test_shared_damping_calibration.py tests/test_temporal_calibration.py tests/test_e3_local_osc.py tests/test_astra_analysis.py -q
```
