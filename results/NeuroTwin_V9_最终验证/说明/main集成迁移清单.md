# NeuroTwin V9（A-E3-Cal）main 集成迁移文件清单

> 本清单仅作后续向 `main` 集成的准备依据；当前阶段**不修改 `main` 分支、不执行合并或推送**。
> 所有路径均为相对于 Astra 工作树根目录的相对路径。

## 一、正式运行与推理必迁文件

| 类别 | 文件路径 | 状态 | 职责说明 |
|---|---|---|---|
| 模型核心 | `models/probabilistic.py` | 修改 | 局域复阻尼振荡核（`use_local_osc`, `local_freq_init_hz`, `freq_u_logits`, `omega_u`） |
| 模型核心 | `models/tfm.py` | 修改 | 向 `HorizonLowRankCovHead` 与采样器传递局域复振子参数 |
| 校准模块 | `models/temporal_calibration.py` | 新增 | `SharedDampingCalibrator`、`SharedDampingForecast`、`load_shared_damping_reference`、`validate_shared_damping_binding`、`cross_lag_covariance`（含旧 LCR 兼容类） |
| 训练损失 | `train/paired_horizon.py` | 新增 | 块白化 + `2r` Woodbury 精确两帧联合对数评分（PLS），支持局域复振子核 |
| 训练损失 | `train/prob_losses.py` | 修改 | 集成 `lambda_pls` 联合训练项与无偏 `S(S-1)` `crps_per_horizon` |
| 训练损失 | `train/losses.py` | 修改 | 兼容辅助变更 |
| 优化与权重 | `train/optim.py` | 修改 | 新参数组与权重元数据兼容 |
| 训练与加载 | `main.py`、`model.py` | 修改 | 接入 `use_local_osc` / `local_freq_init_hz` / `lambda_pls` 配置契约与加载 |
| 最终配置 | `configs/experiments/astra_e3_local_osc.json` | 新增 | V9 正式训练配置（需在迁移后决定是否升格为正式配置或独立登记 SHA256） |
| 正式评估 | `analysis/prob_eval.py` | 修改 | 接入可选 `--hc_cal_ref` / `--mdd_cal_ref` / `--cal_alpha`、无偏 `CRPS`、全窗采样 `PSD/FC` 及完整核心八指标配对检验 |
| 统一评估 | `analysis/v9_final_eval.py` | 新增 | 核心八指标主表、专项动力学诊断与配对统计（含不变性报告） |
| 参考生成 | `analysis/e3_cal_train_ref.py` | 新增 | 基于训练集生成并固化 `A-E3-Cal_校准参考.json`（禁止使用 val/test） |

## 二、正式科学验证与复核脚本

| 类别 | 文件路径 | 职责说明 |
|---|---|---|
| 可解释性工具 | `analysis/astra_analysis_utils.py` | 共享条件映射、ACF1、PSD/FC 采样指标与工具函数 |
| Q1–Q3 整理 | `analysis/v9_consolidate_q1_q3.py` | Q1–Q3 证据汇总与 BH-FDR 补齐 |
| Q3 审计 | `analysis/e3_cal_q3_audit.py` | 校准前后常模偏离、共同因子控制与折内无泄漏 5 折 CV |
| 多随机种子 | `analysis/v9_seed_review.py`、`scripts/run_v9_multiseed.sh` | 三随机种子核心指标、Q1/Q2/Q3 复核与汇总 |
| Q4 扩样 | `analysis/v9_q4_expanded.py`、`analysis/e3_cal_q4_comparison.py` | Q4 有限扩样与同口径流形对照 |
| 统一绘图 | `analysis/v9_make_figures.py` | PDF 格式统一论文图件生成 |

## 三、测试与文档

| 类别 | 文件路径 | 职责说明 |
|---|---|---|
| 单元测试 | `tests/test_shared_damping_calibration.py` | 校准公式、单帧不变性、禁用恢复、跨权重绑定拒绝与无偏 CRPS 精校 |
| 单元测试 | `tests/test_e3_local_osc.py` | 局域复振子数学正确性、梯度与两阶段迁移 |
| 单元测试 | `tests/test_temporal_calibration.py` | 精确 PLS 与 LCR 几何测试 |
| 回归测试 | `tests/test_astra_experiment.py`、`tests/test_astra_joint_training.py`、`tests/test_astra_joint_diagnostics.py`、`tests/test_astra_analysis.py` | 联合训练、诊断与兼容回归 |
| 文档 | `README.md`、`models/README.md`、`docs/方案计划/Astra_审查架构改进方案.md` | 正式方案说明、参数与结论同步 |

## 四、建议留在探索档案、**不迁入** `main` 主运行路径的文件

以下脚本属于历史探索性消融、一次性诊断或验证集扫描产物，建议仅保留在档案分支或归档目录，避免污染 `main` 正式路径：

- `configs/experiments/astra.json`（含 LCR 的联合训练旧配置）
- `configs/experiments/astra_e1_pls.json`（A-E1 消融配置，若需复现论文消融表可归档保留）
- `analysis/e1_negative_gain_diagnostic.py`
- `analysis/e3_d_rho_val_scan.py`
- `analysis/e3_local_osc_diagnostic.py`
- `analysis/e3_shared_local_diagnostic.py`
- `analysis/e3_q3_joint_analysis.py`
- `analysis/e3_q4_fair_comparison.py`
- `analysis/astra_interpretability_report.py`
- `analysis/astra_joint_diagnostics.py`
- `analysis/astra_mechanism_audit.py`
- `analysis/astra_normative_perturbation.py`（除非需在 `main` 完整复跑 Q4 全部原始 428/66 条件）
- `analysis/temporal_calibration.py`（旧冻结校准脚本）

## 五、权重与校准参考（仅本地保存，不入 Git）

- Seed-0 主展示权重：`checkpoints/Astra消融_E3_局域复振子/{HC/pretrain_best.pt, MDD/finetune_best.pt}`
- Seed-0 校准参考：`results/Astra消融_E3_局域复振子/A-E3-Cal_固定训练参考校准/说明/A-E3-Cal_校准参考.json`
- 多随机种子权重：`checkpoints/NeuroTwin_V9_多随机种子/{Seed-1_2025, Seed-2_2026}/`（及其各自独立校准参考）
