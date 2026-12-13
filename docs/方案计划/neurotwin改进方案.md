# NeuroTwin 正式概率预测方案

> 更新日期：2026-12-13
>
> 状态：当前唯一正式训练、推理与分析基线。
>
> 权威配置：[configs/neurotwin.json](../../configs/neurotwin.json)；运行说明：[README.md](../../README.md)。

## 1. 方案范围

本项目采用**无数据增强两阶段概率预测方案**：HC 从头预训练，MDD 条件微调。输入为 116 个 AAL ROI 的 64 TR 可见历史，预测未来 32 TR；TR=2 秒，预测时域为 64 秒。

本方案不保留并行训练路线。后续分析必须使用正式权重登记、固定被试划分和统一评价口径；不得根据独立测试集结果反向修改训练超参数。

## 2. 模型与数据流

1. 原始扫描最早 32 TR 用于固定均值/方差校准，历史窗口执行 RevIN。
2. 历史 signed-Pearson FC 绝对值图与可学习软图混合，叠加低秩残差、自环与 Sinkhorn，同时在 ROI 注意力中保留零初始化有符号历史相关偏置（`beta_sign * FC_signed`）。
3. 四层因果时空 Transformer 编码历史，融合膨胀率 1/2/4/8 的多尺度因果卷积。
4. 使用 `Δt=TR` 参数化的可学习 Slow-4/Slow-5 复指数高斯小波基底，同时输出归一化三尺度物理谱摘要供长程概率振荡条件化。
5. 动态 CPM 先经 1 层交叉注意力 Prelude 初始化，再由 3 轮时距自适应图门控（`2·sigmoid(graph_horizon_logits)`）的共享时空分解 Loop Core（未来因果时间注意力 + 有符号图引导跨 ROI 空间注意力 + 输入锚定）一次生成 H32，并融合 `alpha(h)` 振荡主路径。
6. 逐时距低秩空间协方差头（`r=8`）输出 `L`、`sigma` 及小波/临床条件调制的平稳复 AR(1) 阻尼振子参数 `rho_z`、`rho_u`、`omega_z`（`temporal_freq_max_hz=0.15`），生成 `S=24` 条跨时距相关重参数采样轨迹。

HC 使用 `hc3/demo` 三字段条件；MDD 使用 `mdd8/cat` 八字段条件，共享 HC 编码与统计量，新增字段由 Delta Encoder 编码。

## 3. 训练方式

| 项目 | HC 预训练 | MDD 条件微调 |
|---|---|---|
| 数据 | HC 2201 人 | MDD 2469 人 |
| 固定划分 | 1766/217/218 | 1972/246/251 |
| batch size | 64 | 64 |
| epoch | 60 | 40 |
| 学习率 | `1e-5 → 4e-4 → 1e-5` | `1e-5 → 1.6e-4 → 6e-6` |
| warmup | 2 轮 | 全局 1 轮 + 解冻 1 轮 |
| 主干 | 全参数训练 | 前 3 轮冻结；第 4 轮解冻最后两层 TFM、CPM、final norm 与 RevIN |
| 早停 | patience=8 | patience=40 |

优化器为 AdamW，`β=(0.9,0.95)`，weight decay=0.01；使用 AMP/TF32、梯度裁剪 1.0、EMA=0.99。学习率按 optimizer step 推进，采用线性 warmup 与单次相对余弦退火。

损失由均值/协方差双解耦保真损失（均值守短中程 `rec/delta/corr/local_corr/freq_short`，`delta_far_floor=0.05`；对 `mu/L/sigma` 均阻断梯度的 `sample_fidelity_count=6` 条采样轨承载长程 `PSD/BandPower/FC64/dFC`）、Ouro 式循环深监督（`lambda_loop_ds=0.25`）、FP32 Woodbury 精确高斯 NLL（`lambda_nll=0.5`）、Energy Score（`lambda_es=1.0`）与 Variogram Score（`lambda_vs=1.0`）组成。验证集按采样轨长程 `metric_selection_prob` 选择 EMA best。

## 4. 正式权重

| 角色 | 路径 | SHA256 | best 轮次 |
|---|---|---|---|
| HC | `checkpoints/正式概率方案/HC/pretrain_best.pt` | `32d1abcf148219fdb7bafe27246417dee8cd35cd93d8f0ab3bcda2ab3ecb844a` | 60 |
| MDD | `checkpoints/正式概率方案/MDD/finetune_best.pt` | `6405dcb4e0323863603919bf5eea52e55e1352cfe7c76267c85772070bca0072` | 40 |

权重文件不随 Git 推送；`model.py` 在本地严格校验配置契约、全部参数键与 SHA256。

## 5. 评价协议

- 只使用独立 test 集比较最终模型；train/val 仅用于训练、早停和选模。
- HC 测试集 218 人、1744 个锚点，划分哈希 `6bd4dba9229bcfb5`；MDD 测试集 251 人、2008 个锚点，划分哈希 `39f1f4f7aa8c501f`。
- 聚合顺序：先按锚点计算，再被试内平均，最后跨被试等权。
- 概率主入口：`python -m analysis.prob_eval`。
- 均值主入口：`python -m analysis.evaluate`。
- 选模指标：`0.50·metric_selection_h32 + 0.25·ES + 0.25·VS + 0.10·NLL`，其中 `metric_selection_h32` 长程 PSD/FC/dFC 项按采样轨统计，越低越好。

## 6. 后续分析约束

1. 通过 `analysis.official_inference` 加载正式概率方案，不自行硬编码历史权重。
2. 推理缓存必须核对配置 SHA256、权重 SHA256、划分哈希、采样种子、源码指纹与设备信息。
3. 机制、病理和临床分析只描述模型内行为或横断面关联，不推断真实神经机制、治疗因果或疾病诊断效力。
4. 新实验写入新的结果目录，不覆盖正式权重、原始数据或既有结果。
5. 图片只保留 PDF，表格与图片分开保存，文件命名使用中文；逐被试数组与缓存放入 `中间产物/`。
6. 未经用户明确要求，不修改模型结构、损失、数据增强、优化器或训练超参数。

## 7. 历史资料

旧阶段方案已迁入 `废弃方案与文件/docs/方案计划/`。历史报告中的旧编号与旧路径仅保留实验记录，不作为现行命名、训练或分析依据。
