# NeuroTwin 正式概率预测方案

> 更新日期：2026-11-30
>
> 状态：当前唯一正式训练、推理与分析基线。
>
> 权威配置：[configs/neurotwin.json](../../configs/neurotwin.json)；运行说明：[README.md](../../README.md)。

## 1. 方案范围

本项目采用**无数据增强两阶段概率预测方案**：HC 从头预训练，MDD 条件微调。输入为 116 个 AAL ROI 的 64 TR 可见历史，预测未来 32 TR；TR=2 秒，预测时域为 64 秒。

本方案不保留并行训练路线。后续分析必须使用正式权重登记、固定被试划分和统一评价口径；不得根据独立测试集结果反向修改训练超参数。

## 2. 模型与数据流

1. 原始扫描最早 32 TR 用于固定均值/方差校准，历史窗口执行 RevIN。
2. 历史 signed-Pearson FC 绝对值图与可学习软图混合，叠加低秩残差、自环与 Sinkhorn。
3. 四层因果时空 Transformer 编码历史，融合膨胀率 1/2/4/8 的多尺度因果卷积。
4. 使用 `Δt=TR` 参数化的可学习 Slow-4/Slow-5 复指数高斯小波基底。
5. 动态 CPM 先经 1 层交叉注意力 Prelude 初始化，再由 3 轮共享时空分解 Loop Core（未来因果时间注意力 + 图引导跨 ROI 空间注意力 + 输入锚定）一次生成 H32，并融合 `alpha(h)` 振荡主路径。
6. 逐时距低秩空间协方差头输出 `L`、`sigma`、`rho_z`、`rho_u`，使用平稳 AR(1) 跨时距潜变量生成 `S=24` 条重参数采样。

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

损失由七项平滑时距加权保真损失、Ouro 式循环深监督（`lambda_loop_ds=0.25`）、FP32 Woodbury 精确高斯 NLL、Energy Score 与 Variogram Score 组成。验证集按 `metric_selection_prob` 选择 EMA best。

## 4. 正式权重

| 角色 | 路径 | SHA256 | best 轮次 |
|---|---|---|---|
| HC | `checkpoints/方案A_LoopCore_BS64_20261129/HC/pretrain_best.pt` | `15c5189dd98e638a5c1bf22c2ae09134f0144a8a741702f5de7f09570a14f9e5` | 60 |
| MDD | `checkpoints/方案A_LoopCore_BS64_20261129/MDD/finetune_best.pt` | `4c0931b3bbbafa3fba13b8317a96910f575eb2faae22d88b8d811d6ccb3a7e5e` | 40 |

路径中的目录名是历史训练产物名称，不代表另一方案。权重文件不随 Git 推送；`model.py` 在本地严格校验配置契约、全部参数键与 SHA256。

## 5. 评价协议

- 只使用独立 test 集比较最终模型；train/val 仅用于训练、早停和选模。
- MDD 测试集 251 人、2008 个锚点，划分哈希 `39f1f4f7aa8c501f`。
- 聚合顺序：先按锚点计算，再被试内平均，最后跨被试等权。
- 概率主入口：`python -m analysis.prob_eval`。
- 均值主入口：`python -m analysis.evaluate`。
- 选模指标：`0.50·metric_selection_h32 + 0.25·ES + 0.25·VS + 0.10·NLL`，越低越好。

## 6. 后续分析约束

1. 通过 `analysis.official_inference` 加载正式概率方案，不自行硬编码历史权重。
2. 推理缓存必须核对配置 SHA256、权重 SHA256、划分哈希、采样种子、源码指纹与设备信息。
3. 机制、病理和临床分析只描述模型内行为或横断面关联，不推断真实神经机制、治疗因果或疾病诊断效力。
4. 新实验写入新的结果目录，不覆盖正式权重、原始数据或既有结果。
5. 图片只保留 PDF，表格与图片分开保存，文件命名使用中文；逐被试数组与缓存放入 `中间产物/`。
6. 未经用户明确要求，不修改模型结构、损失、数据增强、优化器或训练超参数。

## 7. 历史资料

旧阶段方案已迁入 `废弃方案与文件/docs/方案计划/`。历史报告中的旧编号与旧路径仅保留实验记录，不作为现行命名、训练或分析依据。
