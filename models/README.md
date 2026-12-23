# 无数据增强两阶段概率预测模型（NeuroTwin-TFM）

正式基线模型类为 `tfm.NeuroTwinTFM`，唯一正式配置为 `configs/neurotwin.json`（不采用数据增强的两阶段概率预测训练：HC 预训练 → MDD 条件微调）。构建、SHA256 核对和严格加载统一通过根目录 `model.py` 完成。

| 文件 | 职责 |
|---|---|
| `tfm.py` | RevIN、有符号历史图、TFM、动态 CPM Prelude、时距图门控共享时空分解 Loop Core（未来因果时间 + 有符号图引导 ROI 空间交互）、`alpha(h)` 振荡融合、空间协方差头集成及公开采样/预测接口 |
| `probabilistic.py` | `HorizonLowRankCovHead`（逐时距低秩空间协方差）与 `reparameterized_complex_ar1_sample`（小波/临床条件平稳复 AR(1) 阻尼振子重参数采样；保留 `reparameterized_ar1_sample` 兼容薄封装） |
| `temporal_calibration.py` | Astra 实验性冻结校准，包含标量核参数偏移、核条件载荷旋转、无核旋转对照及一致的轨迹采样 |
| `tfm_backbone.py` | 时间 patch、逐 ROI 因果时间注意力（`CausalTemporalAttention`）、有符号图引导 ROI 注意力（`SCGuidedROIAttention`）、RMSNorm 和前馈层 |
| `temporal_multiscale.py` | 多尺度因果历史编码及确定性窗口卷积实现 |
| `phase_forecast.py` | `LocalGlobalPhaseForecast`：基于 `Δt=TR` 参数化的可学习 Slow-4/Slow-5 复指数高斯小波基底、归一化多尺度谱摘要与逐时距振荡校正 |
| `graph_prior.py` | 历史 FC、可学习图、低秩残差及对称 Sinkhorn |
| `conditioning.py` | HC 三字段（`hc3`）；MDD 共享编码与新增五个临床字段（`mdd8`） |
| `common.py` | 可逆归一化、图归一化和共享张量运算 |
| `__init__.py` | 权重容器格式 `ARCH_VERSION=8`；严格参数键限定为完整 V2 正式概率结构（CPM Loop Core） |

输入 `[B,116,1,64]`，前向返回 `(prediction, aux)`，预测均值为 `[B,116,32]`，`aux` 含 `L [B,32,116,8]`、`sigma [B,32,116]`、`rho_z`、`rho_u`；传入 `num_samples > 0` 或调用 `sample(history, condition, num_samples=24)` 可获取 `[B,S,116,32]` 跨时距相关轨迹采样。所有模块只读取可见历史、字段条件和已知时距，不输入真实未来。

`forecast_horizon(history, condition)` 接收 `[B,64,116]`，返回 `[B,32,116]` 均值预测。`predict_next_state` 截取同一 H32 前向的 H1，用于观测刷新预测。

Astra 校准器在完整 H32 的空间载荷预测之后应用。`NeuroTwinTFM.forward(..., return_temporal_logits=True)` 可显式取得原核参数的 sigmoid 前 logits。`CalibratedForecast` 在冻结主干后返回校准载荷、核参数及使用该分布生成的样本，校准状态独立于 V8 checkpoint。它提供与 V8 同形的 `forecast_horizon` 和 `predict_next_state`；单步接口先完成 H32 校准后截取 H1，`aux_info` 返回完整校准分布。

联合训练时 `NeuroTwinTFM(use_lcr=True)` 在协方差头后注册零初始化的三参数 `temporal_calibrator`，同一套 LCR 参与预测与所有采样接口。LCR 参数纳入概率头 AdamW 参数组（不使用 weight decay），可以通过 PLS、ES 和 VS 获得梯度，原采样保真视图延续对均值、旋转载荷和尺度的梯度隔离规则。联合 Astra checkpoint 保存 `use_lcr` 结构标记与 `temporal_calibrator.coefficients`，按权重内嵌结构参数严格重建。训练使用 `configs/experiments/astra.json`。
