# 无数据增强两阶段概率预测模型（NeuroTwin-TFM）

正式模型类为 `tfm.NeuroTwinTFM`，基础概率基线配置为 `configs/neurotwin.json`，局域复振子与共享阻尼校准正式配置为 `configs/experiments/local_osc_calibrated.json`（均采用无数据增强的两阶段概率预测训练：HC 预训练 → MDD 条件微调）。构建、SHA256 核对和严格加载统一通过根目录 `model.py` 完成。

| 文件 | 职责 |
|---|---|
| `tfm.py` | RevIN、有符号历史图、TFM、动态 CPM Prelude、时距图门控共享时空分解 Loop Core（未来因果时间 + 有符号图引导 ROI 空间交互）、`alpha(h)` 振荡融合、空间协方差头集成及公开采样/预测接口 |
| `probabilistic.py` | `HorizonLowRankCovHead`（逐时距低秩空间协方差与可选 ROI 级局域复阻尼振子）与 `reparameterized_complex_ar1_sample`（小波/临床条件平稳复 AR(1) 阻尼振子重参数采样；保留 `reparameterized_ar1_sample` 兼容薄封装） |
| `temporal_calibration.py` | 跨时距耦合与共享阻尼校准模块：包含标量核参数偏移、核条件载荷旋转（LCR）、无核旋转对照、`SharedDampingCalibrator` / `SharedDampingForecast` 固定训练集参考共享阻尼校准及一致轨迹采样 |
| `tfm_backbone.py` | 时间 patch、逐 ROI 因果时间注意力（`CausalTemporalAttention`）、有符号图引导 ROI 注意力（`SCGuidedROIAttention`）、RMSNorm 和前馈层 |
| `temporal_multiscale.py` | 多尺度因果历史编码及确定性窗口卷积实现 |
| `phase_forecast.py` | `LocalGlobalPhaseForecast`：基于 `Δt=TR` 参数化的可学习 Slow-4/Slow-5 复指数高斯小波基底、归一化多尺度谱摘要与逐时距振荡校正 |
| `graph_prior.py` | 历史 FC、可学习图、低秩残差及对称 Sinkhorn |
| `conditioning.py` | HC 三字段（`hc3`）；MDD 共享编码与新增五个临床字段（`mdd8`） |
| `common.py` | 可逆归一化、图归一化和共享张量运算 |
| `__init__.py` | 权重容器格式 `ARCH_VERSION=8`；严格参数键限定为完整正式概率结构（CPM Loop Core） |

输入 `[B,116,1,64]`，前向返回 `(prediction, aux)`，预测均值为 `[B,116,32]`，`aux` 含 `L [B,32,116,8]`、`sigma [B,32,116]`、`rho_z`、`rho_u`；传入 `num_samples > 0` 或调用 `sample(history, condition, num_samples=24)` 可获取 `[B,S,116,32]` 跨时距相关轨迹采样。所有模块只读取可见历史、字段条件和已知时距，不输入真实未来。

`forecast_horizon(history, condition)` 接收 `[B,64,116]`，返回 `[B,32,116]` 均值预测。`predict_next_state` 截取同一 H32 前向的 H1，用于观测刷新预测。

时间耦合校准器在完整 H32 的空间载荷预测之后应用。`NeuroTwinTFM.forward(..., return_temporal_logits=True)` 可显式取得原核参数的 sigmoid 前 logits。`CalibratedForecast` 与 `SharedDampingForecast` 在冻结主干后返回校准分布与一致采样，校准状态独立于模型权重文件，并提供与 `NeuroTwinTFM` 同形的 `forecast_horizon` 和 `predict_next_state` 接口。

联合训练时 `NeuroTwinTFM(use_local_osc=True)` 在协方差头注册 `116` 维静态局域频率参数 `cov_head.freq_u_logits`；`NeuroTwinTFM(use_lcr=True)` 在协方差头后注册零初始化的三参数 `temporal_calibrator`。相关参数均纳入概率头 AdamW 参数组（不使用 weight decay），按权重内嵌结构参数严格重建。正式局域复振子与共享阻尼校准配置见 `configs/experiments/local_osc_calibrated.json`。
