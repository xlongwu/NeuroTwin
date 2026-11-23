# 长程P0分段损失与主路径模型（基于原V2）

模型类为 `tfm.NeuroTwinTFM`；两份正式配置并存：`configs/neurotwin.json`（长程P0点预测，默认）与 `configs/neurotwin_probabilistic.json`（概率长程不确定性）。构建、SHA256核对和严格加载统一通过根目录 `model.py`（`--config` 选择配置）；不支持旧方案权重或模块关闭开关。

| 文件 | 职责 |
|---|---|
| `tfm.py` | RevIN、历史图、TFM、动态CPM查询、额外历史记忆、未来时距交互及公开预测接口 |
| `tfm_backbone.py` | 时间patch、逐ROI因果时间注意力（CausalTemporalAttention）、图引导ROI注意力、RMSNorm和前馈层 |
| `temporal_multiscale.py` | 多尺度因果历史编码及确定性窗口卷积实现 |
| `phase_forecast.py` | 唯一的LocalGlobalPhaseForecast：16/32/64 TR复数状态融合与逐时距振荡校正 |
| `graph_prior.py` | 历史FC、可学习图、低秩残差及对称Sinkhorn |
| `conditioning.py` | HC三字段；MDD共享编码与新增五个临床字段 |
| `common.py` | 可逆归一化、图归一化和共享张量运算 |
| `__init__.py` | 权重容器格式ARCH_VERSION=7；严格参数键进一步限定为完整V2结构 |

输入 `[B,116,1,64]`，前向返回 `(prediction, aux)`，P0 预测为 `[B,116,32]`，概率模型为 `[B,116,32,3]`（分位数 0.1/0.5/0.9，末轴已排序）。`return_tokens=True` 可取得 `[B,116,8,256]` 历史token、相位特征、动态状态和振荡校正信息。

正式模型使用 CausalTemporalAttention。GatedDeltaNet 全量对照收益不明显，独立实现和专属测试已移入[历史归档](../废弃方案与文件/说明/归档说明.md)。Token 化、P1 查询增强、半自回归与概率振荡融合未被采纳，其实验脚本、结果和专属测试已归档。

现行概率模型为概率分段保真，2026-11-16 已取代纯概率臂；配置 `configs/neurotwin_probabilistic.json` 的 `probabilistic_fidelity=true` 参与权重契约核对。长程 H17–32 不再使用 q50 pinball，改用谱、FC、差分和相关保真项；振荡以共同平移作用于各分位数，保持区间宽度。两份正式模型的网络参数键与前向路径不因归档改变。

旧实验中与公共构造参数、CLI、训练恢复和权重重建耦合的关闭分支仍保留，以维持已有接口兼容；这些分支不属于正式配方。纯概率基础分位数输出也是当前概率分段保真模型的共享实现，不能整体删除。

`forecast_horizon(history, condition)` 接收 `[B,64,116]`，返回 `[B,32,116]`。`predict_next_state` 截取同一H32前向的H1，用于观测刷新预测。

V2始终创建多尺度编码、局部—全局相位模块、动态查询/记忆及未来时距卷积；没有可选的旧预测路径。P0 长程主路径（`long_phase_primary=true`）以无参 alpha(h) 混合 CPM 预测与 FFT 锚定振荡（长程以振荡为主），在同一RevIN空间相加后统一反归一化。所有模块只读取可见历史、字段条件和已知时距，不输入真实未来。

```bash
python model.py --mode finetune --device cpu
python model.py --mode finetune --device cpu --config configs/neurotwin_probabilistic.json
```

[完整结构（本地归档）](../废弃方案与文件/docs/复现说明/多尺度相位模型结构.md) · [训练与权重（本地归档）](../废弃方案与文件/docs/复现说明/多尺度相位预测实施说明.md)
