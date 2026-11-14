# 长程P0分段损失与主路径模型（基于原V2）

唯一模型类为 `tfm.NeuroTwinTFM`，唯一运行配置为 `configs/neurotwin.json`。构建、SHA256核对和严格加载统一通过根目录 `model.py`；不支持旧方案权重或模块关闭开关。

| 文件 | 职责 |
|---|---|
| `tfm.py` | RevIN、历史图、TFM、动态CPM查询、额外历史记忆、未来时距交互及公开预测接口 |
| `tfm_backbone.py` | 时间patch、逐ROI因果时间注意力（CausalTemporalAttention）、图引导ROI注意力、RMSNorm和前馈层；GatedDeltaNet 类保留供研究但不再装配 |
| `temporal_multiscale.py` | 多尺度因果历史编码及确定性窗口卷积实现 |
| `phase_forecast.py` | 唯一的LocalGlobalPhaseForecast：16/32/64 TR复数状态融合与逐时距振荡校正 |
| `graph_prior.py` | 历史FC、可学习图、低秩残差及对称Sinkhorn |
| `conditioning.py` | HC三字段；MDD共享编码与新增五个临床字段 |
| `common.py` | 可逆归一化、图归一化和共享张量运算 |
| `__init__.py` | 权重容器格式ARCH_VERSION=7；严格参数键进一步限定为完整V2结构 |

输入 `[B,116,1,64]`，前向返回 `(prediction, aux)`，预测为 `[B,116,32]`。`return_tokens=True` 可取得 `[B,116,8,256]` 历史token、相位特征、动态状态和振荡校正信息。

时间模块曾替换为 Gated DeltaNet，2026-11-13 全量对照显示收益不明显（selection 与官方 V2 持平，H1–8 MAE 略差，H17–32 PCC/std_ratio 略差），已回退为原 CausalTemporalAttention（`GatedDeltaNet` 类保留供研究）。此后 P0（分段损失+振荡主路径+分段选模）实验成功并于 2026-11-14 转正为唯一正式模型，权重登记于 `checkpoints/长程P0正式模型_20261114`，三开关写入 `configs/neurotwin.json` 默认配方。

时间 patch 化支持可选变体（`docs/方案计划/时间Token化方案对比与选型.md`），仅经 CLI 传入、不写入 `configs/neurotwin.json`，默认全部关闭且行为与原版逐位一致：`--patch_stride`（重叠 patch，A）、`--patch_scheme multiscale --recent_length --recent_patch`（远端粗/近端细双投影，B）、`--patch_encoder conv`（两层卷积非线性编码，C）。变体改变 token 数 P（A=15、B=10）或 `patch_embed` 参数键，权重与默认结构互不兼容；`return_tokens=True` 的历史 token 形状随 P 变化。

P1-B 半自回归分段解码为研究变体（`docs/方案计划/长程预测逐项优化方案.md` §P1-B），`--semi_autoregressive True` 启用受限反馈 H9–24（新增 `cpm_head.chunk_feedback` 参数，`--teacher_forcing_prob` 控制 scheduled sampling），默认 None=关闭、键集与正式模型一致。新增参数键与默认结构互不兼容，无法从正式 P0 严格热启动；2026-11-14 小规模试点收益边际、未采纳，正式模型仍为 P0。

`forecast_horizon(history, condition)` 接收 `[B,64,116]`，返回 `[B,32,116]`。`predict_next_state` 截取同一H32前向的H1，用于观测刷新预测。

V2始终创建多尺度编码、局部—全局相位模块、动态查询/记忆及未来时距卷积；没有可选的旧预测路径。P0 长程主路径（`long_phase_primary=true`）以无参 alpha(h) 混合 CPM 预测与 FFT 锚定振荡（长程以振荡为主），在同一RevIN空间相加后统一反归一化。所有模块只读取可见历史、字段条件和已知时距，不输入真实未来。

```bash
python model.py --mode finetune --device cpu
```

[完整结构](../docs/复现说明/多尺度相位模型结构.md) · [训练与权重](../docs/复现说明/多尺度相位预测实施说明.md)
