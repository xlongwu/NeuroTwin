# 长程P0分段损失与主路径模型（基于原V2）

模型类为 `tfm.NeuroTwinTFM`；两份正式配置并存：`configs/neurotwin.json`（长程P0点预测，默认）与 `configs/neurotwin_probabilistic.json`（概率长程不确定性）。构建、SHA256核对和严格加载统一通过根目录 `model.py`（`--config` 选择配置）；不支持旧方案权重或模块关闭开关。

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

输入 `[B,116,1,64]`，前向返回 `(prediction, aux)`，P0 预测为 `[B,116,32]`，概率模型为 `[B,116,32,3]`（分位数 0.1/0.5/0.9，末轴已排序）。`return_tokens=True` 可取得 `[B,116,8,256]` 历史token、相位特征、动态状态和振荡校正信息。

时间模块曾替换为 Gated DeltaNet，2026-11-13 全量对照显示收益不明显（selection 与官方 V2 持平，H1–8 MAE 略差，H17–32 PCC/std_ratio 略差），已回退为原 CausalTemporalAttention（`GatedDeltaNet` 类保留供研究）。此后 P0（分段损失+振荡主路径+分段选模）实验成功并于 2026-11-14 转正为正式点预测/统计保真模型，权重登记于 `checkpoints/长程P0正式模型_20261114`，三开关写入 `configs/neurotwin.json` 默认配方。

时间 patch 化支持可选变体（`docs/方案计划/时间Token化方案对比与选型.md`），仅经 CLI 传入、不写入 `configs/neurotwin.json`，默认全部关闭且行为与原版逐位一致：`--patch_stride`（重叠 patch，A）、`--patch_scheme multiscale --recent_length --recent_patch`（远端粗/近端细双投影，B）、`--patch_encoder conv`（两层卷积非线性编码，C）。变体改变 token 数 P（A=15、B=10）或 `patch_embed` 参数键，权重与默认结构互不兼容；`return_tokens=True` 的历史 token 形状随 P 变化。

P1-B 半自回归分段解码为研究变体（`docs/方案计划/长程预测逐项优化方案.md` §P1-B），`--semi_autoregressive True` 启用受限反馈 H9–24（新增 `cpm_head.chunk_feedback` 参数，`--teacher_forcing_prob` 控制 scheduled sampling），默认 None=关闭、键集与正式模型一致。新增参数键与默认结构互不兼容，无法从正式 P0 严格热启动；2026-11-14 小规模试点收益边际、未采纳，正式模型仍为 P0。

概率分位数回归于 2026-11-15 转正为**官方长程不确定性模型**（与 P0 并存，不替换 P0），2026-11-16 由**概率分段保真**取代纯概率臂（旧配置存档 `configs/archive/neurotwin_probabilistic_superseded_20261115.json`、旧权重 `checkpoints/概率预测正式模型_20261115` 仅历史保留）：`--probabilistic True` 把 `cpm_head.out_proj` 改为 `[3,256]` 输出三分位数，损失为 QuantileLoss；`--probabilistic_fidelity True` 时长程 H17–32 去掉拉平中位数的 q50 pinball，改加谱/FC/差分/相关保真项（固定系数、无学习参数），正式配置 `configs/neurotwin_probabilistic.json`、权重 `checkpoints/概率分段保真正式模型_20261116`。该臂 `long_phase_primary=false`：振荡与门控只作为**共同平移**广播到所有分位数（`pred_q + gate*osc`），保持区间宽度随时距增宽；若沿用 P0 的 alpha(h) 混合，分位数 spread 会被乘以 alpha 而压缩长程区间（长程覆盖假阴性的根因），故概率臂不启用主路径混合。`out_proj` 形状变化无法热启动 P0，须从头训练；与 `--semi_autoregressive` 不支持组合。概率配置的 `training_by_mode.pretrain` 记录 HC 从头训练的有效配方（`freeze_backbone_epochs=0`、`unfreeze_last_layers=4`），加载时按角色参与契约核对（含 `probabilistic_fidelity` 身份）。

概率区间融合振荡统计保真为**研究变体**（2026-11-15 起，CLI 门控、默认关闭、尚未转正）：`--probabilistic_oscillation True`（需 `--probabilistic True`）把振荡作为**共同平移**加到所有分位数——`pred_q + (1-alpha(h))*(osc - median) + gate*osc`，alpha(h) 与 P0 主路径同一公式，median 取**排序后的中位数**并 detach。因此 median 与 P0 的 alpha 混合逐点一致（获得 FFT 振荡锚定），而 q10/q90 同步平移使**区间宽度不被压缩**（长程宽度实测为 alpha 压缩变体的约 4.1×）。无新增参数、键集与概率变体一致，可从概率权重热启动；关闭时与纯概率变体逐位一致。锚定参考不能直接用 head 索引1：forward 的 sort 允许各索引的分位角色被训练置换（实测正式概率权重 100% 元素的排序中位数来自 head 索引2）。2026-11-15 的 10% 子集三臂试点显示：校准与宽度守护通过，但**长程统计保真未恢复**（std_ratio 仅补回 P0 与纯概率差距的 3.8%/2.5%）——长程 alpha≈0.2 使振荡主导 median，pinball 反而把振荡自身压平（std_ratio 0.385→0.089），故未采纳为正式模型；P0 的保真来自长程去 L1 + 谱/FC 项而非混合架构。详见 `results/模型优化/概率振荡融合_20261115/说明/实验总结.md`。

概率分段保真损失为**治本研究变体**（2026-11-15 起，CLI 门控、默认关闭、尚未转正）：`--probabilistic_fidelity True`（需 `--probabilistic True`，且禁与 `--probabilistic_oscillation`/`--long_phase_primary` 组合）把 `QuantileLoss` 切到分段保真口径——长程 H17–32 **移除拉平中位数的 q50 pinball**，改在中位数上加 P0-A 长程剖面的谱/FC/差分/相关保真项：`L = mean_{q∈{0.1,0.9}} PB_q(H1–32) + 0.5·PB_0.5(H1–16) + L_fid`，`L_fid = 0.02·10·[frequency_l1 + psd_shape_l1] + 0.02·5·fc_mse + 0.3/3·ΔHuber + 0.2·temporal_pcc + 0.03·局部temporal_pcc`（均取 m[16:32]，corr 取全H）。倍数取 `SEGMENT_PROFILES` 长程档、基值取 json loss 节 λ，**固定系数、无学习参数**（`state_dict()`/`get_loss_weights()`/`parameters()` 两模式均空，保旧概率 training_state 续训兼容）；边界门控复刻 P0。H1–16 三分位与端点 q10/q90 全H pinball 保持，故短程点精度与区间校准身份不变；**不改 forward 混合逻辑**，与纯概率臂构成干净消融。配套 `aux['quantiles_unsorted']`（denorm 后、sort 前，仅概率臂）与 `analysis.probabilistic_eval.quantile_permutation`：以众数置换定位真中位数通道并给出逸出占比（分位角色可被训练置换，固定索引会误判）。2026-11-15 的 10% 子集三臂试点**四门槛全过**：cov 0.807/0.802、段宽为纯概率 1.013×/1.014×、长程 std_ratio 0.646/0.641（超过 P0 的 0.602/0.617）、PSD 0.684/0.708、逸出≈0.01%；机制诊断显示振荡自身 std_ratio 反升（0.385→0.629、0.586→0.764），证实压平振荡的是长程 q50 pinball 而非架构。代价：长程 median MAE 升到 P0 口径、短程 MAE 略升、增宽倍数略降、端点通道仍平坦（区间中心近似平坦）。是否全量与是否登记为官方协议待用户决定。详见 `results/模型优化/概率分段保真_20261116/说明/实验总结.md` 与 `docs/方案计划/概率分段保真损失方案.md`。

`forecast_horizon(history, condition)` 接收 `[B,64,116]`，返回 `[B,32,116]`。`predict_next_state` 截取同一H32前向的H1，用于观测刷新预测。

V2始终创建多尺度编码、局部—全局相位模块、动态查询/记忆及未来时距卷积；没有可选的旧预测路径。P0 长程主路径（`long_phase_primary=true`）以无参 alpha(h) 混合 CPM 预测与 FFT 锚定振荡（长程以振荡为主），在同一RevIN空间相加后统一反归一化。所有模块只读取可见历史、字段条件和已知时距，不输入真实未来。

```bash
python model.py --mode finetune --device cpu
python model.py --mode finetune --device cpu --config configs/neurotwin_probabilistic.json
```

[完整结构](../docs/复现说明/多尺度相位模型结构.md) · [训练与权重](../docs/复现说明/多尺度相位预测实施说明.md)
