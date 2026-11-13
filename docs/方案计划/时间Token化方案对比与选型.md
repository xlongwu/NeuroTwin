# 时间 Token 化方案对比与选型

> **日期**：2026-11-11
> **依据**：[长程预测瓶颈根因分析](../分析结果/长程预测瓶颈根因分析.md) §4.3（Patch 压缩丢失相位细节）
> **关联**：[长程预测逐项优化方案](长程预测逐项优化方案.md) P2-A
> **适用模型**：V2 + GatedDeltaNet，`models/tfm_backbone.py:TemporalPatchEmbed`
> **状态**：小规模验证已完成（2026-11-13）：C/B/BC 均未显示实质收益，守护全部通过，不并入正式模型；结果与结论见 `results/模型优化/时间Token化_小规模验证_20261112/说明/实验总结.md`

---

## 1. 当前设计及其问题

### 1.1 现有实现

```python
# tfm_backbone.py:79
self.patch_proj = nn.Linear(self.patch_len, self.dim)  # Linear(8→256)

# tfm_backbone.py:116-117
tokens = x.reshape(b, f, n_patch, self.patch_len)  # [B,F,8,8]
h = self.norm(self.patch_proj(tokens))               # 单层线性，无激活
```

配置：`patch_len=8, K=64 → P=8`，非重叠、均匀、单层线性投影。

### 1.2 问题 1：patch 边界任意切割振荡周期

BOLD 主频与 patch 周期的关系（TR=2s，patch_len=8 → 16s）：

| 频率 | 周期 (TR) | 周期 (s) | 每 patch 周期数 | 问题 |
|---:|---:|---:|---:|---|
| 0.02 Hz | 25.0 | 50 | 0.32 | 一个慢振荡被切成 ~3 个 patch |
| 0.04 Hz | 12.5 | 25 | 0.64 | 不足一个完整周期 |
| **0.05 Hz** | **10.0** | **20** | **0.80** | **主频：边界在任意相位切割** |
| 0.08 Hz | 6.2 | 12.5 | 1.28 | 略多于一个周期 |
| 0.10 Hz | 5.0 | 10 | 1.60 | 边界仍不对齐周期 |

patch 边界落在振荡的任意相位上。Linear(8→256) 看到的是振荡的相位片段，而非完整周期结构。模型必须在后续层中隐式推断被切割的相位连续性。

### 1.3 问题 2：无重叠 → 边界信息断裂

相邻 patch 共享零信息。跨越边界的波峰被切成两半，分别进入两个 token。GatedDeltaNet 的状态递推是单向的，无法回头修正边界处的信息断裂。

### 1.4 问题 3：单层线性 → 无 patch 内非线性特征

`Linear(8→256)` 只能学 8 个值的线性组合。不能表达"先升后降 = 波峰"、"连续上升 = 趋势"等非线性局部模式。256 > 8 是过完备的（理论上不丢信息），但没有非线性激活就没有特征选择。

### 1.5 设计来源的不适配

当前设计借鉴 TimesFM / PatchTST，面向通用时序（电力、交通等）。BOLD 的特殊性——窄带准周期振荡、短相干时间、多频叠加——使通用 patch 方案不是最优选择。

---

## 2. 替代方案

### 方案 A：重叠 patch

**思路**：stride < patch_len，相邻 patch 共享部分 TR，冗余覆盖边界。

```
当前:    [--p=8--][--p=8--][--p=8--]...     stride=8, P=8
重叠:    [--p=8--]                          stride=4, P=15
             [--p=8--]
                  [--p=8--]
                       ...
```

**参数对比**：

| stride | P | GatedDeltaNet 循环步数 | 状态内存倍率 | batch_size 估计 |
|---:|---:|---:|---:|---|
| 8（当前） | 8 | 8 | 1.0× | 32 |
| **4** | **15** | **15** | **1.9×** | **16–24** |
| 2 | 29 | 29 | 3.6× | 8–12 |

**代码改动**（`TemporalPatchEmbed`）：

```python
def __init__(self, features, context_max, patch_len, dim, dropout=0.1, stride=None):
    ...
    self.stride = stride or patch_len  # 默认非重叠，兼容旧行为
    self.patch_proj = nn.Linear(self.patch_len, self.dim)
    # pos_embed 行数改为按 stride 计算
    max_patches = (context_max - patch_len) // self.stride + 1
    self.pos_embed = nn.Parameter(torch.zeros(max_patches, self.dim))

def forward(self, x):
    ...
    # 当前：tokens = x.reshape(b, f, n_patch, self.patch_len)
    # 改为：
    tokens = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
    # [B, F, K] → [B, F, P, patch_len]
    n_patch = tokens.shape[2]
    h = self.norm(self.patch_proj(tokens))
    h = h + self.roi_embed.view(1, f, 1, self.dim)
    h = h + self.pos_embed[:n_patch].view(1, 1, n_patch, self.dim)
    return self.dropout(h)
```

**核心收益**：每个 TR 出现在 2 个 patch 中（stride=4），边界相位切割被冗余覆盖。PatchTST 原文即使用重叠 patch。

**风险**：
- GatedDeltaNet 循环 15 步，状态内存 1.9×，batch_size 可能需降至 16
- 位置嵌入语义变化：相邻 token 间距从 8 TR 变为 4 TR
- CPM 头的 context token 数从 8 变为 15，交叉注意力计算量增加

**评价**：改动最小、收益确定。直接解决边界切割问题。代价是内存和速度。

---

### 方案 B：多尺度 patch（推荐）

**思路**：近端（最近历史）用细粒度 patch 保留相位细节，远端用粗粒度 patch 捕获趋势。与 BOLD 的多频结构和"近端重要、远端粗略"的预测直觉对齐。

```
远端 48 TR:  [---p=8---][---p=8---][---p=8---][---p=8---][---p=8---][---p=8---]  6 tokens
近端 16 TR:  [-p=4-][-p=4-][-p=4-][-p=4-]                                      4 tokens
总计: 10 tokens（当前 8 个）
```

**参数对比**：

| 配置 | P | 内存倍率 | 近端分辨率 | 远端分辨率 |
|---|---:|---:|---|---|
| 当前 p=8 均匀 | 8 | 1.0× | 8 TR (16s) | 8 TR (16s) |
| **近 p=4 / 远 p=8** | **10** | **1.25×** | **4 TR (8s)** | **8 TR (16s)** |
| 近 p=2 / 远 p=8 | 14 | 1.75× | 2 TR (4s) | 8 TR (16s) |

**代码改动**（`TemporalPatchEmbed`）：

```python
class MultiScalePatchEmbed(nn.Module):
    def __init__(self, features, context_max, dim, dropout=0.1,
                 recent_length=16, recent_patch=4, distant_patch=8):
        super().__init__()
        self.recent_length = recent_length
        self.recent_patch = recent_patch
        self.distant_patch = distant_patch
        self.distant_length = context_max - recent_length

        self.distant_proj = nn.Linear(distant_patch, dim)
        self.recent_proj = nn.Linear(recent_patch, dim)

        n_distant = self.distant_length // distant_patch   # 6
        n_recent = recent_length // recent_patch           # 4
        self.roi_embed = nn.Parameter(torch.zeros(features, dim))
        self.pos_embed = nn.Parameter(torch.zeros(n_distant + n_recent, dim))
        self.norm = RMSNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, f, k = x.shape
        # 远端：粗粒度
        x_distant = x[..., :self.distant_length]
        n_d = self.distant_length // self.distant_patch
        t_d = x_distant.reshape(b, f, n_d, self.distant_patch)
        h_d = self.norm(self.distant_proj(t_d))
        # 近端：细粒度
        x_recent = x[..., self.distant_length:]
        n_r = self.recent_length // self.recent_patch
        t_r = x_recent.reshape(b, f, n_r, self.recent_patch)
        h_r = self.norm(self.recent_proj(t_r))
        # 拼接：远端在前，近端在后（保持时间顺序）
        h = torch.cat([h_d, h_r], dim=2)  # [B, F, 10, D]
        h = h + self.roi_embed.view(1, f, 1, -1)
        h = h + self.pos_embed[:h.shape[2]].view(1, 1, -1, h.shape[-1])
        return self.dropout(h)
```

**核心收益**：
- 近端 4 TR patch：0.05 Hz 振荡的 0.4 个周期 → 比当前 0.8 更细，相位切割影响减半
- 远端 8 TR patch：保持趋势捕获，不增加冗余
- 内存仅 1.25×（10 vs 8 token），batch_size=32 大概率仍可运行
- 与 MultiScaleTemporalEncoder（辅助路径，dilation 1,2,4,8）形成主干-辅助的多尺度呼应

**风险**：
- 位置嵌入需适配非均匀间距（远端 token 间距 8 TR，近端 4 TR）
- GatedDeltaNet 对不等间距 token 的递推语义需验证（decay 门是否自适应间距）
- 近端/远端分界点（16 TR）是超参，需消融
- 接口变化：输出 P=10 而非 8，CPM 头自动适配（交叉注意力不依赖固定 P）

**评价**：内存代价最小，与 BOLD 多频结构最契合。推荐作为首选。

---

### 方案 C：卷积 patch 编码（增强 patch 内表达）

**思路**：不改 patch 划分，改 patch 内编码器。用多层卷积 + 非线性替代单层线性。

**代码改动**（仅替换 `patch_proj`）：

```python
# 当前：
self.patch_proj = nn.Linear(self.patch_len, self.dim)

# 改为：
self.patch_proj = nn.Sequential(
    nn.Conv1d(1, 64, kernel_size=3, padding=1),    # 局部波形特征
    nn.GELU(),
    nn.Conv1d(64, 128, kernel_size=3, padding=1),   # 非线性组合
    nn.GELU(),
    nn.AdaptiveAvgPool1d(1),                         # 时间聚合
    nn.Flatten(),
    nn.Linear(128, self.dim),
)

# forward 中：
# 当前：h = self.norm(self.patch_proj(tokens))  # tokens [B,F,P,8]
# 改为：
t = tokens.reshape(b * f * n_patch, 1, self.patch_len)  # [B*F*P, 1, 8]
h = self.patch_proj(t).reshape(b, f, n_patch, self.dim)
h = self.norm(h)
```

**参数对比**：

| 项 | 当前 Linear(8→256) | 卷积编码 |
|---|---|---|
| 参数量 | 2,304 | ~58,000 |
| P | 8（不变） | 8（不变） |
| 内存 | 基准 | 几乎不变 |
| 非线性 | 无 | 2 层 GELU |
| 可学模式 | 8 值的线性组合 | 波峰/波谷/趋势/局部振荡 |

**核心收益**：patch 内可学非线性局部模式。不改变序列长度、不影响 GatedDeltaNet 和 CPM 头。

**风险**：
- 不解决边界切割和无重叠问题（只解决问题 3）
- 卷积参数增加 ~56K（总量 7.4M 的 0.8%，可忽略）
- AdaptiveAvgPool 丢失 patch 内时间顺序（可改为保留最后时刻或加权聚合）

**评价**：最安全的改动，可与方案 A 或 B 叠加。单独使用收益有限。

---

### 方案 D：频域 token（范式替换，不推荐）

**思路**：不用时间窗，用 FFT 频率成分作为 token。

```
K=64 TR → rFFT → 32 个频率 bin
选 13 个非 DC 有效 bin（与 PhaseForecast 的 phase_modes=13 对齐）
每个 token = [实部, 虚部, 幅值, 频率] → Linear(4→256)
P = 13
```

**核心收益**：token 直接表示振荡成分，不存在相位切割问题。

**不推荐理由**：
1. **丢失时间局部性**：FFT 是全局变换，无法区分"前 32 TR 的 0.05 Hz"和"后 32 TR 的 0.05 Hz"
2. **GatedDeltaNet 语义不明**：沿频率轴递推没有因果物理含义（频率不是时间序列）
3. **与 PhaseForecast 冗余**：辅助路径已做 FFT（16/32/64 TR 窗口），主干再做一次是重复
4. **非平稳性**：BOLD 频率成分随时间变化，全局 FFT 无法捕获

**评价**：理论上契合振荡本质，但代价过大。PhaseForecast 已在辅助路径覆盖了频域表示。

---

## 3. 方案对比总表

| | A 重叠 | B 多尺度 | C 卷积编码 | D 频域 |
|---|:---:|:---:|:---:|:---:|
| 解决边界切割 | **是** | **是（近端）** | 否 | 是 |
| 解决无重叠 | **是** | 部分 | 否 | N/A |
| 解决 patch 内非线性 | 否 | 否 | **是** | N/A |
| P（token 数） | 15 | **10** | 8 | 13 |
| 内存倍率 | 1.9× | **1.25×** | **1.0×** | 1.6× |
| batch_size 影响 | 需降至 16–24 | **32 可能不变** | **不变** | 需降至 24 |
| 改动范围 | TemporalPatchEmbed | TemporalPatchEmbed | patch_proj | 重写 Embed |
| 与 GatedDeltaNet 兼容 | 是（步数增加） | 是（步数略增） | 是 | 语义不明 |
| 与 CPM 头兼容 | 是 | 是 | 是 | 需适配 |

---

## 4. 推荐组合与实施顺序

### 首选：B + C（多尺度 + 卷积编码）

- 多尺度划分解决边界切割和分辨率问题
- 卷积编码解决 patch 内非线性表达
- 内存仅 1.25×，batch_size=32 大概率可行
- 改动集中在 `TemporalPatchEmbed` 一个类
- 输出仍为 `[B,F,P,D]`（P=10），GatedDeltaNet / SCGuidedROIAttention / CPM 头接口不变

### 备选：A + C（重叠 + 卷积编码）

- 如果多尺度方案的位置嵌入 / 不等间距递推验证不通过
- 重叠 stride=4 是更保守的选择
- 代价：内存 1.9×，batch_size 需降

### 消融顺序

1. **C 单独**（最安全基线）：仅替换 patch_proj 为卷积，P=8 不变 → 量化 patch 内非线性的独立收益
2. **B 单独**（多尺度划分）：P=10，Linear 编码 → 量化多尺度划分的独立收益
3. **B + C**（组合）：P=10，卷积编码 → 量化叠加收益
4. 如果 B 不通过，回退到 **A + C**

### 对照约束

- **实际采用协议（2026-11-12 用户确认）**：全部臂在 10% 小规模数据上从头训练（`--from_scratch`，HC 150 轮 → MDD 从本臂 HC best 微调 150 轮），GPU1，batch=32；同被试划分（官方全量名单 ∩ 小规模队列）、同 seed、同数据源。原文"从 GatedDeltaNet_1111 热启动"因结构变体无法通过严格加载校验、且用户选择从头训练而不再采用。
- 守护指标：H1–8 MAE 不退化超过 5%
- 重点观察：H1–8 Temporal PCC（相位保真）、H9–16 MAE（中程过渡）
- 每次只改一个因素

### 超参消融

| 超参 | 候选值 | 理由 |
|---|---|---|
| 近端长度 | 8, **16**, 24 TR | 16 TR = 最近 32s，覆盖 1–2 个主频周期 |
| 近端 patch_len | 2, **4** | 4 TR = 8s，0.05 Hz 的 0.4 周期 |
| 远端 patch_len | **8**, 12 | 8 TR 保持当前远端行为 |
| 卷积层数 | 1, **2**, 3 | 2 层 GELU 足够捕获局部波形 |
| 卷积核大小 | **3**, 5 | 3 TR = 6s，覆盖局部上升/下降 |

---

## 5. 与逐项优化方案的关系

本方案对应[长程预测逐项优化方案](长程预测逐项优化方案.md)的 P2-A，但扩展为完整的选型分析。

实施优先级不变：P0（分段损失 + 主路径切换）> P1（查询 + 解码）> **P2（本方案）**。

原因：patch 改进主要影响短中程相位保真（H1–16），对 H17–32 的根本瓶颈（信号不可预测 + 损失冲突）无直接作用。P0 解决长程根本矛盾后，P2 进一步改善中程精度。