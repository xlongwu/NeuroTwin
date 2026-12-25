# coding=utf-8
"""NeuroTwin-TFM 主模型：有符号历史功能图引导 TFM、局部—全局相位状态、时空循环 CPM 与低秩协方差概率头。"""
from contextlib import contextmanager, nullcontext
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import BrainRevIN
from models.conditioning import ARMS, ConditioningConfig, build_condition_encoder
from models.graph_prior import SoftAnatomicalPrior
from models.temporal_multiscale import MultiScaleTemporalEncoder
from models.phase_forecast import LocalGlobalPhaseForecast
from models.probabilistic import (
    DEFAULT_SAMPLE_SEED,
    HorizonLowRankCovHead,
    reparameterized_complex_ar1_sample,
)
from models.temporal_calibration import TemporalCalibrator
from models.tfm_backbone import (CausalTemporalAttention, RMSNorm, SCGuidedROIAttention,
                                 TFMEncoderBlock, TemporalPatchEmbed, build_context_grid)

@contextmanager
def isolated_global_rng():
    """条件模块初始化不推进外部 RNG，沿用已训练 B 的随机流隔离。"""
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _rng_scope(isolate: bool):
    """条件构件使用独立初始化作用域。"""
    return isolated_global_rng() if isolate else nullcontext()


class ConditionFiLM(nn.Module):
    """字段条件 FiLM 调制。

    条件向量 ``c ∈ R^C`` 经线性层映射为逐通道 (scale, shift)，以
    ``h ← h·(1+scale) + shift`` 的形式调制特征（广播到 ROI / patch 轴）。
    权重零初始化 → 初始为恒等调制，保证「无条件 → 有条件」切换不破坏
    预训练主干的数值行为（与零初始化 ΔA 的稳定起步策略一致）。

    ``lam`` 是**固定的**注入强度 :math:`\\lambda_\\ell`（默认 1）：
    :math:`h'=(1+\\lambda\\gamma(c))\\odot h+\\lambda\\beta(c)`。因为
    :math:`\\lambda` 可被可学习的 :math:`W_\\ell` 吸收，它**不是**「临床特征贡献
    比例」，也不能解释为稳定的物理配比（方案 §11 末）；位置比较使用开关而非
    连续强度，非零强度默认 1。

    ``is_conditioning_adapter`` 标记供 train/optim.py 的微调冻结逻辑识别：
    冻结主干阶段 FiLM 仍参与训练（它们是“让病理条件真正生效”的唯一路径）。
    """

    is_conditioning_adapter = True

    def __init__(self, cond_dim: int, dim: int, lam: float = 1.0):
        super().__init__()
        if cond_dim <= 0:
            raise ValueError(f"cond_dim 必须 > 0，收到 {cond_dim}")
        self.cond_dim = int(cond_dim)
        self.dim = int(dim)
        self.lam = float(lam)
        self.proj = nn.Linear(self.cond_dim, 2 * self.dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, cond: torch.Tensor):
        """cond [B, C] → (scale [B, D], shift [B, D])，已按 ``lam`` 缩放。"""
        if cond.ndim != 2 or cond.shape[1] != self.cond_dim:
            raise ValueError(
                f"条件向量期望 [B, {self.cond_dim}]，收到 {tuple(cond.shape)}")
        scale, shift = self.proj(cond).chunk(2, dim=-1)
        if self.lam != 1.0:
            scale, shift = self.lam * scale, self.lam * shift
        return scale, shift


class DynamicForecastAdapter(nn.Module):
    """小幅动态查询与额外记忆；残差读取不扰动原patch记忆的softmax。"""
    is_prediction_adapter = True

    def __init__(self, dim: int):
        super().__init__()
        self.multiscale_query = nn.Linear(dim, dim)
        self.phase_query = nn.Linear(dim, dim)
        self.memory_proj = nn.Linear(dim, dim)
        self.query_scales = nn.Parameter(torch.full((2,), .1))
        self.memory_logit = nn.Parameter(torch.tensor(-3.))
        for layer in (self.multiscale_query, self.phase_query, self.memory_proj):
            nn.init.normal_(layer.weight, std=.02)
            nn.init.zeros_(layer.bias)

    def forward(self, context: torch.Tensor, roi_embed: torch.Tensor,
                state: torch.Tensor, phase: torch.Tensor) -> tuple:
        mem_proj = self.memory_proj(state)
        roi_e = roi_embed if roi_embed.dtype == mem_proj.dtype else roi_embed.to(mem_proj.dtype)
        memory = mem_proj + roi_e[None]
        mq = self.multiscale_query(state)
        pq = self.phase_query(phase)
        qs = self.query_scales if self.query_scales.dtype == mq.dtype else self.query_scales.to(mq.dtype)
        delta = qs[0] * mq.unsqueeze(2) + qs[1] * pq
        return memory, delta, self.memory_logit.sigmoid()


class SpatiotemporalLoopCore(nn.Module):
    """未来潜状态共享时空分解循环核（Prelude → K 轮循环精炼 → 共享解码）。

    在权重共享的 CausalTemporalAttention（沿未来时距 H，严格因果）、
    SCGuidedROIAttention（沿 ROI 轴 F，注入共享图先验 A_eff）和 FFN 之外，
    为每轮迭代保留轻量独立参数：输入锚定门控、循环步嵌入、三处 RMSNorm、
    逐头图偏置 beta_k、三处残差步长缩放 gamma_k 以及条件缩放系数，
    用以防止多轮激活膨胀与跨 ROI 过平滑。
    """

    def __init__(self, dim: int, num_heads: int = 4, num_loops: int = 3,
                 ff_ratio: int = 4, dropout: float = 0.1,
                 horizon: int = 32):
        super().__init__()
        if int(num_loops) < 1:
            raise ValueError(f"num_loops 必须 >= 1，收到 {num_loops}")
        if int(ff_ratio) < 1:
            raise ValueError(f"ff_ratio 必须 >= 1，收到 {ff_ratio}")
        if int(horizon) < 1:
            raise ValueError(f"horizon 必须 >= 1，收到 {horizon}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.num_loops = int(num_loops)
        self.ff_ratio = int(ff_ratio)
        self.horizon = int(horizon)

        self.anchor_proj = nn.Linear(self.dim, self.dim)
        nn.init.normal_(self.anchor_proj.weight, std=0.02)
        nn.init.zeros_(self.anchor_proj.bias)

        self.attn_temporal = CausalTemporalAttention(self.dim, self.num_heads, dropout)
        self.attn_roi = SCGuidedROIAttention(
            self.dim, self.num_heads, dropout, learnable_beta=False)
        ff_dim = self.ff_ratio * self.dim
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, self.dim))
        self.dropout = nn.Dropout(dropout)

        self.loop_embed = nn.Parameter(torch.zeros(self.num_loops, self.dim))
        nn.init.trunc_normal_(self.loop_embed, std=0.02)
        self.anchor_gates = nn.Parameter(torch.full((self.num_loops, self.dim), 0.1))
        self.norm_temporal = nn.ModuleList([RMSNorm(self.dim) for _ in range(self.num_loops)])
        self.norm_roi = nn.ModuleList([RMSNorm(self.dim) for _ in range(self.num_loops)])
        self.norm_ffn = nn.ModuleList([RMSNorm(self.dim) for _ in range(self.num_loops)])
        self.beta_steps = nn.Parameter(torch.ones(self.num_loops, self.num_heads))
        self.beta_sign_steps = nn.Parameter(torch.zeros(self.num_loops, self.num_heads))
        # 零初始化时距图门控：2 * sigmoid(0) == 1.0，保持恒等起点。
        self.graph_horizon_logits = nn.Parameter(torch.zeros(self.num_loops, self.horizon))
        self.gamma_temporal = nn.Parameter(torch.full((self.num_loops, self.dim), 0.1))
        self.gamma_roi = nn.Parameter(torch.full((self.num_loops, self.dim), 0.1))
        self.gamma_ffn = nn.Parameter(torch.full((self.num_loops, self.dim), 0.1))
        self.loop_cond_scale = nn.Parameter(torch.ones(self.num_loops))

    def step(self, z: torch.Tensor, anchor: torch.Tensor, step: int,
             adj: torch.Tensor, log_adj: Optional[torch.Tensor] = None,
             cond_scale: Optional[torch.Tensor] = None,
             cond_shift: Optional[torch.Tensor] = None,
             signed_adj: Optional[torch.Tensor] = None) -> torch.Tensor:
        """执行第 step 轮（0 <= step < num_loops）时空分解更新，保持未来因果性。"""
        if not 0 <= step < self.num_loops:
            raise ValueError(f"step={step} 超出 [0, {self.num_loops})")
        dtype = z.dtype
        gate = self.anchor_gates[step]
        if gate.dtype != dtype:
            gate = gate.to(dtype)
        le = self.loop_embed[step]
        if le.dtype != dtype:
            le = le.to(dtype)
        anc = anchor if anchor.dtype == dtype else anchor.to(dtype)
        u = z + gate.view(1, 1, 1, -1) * anc + le.view(1, 1, 1, -1)
        if cond_scale is not None and cond_shift is not None:
            cs = self.loop_cond_scale[step]
            if cs.dtype != dtype:
                cs = cs.to(dtype)
            sc = cond_scale if cond_scale.dtype == dtype else cond_scale.to(dtype)
            sh = cond_shift if cond_shift.dtype == dtype else cond_shift.to(dtype)
            b = u.shape[0]
            u = u * (1.0 + cs * sc.view(b, 1, 1, -1)) + cs * sh.view(b, 1, 1, -1)

        gt = self.gamma_temporal[step]
        if gt.dtype != dtype:
            gt = gt.to(dtype)
        h = u + gt.view(1, 1, 1, -1) * self.dropout(
            self.attn_temporal(self.norm_temporal[step](u)))

        gr = self.gamma_roi[step]
        if gr.dtype != dtype:
            gr = gr.to(dtype)
        h_len = h.shape[2]
        if h_len > self.horizon:
            raise ValueError(f"未来时距 {h_len} 超过图门控长度 {self.horizon}")
        gamma_h = 2.0 * torch.sigmoid(self.graph_horizon_logits[step, :h_len])
        beta_eff = gamma_h.unsqueeze(-1) * self.beta_steps[step].unsqueeze(0)
        h = h + gr.view(1, 1, 1, -1) * self.dropout(
            self.attn_roi(self.norm_roi[step](h), adj, log_adj=log_adj,
                          beta_override=beta_eff,
                          signed_adj=signed_adj,
                          beta_sign_override=self.beta_sign_steps[step]))

        gf = self.gamma_ffn[step]
        if gf.dtype != dtype:
            gf = gf.to(dtype)
        return h + gf.view(1, 1, 1, -1) * self.dropout(
            self.ffn(self.norm_ffn[step](h)))

    def forward(self, z0: torch.Tensor, adj: torch.Tensor,
                log_adj: Optional[torch.Tensor] = None,
                cond_scale: Optional[torch.Tensor] = None,
                cond_shift: Optional[torch.Tensor] = None,
                signed_adj: Optional[torch.Tensor] = None) -> torch.Tensor:
        """从初始锚点 z0 [B,F,H,D] 连续执行全部循环步并返回末步表征。"""
        anchor = self.anchor_proj(z0)
        z = z0
        for idx in range(self.num_loops):
            z = self.step(z, anchor, idx, adj, log_adj=log_adj,
                          cond_scale=cond_scale, cond_shift=cond_shift,
                          signed_adj=signed_adj)
        return z


class CPMHorizonHead(nn.Module):
    """CPM 全 horizon 预测头：Prelude 交叉注意力 + 共享时空分解 Loop Core。

    未来查询::

        q_{i,h} = e^ROI_i + e^horizon_h

    先经 Prelude 交叉注意力层从可见历史上下文 ``H_context ∈ R^{B×F×P×D}``
    初始化未来锚点 ``Z^(0)``，再由 ``SpatiotemporalLoopCore`` 执行 ``K`` 轮
    未来因果时间交互与图引导跨 ROI 空间耦合，最后由共享 ``out_norm -> out_proj``
    解码未来轨迹及中间循环预测（供 Ouro 式深监督使用）。
    """

    def __init__(self, dim: int, horizon: int, num_heads: int = 4,
                 num_layers: int = 1, dropout: float = 0.1,
                 cond_dim: Optional[int] = None,
                 cond_lambda: float = 1.0,
                 cond_rng_isolated: bool = False,
                 loop_steps: int = 3,
                 loop_ff_ratio: int = 4):
        super().__init__()
        if horizon < 1:
            raise ValueError(f"cpm_horizon 必须 >= 1，收到 {horizon}")
        self.dim = int(dim)
        self.horizon = int(horizon)
        self.loop_steps = int(loop_steps)
        self.horizon_embed = nn.Parameter(torch.zeros(self.horizon, self.dim))
        nn.init.trunc_normal_(self.horizon_embed, std=0.02)

        self.layers = nn.ModuleList()
        for _ in range(int(num_layers)):
            self.layers.append(nn.ModuleDict({
                'norm_q': RMSNorm(self.dim),
                'norm_m': RMSNorm(self.dim),
                'attn': _CrossAttention(self.dim, num_heads, dropout),
                'norm_ffn': RMSNorm(self.dim),
                'ffn': nn.Sequential(
                    nn.Linear(self.dim, 4 * self.dim), nn.GELU(),
                    nn.Dropout(dropout), nn.Linear(4 * self.dim, self.dim)),
                'drop': nn.Dropout(dropout),
            }))
        self.loop_core = SpatiotemporalLoopCore(
            dim=self.dim, num_heads=num_heads, num_loops=self.loop_steps,
            ff_ratio=loop_ff_ratio, dropout=dropout,
            horizon=self.horizon)
        self.out_norm = RMSNorm(self.dim)
        self.out_proj = nn.Linear(self.dim, 1)
        # 条件 FiLM 的构造不推进全局 RNG（条件注入实验下 H0/H1 非条件参数逐位一致）
        with _rng_scope(cond_rng_isolated):
            self.film = (ConditionFiLM(cond_dim, self.dim, lam=cond_lambda)
                         if cond_dim else None)
        self.dynamic_adapter = DynamicForecastAdapter(dim)

    def forward(self, context: torch.Tensor, roi_embed: torch.Tensor,
                cond: Optional[torch.Tensor] = None,
                multiscale_state: Optional[torch.Tensor] = None,
                phase_features: Optional[torch.Tensor] = None,
                *, adj: torch.Tensor,
                log_adj: Optional[torch.Tensor] = None,
                signed_adj: Optional[torch.Tensor] = None,
                return_features: bool = False,
                return_loop_preds: bool = False):
        """
        Args:
            context: [B, F, P, D] backbone 上下文 token
            roi_embed: [F, D] ROI 嵌入（与 patch embedding 共享）
            cond: [B, C] 或 None
            adj: [B, F, F] 模型级共享图先验 A_eff
        Returns:
            x̂ [B, F, H]（归一化空间的未来轨迹预测），以及可选的末步特征与中间循环预测
        """
        b, f, p, d = context.shape
        h_out = self.horizon
        extra_memory, delta, memory_scale = self.dynamic_adapter(
            context, roi_embed, multiscale_state, phase_features)
        # 查询 [B, F, H, D] = e^ROI + e^horizon，保持与动态查询同精度（避免 AMP 下无意升回 FP32）
        q_dtype = delta.dtype
        roi_q = roi_embed if roi_embed.dtype == q_dtype else roi_embed.to(q_dtype)
        hor_q = self.horizon_embed if self.horizon_embed.dtype == q_dtype else self.horizon_embed.to(q_dtype)
        q = roi_q.view(1, f, 1, d) + hor_q.view(1, 1, h_out, d)
        queries = q.expand(b, f, h_out, d) + delta
        cond_scale, cond_shift = (None, None)
        if self.film is not None and cond is not None:
            cond_scale, cond_shift = self.film(cond)
            if cond_scale.dtype != queries.dtype:
                cond_scale = cond_scale.to(queries.dtype)
                cond_shift = cond_shift.to(queries.dtype)
            queries = queries * (1.0 + cond_scale.view(b, 1, 1, d)) \
                + cond_shift.view(b, 1, 1, d)
        # 额外记忆以小门控残差读取；两组记忆都只来自可见历史。
        ctx_flat = context.reshape(b, -1, d)
        if ctx_flat.dtype != extra_memory.dtype:
            extra_memory = extra_memory.to(ctx_flat.dtype)
        m_base = torch.cat((ctx_flat, extra_memory), 1)
        q_flat = queries.reshape(b, f * h_out, d)
        for layer in self.layers:
            attn_out = layer['attn'](layer['norm_q'](q_flat),
                                     layer['norm_m'](m_base), memory_scale,
                                     f)
            q_flat = q_flat + layer['drop'](attn_out)
            q_flat = q_flat + layer['drop'](layer['ffn'](layer['norm_ffn'](q_flat)))

        z0 = q_flat.reshape(b, f, h_out, d)
        anchor = self.loop_core.anchor_proj(z0)
        z = z0
        loop_preds = []
        for idx in range(self.loop_steps):
            z = self.loop_core.step(
                z, anchor, idx, adj, log_adj=log_adj,
                cond_scale=cond_scale, cond_shift=cond_shift,
                signed_adj=signed_adj)
            feat = self.out_norm(z)
            if return_loop_preds and idx < self.loop_steps - 1:
                loop_preds.append(self.out_proj(feat.reshape(b, f * h_out, d)).view(b, f, h_out))
        features = feat
        out = self.out_proj(features.reshape(b, f * h_out, d)).view(b, f, h_out)
        if return_features and return_loop_preds:
            return out, features, loop_preds
        if return_features:
            return out, features
        if return_loop_preds:
            return out, loop_preds
        return out


class _CrossAttention(nn.Module):
    """多头交叉注意力（q 来自查询集，k/v 来自记忆集；SDPA 实现，无 mask）。"""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim({dim}) 必须能被 num_heads({num_heads}) 整除")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.q_proj = nn.Linear(self.dim, self.dim)
        self.kv_proj = nn.Linear(self.dim, self.dim * 2)
        self.out_proj = nn.Linear(self.dim, self.dim)
        self.dropout = float(dropout)

    def forward(self, q: torch.Tensor, memory: torch.Tensor,
                memory_scale: torch.Tensor,
                extra_memory_count: int) -> torch.Tensor:
        """q [B, Nq, D]，memory [B, Nm, D] → [B, Nq, D]。"""
        b, nq, _ = q.shape
        qh = self.q_proj(q).view(b, nq, self.num_heads, self.head_dim
                                 ).transpose(1, 2)             # [B,h,Nq,d]
        kh, vh = self.kv_proj(memory).chunk(2, dim=-1)
        kh = kh.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        vh = vh.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        dropout = self.dropout if self.training else 0.0
        # 两组历史记忆共享投影，各自归一化后通过门控残差融合。
        split = kh.shape[2] - extra_memory_count
        out = F.scaled_dot_product_attention(qh, kh[:, :, :split], vh[:, :, :split], dropout_p=dropout)
        extra = F.scaled_dot_product_attention(qh, kh[:, :, split:], vh[:, :, split:], dropout_p=dropout)
        ms = memory_scale if memory_scale.dtype == out.dtype else memory_scale.to(out.dtype)
        out = out + ms * extra
        out = out.transpose(1, 2).reshape(b, nq, self.dim)
        return self.out_proj(out)


class NeuroTwinTFM(nn.Module):
    """历史 [B,F,1,K] → 未来 [B,F,H]；条件统计量来自训练集快照。"""

    def __init__(self, features: int = 116, context_max: int = 64,
                 patch_len: int = 8, dim: int = 256, num_layers: int = 4,
                 num_heads: int = 4, ff_ratio: int = 4, dropout: float = 0.1,
                 sc_prior_mode: str = 'soft_prior', sc_lambda_mode: str = 'global',
                 sc_lambda_init: float = 0.7, sc_prior_rank: int = 12,
                 sc_delta_a: bool = True, sc_delta_rank: Optional[int] = None,
                 sc_sinkhorn_iters: int = 64, cpm_horizon: int = 32,
                 cpm_layers: int = 1, cpm_loop_steps: int = 3,
                 cpm_loop_ff_ratio: int = 4, condition_config: Optional[dict] = None,
                 condition_stats_payload: Optional[dict] = None,
                 condition_arm: Optional[str] = None, use_revin: bool = True,
                 multiscale_channels: int = 64,
                 phase_modes: int = 13, tr_seconds: float = 2.,
                 cov_rank: int = 8,
                 max_rho: float = 0.98, min_sigma: float = 1e-3,
                 sample_seed: int = DEFAULT_SAMPLE_SEED,
                 temporal_freq_max_hz: float = 0.15,
                 use_lcr: bool = False,
                 use_local_osc: bool = False,
                 local_freq_init_hz: float = 0.045):
        super().__init__()
        if patch_len < 1 or context_max < patch_len:
            raise ValueError('patch_len 必须位于 [1, context_max]')
        self.features, self.context_max = int(features), int(context_max)
        self.patch_len, self.dim = int(patch_len), int(dim)
        self.cpm_horizon = int(cpm_horizon)
        self.cpm_loop_steps = int(cpm_loop_steps)
        self.cpm_loop_ff_ratio = int(cpm_loop_ff_ratio)
        self.use_revin = bool(use_revin)
        self.cov_rank = int(cov_rank)
        self.default_sample_seed = int(sample_seed)
        self.temporal_kernel = 'complex_ar1'
        self.temporal_freq_max_hz = float(temporal_freq_max_hz)
        self.use_local_osc = bool(use_local_osc)
        self.local_freq_init_hz = float(local_freq_init_hz)
        self.condition_cfg_dict = dict(condition_config) if condition_config else None
        cfg_arm = (condition_config or {}).get('arm')
        if condition_arm is not None and condition_arm not in ARMS:
            raise ValueError(f'未知条件臂: {condition_arm}')
        if condition_arm is not None and cfg_arm is not None and condition_arm != cfg_arm:
            raise ValueError('condition_arm 与 condition_config.arm 不一致')
        if condition_arm not in (None, 'none') and condition_config is None:
            raise ValueError('字段条件需要 condition_config 和训练统计量')
        self.rev_norm = BrainRevIN(features) if use_revin else None
        self.sc_prior = SoftAnatomicalPrior(
            features=features, seq_len=context_max, mode=sc_prior_mode,
            rank=sc_prior_rank, lambda_mode=sc_lambda_mode,
            lambda_init=sc_lambda_init, delta_a=sc_delta_a,
            delta_rank=sc_delta_rank, sinkhorn_iters=sc_sinkhorn_iters)
        self.conditioner = None
        condition_cfg = ConditioningConfig.from_dict(condition_config) if condition_config else None
        self.conditioning_on = condition_cfg is not None and condition_cfg.arm != 'none'
        cond_dim = 0
        if self.conditioning_on:
            from utils.condition_schema import ConditionStats, schema_for
            if not condition_stats_payload:
                raise ValueError('字段条件需要 train-only 统计量快照')
            specs = schema_for(condition_cfg.group)
            stats = ConditionStats.from_dict(specs, condition_stats_payload)
            with isolated_global_rng():
                self.conditioner = build_condition_encoder(specs, stats, condition_cfg)
            cond_dim = condition_cfg.cond_dim
        self.cond_dim = cond_dim
        self.patch_embed = TemporalPatchEmbed(
            features=features, context_max=context_max, patch_len=patch_len,
            dim=dim, dropout=dropout)
        self.blocks = nn.ModuleList([
            TFMEncoderBlock(dim=dim, num_heads=num_heads, ff_ratio=ff_ratio, dropout=dropout)
            for _ in range(num_layers)])
        self.final_norm = RMSNorm(dim)
        self.cpm_head = CPMHorizonHead(
            dim=dim, horizon=cpm_horizon, num_heads=num_heads,
            num_layers=cpm_layers, dropout=dropout, cond_dim=cond_dim or None,
            cond_rng_isolated=self.conditioning_on,
            loop_steps=self.cpm_loop_steps, loop_ff_ratio=self.cpm_loop_ff_ratio)
        self.multiscale_encoder = MultiScaleTemporalEncoder(multiscale_channels, dim)
        self.phase_forecast = LocalGlobalPhaseForecast(
            context_max, cpm_horizon, dim, phase_modes, tr_seconds)
        self.cov_head = HorizonLowRankCovHead(
            dim=dim, num_rois=features, horizon=cpm_horizon,
            cov_rank=self.cov_rank,
            max_rho=max_rho, min_sigma=min_sigma,
            tr_seconds=tr_seconds,
            freq_max_hz=self.temporal_freq_max_hz,
            cond_dim=cond_dim,
            spectral_cond_dim=self.phase_forecast.spectral_summary_dim,
            use_local_osc=self.use_local_osc,
            local_freq_init_hz=self.local_freq_init_hz)
        self.temporal_calibrator = TemporalCalibrator.from_model(self, 'lcr') if use_lcr else None
        self.register_buffer('_roi_eye', torch.eye(self.features, dtype=torch.bool), persistent=False)
        h_norm = torch.arange(1, self.cpm_horizon + 1, dtype=torch.float32) / self.cpm_horizon
        self.register_buffer('_horizon_alpha_buf', 1.0 - 0.8 * torch.sigmoid((h_norm - 0.4) * 10), persistent=False)

    def _prepare_condition(self, condition, condition_epoch=None):
        if condition is None:
            return None
        if self.conditioner is None:
            raise ValueError('当前模型没有条件编码器，却收到 condition')
        return self.conditioner(condition['cond_z'], condition['cond_code'],
                                condition['cond_mask'],
                                subject_index=condition.get('subject_index'),
                                epoch=condition_epoch)

    def _history_fc_signed(self, x_grid: torch.Tensor) -> torch.Tensor:
        r = x_grid - x_grid.mean(dim=-1, keepdim=True)
        num = torch.bmm(r, r.transpose(1, 2))
        denom = torch.sqrt((r * r).sum(-1, keepdim=True) + 1e-6)
        corr = num / (denom * denom.transpose(1, 2))
        n = x_grid.shape[1]
        eye = self._roi_eye if n == self.features else torch.eye(n, dtype=torch.bool, device=x_grid.device)
        return corr.masked_fill(eye, 0.0)

    def _history_fc_adj(self, x_grid: torch.Tensor) -> torch.Tensor:
        return self._history_fc_signed(x_grid).abs()

    def _encode_with_signed(self, x_grid: torch.Tensor):
        signed_fc = self._history_fc_signed(x_grid)
        graph = self.sc_prior(x_grid.unsqueeze(2), signed_fc.abs())
        tokens = self.patch_embed(x_grid)
        adj = graph['A_eff']
        log_adj = torch.log((adj + 1e-6).clamp_min(0.0))
        for block in self.blocks:
            tokens = block(tokens, adj, log_adj=log_adj, signed_adj=signed_fc)
        return self.final_norm(tokens), graph, log_adj, signed_fc

    def _encode(self, x_grid: torch.Tensor):
        tokens, graph, log_adj, _ = self._encode_with_signed(x_grid)
        return tokens, graph, log_adj

    def _horizon_alpha(self, reference: torch.Tensor) -> torch.Tensor:
        """无参时距混合权重 alpha(h)：H1≈0.98 / H8≈0.854 / H32≈0.202。"""
        buf = self._horizon_alpha_buf
        return buf if buf.dtype == reference.dtype else buf.to(dtype=reference.dtype)

    def _revin_channel_scale(self, norm_stats) -> Optional[torch.Tensor]:
        if self.rev_norm is None or norm_stats is None:
            return None
        _, stdev = norm_stats
        scale = stdev.squeeze(-1).squeeze(-1).float()
        if self.rev_norm.affine:
            w = self.rev_norm.affine_weight.float().view(1, -1) + self.rev_norm.eps
            scale = scale / w
        return scale

    def _fuse_and_denorm(self, cpm_raw: torch.Tensor, alpha: torch.Tensor,
                         oscillation: torch.Tensor, gate: torch.Tensor,
                         norm_stats) -> torch.Tensor:
        fused = alpha * cpm_raw + (1 - alpha) * oscillation + gate * oscillation
        if self.rev_norm is not None:
            return self.rev_norm(
                fused.unsqueeze(-1), 'denorm', stats=norm_stats).squeeze(-1)
        return fused

    def forward(self, x: torch.Tensor, condition: Optional[dict] = None,
                condition_epoch: Optional[int] = None,
                return_tokens: bool = False, *, return_future_features: bool = False,
                return_loop_preds: bool = False,
                num_samples: int = 0, generator: Optional[torch.Generator] = None,
                sample_seed: Optional[int] = None,
                fidelity_detached_samples: int = 0,
                return_temporal_logits: bool = False) -> tuple:
        """输出完整 [B,F,H] 预测均值及低秩空间协方差、采样轨迹与图/条件辅助信息；不读取未来。"""
        x_grid, _ = build_context_grid(x)
        norm_stats = None
        if self.rev_norm is not None:
            normalized, norm_stats = self.rev_norm(x, 'norm')
            x_grid = normalized[:, :, 0, :]
        cond = self._prepare_condition(condition, condition_epoch)
        tokens, graph, log_adj, signed_adj = self._encode_with_signed(x_grid)
        state = self.multiscale_encoder(x_grid)
        phase_features, oscillation, spectral_summary = self.phase_forecast(
            x_grid, state, return_spectral_summary=True)
        want_loop_preds = bool(self.training or self.cpm_head.training or return_loop_preds) and self.cpm_head.loop_steps > 1
        head_out = self.cpm_head(
            tokens, self.patch_embed.roi_embed, cond, state, phase_features,
            adj=graph['A_eff'], log_adj=log_adj, signed_adj=signed_adj,
            return_features=True, return_loop_preds=want_loop_preds)
        if want_loop_preds:
            prediction, future_features, loop_cpm_preds = head_out
        else:
            prediction, future_features = head_out
            loop_cpm_preds = None
        cpm_prediction = prediction
        gate = self.phase_forecast.correction_gate(state, phase_features)
        # 时距依赖无参混合 alpha(h)：短程以 CPM 为主，长程以小波锚定振荡为主。
        alpha = self._horizon_alpha(prediction)
        prediction = self._fuse_and_denorm(
            prediction, alpha, oscillation, gate, norm_stats)
        dynamic = dict(multiscale_state=state, phase_features=phase_features,
                       oscillation_pred=oscillation, oscillation_gate=gate)
        channel_scale = self._revin_channel_scale(norm_stats)
        cov = self.cov_head(
            future_features, channel_scale=channel_scale, cond=cond,
            spectral_summary=spectral_summary)
        if self.temporal_calibrator is not None:
            cov = self.temporal_calibrator(cov)
        aux = {
            'sc_prior': graph,
            'norm_stats': norm_stats,
            'L': cov['L'],
            'sigma': cov['sigma'],
            'rho_z': cov['rho_z'],
            'rho_u': cov['rho_u'],
            'omega_z': cov['omega_z'],
            'freq_z_hz': cov['freq_z_hz'],
            'channel_scale': channel_scale,
        }
        if 'omega_u' in cov:
            aux['omega_u'] = cov['omega_u']
            aux['freq_u_hz'] = cov['freq_u_hz']
        if return_temporal_logits:
            aux.update({key: cov[key] for key in ('rho_z_logits', 'rho_u_logits', 'freq_z_logits')})
            if 'freq_u_logits' in cov:
                aux['freq_u_logits'] = cov['freq_u_logits']
        if loop_cpm_preds is not None:
            aux['loop_preds'] = [
                self._fuse_and_denorm(p_k, alpha, oscillation, gate, norm_stats)
                for p_k in loop_cpm_preds
            ]
        if int(num_samples) > 0:
            fd_count = int(fidelity_detached_samples)
            samp_out = reparameterized_complex_ar1_sample(
                prediction, cov['L'], cov['sigma'], cov['rho_z'], cov['rho_u'],
                cov['omega_z'], num_samples=int(num_samples),
                omega_u=cov.get('omega_u'),
                generator=generator, seed=sample_seed,
                fidelity_detached_count=fd_count)
            if fd_count > 0:
                aux['samples'], aux['samples_fidelity'] = samp_out
            else:
                aux['samples'] = samp_out
        if return_future_features:
            aux.update(future_features=future_features, cpm_prediction=cpm_prediction)
        if cond is not None:
            aux['condition_embedding'] = cond
        if return_tokens:
            aux['history_tokens'] = tokens
            aux.update(dynamic)
        return prediction, aux

    def sample(self, x: torch.Tensor, condition: Optional[dict] = None,
               num_samples: int = 24, *, generator: Optional[torch.Generator] = None,
               seed: Optional[int] = None, return_dist: bool = False):
        """固定或显式种子的平稳 AR(1) 重参数采样接口，默认返回 [B, S, F, H]。"""
        effective_seed = (
            self.default_sample_seed
            if (seed is None and generator is None and not self.training)
            else seed
        )
        mu, aux = self.forward(
            x, condition=condition, num_samples=int(num_samples),
            generator=generator, sample_seed=effective_seed)
        if return_dist:
            return aux['samples'], mu, aux
        return aux['samples']

    @staticmethod
    def covariance_matrices(L: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """显式构造 [B, H, F, F] 空间协方差矩阵 Sigma_h = L_h L_h^T + diag(sigma_h^2)。"""
        with torch.autocast(device_type=L.device.type, enabled=False):
            Lf = L.float()
            var = sigma.float().square()
            return torch.matmul(Lf, Lf.transpose(-1, -2)) + torch.diag_embed(var)

    def forecast_horizon(self, history: torch.Tensor,
                         condition: Optional[dict] = None) -> torch.Tensor:
        """公开预测接口：[B,K,F] → [B,H,F]。"""
        if history.ndim != 3:
            raise ValueError('history 期望 [B,K,F]')
        prediction, _ = self(history.transpose(1, 2).unsqueeze(2), condition=condition)
        return prediction.transpose(1, 2)

    def predict_next_state(self, history: torch.Tensor,
                           condition: Optional[dict] = None) -> dict:
        prediction, aux = self(history.transpose(1, 2).unsqueeze(2), condition=condition)
        first = prediction[:, :, :1]
        return {'pred_next': first, 'pred_delta': first - history[:, -1, :, None],
                'pred': first.unsqueeze(-1), 'aux_info': aux}
