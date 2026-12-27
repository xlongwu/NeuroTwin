# coding=utf-8
"""机制可信度验收：结构路径拆解、Top-K 忠实度、跨站点稳健性与合成真值前向验收。

全程对正式概率方案冻结权重与数据执行只读推理，不修改模型结构、训练代码或权重。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import json
import math
from pathlib import Path
import time
import types
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.metrics import roc_auc_score
import torch

from analysis.aal_atlas import load_analysis_atlas
from analysis.attribution_acceptance import site_signflip
from analysis.condition_usage import zero_condition
from analysis.metadata_registry import (
    align_subject_metadata,
    load_subject_metadata,
    summarize_aal116_metadata,
)
from analysis.interpretability import (
    check_metadata,
    dump,
    fixed_revin,
    integrated_gradients,
    load_npz,
    save_npz,
)
from analysis.mechanistic_features import mapped_condition
from analysis.next_point_eval import bh_fdr
from analysis.official_downstream import point
from analysis.official_inference import (
    OFFICIAL_NAME,
    ROLES,
    load_registered,
    registered_target_loader,
)
from analysis.pathology_dynamics import (
    anchor_cube,
    resolve_site_matched_membership,
)
from main import forecast_batch
from model import ROOT, default_data_root
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from train.forecast_metrics import network_spectral_metrics, sample_long_horizon_metrics
from train.prob_losses import (
    energy_score_per_horizon,
    low_rank_gaussian_nll_per_horizon,
    variogram_score_components,
)
from utils.common import set_seed
from utils.condition_schema import ConditionStats, file_sha256, schema_for
from utils.site_subset import parse_site

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'
VIEW = '仅共享人口学'
Z_90 = 1.6448536269514722

ROI_TOP_KS = (0, 5, 10, 20, 30, 50, 70, 90)
EDGE_TOP_PCTS = (0, 5, 10, 20, 35, 50, 70, 90)
RANDOM_SEEDS = (2024, 2025, 2026)

ABLATION_CONFIGS = (
    '完整模型',
    '关闭有符号图偏置',
    '关闭全部图先验',
    '切断跨区交互_仅自注意力',
    '关闭多尺度相位演化',
    '关闭多尺度卷积状态',
    '仅历史自回归_无跨区无相位',
)


# ----------------------------------------------------------------------------
# 只读前向干预上下文管理器
# ----------------------------------------------------------------------------
def _roi_attention_modules(model) -> List[torch.nn.Module]:
    mods = [block.attn_roi for block in getattr(model, 'blocks', [])]
    loop_core = getattr(getattr(model, 'cpm_head', None), 'loop_core', None)
    if loop_core is not None and hasattr(loop_core, 'attn_roi'):
        mods.append(loop_core.attn_roi)
    return mods


@contextmanager
def graph_prior_intervention(model, mode: str):
    """临时屏蔽图先验偏置（signed_adj 或 log_adj + signed_adj），不改动模型权重。"""
    if mode not in ('no_signed_graph', 'no_graph_prior'):
        raise ValueError(f'未知图先验干预模式：{mode}')
    handles = []

    def pre_hook(_mod, args, kwargs):
        new_kwargs = dict(kwargs)
        adj = args[1] if len(args) > 1 else new_kwargs.get('adj')
        if mode == 'no_signed_graph':
            if 'signed_adj' in new_kwargs and new_kwargs['signed_adj'] is not None:
                new_kwargs['signed_adj'] = torch.zeros_like(new_kwargs['signed_adj'])
        else:
            if adj is not None:
                new_kwargs['log_adj'] = torch.zeros_like(adj)
            if 'signed_adj' in new_kwargs and new_kwargs['signed_adj'] is not None:
                new_kwargs['signed_adj'] = torch.zeros_like(new_kwargs['signed_adj'])
        return args, new_kwargs

    for mod in _roi_attention_modules(model):
        handles.append(mod.register_forward_pre_hook(pre_hook, with_kwargs=True))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def masked_graph_attention(model, keep_mask: torch.Tensor):
    """临时遮罩 SCGuidedROIAttention 中被屏蔽边的注意力得分（对角强制保留）。"""
    mods = _roi_attention_modules(model)
    originals = [(mod, mod.forward) for mod in mods]
    if keep_mask.ndim == 2:
        f = keep_mask.shape[0]
        eye = torch.eye(f, dtype=torch.bool, device=keep_mask.device)
        effective_mask = (keep_mask.bool() | eye).unsqueeze(0).unsqueeze(1).unsqueeze(1)  # [1,1,1,F,F]
    elif keep_mask.ndim == 3:
        f = keep_mask.shape[-1]
        eye = torch.eye(f, dtype=torch.bool, device=keep_mask.device).unsqueeze(0)
        effective_mask = (keep_mask.bool() | eye).unsqueeze(1).unsqueeze(1)  # [B,1,1,F,F]
    else:
        raise ValueError(f'keep_mask 期望 2D 或 3D，收到 {tuple(keep_mask.shape)}')

    def make_forward():
        def forward(
            self,
            x: torch.Tensor,
            adj: torch.Tensor,
            log_adj: Optional[torch.Tensor] = None,
            beta_override: Optional[torch.Tensor] = None,
            signed_adj: Optional[torch.Tensor] = None,
            beta_sign_override: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            b, f, p, d = x.shape
            beta_src = self.beta if beta_override is None else beta_override
            if beta_src is None:
                raise ValueError('SCGuidedROIAttention 未启用内部 beta 时必须传入 beta_override')
            qkv = self.qkv(x).permute(0, 2, 1, 3).reshape(
                b * p, f, 3, self.num_heads, self.head_dim
            )
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            bias = (
                torch.log((adj + self.LOG_EPS).clamp_min(0.0))
                if log_adj is None
                else log_adj
            )
            attn_term = self._expand_graph_term(bias, beta_src, b, p, f, q.dtype)
            beta_sign_src = self.beta_sign if beta_sign_override is None else beta_sign_override
            if signed_adj is not None and beta_sign_src is not None:
                attn_term = attn_term + self._expand_graph_term(
                    signed_adj, beta_sign_src, b, p, f, q.dtype
                )
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = scores.reshape(b, p, self.num_heads, f, f) + attn_term
            km = effective_mask if effective_mask.device == scores.device else effective_mask.to(scores.device)
            if km.shape[0] != 1 and km.shape[0] != b:
                if b % km.shape[0] == 0:
                    km = km.repeat_interleave(b // km.shape[0], dim=0)
                else:
                    raise ValueError(f'keep_mask batch={km.shape[0]} 与输入 batch={b} 不匹配')
            scores = scores.masked_fill(~km, torch.finfo(scores.dtype).min)
            attn = scores.softmax(dim=-1)
            out = attn.flatten(0, 1) @ v
            out = self.out_proj(out.transpose(1, 2).reshape(b * p, f, d))
            return out.reshape(b, p, f, d).permute(0, 2, 1, 3)

        return forward

    for mod, _ in originals:
        mod.forward = types.MethodType(make_forward(), mod)
    try:
        yield
    finally:
        for mod, orig in originals:
            mod.forward = orig


@contextmanager
def phase_intervention(model, disable_phase: bool = False, disable_multiscale: bool = False):
    """临时屏蔽多尺度相位演化与/或多尺度卷积状态分支。"""
    handles = []
    if disable_phase and hasattr(model, 'phase_forecast'):
        def zero_phase(_mod, _inp, output):
            if isinstance(output, tuple):
                return tuple(torch.zeros_like(t) for t in output)
            return torch.zeros_like(output)

        handles.append(model.phase_forecast.register_forward_hook(zero_phase))

    if disable_multiscale and hasattr(model, 'multiscale_encoder'):
        def zero_ms(_mod, _inp, output):
            return torch.zeros_like(output)
        handles.append(model.multiscale_encoder.register_forward_hook(zero_ms))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def apply_structural_config(model, config_name: str, num_rois: int = 116):
    """按配置名叠加只读结构干预，退出后完整复原。"""
    with ExitStack() as stack:
        if config_name == '完整模型':
            pass
        elif config_name == '关闭有符号图偏置':
            stack.enter_context(graph_prior_intervention(model, 'no_signed_graph'))
        elif config_name == '关闭全部图先验':
            stack.enter_context(graph_prior_intervention(model, 'no_graph_prior'))
        elif config_name == '切断跨区交互_仅自注意力':
            eye = torch.eye(num_rois, dtype=torch.bool)
            stack.enter_context(masked_graph_attention(model, eye))
        elif config_name == '关闭多尺度相位演化':
            stack.enter_context(phase_intervention(model, disable_phase=True))
        elif config_name == '关闭多尺度卷积状态':
            stack.enter_context(phase_intervention(model, disable_multiscale=True))
        elif config_name == '仅历史自回归_无跨区无相位':
            eye = torch.eye(num_rois, dtype=torch.bool)
            stack.enter_context(masked_graph_attention(model, eye))
            stack.enter_context(phase_intervention(model, disable_phase=True))
        else:
            raise ValueError(f'未知结构配置：{config_name}')
        yield


# ----------------------------------------------------------------------------
# 通用概率与忠实度指标计算
# ----------------------------------------------------------------------------
@torch.no_grad()
def compute_horizon_metrics(
    mu: torch.Tensor,
    aux: dict,
    target: torch.Tensor,
    mask: torch.Tensor,
    history_tail_32: torch.Tensor,
    history_full_64: Optional[torch.Tensor] = None,
) -> Dict[str, np.ndarray]:
    """计算 H=18 与 H=32 校准、误差、FC 与 PSD 指标，每项返回 [B] numpy。"""
    mu_f = mu.float()
    tgt_f = target.float()
    L_f = aux['L'].float()
    sig_f = aux['sigma'].float().clamp_min(1e-6)
    samples = aux['samples'].float()  # [B, S, F, H]

    nll_bh, mahal_bh = low_rank_gaussian_nll_per_horizon(mu_f, tgt_f, L_f, sig_f, per_dim=True)
    es_bh = energy_score_per_horizon(samples, tgt_f)
    _, _, vs_sp_bh, vs_tp_b = variogram_score_components(samples, tgt_f, mask=mask, p=0.5)
    vs_b = 0.5 * (vs_sp_bh.mean(-1) + vs_tp_b)

    marg_std = (L_f.square().sum(-1) + sig_f.square()).sqrt().transpose(1, 2)  # [B, F, H]
    abs_err = (tgt_f - mu_f).abs()
    cov90_bh = (abs_err <= Z_90 * marg_std).float().mean(dim=1)  # [B, H]

    samp_net = sample_long_horizon_metrics(samples, tgt_f, mask, history_tail_32)
    mean_net = network_spectral_metrics(mu_f, tgt_f, mask, history_tail_32)

    # H=18 FC64 等长度 46+18 拼接对比
    if history_full_64 is not None:
        ht46 = history_full_64[:, :, -46:].float()
    else:
        ht46 = history_tail_32.float()
    b, s_num, f, _ = samples.shape
    s_cat18 = torch.cat((ht46.unsqueeze(1).expand(b, s_num, f, -1), samples[..., :18]), dim=-1)
    t_cat18 = torch.cat((ht46, tgt_f[..., :18]), dim=-1)

    def _corr_edges(z):
        zc = z - z.mean(-1, keepdim=True)
        zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        mat = zn @ zn.transpose(-1, -2)
        iu = torch.triu_indices(f, f, 1, device=z.device)
        return mat[..., iu[0], iu[1]]

    se18 = _corr_edges(s_cat18.reshape(b * s_num, f, -1)).reshape(b, s_num, -1)
    te18 = _corr_edges(t_cat18)
    se18_c = se18 - se18.mean(-1, keepdim=True)
    te18_c = te18.unsqueeze(1) - te18.unsqueeze(1).mean(-1, keepdim=True)
    fc18_pcc = (
        (se18_c * te18_c).sum(-1)
        / (se18_c.norm(dim=-1) * te18_c.norm(dim=-1)).clamp_min(1e-12)
    ).mean(dim=1)

    return {
        'MAE_H1_8': abs_err[:, :, :8].mean((1, 2)).cpu().numpy(),
        'MAE_H1_18': abs_err[:, :, :18].mean((1, 2)).cpu().numpy(),
        'MAE_H1_32': abs_err.mean((1, 2)).cpu().numpy(),
        'NLL_H1_18': nll_bh[:, :18].mean(-1).cpu().numpy(),
        'NLL_H1_32': nll_bh.mean(-1).cpu().numpy(),
        'ES_H1_18': es_bh[:, :18].mean(-1).cpu().numpy(),
        'ES_H1_32': es_bh.mean(-1).cpu().numpy(),
        'VS': vs_b.cpu().numpy(),
        'Cov90_H1_18': cov90_bh[:, :18].mean(-1).cpu().numpy(),
        'Cov90_H1_32': cov90_bh.mean(-1).cpu().numpy(),
        'Cov90_err_H1_18': (cov90_bh[:, :18].mean(-1) - 0.90).abs().cpu().numpy(),
        'Cov90_err_H1_32': (cov90_bh.mean(-1) - 0.90).abs().cpu().numpy(),
        'Mahalanobis_Ratio': mahal_bh.mean(-1).cpu().numpy(),
        'H18_采样FC_PCC': fc18_pcc.cpu().numpy(),
        'sample_FC64_PCC': samp_net['sample_fc64_pcc'].cpu().numpy(),
        'mean_FC64_PCC': mean_net['fc64_pcc'].cpu().numpy(),
        'sample_PSD_PCC_H17_32': samp_net['sample_psd_shape_pcc_h17_32'].cpu().numpy(),
    }


def compute_curve_monotonicity(x_vals: np.ndarray, y_vals: np.ndarray) -> float:
    """计算屏蔽量 x 与恶化曲线 y 之间的 Spearman 单调秩相关。"""
    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    if len(x) < 3 or np.all(np.isclose(y, y[0])):
        return float('nan')
    return float(stats.spearmanr(x, y).statistic)


def compute_aopc(curve_subj_by_k: np.ndarray) -> np.ndarray:
    """给定 [N_subj, len(K)] 曲线（K[0]=0 为基准），返回逐被试平均增量 AOPC。"""
    arr = np.asarray(curve_subj_by_k, dtype=np.float64)
    if arr.shape[1] < 2:
        return np.zeros(arr.shape[0], dtype=np.float64)
    return np.nanmean(arr[:, 1:] - arr[:, :1], axis=1)


# ----------------------------------------------------------------------------
# 子模块 A：结构路径贡献定量拆解
# ----------------------------------------------------------------------------
def run_structural_ablation(
    out_dir: Path,
    data_root: Path,
    device: str,
    batch_size: int,
    source_cohorts: Sequence[str] = ROLES,
    target_cohorts: Sequence[str] = ROLES,
    limit_batches: Optional[int] = None,
    write_csv_table: bool = True,
) -> pd.DataFrame:
    stage_dir = out_dir / '中间产物/阶段1_可信度/结构消融'
    stage_dir.mkdir(parents=True, exist_ok=True)

    for target in target_cohorts:
        set_seed(2024)
        loader, _, owner, target_args, target_bundle = registered_target_loader(
            OFFICIAL_NAME, target, 'test', batch_size, data_root=data_root
        )
        for source in source_cohorts:
            set_seed(2024)
            model, source_args, source_bundle, identity = load_registered(
                OFFICIAL_NAME, source, device, batch_size, data_root=data_root
            )
            stats_obj = ConditionStats.from_dict(schema_for(source_args.condition_group), source_bundle['stats'])
            unit_dir = stage_dir / f'{OFFICIAL_NAME}_权重{source}_目标{target}'
            unit_dir.mkdir(parents=True, exist_ok=True)
            protocol = {
                '版本': 1, '实验': '阶段1结构路径拆解', '模型': OFFICIAL_NAME,
                '来源权重': identity, '目标队列': target,
                '目标划分哈希': target_bundle['split_hash'],
                '代码SHA256': file_sha256(Path(__file__)),
                '配置清单': list(ABLATION_CONFIGS),
                'limit_batches': limit_batches,
            }
            check_metadata(unit_dir / '身份.json', protocol)
            summary_npz = unit_dir / '汇总.npz'
            if not summary_npz.exists() or limit_batches:
                subj_store: Dict[str, Dict[str, Dict[str, list]]] = {
                    cfg: defaultdict(lambda: defaultdict(list)) for cfg in ABLATION_CONFIGS
                }
                started = time.monotonic()
                torch_dev = torch.device(device)
                for num, batch in enumerate(loader):
                    x, target_fut, mask, _, _ = forecast_batch(batch, torch_dev)
                    if not torch.all(mask > 0):
                        raise ValueError('结构消融要求完整 H32 窗口')
                    cond = mapped_condition(batch['subj_id'], owner.base_dataset.condition_table, stats_obj, VIEW, device)
                    sids = [str(s) for s in batch['subj_id']]
                    hist32 = x[:, :, 0, -32:]
                    hist64 = x[:, :, 0, :]
                    with torch.no_grad():
                        for cfg in ABLATION_CONFIGS:
                            with apply_structural_config(model, cfg, num_rois=x.shape[1]):
                                mu, aux = model(
                                    x, condition=cond, num_samples=24, sample_seed=DEFAULT_SAMPLE_SEED
                                )
                            m_dict = compute_horizon_metrics(mu, aux, target_fut, mask, hist32, hist64)
                            for i, sid in enumerate(sids):
                                for mk, arr in m_dict.items():
                                    subj_store[cfg][sid][mk].append(float(arr[i]))
                    if num % 8 == 0 or num == len(loader) - 1:
                        print(f'[阶段1结构拆解 {source}→{target}] {num+1}/{len(loader)} ({time.monotonic()-started:.1f}s)', flush=True)
                    if limit_batches and num + 1 >= limit_batches:
                        break
                subjects = np.asarray(sorted(subj_store[ABLATION_CONFIGS[0]].keys()), str)
                metric_keys = sorted(subj_store[ABLATION_CONFIGS[0]][subjects[0]].keys())
                cube = np.zeros((len(subjects), len(ABLATION_CONFIGS), len(metric_keys)), dtype=np.float64)
                for ci, cfg in enumerate(ABLATION_CONFIGS):
                    for si, sid in enumerate(subjects):
                        for mi, mk in enumerate(metric_keys):
                            cube[si, ci, mi] = float(np.nanmean(subj_store[cfg][sid][mk]))
                save_npz(
                    summary_npz,
                    subjects=subjects,
                    configs=np.asarray(ABLATION_CONFIGS, str),
                    metric_keys=np.asarray(metric_keys, str),
                    values=cube,
                )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del loader, owner

    if not write_csv_table:
        return pd.DataFrame()
    return summarize_structural_ablation(out_dir)


def summarize_structural_ablation(out_dir: Path) -> pd.DataFrame:
    stage_dir = out_dir / '中间产物/阶段1_可信度/结构消融'
    rows = []
    for unit_dir in sorted(stage_dir.glob('*_权重*_目标*')):
        npz_path = unit_dir / '汇总.npz'
        if not npz_path.exists():
            continue
        ident = json.loads((unit_dir / '身份.json').read_text(encoding='utf-8'))
        src = ident['来源权重']['队列']
        tgt = ident['目标队列']
        d = load_npz(npz_path)
        subjects = d['subjects']
        configs = d['configs'].tolist()
        metric_keys = d['metric_keys'].tolist()
        vals = d['values']  # [N, C, M]
        base_idx = configs.index('完整模型')
        p_raw = []
        tmp_rows = []
        for ci, cfg in enumerate(configs):
            for mi, mk in enumerate(metric_keys):
                v = vals[:, ci, mi]
                diff = v - vals[:, base_idx, mi]
                ok = np.isfinite(diff)
                if ci == base_idx or not ok.any() or np.allclose(diff[ok], 0.0):
                    p_val = 1.0
                else:
                    # 双侧站点配对符号翻转检验（将单侧正/负分别测后取 2*min）
                    _, p_pos = site_signflip(diff[ok], subjects[ok], repeats=2000)
                    _, p_neg = site_signflip(-diff[ok], subjects[ok], repeats=2000)
                    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
                p_raw.append(p_val)
                tmp_rows.append({
                    '来源权重': src, '目标队列': tgt, '结构配置': cfg, '指标': mk,
                    '被试数': int(ok.sum()),
                    '均值': float(np.nanmean(v)),
                    '标准差': float(np.nanstd(v, ddof=1)) if ok.sum() > 1 else 0.0,
                    '中位数': float(np.nanmedian(v)),
                    '相对完整模型Δ均值': float(np.nanmean(diff)),
                    '相对完整模型Δ中位数': float(np.nanmedian(diff)),
                    'p': p_val,
                })
        q_vals = bh_fdr(np.asarray(p_raw, dtype=np.float64))
        for r, qv in zip(tmp_rows, q_vals):
            r['q'] = float(qv)
        rows.extend(tmp_rows)
    df = pd.DataFrame(rows)
    if not df.empty:
        (out_dir / '表格').mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / '表格/阶段1_结构路径贡献拆解.csv', index=False, encoding='utf-8-sig')
    return df


# ----------------------------------------------------------------------------
# 子模块 B：Top-K 脑区与图边屏蔽忠实度及单调性验收
# ----------------------------------------------------------------------------
def _attribution_roi_rankings(out_dir: Path, source: str, target: str) -> Tuple[np.ndarray, np.ndarray]:
    """从已完成归因缓存读取跨被试平均 ROI 重要性排序（从高到低索引）。"""
    attr_dir = out_dir / '中间产物/归因' / f'{OFFICIAL_NAME}_权重{source}_目标{target}'
    if not (attr_dir / '归因完成.json').exists():
        raise FileNotFoundError(f'请先完成全量归因以生成忠实度排名：{attr_dir}')
    ig_chunks, occ_chunks, subj_chunks = [], [], []
    for p in sorted(attr_dir.glob('归因批次_*.npz')):
        d = load_npz(p)
        ig_chunks.append(d['IG'].mean(-1))
        occ_chunks.append(np.abs(d['短程_ΔMAE']).mean(-1))
        subj_chunks.append(d['subjects'])
    subjects = np.concatenate(subj_chunks)
    _, ig_cube = anchor_cube(subjects, np.concatenate(ig_chunks))
    _, occ_cube = anchor_cube(subjects, np.concatenate(occ_chunks))
    ig_share = ig_cube / np.maximum(ig_cube.sum(-1, keepdims=True), 1e-30)
    occ_share = occ_cube / np.maximum(occ_cube.sum(-1, keepdims=True), 1e-30)
    ig_rank = np.argsort(-ig_share.mean((0, 1)))
    occ_rank = np.argsort(-occ_share.mean((0, 1)))
    return ig_rank, occ_rank


def run_faithfulness_monotonicity(
    out_dir: Path,
    data_root: Path,
    device: str,
    batch_size: int,
    source_cohorts: Sequence[str] = ROLES,
    target_cohorts: Sequence[str] = ROLES,
    limit_batches: Optional[int] = None,
    write_csv_table: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    faith_dir = out_dir / '中间产物/阶段1_可信度/忠实度'
    faith_dir.mkdir(parents=True, exist_ok=True)
    torch_dev = torch.device(device)
    iu_r, iu_c = np.triu_indices(116, 1)
    n_edges = len(iu_r)

    for target in target_cohorts:
        set_seed(2024)
        loader, _, owner, target_args, target_bundle = registered_target_loader(
            OFFICIAL_NAME, target, 'test', batch_size, data_root=data_root
        )
        wave_path = out_dir / '中间产物/归因' / f'训练归一化波形_{OFFICIAL_NAME}_{target}.npz'
        if not wave_path.exists():
            raise FileNotFoundError(f'缺失训练归一化基线波形：{wave_path}')
        wave = load_npz(wave_path)['wave']
        wave_t = torch.as_tensor(wave, device=torch_dev, dtype=torch.float32).view(1, 116, 1, 64)

        for source in source_cohorts:
            set_seed(2024)
            model, source_args, source_bundle, identity = load_registered(
                OFFICIAL_NAME, source, device, batch_size, data_root=data_root
            )
            stats_obj = ConditionStats.from_dict(schema_for(source_args.condition_group), source_bundle['stats'])
            ig_rank, occ_rank = _attribution_roi_rankings(out_dir, source, target)

            unit_dir = faith_dir / f'{OFFICIAL_NAME}_权重{source}_目标{target}'
            unit_dir.mkdir(parents=True, exist_ok=True)
            check_metadata(unit_dir / '身份.json', {
                '版本': 1, '实验': '阶段1忠实度与单调性', '来源权重': identity,
                '目标队列': target, '目标划分哈希': target_bundle['split_hash'],
                '代码SHA256': file_sha256(Path(__file__)),
                'ROI_K': list(ROI_TOP_KS), 'EDGE_PCT': list(EDGE_TOP_PCTS),
                'limit_batches': limit_batches,
            })
            roi_npz = unit_dir / '脑区屏蔽汇总.npz'
            edge_npz = unit_dir / '图边屏蔽汇总.npz'
            if (not roi_npz.exists() or not edge_npz.exists()) or limit_batches:
                roi_orders = {
                    'MoRF_IG': [ig_rank.copy()],
                    'MoRF_遮挡': [occ_rank.copy()],
                    'LeRF_IG': [ig_rank[::-1].copy()],
                    'Random_ROI': [np.random.default_rng(s).permutation(116) for s in RANDOM_SEEDS],
                }
                edge_modes = ('MoRF_边权', 'LeRF_边权', 'Random_边')
                roi_store = {m: {k: defaultdict(lambda: defaultdict(list)) for k in ROI_TOP_KS} for m in roi_orders}
                edge_store = {m: {p: defaultdict(lambda: defaultdict(list)) for p in EDGE_TOP_PCTS} for m in edge_modes}

                started = time.monotonic()
                for num, batch in enumerate(loader):
                    x, target_fut, mask, _, _ = forecast_batch(batch, torch_dev)
                    if not torch.all(mask > 0):
                        raise ValueError('忠实度验收要求完整 H32 窗口')
                    cond = mapped_condition(batch['subj_id'], owner.base_dataset.condition_table, stats_obj, VIEW, device)
                    sids = [str(s) for s in batch['subj_id']]
                    hist32 = x[:, :, 0, -32:]
                    hist64 = x[:, :, 0, :]
                    revin_stats = tuple(z.detach() for z in model.rev_norm._get_statistics(x))
                    baseline_x = revin_stats[0] + revin_stats[1] * wave_t

                    with torch.no_grad():
                        # 基线 K=0（全模型）
                        with fixed_revin(model, revin_stats):
                            base_mu, base_aux = model(
                                x, condition=cond, num_samples=24, sample_seed=DEFAULT_SAMPLE_SEED
                            )
                        base_metrics = compute_horizon_metrics(base_mu, base_aux, target_fut, mask, hist32, hist64)
                        a_eff = base_aux['sc_prior']['A_eff'].detach()  # [B, 116, 116]
                        x_norm = ((x - revin_stats[0]) / revin_stats[1])[:, :, 0, :]
                        signed_fc = model._history_fc_signed(x_norm).detach()
                        a_sym = 0.5 * (a_eff + a_eff.transpose(-1, -2))
                        a_norm = a_sym / a_sym.amax(dim=(-1, -2), keepdim=True).clamp_min(1e-8)
                        edge_score = (a_norm + signed_fc.abs())[:, iu_r, iu_c].cpu().numpy()  # [B, 6670]

                        # 1. Top-K 脑区屏蔽
                        for mode_name, perms in roi_orders.items():
                            for k_val in ROI_TOP_KS:
                                if k_val == 0:
                                    for i, sid in enumerate(sids):
                                        for mk, arr in base_metrics.items():
                                            roi_store[mode_name][k_val][sid][mk].append(float(arr[i]))
                                    continue
                                acc_batch = defaultdict(list)
                                for perm in perms:
                                    drop = perm[:k_val]
                                    x_masked = x.clone()
                                    x_masked[:, drop] = baseline_x[:, drop]
                                    with fixed_revin(model, revin_stats):
                                        mu_m, aux_m = model(
                                            x_masked, condition=cond, num_samples=24, sample_seed=DEFAULT_SAMPLE_SEED
                                        )
                                    m_dict = compute_horizon_metrics(mu_m, aux_m, target_fut, mask, hist32, hist64)
                                    for mk, arr in m_dict.items():
                                        acc_batch[mk].append(arr)
                                for mk, arr_list in acc_batch.items():
                                    mean_arr = np.mean(arr_list, axis=0)
                                    for i, sid in enumerate(sids):
                                        roi_store[mode_name][k_val][sid][mk].append(float(mean_arr[i]))

                        # 2. Top-K% 图边屏蔽
                        for mode_name in edge_modes:
                            for pct in EDGE_TOP_PCTS:
                                if pct == 0:
                                    for i, sid in enumerate(sids):
                                        for mk, arr in base_metrics.items():
                                            edge_store[mode_name][pct][sid][mk].append(float(arr[i]))
                                    continue
                                n_drop = int(round(n_edges * pct / 100.0))
                                n_reps = len(RANDOM_SEEDS) if mode_name == 'Random_边' else 1
                                acc_batch = defaultdict(list)
                                for rep in range(n_reps):
                                    keep_np = np.ones((len(x), 116, 116), dtype=bool)
                                    if mode_name == 'MoRF_边权':
                                        order = np.argsort(-edge_score, axis=1)[:, :n_drop]
                                        for bi in range(len(x)):
                                            rr, cc = iu_r[order[bi]], iu_c[order[bi]]
                                            keep_np[bi, rr, cc] = False
                                            keep_np[bi, cc, rr] = False
                                    elif mode_name == 'LeRF_边权':
                                        order = np.argsort(edge_score, axis=1)[:, :n_drop]
                                        for bi in range(len(x)):
                                            rr, cc = iu_r[order[bi]], iu_c[order[bi]]
                                            keep_np[bi, rr, cc] = False
                                            keep_np[bi, cc, rr] = False
                                    else:
                                        rng_e = np.random.default_rng(RANDOM_SEEDS[rep] + num)
                                        drop_e = rng_e.permutation(n_edges)[:n_drop]
                                        rr, cc = iu_r[drop_e], iu_c[drop_e]
                                        keep_np[:, rr, cc] = False
                                        keep_np[:, cc, rr] = False
                                    keep_t = torch.as_tensor(keep_np, device=torch_dev, dtype=torch.bool)
                                    with masked_graph_attention(model, keep_t):
                                        mu_e, aux_e = model(
                                            x, condition=cond, num_samples=24, sample_seed=DEFAULT_SAMPLE_SEED
                                        )
                                    m_dict = compute_horizon_metrics(mu_e, aux_e, target_fut, mask, hist32, hist64)
                                    for mk, arr in m_dict.items():
                                        acc_batch[mk].append(arr)
                                for mk, arr_list in acc_batch.items():
                                    mean_arr = np.mean(arr_list, axis=0)
                                    for i, sid in enumerate(sids):
                                        edge_store[mode_name][pct][sid][mk].append(float(mean_arr[i]))

                    if num % 4 == 0 or num == len(loader) - 1:
                        print(f'[阶段1忠实度 {source}→{target}] {num+1}/{len(loader)} ({time.monotonic()-started:.1f}s)', flush=True)
                    if limit_batches and num + 1 >= limit_batches:
                        break

                def _pack(store, modes, levels):
                    subjects = np.asarray(sorted(store[modes[0]][levels[0]].keys()), str)
                    metric_keys = sorted(store[modes[0]][levels[0]][subjects[0]].keys())
                    arr = np.zeros((len(subjects), len(modes), len(levels), len(metric_keys)), dtype=np.float64)
                    for mi, m in enumerate(modes):
                        for li, lv in enumerate(levels):
                            for si, sid in enumerate(subjects):
                                for ki, mk in enumerate(metric_keys):
                                    arr[si, mi, li, ki] = float(np.nanmean(store[m][lv][sid][mk]))
                    return subjects, np.asarray(modes, str), np.asarray(levels), np.asarray(metric_keys, str), arr

                s_r, m_r, lv_r, mk_r, arr_r = _pack(roi_store, list(roi_orders.keys()), ROI_TOP_KS)
                save_npz(roi_npz, subjects=s_r, modes=m_r, levels=lv_r, metric_keys=mk_r, values=arr_r)
                s_e, m_e, lv_e, mk_e, arr_e = _pack(edge_store, list(edge_modes), EDGE_TOP_PCTS)
                save_npz(edge_npz, subjects=s_e, modes=m_e, levels=lv_e, metric_keys=mk_e, values=arr_e)

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del loader, owner

    if not write_csv_table:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    return summarize_faithfulness_monotonicity(out_dir)


def summarize_faithfulness_monotonicity(out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    faith_dir = out_dir / '中间产物/阶段1_可信度/忠实度'
    roi_rows, edge_rows, summary_rows = [], [], []
    key_metrics = (
        'NLL_H1_18', 'ES_H1_18', 'Cov90_err_H1_18', 'MAE_H1_18', 'H18_采样FC_PCC',
        'NLL_H1_32', 'ES_H1_32', 'Cov90_err_H1_32', 'MAE_H1_32', 'sample_FC64_PCC',
    )

    for unit_dir in sorted(faith_dir.glob('*_权重*_目标*')):
        roi_npz = unit_dir / '脑区屏蔽汇总.npz'
        edge_npz = unit_dir / '图边屏蔽汇总.npz'
        if not (roi_npz.exists() and edge_npz.exists()):
            continue
        ident = json.loads((unit_dir / '身份.json').read_text(encoding='utf-8'))
        src, tgt = ident['来源权重']['队列'], ident['目标队列']

        for kind, npz_path, target_rows in (
            ('脑区屏蔽', roi_npz, roi_rows),
            ('图边屏蔽', edge_npz, edge_rows),
        ):
            d = load_npz(npz_path)
            subjects = d['subjects']
            modes = d['modes'].tolist()
            levels = d['levels'].astype(float)
            metric_keys = d['metric_keys'].tolist()
            vals = d['values']  # [N, M, L, K]

            for mi, mode in enumerate(modes):
                for li, lv in enumerate(levels):
                    for mk in key_metrics:
                        ki = metric_keys.index(mk)
                        v = vals[:, mi, li, ki]
                        delta = v - vals[:, mi, 0, ki]
                        target_rows.append({
                            '来源权重': src, '目标队列': tgt, '顺序': mode,
                            '屏蔽量': float(lv), '指标': mk,
                            '均值': float(np.nanmean(v)),
                            '中位数': float(np.nanmedian(v)),
                            '标准差': float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0,
                            '相对K0增量均值': float(np.nanmean(delta)),
                        })

            # 单调性与 AOPC 检验
            morf_list = [m for m in modes if m.startswith('MoRF')]
            lerf_name = [m for m in modes if m.startswith('LeRF')][0]
            rand_name = [m for m in modes if m.startswith('Random')][0]
            p_raw = []
            tmp_sum = []
            for mk in key_metrics:
                ki = metric_keys.index(mk)
                higher_worse = not mk.endswith('PCC')
                for morf_name in morf_list:
                    mi_m = modes.index(morf_name)
                    mi_l = modes.index(lerf_name)
                    mi_r = modes.index(rand_name)
                    curve_m = vals[:, mi_m, :, ki]
                    curve_l = vals[:, mi_l, :, ki]
                    curve_r = vals[:, mi_r, :, ki]
                    mean_m = np.nanmean(curve_m, axis=0)
                    # 若越高越好（如 PCC），恶化曲线取负号使“越大越差”一致
                    signed_m = mean_m if higher_worse else -mean_m
                    mono_rho = compute_curve_monotonicity(levels, signed_m)
                    aopc_m = compute_aopc(curve_m if higher_worse else -curve_m)
                    aopc_l = compute_aopc(curve_l if higher_worse else -curve_l)
                    aopc_r = compute_aopc(curve_r if higher_worse else -curve_r)
                    diff_rand = aopc_m - aopc_r
                    diff_lerf = aopc_m - aopc_l
                    ok = np.isfinite(diff_rand)
                    _, p_rand = site_signflip(diff_rand[ok], subjects[ok], repeats=2000) if ok.any() else (np.nan, 1.0)
                    _, p_lerf = site_signflip(diff_lerf[ok], subjects[ok], repeats=2000) if ok.any() else (np.nan, 1.0)
                    p_raw.append(p_rand)
                    tmp_sum.append({
                        '类型': kind, '来源权重': src, '目标队列': tgt,
                        'MoRF策略': morf_name, '指标': mk,
                        '单调性Spearman_rho': mono_rho,
                        'MoRF_AOPC恶化均值': float(np.nanmean(aopc_m)),
                        'Random_AOPC恶化均值': float(np.nanmean(aopc_r)),
                        'LeRF_AOPC恶化均值': float(np.nanmean(aopc_l)),
                        'ΔAUC_MoRF减Random': float(np.nanmean(diff_rand)),
                        'ΔAUC_MoRF减LeRF': float(np.nanmean(diff_lerf)),
                        'p_vs_Random': float(p_rand),
                        'p_vs_LeRF': float(p_lerf),
                    })
            q_vals = bh_fdr(np.asarray(p_raw, dtype=np.float64))
            for r, qv in zip(tmp_sum, q_vals):
                r['q_vs_Random'] = float(qv)
                r['单调且显著优于Random'] = bool(np.isfinite(r['单调性Spearman_rho']) and r['单调性Spearman_rho'] >= 0.85 and r['ΔAUC_MoRF减Random'] > 0 and qv < 0.05)
            summary_rows.extend(tmp_sum)

    df_roi = pd.DataFrame(roi_rows)
    df_edge = pd.DataFrame(edge_rows)
    df_sum = pd.DataFrame(summary_rows)
    (out_dir / '表格').mkdir(parents=True, exist_ok=True)
    if not df_roi.empty:
        df_roi.to_csv(out_dir / '表格/阶段1_TopK脑区屏蔽忠实度.csv', index=False, encoding='utf-8-sig')
    if not df_edge.empty:
        df_edge.to_csv(out_dir / '表格/阶段1_TopK图边屏蔽忠实度.csv', index=False, encoding='utf-8-sig')
    if not df_sum.empty:
        df_sum.to_csv(out_dir / '表格/阶段1_忠实度单调性汇总.csv', index=False, encoding='utf-8-sig')
    return df_roi, df_edge, df_sum


# ----------------------------------------------------------------------------
# 子模块 C：纯 CPU 跨站点稳健性与快捷方式排雷
# ----------------------------------------------------------------------------
def leave_one_site_spearman(
    site_vectors: Dict[str, np.ndarray],
    site_counts: Dict[str, int],
) -> Dict[str, float]:
    """计算每个站点向量与其余所有站点按被试加权均值的 Spearman ρ。"""
    sites = sorted(site_vectors.keys())
    if len(sites) < 2:
        return {s: float('nan') for s in sites}
    total_vec = sum(site_vectors[s] * site_counts[s] for s in sites)
    total_n = sum(site_counts[s] for s in sites)
    out = {}
    for s in sites:
        rest_n = total_n - site_counts[s]
        if rest_n <= 0:
            out[s] = float('nan')
            continue
        rest_vec = (total_vec - site_vectors[s] * site_counts[s]) / rest_n
        out[s] = float(stats.spearmanr(site_vectors[s], rest_vec).statistic)
    return out


def _site_eta2_1d(values: np.ndarray, sites: np.ndarray) -> float:
    """计算单因素站点分组对个体指标的方差解释比例 η²。"""
    ok = np.isfinite(values)
    v = values[ok]
    s = sites[ok]
    if len(v) < 3:
        return float('nan')
    ss_tot = float(np.sum((v - v.mean()) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    grand = v.mean()
    ss_between = 0.0
    for site in np.unique(s):
        sub = v[s == site]
        ss_between += len(sub) * float((sub.mean() - grand) ** 2)
    return float(ss_between / ss_tot)


def run_cross_site_robustness(
    out_dir: Path,
    qc_csv: Path = ROOT / 'results/训练数据分析/原始数据质量筛查_20261118/表格/分站点质控汇总.csv',
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    attr_root = out_dir / '中间产物/归因'
    path_root = out_dir / '中间产物/路径分解'
    qc_df = pd.read_csv(qc_csv) if qc_csv.exists() else pd.DataFrame()
    qc_total = qc_df[qc_df['队列'] == '合计'].set_index('站点') if not qc_df.empty else pd.DataFrame()

    # 读取匹配成员（按 HC/MDD 测试被试构建）
    matched_members = set()
    m_paths = {
        'HC': out_dir / '中间产物' / f'{OFFICIAL_NAME}_HC' / '临床协变量.npz',
        'MDD': out_dir / '中间产物' / f'{OFFICIAL_NAME}_MDD' / '临床协变量.npz',
    }
    if m_paths['HC'].exists() and m_paths['MDD'].exists():
        hc_c = load_npz(m_paths['HC'])
        mdd_c = load_npz(m_paths['MDD'])
        all_s = np.concatenate([hc_c['subjects'], mdd_c['subjects']])
        is_mdd = np.concatenate([np.zeros(len(hc_c['subjects'])), np.ones(len(mdd_c['subjects']))])
        # HC 字段 [Sex, Age, education]；MDD 字段 [Sex, Age, education, ...]；resolve_site_matched_membership 需要 [Age, Sex]
        hc_demo = np.column_stack([hc_c['values'][:, 1], hc_c['values'][:, 0]])
        mdd_demo = np.column_stack([mdd_c['values'][:, 1], mdd_c['values'][:, 0]])
        hc_ok = hc_c['valid'][:, 0].astype(bool) & hc_c['valid'][:, 1].astype(bool)
        mdd_ok = mdd_c['valid'][:, 0].astype(bool) & mdd_c['valid'][:, 1].astype(bool)
        all_demo = np.concatenate([hc_demo, mdd_demo], axis=0)
        all_ok = np.concatenate([hc_ok, mdd_ok])
        all_sites = np.asarray([parse_site(s) for s in all_s])
        matched_members = resolve_site_matched_membership(
            all_s, is_mdd, all_demo, all_ok, all_sites, split_file=None, min_per_group=5, caliper=5.0
        )

    unit_vectors: Dict[Tuple[str, str, str], np.ndarray] = {}
    unit_site_vectors: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = {}
    unit_site_counts: Dict[Tuple[str, str, str], Dict[str, int]] = {}
    per_site_rows, summary_rows, pairwise_rows = [], [], []

    for unit_dir in sorted(attr_root.glob('*_权重*_目标*')):
        if not (unit_dir / '归因完成.json').exists():
            continue
        ident = json.loads((unit_dir / '身份.json').read_text(encoding='utf-8'))
        src, tgt = ident['来源权重']['队列'], ident['目标队列']
        chunks = defaultdict(list)
        for p in sorted(unit_dir.glob('归因批次_*.npz')):
            d = load_npz(p)
            for k in ('subjects', 'IG', '短程_ΔMAE', '注意力'):
                chunks[k].append(d[k])
        raw_subjs = np.concatenate(chunks['subjects'])
        subjs, ig_cube = anchor_cube(raw_subjs, np.concatenate(chunks['IG']).mean(-1))
        _, occ_cube = anchor_cube(raw_subjs, np.abs(np.concatenate(chunks['短程_ΔMAE'])).mean(-1))
        _, attn_cube = anchor_cube(raw_subjs, np.concatenate(chunks['注意力']).mean(1))
        ig_subj = (ig_cube / np.maximum(ig_cube.sum(-1, keepdims=True), 1e-30)).mean(1)
        occ_subj = (occ_cube / np.maximum(occ_cube.sum(-1, keepdims=True), 1e-30)).mean(1)
        attn_subj = (attn_cube / np.maximum(attn_cube.sum(-1, keepdims=True), 1e-30)).mean(1)
        sites = np.asarray([parse_site(s) for s in subjs])

        feature_map = [('IG份额', ig_subj), ('遮挡份额', occ_subj), ('注意力份额', attn_subj)]
        path_npz = path_root / f'{OFFICIAL_NAME}_权重{src}_目标{tgt}' / '汇总.npz'
        if path_npz.exists():
            pd_data = load_npz(path_npz)
            if np.array_equal(pd_data['subjects'], subjs):
                cpm_subj = pd_data['share_subject'][..., :8, 0].mean(-1)  # H1-8 CPM 份额
                feature_map.append(('CPM_H1_8份额', cpm_subj))

        for feat_name, mat in feature_map:
            global_vec = mat.mean(0)
            unit_vectors[(src, tgt, feat_name)] = global_vec
            uniq_sites = sorted(set(sites.tolist()))
            s_vecs_all = {s: mat[sites == s].mean(0) for s in uniq_sites}
            s_cnts_all = {s: int(np.sum(sites == s)) for s in uniq_sites}
            unit_site_vectors[(src, tgt, feat_name)] = s_vecs_all
            unit_site_counts[(src, tgt, feat_name)] = s_cnts_all

            # 站点留一 Spearman (n >= 3)
            elig_sites = [s for s in uniq_sites if s_cnts_all[s] >= 3]
            loso = leave_one_site_spearman(
                {s: s_vecs_all[s] for s in elig_sites},
                {s: s_cnts_all[s] for s in elig_sites},
            )

            # 样本量分层向量
            strata = {
                '大站点(n>=15)': [s for s in uniq_sites if s_cnts_all[s] >= 15],
                '中站点(5<=n<15)': [s for s in uniq_sites if 5 <= s_cnts_all[s] < 15],
                '小站点(n<5)': [s for s in uniq_sites if s_cnts_all[s] < 5],
            }
            strata_vecs = {}
            for st_name, st_sites in strata.items():
                if st_sites:
                    mask_st = np.isin(sites, st_sites)
                    strata_vecs[st_name] = mat[mask_st].mean(0)

            # 两两站点相关
            pw_vals = []
            for i in range(len(elig_sites)):
                for j in range(i + 1, len(elig_sites)):
                    si, sj = elig_sites[i], elig_sites[j]
                    rho = float(stats.spearmanr(s_vecs_all[si], s_vecs_all[sj]).statistic)
                    pw_vals.append(rho)
                    pairwise_rows.append({
                        '来源权重': src, '目标队列': tgt, '特征': feat_name,
                        '站点A': si, '站点A样本数': s_cnts_all[si],
                        '站点B': sj, '站点B样本数': s_cnts_all[sj],
                        'Spearman_rho': rho,
                    })

            # 分站点表 + QC 关联
            qc_devs, qc_cols = [], ['扫描数', '原始幅值中位数', '高频能量占比中位数', '一阶自相关中位数', '整段ROI标准差中位数']
            for s in uniq_sites:
                rho_global = float(stats.spearmanr(s_vecs_all[s], global_vec).statistic)
                rho_loso = loso.get(s, float('nan'))
                row = {
                    '来源权重': src, '目标队列': tgt, '特征': feat_name,
                    '站点': s, '被试数': s_cnts_all[s],
                    '与全局均值Spearman_rho': rho_global,
                    '留一站点Spearman_rho': rho_loso,
                    '样本量分层': ('大站点' if s_cnts_all[s] >= 15 else ('中站点' if s_cnts_all[s] >= 5 else '小站点')),
                }
                if not qc_total.empty and s in qc_total.index:
                    for col in qc_cols:
                        row[f'QC_{col}'] = float(qc_total.loc[s, col])
                    if np.isfinite(rho_loso):
                        qc_devs.append((1.0 - rho_loso, *[float(qc_total.loc[s, col]) for col in qc_cols]))
                per_site_rows.append(row)

            # 匹配子集一致性 & 站点 η²（取 Top-10 全局重要 ROI 平均的个体份额）
            top10 = np.argsort(-global_vec)[:10]
            eta2_top10 = _site_eta2_1d(mat[:, top10].mean(1), sites)
            matched_mask = np.isin(subjs, list(matched_members))
            rho_matched = (
                float(stats.spearmanr(mat[matched_mask].mean(0), global_vec).statistic)
                if matched_mask.sum() >= 10 else float('nan')
            )
            loso_vals = np.asarray([loso[s] for s in elig_sites if np.isfinite(loso[s])], dtype=np.float64)
            pw_arr = np.asarray(pw_vals, dtype=np.float64)

            qc_corr_str = {}
            if len(qc_devs) >= 4:
                arr_q = np.asarray(qc_devs, dtype=np.float64)
                for ci, col in enumerate(qc_cols, start=1):
                    r_qc, p_qc = stats.spearmanr(arr_q[:, 0], arr_q[:, ci])
                    qc_corr_str[f'偏离度与QC_{col}_rho'] = float(r_qc)
                    qc_corr_str[f'偏离度与QC_{col}_p'] = float(p_qc)

            rho_lm = (
                float(stats.spearmanr(strata_vecs['大站点(n>=15)'], strata_vecs['中站点(5<=n<15)']).statistic)
                if '大站点(n>=15)' in strata_vecs and '中站点(5<=n<15)' in strata_vecs else float('nan')
            )
            rho_ls = (
                float(stats.spearmanr(strata_vecs['大站点(n>=15)'], strata_vecs['小站点(n<5)']).statistic)
                if '大站点(n>=15)' in strata_vecs and '小站点(n<5)' in strata_vecs else float('nan')
            )

            summary_rows.append({
                '来源权重': src, '目标队列': tgt, '特征': feat_name,
                '全站点数': len(uniq_sites), 'n>=3站点数': len(elig_sites),
                '留一站点rho中位数': float(np.nanmedian(loso_vals)) if len(loso_vals) else float('nan'),
                '留一站点rho四分位距': float(np.nanpercentile(loso_vals, 75) - np.nanpercentile(loso_vals, 25)) if len(loso_vals) else float('nan'),
                '留一站点rho最小值': float(np.nanmin(loso_vals)) if len(loso_vals) else float('nan'),
                '两两站点rho中位数': float(np.nanmedian(pw_arr)) if len(pw_arr) else float('nan'),
                '大vs中站点rho': rho_lm,
                '大vs小站点rho': rho_ls,
                '站点1比1匹配子集vs全量rho': rho_matched,
                '匹配子集被试数': int(matched_mask.sum()),
                'Top10均值个体站点方差eta2': eta2_top10,
                **qc_corr_str,
            })

    # 补充同队列下 HC 权重 vs MDD 权重的跨权重一致度
    for tgt in ROLES:
        for feat_name in ('IG份额', '遮挡份额', '注意力份额', 'CPM_H1_8份额'):
            k_hc = ('HC', tgt, feat_name)
            k_mdd = ('MDD', tgt, feat_name)
            if k_hc in unit_vectors and k_mdd in unit_vectors:
                rho_w = float(stats.spearmanr(unit_vectors[k_hc], unit_vectors[k_mdd]).statistic)
                s_hc, s_mdd = unit_site_vectors[k_hc], unit_site_vectors[k_mdd]
                c_hc = unit_site_counts[k_hc]
                common_sites = [s for s in s_hc if s in s_mdd and c_hc[s] >= 3]
                site_w = [float(stats.spearmanr(s_hc[s], s_mdd[s]).statistic) for s in common_sites]
                summary_rows.append({
                    '来源权重': 'HCvsMDD跨权重', '目标队列': tgt, '特征': feat_name,
                    '全站点数': len(common_sites), 'n>=3站点数': len(common_sites),
                    '留一站点rho中位数': float(np.nanmedian(site_w)) if site_w else float('nan'),
                    '两两站点rho中位数': rho_w,
                })

    df_site = pd.DataFrame(per_site_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_pw = pd.DataFrame(pairwise_rows)
    (out_dir / '表格').mkdir(parents=True, exist_ok=True)
    df_site.to_csv(out_dir / '表格/阶段1_跨站点归因稳健性_分站点.csv', index=False, encoding='utf-8-sig')
    df_sum.to_csv(out_dir / '表格/阶段1_跨站点归因稳健性_汇总.csv', index=False, encoding='utf-8-sig')
    df_pw.to_csv(out_dir / '表格/阶段1_跨站点两两秩相关矩阵.csv', index=False, encoding='utf-8-sig')
    return df_site, df_sum, df_pw


# ----------------------------------------------------------------------------
# 子模块 D：已知真值合成序列前向验收（S1 / S2 / S3）
# ----------------------------------------------------------------------------
def generate_synthetic_suite(n_samples: int = 32, num_rois: int = 116, seed: int = 2024) -> dict:
    """生成 3 类解析已知真值合成 BOLD 序列（K=64 + H=32, TR=2.0 s）。"""
    rng = np.random.default_rng(seed)
    tr = 2.0
    total_t = 96
    t_sec = np.arange(total_t, dtype=np.float64) * tr

    # S1：已知定向耦合驱动（前 6 ROI 混合 Slow-5 + Slow-4 驱动后 6 ROI，lag=2 TR，3 正 3 负）
    s1 = np.zeros((n_samples, num_rois, total_t), dtype=np.float32)
    src_idx = np.arange(0, 6)
    tgt_idx = np.arange(6, 12)
    bg_idx = np.arange(12, num_rois)
    weights = np.array([0.85, 0.85, 0.85, -0.85, -0.85, -0.85], dtype=np.float64)
    for b in range(n_samples):
        # 背景 AR(1) 弱漂移 + 白噪（非恒定，避免 RevIN 常数除零）
        bg = np.zeros((len(bg_idx), total_t), dtype=np.float64)
        bg[:, 0] = rng.normal(0, 0.12, size=len(bg_idx))
        for tt in range(1, total_t):
            bg[:, tt] = 0.55 * bg[:, tt - 1] + rng.normal(0, 0.10, size=len(bg_idx))
        s1[b, bg_idx] = bg.astype(np.float32)
        for j in range(6):
            p1 = rng.uniform(0, 2 * np.pi)
            p2 = rng.uniform(0, 2 * np.pi)
            drv = 0.8 * np.sin(2 * np.pi * 0.020 * t_sec + p1) + 0.6 * np.sin(2 * np.pi * 0.050 * t_sec + p2)
            drv += rng.normal(0, 0.04, size=total_t)
            s1[b, src_idx[j]] = drv.astype(np.float32)
            tgt = np.zeros(total_t, dtype=np.float64)
            tgt[2:] = weights[j] * drv[:-2] + rng.normal(0, 0.04, size=total_t - 2)
            tgt[:2] = rng.normal(0, 0.04, size=2)
            s1[b, tgt_idx[j]] = tgt.astype(np.float32)

    # S2：双频段相位外推（0..57 为 Slow-5 0.018 Hz，58..115 为 Slow-4 0.048 Hz）
    s2 = np.zeros((n_samples, num_rois, total_t), dtype=np.float32)
    s2_freqs = np.concatenate([np.full(58, 0.018), np.full(num_rois - 58, 0.048)])
    for b in range(n_samples):
        phases = rng.uniform(0, 2 * np.pi, size=num_rois)
        wave = np.sin(2 * np.pi * s2_freqs[:, None] * t_sec[None, :] + phases[:, None])
        s2[b] = (wave + rng.normal(0, 0.05, size=wave.shape)).astype(np.float32)

    # S3：已知低秩空间协方差（4 块正交空间因子）
    s3 = np.zeros((n_samples, num_rois, total_t), dtype=np.float32)
    u_true = np.zeros((num_rois, 4), dtype=np.float64)
    block_size = num_rois // 4
    for k in range(4):
        lo, hi = k * block_size, (k + 1) * block_size if k < 3 else num_rois
        u_true[lo:hi, k] = 1.0 / np.sqrt(hi - lo)
    lam_true = np.array([14.0, 10.0, 7.0, 5.0], dtype=np.float64)
    sigma0 = 0.25
    cov_true = (u_true * lam_true[None, :]) @ u_true.T + (sigma0 ** 2) * np.eye(num_rois)
    for b in range(n_samples):
        z_lat = np.zeros((4, total_t), dtype=np.float64)
        for tt in range(1, total_t):
            z_lat[:, tt] = 0.85 * z_lat[:, tt - 1] + np.sqrt(1 - 0.85 ** 2) * rng.normal(0, np.sqrt(lam_true))
        noise = rng.normal(0, sigma0, size=(num_rois, total_t))
        s3[b] = (u_true @ z_lat + noise).astype(np.float32)

    return {
        'S1': {'series': s1, 'src_idx': src_idx, 'tgt_idx': tgt_idx, 'bg_idx': bg_idx},
        'S2': {'series': s2, 'freqs_hz': s2_freqs},
        'S3': {'series': s3, 'cov_true': cov_true, 'u_true': u_true},
    }


def run_synthetic_verification(
    out_dir: Path,
    device: str,
    seed: int = 2024,
) -> Tuple[pd.DataFrame, dict]:
    """在冻结 HC 权重上运行 S1/S2/S3 已知真值前向验收。"""
    model, args, _, identity = load_registered(OFFICIAL_NAME, 'HC', device, batch_size=32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch_dev = torch.device(device)
    suite = generate_synthetic_suite(n_samples=32, num_rois=116, seed=seed)
    cond_dim = int(args.cond_dim) if getattr(args, 'cond_dim', 0) else 32
    zero_cond = {
        'cond_z': torch.zeros((32, 3), device=torch_dev, dtype=torch.float32),
        'cond_code': torch.zeros((32, 3), device=torch_dev, dtype=torch.long),
        'cond_mask': torch.zeros((32, 3), device=torch_dev, dtype=torch.float32),
    } if getattr(model, 'conditioning_on', False) else None

    rows = []
    details = {'模型': identity, 'seed': seed, '条件口径': 'zero_condition（剥离临床条件）'}

    # --- S1: 定向耦合驱动与归因源定位 ---
    s1_ser = torch.as_tensor(suite['S1']['series'], device=torch_dev, dtype=torch.float32)
    x1 = s1_ser[:, :, :64].unsqueeze(2)
    y1 = s1_ser[:, :, 64:]
    src_idx = suite['S1']['src_idx']
    tgt_idx = suite['S1']['tgt_idx']
    bg_idx = suite['S1']['bg_idx']
    with torch.no_grad():
        mu1, _ = model(x1, condition=zero_cond)
    # 计算每个 ROI 跨样本的未来预测 Temporal PCC
    def _temporal_pcc(a, b):
        ac = a - a.mean(-1, keepdim=True)
        bc = b - b.mean(-1, keepdim=True)
        return (ac * bc).sum(-1) / (ac.norm(dim=-1) * bc.norm(dim=-1)).clamp_min(1e-12)

    pcc1 = _temporal_pcc(mu1, y1).cpu().numpy()  # [B, 116]
    pcc_tgt = float(np.nanmean(pcc1[:, tgt_idx]))
    pcc_bg = float(np.nanmean(pcc1[:, bg_idx]))

    # 对“仅目标 ROI 6..11”定义损失做梯度/遮挡归因，核验真源 ROI 0..5 是否排序靠前
    stats1 = tuple(z.detach() for z in model.rev_norm._get_statistics(x1))
    base1 = stats1[0] + stats1[1] * x1.new_zeros((1, 116, 1, 64))
    # 用微小 AR(1) 非恒定基线防奇异
    rng_t = torch.Generator(device=torch_dev).manual_seed(seed)
    wave_bg = torch.randn((1, 116, 1, 64), generator=rng_t, device=torch_dev) * 0.05
    base1 = stats1[0] + stats1[1] * wave_bg

    from numpy.polynomial.legendre import leggauss
    nodes, weights_gl = leggauss(16)
    nodes, weights_gl = (nodes + 1) / 2, weights_gl / 2
    delta1 = x1 - base1
    grad_sum = torch.zeros_like(x1)
    with fixed_revin(model, stats1):
        for nd, wt in zip(nodes, weights_gl):
            z = (base1 + delta1 * float(nd)).detach().requires_grad_(True)
            p_z, _ = model(z, condition=zero_cond)
            loss_tgt = ((point(p_z)[:, tgt_idx, :8] - y1[:, tgt_idx, :8]) / stats1[1][:, tgt_idx, 0]).abs().mean((1, 2))
            g_z, = torch.autograd.grad(loss_tgt.sum(), z)
            grad_sum += g_z.detach() * float(wt)
    ig1 = (delta1 * grad_sum).abs().mean((2, 3)).cpu().numpy()  # [B, 116]
    # 屏蔽真源后测目标 ROI MAE 恶化 vs 屏蔽背景后测目标 ROI MAE 恶化
    with torch.no_grad(), fixed_revin(model, stats1):
        base_tgt_mae = (mu1[:, tgt_idx, :8] - y1[:, tgt_idx, :8]).abs().mean((1, 2))
        roi_occ = np.zeros((32, 116), dtype=np.float64)
        for r in range(116):
            xm = x1.clone()
            xm[:, r] = base1[:, r]
            pm, _ = model(xm, condition=zero_cond)
            roi_occ[:, r] = ((pm[:, tgt_idx, :8] - y1[:, tgt_idx, :8]).abs().mean((1, 2)) - base_tgt_mae).cpu().numpy()

    y_true_src = np.zeros(116, dtype=int)
    y_true_src[src_idx] = 1
    # 排除目标自身，仅评估候选驱动 ROI（src + bg = 110 个）
    cand_mask = np.ones(116, dtype=bool)
    cand_mask[tgt_idx] = False
    mean_ig_cand = ig1.mean(0)[cand_mask]
    mean_occ_cand = np.abs(roi_occ).mean(0)[cand_mask]
    y_cand = y_true_src[cand_mask]
    auroc_ig = float(roc_auc_score(y_cand, mean_ig_cand))
    auroc_occ = float(roc_auc_score(y_cand, mean_occ_cand))
    top6_ig = set(np.flatnonzero(cand_mask)[np.argsort(-mean_ig_cand)[:6]].tolist())
    top6_occ = set(np.flatnonzero(cand_mask)[np.argsort(-mean_occ_cand)[:6]].tolist())
    prec6_ig = len(top6_ig & set(src_idx.tolist())) / 6.0
    prec6_occ = len(top6_occ & set(src_idx.tolist())) / 6.0

    # 10,000 次标签置换 p 值
    rng_np = np.random.default_rng(seed)
    obs_diff = float(mean_occ_cand[y_cand == 1].mean() - mean_occ_cand[y_cand == 0].mean())
    exceed = 0
    for _ in range(10000):
        perm = rng_np.permutation(y_cand)
        d_p = float(mean_occ_cand[perm == 1].mean() - mean_occ_cand[perm == 0].mean())
        if d_p >= obs_diff - 1e-12:
            exceed += 1
    p_s1 = (exceed + 1) / 10001.0

    rows.extend([
        {'场景': 'S1_定向耦合驱动', '指标': '目标ROI预测Temporal_PCC', '真实输入值': pcc_tgt, '负对照值': pcc_bg, '差值': pcc_tgt - pcc_bg, 'p': float('nan'), '通过门槛': bool(pcc_tgt > pcc_bg + 0.2)},
        {'场景': 'S1_定向耦合驱动', '指标': '真源定位_遮挡AUROC', '真实输入值': auroc_occ, '负对照值': 0.5, '差值': auroc_occ - 0.5, 'p': p_s1, '通过门槛': bool(auroc_occ >= 0.80 and p_s1 < 0.05)},
        {'场景': 'S1_定向耦合驱动', '指标': '真源定位_遮挡Precision@6', '真实输入值': prec6_occ, '负对照值': 6.0 / 110.0, '差值': prec6_occ - 6.0 / 110.0, 'p': p_s1, '通过门槛': bool(prec6_occ >= 0.5)},
        {'场景': 'S1_定向耦合驱动', '指标': '真源定位_IG_AUROC', '真实输入值': auroc_ig, '负对照值': 0.5, '差值': auroc_ig - 0.5, 'p': float('nan'), '通过门槛': bool(auroc_ig >= 0.70)},
    ])

    # --- S2: 双频段相位外推（同时评估完整均值 mu 与小波振荡分支 oscillation_pred） ---
    s2_ser = torch.as_tensor(suite['S2']['series'], device=torch_dev, dtype=torch.float32)
    x2 = s2_ser[:, :, :64].unsqueeze(2)
    y2 = s2_ser[:, :, 64:]
    with torch.no_grad():
        mu2, aux2 = model(x2, condition=zero_cond, return_tokens=True)
        osc2 = model.rev_norm(
            aux2['oscillation_pred'].unsqueeze(-1), 'denorm', stats=aux2['norm_stats']
        ).squeeze(-1)
        x2_fft = torch.fft.rfft(x2, dim=-1)
        rand_ph = torch.rand_like(x2_fft.real) * (2 * math.pi)
        rand_ph[..., 0] = 0.0
        if x2.shape[-1] % 2 == 0:
            rand_ph[..., -1] = 0.0
        x2_perm = torch.fft.irfft(x2_fft * torch.polar(torch.ones_like(rand_ph), rand_ph), n=64, dim=-1)
        mu2_perm, aux2_perm = model(x2_perm, condition=zero_cond, return_tokens=True)
        osc2_perm = model.rev_norm(
            aux2_perm['oscillation_pred'].unsqueeze(-1), 'denorm', stats=aux2_perm['norm_stats']
        ).squeeze(-1)

    pcc2_mu = float(_temporal_pcc(mu2[..., :8], y2[..., :8]).mean())
    pcc2_mu_perm = float(_temporal_pcc(mu2_perm[..., :8], y2[..., :8]).mean())
    pcc2_osc = float(_temporal_pcc(osc2[..., :8], y2[..., :8]).mean())
    pcc2_osc_perm = float(_temporal_pcc(osc2_perm[..., :8], y2[..., :8]).mean())

    # Slow-5 (0.010–0.027 Hz) vs Slow-4 (0.027–0.073 Hz) 频带分离度（在 oscillation_pred H1-32 验证）
    freqs_r = np.fft.rfftfreq(32, d=2.0)[1:]
    s5_mask = (freqs_r >= 0.010) & (freqs_r < 0.027)
    s4_mask = (freqs_r >= 0.027) & (freqs_r <= 0.073)
    osc_np = osc2.cpu().numpy()
    osc_psd = np.abs(np.fft.rfft(osc_np - osc_np.mean(-1, keepdims=True), axis=-1))[..., 1:] ** 2
    osc_tot = np.maximum(osc_psd.sum(-1), 1e-12)
    s5_in_s5 = float((osc_psd[:, :58][..., s5_mask].sum(-1) / osc_tot[:, :58]).mean())
    s5_in_s4 = float((osc_psd[:, 58:][..., s5_mask].sum(-1) / osc_tot[:, 58:]).mean())
    s4_in_s4 = float((osc_psd[:, 58:][..., s4_mask].sum(-1) / osc_tot[:, 58:]).mean())
    s4_in_s5 = float((osc_psd[:, :58][..., s4_mask].sum(-1) / osc_tot[:, :58]).mean())

    peak_hz = freqs_r[np.argmax(osc_psd, axis=-1)]
    freq_err_hz = float(np.abs(peak_hz - suite['S2']['freqs_hz'][None, :]).mean())

    # 配对检验 p 值
    osc_diff_b = (_temporal_pcc(osc2[..., :8], y2[..., :8]) - _temporal_pcc(osc2_perm[..., :8], y2[..., :8])).mean(-1).cpu().numpy()
    _, p_s2 = stats.wilcoxon(osc_diff_b, alternative='greater')
    mu_diff_b = (_temporal_pcc(mu2[..., :8], y2[..., :8]) - _temporal_pcc(mu2_perm[..., :8], y2[..., :8])).mean(-1).cpu().numpy()
    _, p_s2_mu = stats.wilcoxon(mu_diff_b, alternative='greater')

    rows.extend([
        {'场景': 'S2_双频段相位外推', '指标': '振荡分支H1_8_Temporal_PCC', '真实输入值': pcc2_osc, '负对照值': pcc2_osc_perm, '差值': pcc2_osc - pcc2_osc_perm, 'p': float(p_s2), '通过门槛': bool(pcc2_osc > pcc2_osc_perm + 0.15 and p_s2 < 0.05)},
        {'场景': 'S2_双频段相位外推', '指标': '完整均值H1_8_Temporal_PCC', '真实输入值': pcc2_mu, '负对照值': pcc2_mu_perm, '差值': pcc2_mu - pcc2_mu_perm, 'p': float(p_s2_mu), '通过门槛': bool(pcc2_mu > pcc2_mu_perm and p_s2_mu < 0.05)},
        {'场景': 'S2_双频段相位外推', '指标': 'Slow5组_Slow5相对功率占比', '真实输入值': s5_in_s5, '负对照值': s5_in_s4, '差值': s5_in_s5 - s5_in_s4, 'p': float('nan'), '通过门槛': bool(s5_in_s5 > s5_in_s4 + 0.10)},
        {'场景': 'S2_双频段相位外推', '指标': 'Slow4组_Slow4相对功率占比', '真实输入值': s4_in_s4, '负对照值': s4_in_s5, '差值': s4_in_s4 - s4_in_s5, 'p': float('nan'), '通过门槛': bool(s4_in_s4 > s4_in_s5 + 0.05)},
        {'场景': 'S2_双频段相位外推', '指标': '振荡分支主导频率峰误差_Hz(越小越好)', '真实输入值': freq_err_hz, '负对照值': 0.0156, '差值': freq_err_hz - 0.0156, 'p': float('nan'), '通过门槛': bool(freq_err_hz <= 0.02)},
    ])

    # --- S3: 已知低秩空间协方差结构 ---
    s3_ser = torch.as_tensor(suite['S3']['series'], device=torch_dev, dtype=torch.float32)
    x3 = s3_ser[:, :, :64].unsqueeze(2)
    # 负对照：对各 ROI 独立打乱样本与时间破坏跨区协同，保持各通道边际方差一致
    x3_iso = x3.clone()
    rng_s3 = torch.Generator(device=torch_dev).manual_seed(seed)
    for r in range(116):
        perm_b = torch.randperm(32, generator=rng_s3, device=torch_dev)
        x3_iso[:, r] = x3_iso[perm_b, r]

    with torch.no_grad():
        _, aux3 = model(x3, condition=zero_cond)
        _, aux3_iso = model(x3_iso, condition=zero_cond)

    def _cov_eval(aux_obj):
        L_f = aux_obj['L'].float()
        sig_f = aux_obj['sigma'].float().clamp_min(1e-6)
        cov = torch.matmul(L_f, L_f.transpose(-1, -2)) + torch.diag_embed(sig_f.square())  # [B,H,F,F]
        mean_cov = cov.mean(dim=(0, 1)).cpu().numpy()
        lr_v = L_f.square().sum(-1)
        svr = (lr_v / (lr_v + sig_f.square())).mean(dim=(1, 2)).cpu().numpy()
        return mean_cov, svr

    cov_pred, svr_real = _cov_eval(aux3)
    cov_iso, svr_iso = _cov_eval(aux3_iso)
    iu = np.triu_indices(116, 1)
    cov_true = suite['S3']['cov_true']
    pcc_cov_real = float(np.corrcoef(cov_pred[iu], cov_true[iu])[0, 1])
    pcc_cov_iso = float(np.corrcoef(cov_iso[iu], cov_true[iu])[0, 1])
    _, p_s3 = stats.wilcoxon(svr_real - svr_iso, alternative='greater')

    rows.extend([
        {'场景': 'S3_低秩空间协方差', '指标': '预测空间Cov非对角PCC', '真实输入值': pcc_cov_real, '负对照值': pcc_cov_iso, '差值': pcc_cov_real - pcc_cov_iso, 'p': float('nan'), '通过门槛': bool(pcc_cov_real > pcc_cov_iso and pcc_cov_real >= 0.4)},
        {'场景': 'S3_低秩空间协方差', '指标': '结构化方差占比SVR', '真实输入值': float(svr_real.mean()), '负对照值': float(svr_iso.mean()), '差值': float((svr_real - svr_iso).mean()), 'p': float(p_s3), '通过门槛': bool(svr_real.mean() > svr_iso.mean() and p_s3 < 0.05)},
    ])

    df = pd.DataFrame(rows)
    (out_dir / '表格').mkdir(parents=True, exist_ok=True)
    (out_dir / '说明').mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / '表格/阶段1_合成真值前向验收.csv', index=False, encoding='utf-8-sig')
    clean_rows = [
        {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()}
        for r in rows
    ]
    details['汇总'] = clean_rows
    dump(out_dir / '说明/阶段1_合成真值验收详情.json', details)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return df, details


# ----------------------------------------------------------------------------
# 子模块 E：纯 CPU 头动、扫描仪、TR 与 V1/V2 预处理排雷补验
# ----------------------------------------------------------------------------
def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    if len(xv) < 4 or np.std(xv) <= 1e-12 or np.std(yv) <= 1e-12:
        return float('nan'), float('nan'), int(len(xv))
    res = stats.spearmanr(xv, yv)
    return float(res.statistic), float(res.pvalue), int(len(xv))


def _load_unit_subject_features(
    out_dir: Path,
    source: str,
    target: str,
) -> Optional[tuple[np.ndarray, list[tuple[str, np.ndarray]], dict[str, np.ndarray]]]:
    attr_dir = out_dir / '中间产物/归因' / f'{OFFICIAL_NAME}_权重{source}_目标{target}'
    if not (attr_dir / '归因完成.json').exists():
        return None
    chunks = defaultdict(list)
    for p in sorted(attr_dir.glob('归因批次_*.npz')):
        d = load_npz(p)
        for k in ('subjects', 'IG', '短程_ΔMAE', '注意力'):
            chunks[k].append(d[k])
    raw_subjs = np.concatenate(chunks['subjects'])
    subjs, ig_cube = anchor_cube(raw_subjs, np.concatenate(chunks['IG']).mean(-1))
    _, occ_cube = anchor_cube(raw_subjs, np.abs(np.concatenate(chunks['短程_ΔMAE'])).mean(-1))
    _, attn_cube = anchor_cube(raw_subjs, np.concatenate(chunks['注意力']).mean(1))
    ig_subj = (ig_cube / np.maximum(ig_cube.sum(-1, keepdims=True), 1e-30)).mean(1)
    occ_subj = (occ_cube / np.maximum(occ_cube.sum(-1, keepdims=True), 1e-30)).mean(1)
    attn_subj = (attn_cube / np.maximum(attn_cube.sum(-1, keepdims=True), 1e-30)).mean(1)

    feature_map: list[tuple[str, np.ndarray]] = [
        ('IG份额', ig_subj),
        ('遮挡份额', occ_subj),
        ('注意力份额', attn_subj),
    ]
    path_npz = out_dir / '中间产物/路径分解' / f'{OFFICIAL_NAME}_权重{source}_目标{target}' / '汇总.npz'
    if path_npz.exists():
        pd_data = load_npz(path_npz)
        if np.array_equal(pd_data['subjects'], subjs):
            feature_map.append(('CPM_H1_8份额', pd_data['share_subject'][..., :8, 0].mean(-1)))

    baseline_metrics: dict[str, np.ndarray] = {}
    roi_npz = out_dir / '中间产物/阶段1_可信度/忠实度' / f'{OFFICIAL_NAME}_权重{source}_目标{target}' / '脑区屏蔽汇总.npz'
    if roi_npz.exists():
        fd = load_npz(roi_npz)
        f_subjs = [str(s) for s in fd['subjects'].tolist()]
        f_idx = {s: i for i, s in enumerate(f_subjs)}
        if all(str(s) in f_idx for s in subjs.tolist()):
            order = np.asarray([f_idx[str(s)] for s in subjs.tolist()], dtype=int)
            mkeys = fd['metric_keys'].tolist()
            for mk in ('NLL_H1_32', 'MAE_H1_32', 'sample_FC64_PCC'):
                if mk in mkeys:
                    ki = mkeys.index(mk)
                    baseline_metrics[mk] = fd['values'][order, 0, 0, ki].astype(np.float64)
    return subjs, feature_map, baseline_metrics


def run_metadata_confound_audit(
    out_dir: Path,
    data_root: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """纯 CPU 核验全量元信息覆盖率及头动、扫描仪、TR 与 V1/V2 预处理对阶段 1 归因与预测的影响。"""
    meta_df = load_subject_metadata(data_root=data_root)
    df_cohort = summarize_aal116_metadata(meta_df)

    confound_rows: list[dict] = []
    strata_rows: list[dict] = []
    site_csv = out_dir / '表格/阶段1_跨站点归因稳健性_分站点.csv'
    df_site_loso = pd.read_csv(site_csv) if site_csv.exists() else pd.DataFrame()

    motion_cols = ('Mean_FD_Power', 'Mean_FD_Jenkinson', 'Max_Trans_mm', 'Max_Rot_deg')

    for target in ROLES:
        for source in ROLES:
            loaded = _load_unit_subject_features(out_dir, source, target)
            if loaded is None:
                continue
            subjs, feature_map, baseline_metrics = loaded
            meta = align_subject_metadata(subjs.tolist(), meta_df, strict=True)
            sites = np.asarray([parse_site(s) for s in subjs])

            # 1. 个体级头动相关检验
            unit_confound: list[dict] = []
            for feat_name, mat in feature_map:
                global_vec = mat.mean(0)
                top10 = np.argsort(-global_vec)[:10]
                top10_score = mat[:, top10].mean(1)
                subj_rho = np.asarray(
                    [float(stats.spearmanr(mat[i], global_vec).statistic) for i in range(len(mat))],
                    dtype=np.float64,
                )
                for scalar_name, scalar_arr in (
                    ('全局Top10均值份额', top10_score),
                    ('个体vs全局Spearman_rho', subj_rho),
                ):
                    for mc in motion_cols:
                        mv = meta[mc].to_numpy(dtype=np.float64)
                        r, p, n_ok = _safe_spearman(scalar_arr, mv)
                        unit_confound.append({
                            '来源权重': source, '目标队列': target, '层级': '个体级头动关联',
                            '特征': feat_name, '指标': scalar_name, '协变量': mc,
                            'n': n_ok, 'Spearman_rho': r, 'p': p,
                        })

            for mk, arr in baseline_metrics.items():
                for mc in motion_cols:
                    mv = meta[mc].to_numpy(dtype=np.float64)
                    r, p, n_ok = _safe_spearman(arr, mv)
                    unit_confound.append({
                        '来源权重': source, '目标队列': target, '层级': '个体级基线预测关联',
                        '特征': '全模型基线', '指标': mk, '协变量': mc,
                        'n': n_ok, 'Spearman_rho': r, 'p': p,
                    })

            # 按层级内校正 BH-FDR
            for layer_name in ('个体级头动关联', '个体级基线预测关联'):
                sub_rows = [r for r in unit_confound if r['层级'] == layer_name]
                p_arr = np.asarray([r['p'] if np.isfinite(r['p']) else 1.0 for r in sub_rows], dtype=np.float64)
                q_arr = bh_fdr(p_arr) if len(p_arr) else np.asarray([], dtype=np.float64)
                for r, qv in zip(sub_rows, q_arr):
                    r['q'] = float(qv)
            confound_rows.extend(unit_confound)

            # 2. 站点级头动/预处理与留一站点偏离度关联
            if not df_site_loso.empty:
                site_meta = meta.assign(
                    _site=sites,
                    _is_v2=(meta['Version'].astype(str) == 'V2').astype(float),
                    _field_t=meta['Field_Strength_T'].astype(np.float64),
                ).groupby('_site').agg(
                    站点FD_Power中位数=('Mean_FD_Power', 'median'),
                    站点FD_Jenkinson中位数=('Mean_FD_Jenkinson', 'median'),
                    站点V2占比=('_is_v2', 'mean'),
                    站点场强T=('_field_t', 'median'),
                )
                unit_site_rows: list[dict] = []
                for feat_name, _ in feature_map:
                    sub_loso = df_site_loso[
                        (df_site_loso['来源权重'] == source)
                        & (df_site_loso['目标队列'] == target)
                        & (df_site_loso['特征'] == feat_name)
                        & (df_site_loso['被试数'] >= 3)
                    ].copy()
                    sub_loso = sub_loso[np.isfinite(sub_loso['留一站点Spearman_rho'])]
                    if len(sub_loso) < 4:
                        continue
                    merged = sub_loso.set_index('站点').join(site_meta, how='inner')
                    dev = 1.0 - merged['留一站点Spearman_rho'].to_numpy(dtype=np.float64)
                    for col in ('站点FD_Power中位数', '站点FD_Jenkinson中位数', '站点V2占比', '站点场强T'):
                        r, p, n_ok = _safe_spearman(dev, merged[col].to_numpy(dtype=np.float64))
                        unit_site_rows.append({
                            '来源权重': source, '目标队列': target, '层级': '站点级LOSO偏离',
                            '特征': feat_name, '指标': '1减留一站点rho', '协变量': col,
                            'n': n_ok, 'Spearman_rho': r, 'p': p,
                        })
                if unit_site_rows:
                    q_site = bh_fdr(
                        np.asarray([r['p'] if np.isfinite(r['p']) else 1.0 for r in unit_site_rows], dtype=np.float64)
                    )
                    for r, qv in zip(unit_site_rows, q_site):
                        r['q'] = float(qv)
                    confound_rows.extend(unit_site_rows)

            # 3. 跨协议与低头动敏感性分层一致性
            all_mask = np.ones(len(meta), dtype=bool)
            pipe = meta['Pipeline_Short'].to_numpy(str)
            vendor = meta['Scanner_Vendor_Clean'].to_numpy(str)
            field_lbl = meta['Field_Strength_Label'].to_numpy(str)
            is_tr2 = meta['Is_TR_2s'].to_numpy(bool)
            is_tr25 = (np.isfinite(meta['Effective_TR_sec']) & np.isclose(meta['Effective_TR_sec'], 2.5, atol=0.05)).to_numpy(bool)
            low_pass = meta['Uniform_LowMotion_Pass'].to_numpy(bool)
            ex_3mm = meta['Uniform_Exclude_3mm3deg'].to_numpy(bool)
            eyes = meta['Eyes_Clean'].to_numpy(str)

            comparisons = [
                ('预处理版本_V1vsV2', 'V1_DPARSF_4mm', pipe == 'V1_DPARSF_4mm', 'V2_DPABISurf_AROMA_6mm', pipe == 'V2_DPABISurf_AROMA_6mm'),
                ('设备厂商_Siemens_vs_GE', 'Siemens', vendor == 'Siemens', 'GE', vendor == 'GE'),
                ('设备厂商_Siemens_vs_Philips', 'Siemens', vendor == 'Siemens', 'Philips', vendor == 'Philips'),
                ('设备厂商_GE_vs_Philips', 'GE', vendor == 'GE', 'Philips', vendor == 'Philips'),
                ('场强_3T_vs_1.5T', '3.0T', field_lbl == '3.0T', '1.5T', field_lbl == '1.5T'),
                ('TR敏感性_2s_vs_全量', '仅TR=2.0s', is_tr2, '全量测试集', all_mask),
                ('TR配对_2s_vs_2.5s', '仅TR=2.0s', is_tr2, '仅TR=2.5s', is_tr25),
                ('严格低头动_vs_全量', '严格低头动(<=3mm/3deg且FD_Jenk<=0.2)', low_pass, '全量测试集', all_mask),
                ('严格低头动通过_vs_未通过', '严格低头动通过', low_pass, '高头动未通过', ~low_pass),
                ('重算3mm3deg剔除_vs_全量', '仅<=3mm/3deg', ~ex_3mm, '全量测试集', all_mask),
                ('睁闭眼_闭眼vs未注明', 'closed', eyes == 'closed', 'Unspecified', eyes == 'Unspecified'),
            ]
            for feat_name, mat in feature_map:
                for cmp_name, lbl_a, mask_a, lbl_b, mask_b in comparisons:
                    na, nb = int(mask_a.sum()), int(mask_b.sum())
                    if na >= 3 and nb >= 3:
                        vec_a = mat[mask_a].mean(0)
                        vec_b = mat[mask_b].mean(0)
                        rho = float(stats.spearmanr(vec_a, vec_b).statistic)
                    else:
                        rho = float('nan')
                    strata_rows.append({
                        '来源权重': source, '目标队列': target, '比较维度': cmp_name,
                        '特征': feat_name, '层A': lbl_a, '层A样本数': na,
                        '层B': lbl_b, '层B样本数': nb, '组均值116ROI_Spearman_rho': rho,
                    })

            for mk, arr in baseline_metrics.items():
                for cmp_name, lbl_a, mask_a, lbl_b, mask_b in (
                    ('预处理版本_V1vsV2', 'V1_DPARSF_4mm', pipe == 'V1_DPARSF_4mm', 'V2_DPABISurf_AROMA_6mm', pipe == 'V2_DPABISurf_AROMA_6mm'),
                    ('场强_3T_vs_1.5T', '3.0T', field_lbl == '3.0T', '1.5T', field_lbl == '1.5T'),
                    ('TR配对_2s_vs_2.5s', '仅TR=2.0s', is_tr2, '仅TR=2.5s', is_tr25),
                    ('严格低头动通过_vs_未通过', '严格低头动通过', low_pass, '高头动未通过', ~low_pass),
                ):
                    na, nb = int(mask_a.sum()), int(mask_b.sum())
                    med_a = float(np.nanmedian(arr[mask_a])) if na >= 1 else float('nan')
                    med_b = float(np.nanmedian(arr[mask_b])) if nb >= 1 else float('nan')
                    strata_rows.append({
                        '来源权重': source, '目标队列': target, '比较维度': cmp_name,
                        '特征': f'基线_{mk}', '层A': lbl_a, '层A样本数': na,
                        '层B': lbl_b, '层B样本数': nb, '组均值116ROI_Spearman_rho': float('nan'),
                        '层A中位数': med_a, '层B中位数': med_b, '中位差_A减B': med_a - med_b,
                    })

    df_confound = pd.DataFrame(confound_rows)
    df_strata = pd.DataFrame(strata_rows)
    (out_dir / '表格').mkdir(parents=True, exist_ok=True)
    df_cohort.to_csv(out_dir / '表格/阶段1_队列人口学与头动预处理汇总.csv', index=False, encoding='utf-8-sig')
    df_confound.to_csv(out_dir / '表格/阶段1_头动与采集协议排雷汇总.csv', index=False, encoding='utf-8-sig')
    df_strata.to_csv(out_dir / '表格/阶段1_分层协议一致性汇总.csv', index=False, encoding='utf-8-sig')
    return df_cohort, df_confound, df_strata


# ----------------------------------------------------------------------------
# CLI 入口
# ----------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        '--stage',
        choices=['ablation', 'faithfulness', 'site_robustness', 'synthetic', 'metadata_audit', 'summarize', 'all'],
        default='all',
    )
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--source_cohorts', nargs='+', choices=list(ROLES), default=list(ROLES))
    ap.add_argument('--target_cohorts', nargs='+', choices=list(ROLES), default=list(ROLES))
    ap.add_argument('--data_root', type=Path, default=default_data_root())
    ap.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--limit_batches', type=int, default=None)
    ap.add_argument('--no_tables', action='store_true', help='仅运行单元计算并写中间缓存，稍后统一汇总 CSV')
    ns = ap.parse_args(argv)

    if ns.batch_size < 8 or ns.batch_size % 8 != 0:
        raise ValueError('batch_size 必须是 8 的正整数倍')
    out_dir = ns.out_dir.resolve()
    for d in ('中间产物', '说明', '图片', '表格'):
        (out_dir / d).mkdir(parents=True, exist_ok=True)

    if ns.stage in ('ablation', 'all'):
        run_structural_ablation(
            out_dir, ns.data_root, ns.device, ns.batch_size,
            source_cohorts=ns.source_cohorts, target_cohorts=ns.target_cohorts,
            limit_batches=ns.limit_batches, write_csv_table=not ns.no_tables,
        )
    if ns.stage in ('faithfulness', 'all'):
        run_faithfulness_monotonicity(
            out_dir, ns.data_root, ns.device, ns.batch_size,
            source_cohorts=ns.source_cohorts, target_cohorts=ns.target_cohorts,
            limit_batches=ns.limit_batches, write_csv_table=not ns.no_tables,
        )
    if ns.stage in ('site_robustness', 'all'):
        run_cross_site_robustness(out_dir)
    if ns.stage in ('metadata_audit', 'all'):
        run_metadata_confound_audit(out_dir, data_root=ns.data_root)
    if ns.stage in ('synthetic', 'all'):
        run_synthetic_verification(out_dir, ns.device)
    if ns.stage == 'summarize':
        summarize_structural_ablation(out_dir)
        summarize_faithfulness_monotonicity(out_dir)


if __name__ == '__main__':
    main()
