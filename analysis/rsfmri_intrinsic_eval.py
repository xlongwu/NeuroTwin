# coding=utf-8
"""独立测试集综合评估：信号预测扩展指标 + rs-fMRI 固有特性专项指标。

输入是 ``python -m analysis.evaluate --save_arrays`` 生成的
``中间产物/预测数组_测试集.npz`` 与 ``指标_测试集.json``。脚本不重新训练、不改权重，
只做只读计算；逐被试数组、报告片段等中间结果写入同级 ``中间产物``，
交付表格写入 ``表格``，图件（仅 PDF）写入 ``图片``，实验记录写入 ``说明``。

指标分两层：

1. 信号预测：逐时距与分阶段的误差、空间/时间相关、差分方向、振幅与相位保真；
2. rs-fMRI 固有特性：静态功能连接、网络级连接、动态功能连接、频谱功率、
   自相关与振幅分布、网络内局部同质性、个体 FC 的群体代表性。

标准保真指标（MAE/RMSE/时间 PCC/FC MSE/FC PCC/PSD 形状 PCC 等）沿用
``train.forecast_metrics`` 的定义，并与官方 JSON 交叉核对；扩展指标在此实现，
定义在报告的指标表中逐条给出。
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

from model import default_data_root

EPS = 1e-8
TR_SECONDS = 2.0
STAGE_ORDER = ('H1', 'H1_8', 'H9_16', 'H17_32', 'H1_32', 'H17_24', 'H25_32')
STAGE_BOUNDS = {'H1': (0, 1), 'H1_8': (0, 8), 'H9_16': (8, 16),
                'H17_32': (16, 32), 'H1_32': (0, 32),
                'H17_24': (16, 24), 'H25_32': (24, 32)}
MULTI_STAGE_ORDER = ('H1_8', 'H9_16', 'H17_32', 'H1_32', 'H17_24', 'H25_32')
BANDS = (('slow-5 (0.010–0.027 Hz)', 0.010, 0.027),
         ('slow-4 (0.027–0.073 Hz)', 0.027, 0.073),
         ('中间频段 (0.073–0.150 Hz)', 0.073, 0.150),
         ('高频 (0.150–0.250 Hz)', 0.150, 0.250))


def load_npz(path):
    with np.load(path) as saved:
        return {key: saved[key] for key in saved.files}


def load_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def _finite(values):
    return np.asarray(values, dtype=np.float64).reshape(-1)


def describe(values):
    """被试级向量的均值/标准差/中位数与样本数。"""
    values = _finite(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'mean': float('nan'), 'std': float('nan'),
                'median': float('nan'), 'n': 0}
    return {'mean': float(values.mean()), 'std': float(values.std(ddof=0)),
            'median': float(np.median(values)), 'n': int(values.size)}


def ci95(values):
    """被试级均值的 95% t 置信区间。"""
    values = _finite(values)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float('nan'), float('nan')
    half = stats.t.ppf(0.975, values.size - 1) * values.std(ddof=1) / math.sqrt(values.size)
    return float(values.mean() - half), float(values.mean() + half)


def subject_means(values, subjects):
    """[N] 任务级数组按被试求均值；返回与被试顺序一致的一维数组。"""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    uniq = np.unique(subjects)
    return np.array([values[subjects == sid].mean() for sid in uniq], dtype=np.float64)


def subject_matrix_means(values, subjects):
    """[N, C] 任务级数组按被试求均值；返回 [n_subject, C]。"""
    values = np.asarray(values, dtype=np.float64)
    uniq = np.unique(subjects)
    return np.stack([values[subjects == sid].mean(axis=0) for sid in uniq])


def corr_last(a, b):
    """沿最后一维的 Pearson 相关，广播到共同前缀维。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ac = a - a.mean(axis=-1, keepdims=True)
    bc = b - b.mean(axis=-1, keepdims=True)
    den = np.sqrt((ac * ac).sum(-1) * (bc * bc).sum(-1)) + EPS
    return (ac * bc).sum(-1) / den


def rank_corr_last(a, b):
    """沿最后一维的 Spearman 相关（平均秩）。"""
    ra = rankdata(np.asarray(a, dtype=np.float64), axis=-1)
    rb = rankdata(np.asarray(b, dtype=np.float64), axis=-1)
    return corr_last(ra, rb)


def nan_masked_mean(values, valid):
    """沿最后一维、仅对有效元素求均值；全无效返回 NaN。"""
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    count = valid.sum(-1)
    total = np.where(valid, values, 0.0).sum(-1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def correlation_matrix(series, eps=1e-6):
    """[B, F, T] 逐样本 Pearson FC 矩阵，与训练侧 ``correlation_matrix`` 同式。"""
    series = np.asarray(series, dtype=np.float64)
    centered = series - series.mean(axis=-1, keepdims=True)
    std = np.sqrt((centered * centered).mean(axis=-1) + eps)
    cov = np.einsum('bfs,bgs->bfg', centered, centered) / series.shape[-1]
    return cov / (std[..., None] * std[..., None, :] + eps)


def edge_corr(a, b):
    """[B, E] 逐样本沿边维的 Pearson 相关。"""
    return corr_last(a, b)


def bh_fdr(pvalues):
    p = np.asarray(pvalues, dtype=np.float64).reshape(-1)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p, kind='mergesort')
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


# ----------------------------------------------------------------------------
# 逐时距指标
# ----------------------------------------------------------------------------
def horizon_metrics(pred, target, mask, anchor):
    """返回逐时距指标字典，全部为 [N, 32]；无效位置置 NaN。"""
    n, f, h = pred.shape
    valid = np.asarray(mask, dtype=bool) if mask is not None else np.ones((n, h), bool)
    p64 = np.asarray(pred, dtype=np.float64)
    t64 = np.asarray(target, dtype=np.float64)
    a64 = np.asarray(anchor, dtype=np.float64)
    err = p64 - t64
    out = {}
    out['mae'] = np.abs(err).mean(axis=1)
    out['rmse'] = np.sqrt((err * err).mean(axis=1))
    out['bias'] = err.mean(axis=1)
    out['nmae'] = out['mae'] / (np.abs(t64).mean(axis=1) + EPS)
    out['nrmse'] = out['rmse'] / (t64.std(axis=1) + EPS)

    spatial_pcc = np.full((n, h), np.nan)
    spatial_spearman = np.full((n, h), np.nan)
    cosine = np.full((n, h), np.nan)
    willmott = np.full((n, h), np.nan)
    r2 = np.full((n, h), np.nan)
    var_ratio = np.full((n, h), np.nan)
    for hi in range(h):
        p, t = p64[:, :, hi], t64[:, :, hi]
        spatial_pcc[:, hi] = corr_last(p, t)
        spatial_spearman[:, hi] = rank_corr_last(p, t)
        cosine[:, hi] = ((p * t).sum(1)
                         / (np.sqrt((p * p).sum(1)) * np.sqrt((t * t).sum(1)) + EPS))
        tc = t - t.mean(1, keepdims=True)
        pc = p - p.mean(1, keepdims=True)
        denominator = ((np.abs(pc) + np.abs(tc)) ** 2).sum(1) + EPS
        willmott[:, hi] = 1.0 - (err[:, :, hi] ** 2).sum(1) / denominator
        r2[:, hi] = 1.0 - (err[:, :, hi] ** 2).sum(1) / ((tc * tc).sum(1) + EPS)
        var_ratio[:, hi] = p.var(1) / (t.var(1) + EPS)
    out.update(spatial_pcc=spatial_pcc, spatial_spearman=spatial_spearman,
               cosine=cosine, willmott=willmott, r2=r2, variance_ratio=var_ratio)

    prev_p = np.concatenate([a64[:, :, None], p64[:, :, :-1]], axis=2)
    prev_t = np.concatenate([a64[:, :, None], t64[:, :, :-1]], axis=2)
    d_pred = p64 - prev_p
    d_true = t64 - prev_t
    out['delta_mae_step'] = np.abs(d_pred - d_true).mean(axis=1)
    delta_pcc = np.full((n, h), np.nan)
    for hi in range(h):
        delta_pcc[:, hi] = corr_last(d_pred[:, :, hi], d_true[:, :, hi])
    out['delta_pcc'] = delta_pcc
    out['delta_std_ratio'] = (d_pred.std(axis=1) / (d_true.std(axis=1) + EPS))
    out['delta_magnitude_ratio'] = (np.abs(d_pred).mean(axis=1)
                                    / (np.abs(d_true).mean(axis=1) + EPS))
    eligible = np.abs(d_true) > 0.05
    agree = (np.sign(d_pred) == np.sign(d_true)) & eligible
    counts = eligible.sum(axis=1)
    out['direction_accuracy_step'] = np.where(
        counts > 0, agree.sum(axis=1) / np.maximum(counts, 1), np.nan)
    h_delta = p64 - a64[:, :, None]
    h_delta_true = t64 - a64[:, :, None]
    eligible_anchor = np.abs(h_delta_true) > 0.05
    agree_anchor = (np.sign(h_delta) == np.sign(h_delta_true)) & eligible_anchor
    counts_anchor = eligible_anchor.sum(axis=1)
    out['direction_accuracy_anchor'] = np.where(
        counts_anchor > 0,
        agree_anchor.sum(axis=1) / np.maximum(counts_anchor, 1), np.nan)
    out['delta_mae_anchor'] = out['mae'].copy()

    for key in ('mae', 'rmse', 'bias', 'nmae', 'nrmse', 'delta_mae_step', 'delta_mae_anchor'):
        out[key] = np.where(valid, out[key], np.nan)
    for key in ('spatial_pcc', 'spatial_spearman', 'cosine', 'willmott', 'r2',
                'variance_ratio', 'delta_pcc', 'delta_std_ratio',
                'delta_magnitude_ratio', 'direction_accuracy_step',
                'direction_accuracy_anchor'):
        out[key] = np.where(valid, out[key], np.nan)
    return out


# ----------------------------------------------------------------------------
# 分阶段标准保真指标（与 train.forecast_metrics 同定义，便于置信区间与交叉核对）
# ----------------------------------------------------------------------------
def _roi_mean_valid(values, varying):
    return nan_masked_mean(values, varying & np.isfinite(values))


def stage_standard_metrics(pred, target, mask, anchor):
    """返回 {metric: [N, 7]}，阶段顺序为 STAGE_ORDER。"""
    n, f, h = pred.shape
    complete = (np.asarray(mask) > 0).all(-1) if mask is not None else np.ones(n, bool)
    p64 = np.asarray(pred, dtype=np.float64)
    t64 = np.asarray(target, dtype=np.float64)
    a64 = np.asarray(anchor, dtype=np.float64)
    delta_p = np.diff(np.concatenate([a64[:, :, None], p64], axis=2), axis=2)
    delta_t = np.diff(np.concatenate([a64[:, :, None], t64], axis=2), axis=2)
    iu = np.triu_indices(f, 1)
    off_diag = 1.0 - np.eye(f)

    keys = ('mae', 'rmse', 'temporal_pcc', 'std_ratio', 'delta_mae', 'delta_pcc',
            'direction_accuracy', 'acf1_error', 'psd_shape_pcc', 'log_psd_mae',
            'fc_mse', 'fc_pcc', 'freq_l1', 'temporal_spearman')
    out = {key: np.full((n, len(STAGE_ORDER)), np.nan) for key in keys}
    for si, stage in enumerate(STAGE_ORDER):
        lo, hi = STAGE_BOUNDS[stage]
        p, t = p64[..., lo:hi], t64[..., lo:hi]
        seg = hi - lo
        err = p - t
        out['mae'][:, si] = np.abs(err).mean((1, 2))
        out['rmse'][:, si] = np.sqrt((err * err).mean((1, 2)))
        dp, dt = delta_p[..., lo:hi], delta_t[..., lo:hi]
        out['delta_mae'][:, si] = np.abs(dp - dt).mean((1, 2))
        meaningful = np.abs(dt) > 0.05
        agree = (np.sign(dp) == np.sign(dt)) & meaningful
        counts = meaningful.sum((1, 2))
        out['direction_accuracy'][:, si] = np.where(
            counts > 0, agree.sum((1, 2)) / np.maximum(counts, 1), np.nan)
        if seg <= 1:
            continue
        varying = t.std(-1) > 1e-8
        out['temporal_pcc'][:, si] = _roi_mean_valid(corr_last(p, t), varying)
        out['temporal_spearman'][:, si] = _roi_mean_valid(rank_corr_last(p, t), varying)
        out['std_ratio'][:, si] = _roi_mean_valid(
            p.std(-1) / (t.std(-1) + EPS), varying)
        out['delta_pcc'][:, si] = _roi_mean_valid(corr_last(dp, dt), dt.std(-1) > 1e-8)
        pc = p - p.mean(-1, keepdims=True)
        tc = t - t.mean(-1, keepdims=True)
        acp = (pc[..., 1:] * pc[..., :-1]).sum(-1) / (pc * pc).sum(-1)
        act = (tc[..., 1:] * tc[..., :-1]).sum(-1) / (tc * tc).sum(-1)
        out['acf1_error'][:, si] = _roi_mean_valid(np.abs(acp - act), varying)
        pp = np.abs(np.fft.rfft(pc, axis=-1, norm='ortho')) ** 2
        tp = np.abs(np.fft.rfft(tc, axis=-1, norm='ortho')) ** 2
        pp, tp = pp[..., 1:], tp[..., 1:]
        out['psd_shape_pcc'][:, si] = _roi_mean_valid(corr_last(pp, tp), varying)
        out['log_psd_mae'][:, si] = _roi_mean_valid(
            np.abs(np.log(np.clip(pp, 1e-8, None)) - np.log(np.clip(tp, 1e-8, None))).mean(-1),
            varying)
        pc_fc, tc_fc = correlation_matrix(p), correlation_matrix(t)
        out['fc_mse'][:, si] = (((pc_fc - tc_fc) ** 2) * off_diag).sum((1, 2)) / (f * (f - 1))
        out['fc_pcc'][:, si] = edge_corr(pc_fc[:, iu[0], iu[1]], tc_fc[:, iu[0], iu[1]])
        fp = np.abs(np.fft.rfft(p, axis=-1, norm='ortho'))
        ft = np.abs(np.fft.rfft(t, axis=-1, norm='ortho'))
        out['freq_l1'][:, si] = np.abs(fp - ft).mean((1, 2))
    for key in keys:
        out[key] = np.where(complete[:, None], out[key], np.nan)
    return out


# ----------------------------------------------------------------------------
# 分阶段扩展指标
# ----------------------------------------------------------------------------
def _temporal_corr(a, b):
    return corr_last(a, b)


def _network_indices(network_names):
    return {name: np.flatnonzero(network_names == name)
            for name in dict.fromkeys(network_names)}


def _network_matrices(edge_p, edge_t, pair_key, n_net):
    """由边向量构造逐样本对称网络级 FC 矩阵 [B, M, M]。"""
    batch = edge_p.shape[0]
    net_p = np.zeros((batch, n_net, n_net))
    net_t = np.zeros((batch, n_net, n_net))
    for key in range(n_net * n_net):
        sel = pair_key == key
        if not sel.any():
            continue
        i, j = divmod(key, n_net)
        net_p[:, i, j] = net_p[:, j, i] = edge_p[:, sel].mean(1)
        net_t[:, i, j] = net_t[:, j, i] = edge_t[:, sel].mean(1)
    return net_p, net_t


def stage_extended_metrics(pred, target, mask, anchor, network_names,
                           need_band=False):
    """分阶段扩展指标，返回 {metric: [N, 6]}（H1_8…H25_32）。

    FC、网络、频谱量只在多时间点阶段可定义；频带量只在完整 H1_32 上有足够频率分辨率。
    """
    n, f, h = pred.shape
    complete = (np.asarray(mask) > 0).all(-1) if mask is not None else np.ones(n, bool)
    p64 = np.asarray(pred, dtype=np.float64)
    t64 = np.asarray(target, dtype=np.float64)
    net_names = list(dict.fromkeys(network_names))
    net_id = np.array([net_names.index(name) for name in network_names])
    net_idx = _network_indices(network_names)
    m = len(net_names)
    iu = np.triu_indices(f, 1)
    g1, g2 = net_id[iu[0]], net_id[iu[1]]
    pair_key = np.where(g1 <= g2, g1 * m + g2, g2 * m + g1)
    diag_keys = {i * m + i for i in range(m)}
    pair_is_within = np.array([key in diag_keys for key in pair_key])

    keys = ('bias', 'nmae', 'nrmse', 'cosine', 'willmott', 'acf2_error',
            'zcr_error', 'skew_error', 'kurtosis_error', 'amplitude_quantile_error',
            'global_signal_pcc', 'global_signal_std_ratio',
            'reho_map_pcc', 'reho_map_mae',
            'fc_fisher_pcc', 'fc_edge_mae', 'fc_strength_ratio', 'fc_variance_ratio',
            'network_within_mae', 'network_between_mae', 'network_matrix_pcc',
            'band_slow5_error', 'band_slow4_error', 'band_mid_error', 'band_high_error',
            'falff_error', 'spectral_centroid_error', 'dominant_band_agreement')
    out = {key: np.full((n, len(MULTI_STAGE_ORDER)), np.nan) for key in keys}
    for si, stage in enumerate(MULTI_STAGE_ORDER):
        lo, hi = STAGE_BOUNDS[stage]
        p, t = p64[..., lo:hi], t64[..., lo:hi]
        seg = hi - lo
        err = p - t
        out['bias'][:, si] = err.mean((1, 2))
        out['nmae'][:, si] = np.abs(err).mean((1, 2)) / (np.abs(t).mean((1, 2)) + EPS)
        out['nrmse'][:, si] = np.sqrt((err * err).mean((1, 2))) / (t.std((1, 2)) + EPS)
        out['cosine'][:, si] = ((p * t).sum((1, 2))
                                / (np.sqrt((p * p).sum((1, 2)))
                                   * np.sqrt((t * t).sum((1, 2))) + EPS))
        tc = t - t.mean(-1, keepdims=True)
        pc = p - p.mean(-1, keepdims=True)
        out['willmott'][:, si] = 1.0 - (err ** 2).sum((1, 2)) / (
            ((np.abs(pc) + np.abs(tc)) ** 2).sum((1, 2)) + EPS)

        varying = t.std(-1) > 1e-8
        if seg > 2:
            acp2 = (pc[..., 2:] * pc[..., :-2]).sum(-1) / (pc * pc).sum(-1)
            act2 = (tc[..., 2:] * tc[..., :-2]).sum(-1) / (tc * tc).sum(-1)
            out['acf2_error'][:, si] = _roi_mean_valid(np.abs(acp2 - act2), varying)
        sign_p = np.sign(pc)
        sign_t = np.sign(tc)
        zcr_p = (sign_p[..., 1:] != sign_p[..., :-1]).mean(-1)
        zcr_t = (sign_t[..., 1:] != sign_t[..., :-1]).mean(-1)
        out['zcr_error'][:, si] = nan_masked_mean(np.abs(zcr_p - zcr_t), varying)
        skew_p = stats.skew(p, axis=-1, bias=True)
        skew_t = stats.skew(t, axis=-1, bias=True)
        out['skew_error'][:, si] = _roi_mean_valid(np.abs(skew_p - skew_t), varying)
        kurt_p = stats.kurtosis(p, axis=-1, bias=True, fisher=True)
        kurt_t = stats.kurtosis(t, axis=-1, bias=True, fisher=True)
        out['kurtosis_error'][:, si] = _roi_mean_valid(np.abs(kurt_p - kurt_t), varying)
        qp = np.quantile(p, [0.1, 0.25, 0.5, 0.75, 0.9], axis=-1)
        qt = np.quantile(t, [0.1, 0.25, 0.5, 0.75, 0.9], axis=-1)
        out['amplitude_quantile_error'][:, si] = np.abs(qp - qt).mean(axis=(0, 2))

        gp, gt = p.mean(1), t.mean(1)
        out['global_signal_pcc'][:, si] = corr_last(gp, gt)
        out['global_signal_std_ratio'][:, si] = gp.std(-1) / (gt.std(-1) + EPS)

        reho_p = np.full((n, f), np.nan)
        reho_t = np.full((n, f), np.nan)
        for name, idx in net_idx.items():
            if idx.size < 2:
                reho_p[:, idx] = 0.0
                reho_t[:, idx] = 0.0
                continue
            xp = p[:, idx, :]
            xt = t[:, idx, :]
            loo_p = (xp.sum(1, keepdims=True) - xp) / (idx.size - 1)
            loo_t = (xt.sum(1, keepdims=True) - xt) / (idx.size - 1)
            reho_p[:, idx] = _temporal_corr(xp, loo_p)
            reho_t[:, idx] = _temporal_corr(xt, loo_t)
        map_valid = np.isfinite(reho_p) & np.isfinite(reho_t)
        sample_valid = map_valid.any(1)
        out['reho_map_pcc'][:, si] = np.where(
            sample_valid, corr_last(reho_p, reho_t), np.nan)
        out['reho_map_mae'][:, si] = nan_masked_mean(np.abs(reho_p - reho_t), map_valid)

        fc_p = correlation_matrix(p)
        fc_t = correlation_matrix(t)
        ep, et = fc_p[:, iu[0], iu[1]], fc_t[:, iu[0], iu[1]]
        out['fc_edge_mae'][:, si] = np.abs(ep - et).mean(1)
        out['fc_fisher_pcc'][:, si] = edge_corr(
            np.arctanh(np.clip(ep, -0.999, 0.999)),
            np.arctanh(np.clip(et, -0.999, 0.999)))
        out['fc_strength_ratio'][:, si] = (np.abs(ep).mean(1)
                                           / (np.abs(et).mean(1) + EPS))
        out['fc_variance_ratio'][:, si] = ep.var(1) / (et.var(1) + EPS)
        net_p, net_t = _network_matrices(ep, et, pair_key, m)
        ui, uj = np.triu_indices(m)
        diff = np.abs(net_p[:, ui, uj] - net_t[:, ui, uj])
        out['network_within_mae'][:, si] = diff[:, ui == uj].mean(1)
        out['network_between_mae'][:, si] = diff[:, ui != uj].mean(1)
        out['network_matrix_pcc'][:, si] = corr_last(
            net_p[:, ui, uj], net_t[:, ui, uj])

        if need_band and stage == 'H1_32':
            freqs = np.fft.rfftfreq(seg, d=TR_SECONDS)
            power_p = np.abs(np.fft.rfft(p - p.mean(-1, keepdims=True),
                                        axis=-1, norm='ortho')) ** 2
            power_t = np.abs(np.fft.rfft(t - t.mean(-1, keepdims=True),
                                        axis=-1, norm='ortho')) ** 2
            total_sel = (freqs >= 0.010) & (freqs <= 0.250)
            total_p = power_p[..., total_sel].sum(-1)
            total_t = power_t[..., total_sel].sum(-1)
            band_errors, rel_p_list, rel_t_list, band_powers = [], [], [], []
            for _, low, high in BANDS:
                sel = (freqs >= low) & (freqs < high)
                rel_p = power_p[..., sel].sum(-1) / (total_p + EPS)
                rel_t = power_t[..., sel].sum(-1) / (total_t + EPS)
                band_errors.append(np.abs(rel_p - rel_t).mean(-1))
                rel_p_list.append(rel_p)
                rel_t_list.append(rel_t)
                band_powers.append(power_p[..., sel].sum(-1))
            out['band_slow5_error'][:, si] = band_errors[0]
            out['band_slow4_error'][:, si] = band_errors[1]
            out['band_mid_error'][:, si] = band_errors[2]
            out['band_high_error'][:, si] = band_errors[3]
            low_sel = (freqs >= 0.010) & (freqs <= 0.080)
            falff_p = power_p[..., low_sel].sum(-1) / (total_p + EPS)
            falff_t = power_t[..., low_sel].sum(-1) / (total_t + EPS)
            out['falff_error'][:, si] = np.abs(falff_p - falff_t).mean(-1)
            centroid_p = ((freqs[total_sel] * power_p[..., total_sel]).sum(-1)
                          / (total_p + EPS))
            centroid_t = ((freqs[total_sel] * power_t[..., total_sel]).sum(-1)
                          / (total_t + EPS))
            out['spectral_centroid_error'][:, si] = np.abs(centroid_p - centroid_t).mean(-1)
            dom_p = np.argmax(np.stack(band_powers, -1), -1)
            dom_t = np.argmax(np.stack(band_powers, -1), -1)
            out['dominant_band_agreement'][:, si] = (dom_p == dom_t).mean(-1)
    for key in keys:
        out[key] = np.where(complete[:, None], out[key], np.nan)
    return out


# ----------------------------------------------------------------------------
# 静态 FC / 网络 / 动态 FC / 个体 FC 群体代表性
# ----------------------------------------------------------------------------
def static_fc_summary(pred, target, chunk=128):
    """H1_32 静态 FC 的组平均矩阵与逐任务标量。"""
    n, f, _ = pred.shape
    iu = np.triu_indices(f, 1)
    scalars = {key: np.full(n, np.nan) for key in
               ('fc_pcc', 'fc_fisher_pcc', 'fc_mse', 'fc_edge_mae',
                'fc_strength_ratio', 'fc_variance_ratio')}
    group_p = np.zeros((f, f))
    group_t = np.zeros((f, f))
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        fp = correlation_matrix(pred[start:end])
        ft = correlation_matrix(target[start:end])
        ep = fp[:, iu[0], iu[1]]
        et = ft[:, iu[0], iu[1]]
        scalars['fc_pcc'][start:end] = edge_corr(ep, et)
        scalars['fc_fisher_pcc'][start:end] = edge_corr(
            np.arctanh(np.clip(ep, -0.999, 0.999)),
            np.arctanh(np.clip(et, -0.999, 0.999)))
        scalars['fc_mse'][start:end] = ((fp - ft) ** 2).sum((1, 2)) / (f * (f - 1))
        scalars['fc_edge_mae'][start:end] = np.abs(ep - et).mean(1)
        scalars['fc_strength_ratio'][start:end] = (
            np.abs(ep).mean(1) / (np.abs(et).mean(1) + EPS))
        scalars['fc_variance_ratio'][start:end] = ep.var(1) / (et.var(1) + EPS)
        group_p += fp.sum(0)
        group_t += ft.sum(0)
    return scalars, group_p / n, group_t / n


def network_summary(pred, target, network_names, chunk=128):
    """H1_32 网络级 FC：组平均 7×7 矩阵与逐任务标量。"""
    n, f, _ = pred.shape
    net_names = list(dict.fromkeys(network_names))
    net_id = np.array([net_names.index(name) for name in network_names])
    m = len(net_names)
    iu = np.triu_indices(f, 1)
    g1, g2 = net_id[iu[0]], net_id[iu[1]]
    pair_key = np.where(g1 <= g2, g1 * m + g2, g2 * m + g1)
    scalars = {key: np.full(n, np.nan) for key in
               ('network_within_mae', 'network_between_mae', 'network_matrix_pcc')}
    group_p = np.zeros((m, m))
    group_t = np.zeros((m, m))
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        fp = correlation_matrix(pred[start:end])
        ft = correlation_matrix(target[start:end])
        ep, et = fp[:, iu[0], iu[1]], ft[:, iu[0], iu[1]]
        net_p, net_t = _network_matrices(ep, et, pair_key, m)
        ui, uj = np.triu_indices(m)
        diff = np.abs(net_p[:, ui, uj] - net_t[:, ui, uj])
        scalars['network_within_mae'][start:end] = diff[:, ui == uj].mean(1)
        scalars['network_between_mae'][start:end] = diff[:, ui != uj].mean(1)
        scalars['network_matrix_pcc'][start:end] = corr_last(
            net_p[:, ui, uj], net_t[:, ui, uj])
        group_p += net_p.sum(0)
        group_t += net_t.sum(0)
    return scalars, group_p / n, group_t / n, net_names


def _windowed_fc(series, window=8, step=4):
    """[B, F, T] → [B, W, F, F] 滑窗 FC。"""
    starts = list(range(0, series.shape[-1] - window + 1, step))
    mats = [correlation_matrix(series[..., start:start + window]) for start in starts]
    return np.stack(mats, axis=1), starts


def dynamic_fc_summary(pred, target, chunk=64):
    """H1_32 滑窗动态 FC：模式相关与变异性保真。"""
    n, f, _ = pred.shape
    iu = np.triu_indices(f, 1)
    out = {key: np.full(n, np.nan) for key in
           ('dfc_pattern_pcc', 'dfc_variability_pcc', 'dfc_variability_ratio')}
    edge_var_p_sum = np.zeros(iu[0].size)
    edge_var_t_sum = np.zeros(iu[0].size)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        wp, _ = _windowed_fc(pred[start:end])
        wt, _ = _windowed_fc(target[start:end])
        ep = wp[:, :, iu[0], iu[1]]
        et = wt[:, :, iu[0], iu[1]]
        out['dfc_pattern_pcc'][start:end] = np.stack(
            [edge_corr(ep[:, w], et[:, w]) for w in range(ep.shape[1])], -1).mean(1)
        vp = ep.std(1)
        vt = et.std(1)
        out['dfc_variability_pcc'][start:end] = edge_corr(vp, vt)
        out['dfc_variability_ratio'][start:end] = (
            vp.mean(1) / (vt.mean(1) + EPS))
        edge_var_p_sum += vp.sum(0)
        edge_var_t_sum += vt.sum(0)
    return out, edge_var_p_sum / n, edge_var_t_sum / n


def individual_fc_similarity(pred, target, subjects, chunk=128):
    """以 H1_32 FC 计算个体 FC 与留一共被试均值的相似度。"""
    n, f, _ = pred.shape
    iu = np.triu_indices(f, 1)
    uniq = np.unique(subjects)
    index = {sid: i for i, sid in enumerate(uniq)}
    subj_p = np.zeros((len(uniq), iu[0].size))
    subj_t = np.zeros((len(uniq), iu[0].size))
    counts = np.zeros(len(uniq))
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        fp = correlation_matrix(pred[start:end])
        ft = correlation_matrix(target[start:end])
        ep = fp[:, iu[0], iu[1]]
        et = ft[:, iu[0], iu[1]]
        for row, sid in enumerate(subjects[start:end]):
            si = index[sid]
            subj_p[si] += ep[row]
            subj_t[si] += et[row]
            counts[si] += 1
    subj_p /= counts[:, None]
    subj_t /= counts[:, None]
    total_p = subj_p.sum(0)
    total_t = subj_t.sum(0)
    sim_p = np.array([edge_corr(subj_p[i:i + 1], ((total_p - subj_p[i]) / (len(uniq) - 1))[None])[0]
                      for i in range(len(uniq))])
    sim_t = np.array([edge_corr(subj_t[i:i + 1], ((total_t - subj_t[i]) / (len(uniq) - 1))[None])[0]
                      for i in range(len(uniq))])
    return sim_p, sim_t


def psd_group_curve(pred, target, chunk=256):
    """组平均逐 ROI 功率谱（H1_32），用于图件。"""
    n, f, t = pred.shape
    freqs = np.fft.rfftfreq(t, d=TR_SECONDS)
    sum_p = np.zeros((f, freqs.size))
    sum_t = np.zeros((f, freqs.size))
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        pp = np.abs(np.fft.rfft(pred[start:end] - pred[start:end].mean(-1, keepdims=True),
                                axis=-1, norm='ortho')) ** 2
        pt = np.abs(np.fft.rfft(target[start:end] - target[start:end].mean(-1, keepdims=True),
                                axis=-1, norm='ortho')) ** 2
        sum_p += pp.sum(0)
        sum_t += pt.sum(0)
    return freqs, sum_p / n, sum_t / n


def band_group_power(pred, target):
    """组平均频带相对功率（H1_32）。"""
    n, f, t = pred.shape
    freqs = np.fft.rfftfreq(t, d=TR_SECONDS)
    pp = np.abs(np.fft.rfft(pred - pred.mean(-1, keepdims=True), axis=-1, norm='ortho')) ** 2
    pt = np.abs(np.fft.rfft(target - target.mean(-1, keepdims=True), axis=-1, norm='ortho')) ** 2
    total_sel = (freqs >= 0.010) & (freqs <= 0.250)
    total_p = pp[..., total_sel].sum(-1)
    total_t = pt[..., total_sel].sum(-1)
    rows = []
    for label, low, high in BANDS:
        sel = (freqs >= low) & (freqs < high)
        rows.append({'频带': label,
                     '真实相对功率': float((pt[..., sel].sum(-1) / (total_t + EPS)).mean()),
                     '预测相对功率': float((pp[..., sel].sum(-1) / (total_p + EPS)).mean())})
    low_sel = (freqs >= 0.010) & (freqs <= 0.080)
    rows.append({'频带': 'fALFF 代理 (0.010–0.080 Hz)',
                 '真实相对功率': float((pt[..., low_sel].sum(-1) / (total_t + EPS)).mean()),
                 '预测相对功率': float((pp[..., low_sel].sum(-1) / (total_p + EPS)).mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 基线、统计检验与置信区间
# ----------------------------------------------------------------------------
def baseline_trajectories(anchor, previous, history_mean, horizon):
    k = np.arange(1, horizon + 1, dtype=np.float64)[None, None, :]
    return {
        'persistence': np.repeat(anchor[:, :, None], horizon, axis=2),
        'trend': anchor[:, :, None] + k * (anchor - previous)[:, :, None],
        'history_mean': np.repeat(history_mean[:, :, None], horizon, axis=2),
    }


def paired_tests(model, base):
    """被试级配对检验：Wilcoxon 与配对 t；两输入均为被试级一维数组。"""
    model = np.asarray(model, dtype=np.float64)
    base = np.asarray(base, dtype=np.float64)
    diff = base - model       # 正数表示模型误差更低
    out = {'n': int(diff.size), 'mean_difference': float(diff.mean())}
    if np.allclose(diff, 0):
        out.update(wilcoxon_p=1.0, ttest_p=1.0)
        return out
    try:
        out['wilcoxon_p'] = float(stats.wilcoxon(model, base, zero_method='wilcox').pvalue)
    except ValueError:
        out['wilcoxon_p'] = 1.0
    out['ttest_p'] = float(stats.ttest_rel(model, base).pvalue)
    return out


def welch_test(a, b):
    a = _finite(a)
    b = _finite(b)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return float('nan'), float('nan')
    res = stats.ttest_ind(a, b, equal_var=False)
    return float(a.mean() - b.mean()), float(res.pvalue)


def subject_stage_table(arrays, subjects, stages, metrics):
    """把 {metric: [N, n_stage]} 汇总成 mean/std DataFrame。"""
    rows = []
    for si, stage in enumerate(stages):
        row = {'阶段': stage}
        for metric in metrics:
            vals = subject_means(arrays[metric][:, si], subjects)
            info = describe(vals)
            row[f'{metric}_mean'] = info['mean']
            row[f'{metric}_std'] = info['std']
        rows.append(row)
    return pd.DataFrame(rows)


def subject_horizon_table(arrays, subjects, horizon, metrics):
    rows = []
    for hi in range(horizon):
        row = {'时距': f'H{hi + 1}'}
        for metric in metrics:
            vals = subject_means(arrays[metric][:, hi], subjects)
            info = describe(vals)
            row[f'{metric}_mean'] = info['mean']
            row[f'{metric}_std'] = info['std']
        rows.append(row)
    return pd.DataFrame(rows)


def fmt_mean_std(mean, std, digits=4):
    if not np.isfinite(mean):
        return '—'
    if not np.isfinite(std):
        return f'{mean:.{digits}f}'
    return f'{mean:.{digits}f} ± {std:.{digits}f}'


def md_table(frame, columns=None, digits=4):
    """DataFrame → GitHub Markdown 表；数值保留指定小数位。"""
    if columns is not None:
        frame = frame[columns]
    lines = ['| ' + ' | '.join(frame.columns) + ' |',
             '|' + '|'.join(['---'] * len(frame.columns)) + '|']
    for _, row in frame.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append('—' if not np.isfinite(value) else f'{value:.{digits}f}')
            else:
                cells.append(str(value))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


# ----------------------------------------------------------------------------
# 图件
# ----------------------------------------------------------------------------
def configure_fonts():
    # Noto CJK 为 .ttc 多面字体，与 matplotlib Type 42 子集嵌入会在部分
    # 渲染器中出现字形错位；改用已验证可正确嵌入的 AR PL UMing CN。
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['AR PL UMing CN']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['font.size'] = 8.5
    plt.rcParams['axes.linewidth'] = 0.8
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['xtick.direction'] = 'out'
    plt.rcParams['ytick.direction'] = 'out'
    plt.rcParams['xtick.major.width'] = 0.8
    plt.rcParams['ytick.major.width'] = 0.8
    plt.rcParams['legend.frameon'] = False
    plt.rcParams['savefig.dpi'] = 300


def _style_axis(ax, grid_axis='y'):
    """统一轻网格、细轴线与刻度，避免网格压过数据。"""
    ax.grid(axis=grid_axis, color='#DCDCDC', lw=.5, alpha=.75)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8, length=3, width=.7)


def _plain_log_ticks(ax):
    """对数轴用 ASCII 科学计数（1e-2），避免 CJK 字体缺少 U+2212 产生缺字。"""
    from matplotlib.ticker import FuncFormatter, NullFormatter

    def _fmt(value, _):
        if value <= 0:
            return ''
        exponent = int(round(np.log10(value)))
        return f'1e{exponent}' if abs(value / 10 ** exponent - 1) < 1e-6 else ''

    ax.yaxis.set_major_formatter(FuncFormatter(_fmt))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _short_band(label):
    if label.startswith('slow-'):
        return label.split(' ')[0]
    if label.startswith('fALFF'):
        return 'fALFF'
    if '中间' in label:
        return '中间频段'
    if '高频' in label:
        return '高频'
    return label


def _save(fig, path, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def _plot_curve_and_difference(data, metrics, colors, filename, out_dir, x_max=8):
    """上排绝对曲线、下排 MDD−HC 差值；解决两队列曲线高度重叠的问题。"""
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.6),
                             gridspec_kw={'height_ratios': [2.2, 1.0]}, sharex=True)
    x = np.arange(1, x_max + 1)
    hc = data['HC']['horizon_core'].iloc[:x_max]
    mdd = data['MDD']['horizon_core'].iloc[:x_max]
    styles = {'HC': dict(color=colors['HC'], ls='-', marker='o'),
              'MDD': dict(color=colors['MDD'], ls='--', marker='s')}
    for col, (metric, label, ylabel) in enumerate(metrics):
        ax = axes[0, col]
        yh = hc[f'{metric}_mean'].to_numpy(dtype=float)
        ym = mdd[f'{metric}_mean'].to_numpy(dtype=float)
        sh = hc[f'{metric}_std'].to_numpy(dtype=float)
        sm = mdd[f'{metric}_std'].to_numpy(dtype=float)
        ax.fill_between(x, yh - sh, yh + sh, color=colors['HC'], alpha=.10, lw=0)
        ax.fill_between(x, ym - sm, ym + sm, color=colors['MDD'], alpha=.10, lw=0)
        ax.plot(x, yh, lw=1.7, ms=4.2, mfc='white', mew=1.1, **styles['HC'])
        ax.plot(x, ym, lw=1.7, ms=4.0, mfc='white', mew=1.1, **styles['MDD'])
        ax.set_ylabel(ylabel)
        ax.set_title(f'({"ab"[col]}) {label}', loc='left', fontsize=9.5,
                     fontweight='bold', pad=7)
        high_hc = yh[-1] >= ym[-1]
        ax.annotate('HC', xy=(x[-1], yh[-1]), xytext=(6, 4 if high_hc else -10),
                    textcoords='offset points', color=colors['HC'],
                    fontsize=8, va='center', fontweight='bold')
        ax.annotate('MDD', xy=(x[-1], ym[-1]), xytext=(6, -10 if high_hc else 4),
                    textcoords='offset points', color=colors['MDD'],
                    fontsize=8, va='center', fontweight='bold')
        ax.set_xlim(0.8, x_max + 0.9)
        _style_axis(ax)

        axd = axes[1, col]
        diff = ym - yh
        axd.axhline(0, color='#4D4D4D', lw=.8)
        axd.fill_between(x, diff, 0, color='#9E9E9E', alpha=.22, lw=0)
        axd.plot(x, diff, color='#4D4D4D', lw=1.4, marker='D', ms=3.2)
        axd.set_ylabel(f'{label} 差值')
        axd.set_xlabel('预测时距 H（TR，1 TR = 2 s）')
        axd.set_xticks(x)
        axd.set_xticklabels([f'H{i}' for i in x], fontsize=8)
        axd.text(0.98, 0.90, f'平均差值 = {diff.mean():+.3f}', transform=axd.transAxes,
                 ha='right', va='top', fontsize=7.5, color='#4D4D4D')
        axd.set_title(f'({"cd"[col]}) {label} 差值（MDD - HC）', loc='left',
                      fontsize=9, fontweight='bold', pad=6)
        _style_axis(axd)
    fig.align_ylabels()
    _save(fig, out_dir / filename)


def make_figures(data, out_dir):
    configure_fonts()
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {'HC': '#2E5EAA', 'MDD': '#C4513B'}

    # 图1 逐时距误差（核心 H1–8；上排绝对曲线，下排 MDD−HC 差值）
    _plot_curve_and_difference(
        data,
        [('mae', 'MAE', 'MAE（原始信号单位）'),
         ('rmse', 'RMSE', 'RMSE（原始信号单位）')],
        colors, '图1_逐时距误差曲线_HC_MDD.pdf', out_dir, x_max=8)

    # 图2 逐时距空间保真（核心 H1–8；上排绝对曲线，下排 MDD−HC 差值）
    _plot_curve_and_difference(
        data,
        [('spatial_pcc', '空间 PCC', '空间 PCC'),
         ('r2', 'R²', 'R²')],
        colors, '图2_逐时距空间保真_HC_MDD.pdf', out_dir, x_max=8)

    # 图3 分阶段核心指标：分组柱形，统一细边与数值标注
    quad = [('mae', 'MAE', 'MAE'), ('temporal_pcc', '时间 PCC', '时间 PCC'),
            ('fc_pcc', 'FC PCC', 'FC PCC'), ('psd_shape_pcc', 'PSD 形状 PCC', 'PSD 形状 PCC')]
    fig, axes = plt.subplots(1, 4, figsize=(10.6, 3.0))
    stages = ['H1_8', 'H9_16', 'H17_32']
    width = .36
    for ax, (metric, title, ylabel), letter in zip(axes, quad, 'abcd'):
        vals = {}
        for name in ('HC', 'MDD'):
            frame = data[name]['stage_std']
            vals[name] = [float(frame.loc[frame['阶段'] == stage, f'{metric}_mean'].iloc[0])
                          for stage in stages]
        x = np.arange(len(stages))
        ax.bar(x - width / 2, vals['HC'], width, color=colors['HC'],
               edgecolor='white', lw=.6, label='HC', zorder=3)
        ax.bar(x + width / 2, vals['MDD'], width, color=colors['MDD'],
               edgecolor='white', lw=.6, label='MDD', zorder=3)
        for offset, name in zip((-width / 2, width / 2), ('HC', 'MDD')):
            for xi, value in zip(x + offset, vals[name]):
                ax.text(xi, value, f'{value:.3f}', ha='center', va='bottom',
                        fontsize=6.3, color='#333333')
        ax.set_xticks(x)
        ax.set_xticklabels(['H1–8', 'H9–16', 'H17–32'], fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(max(vals['HC']), max(vals['MDD'])) * 1.20)
        ax.set_title(f'({letter}) {title}', loc='left', fontsize=9.5,
                     fontweight='bold', pad=7)
        _style_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2,
               bbox_to_anchor=(0.5, 1.03), fontsize=8)
    _save(fig, out_dir / '图3_分阶段核心指标_HC_MDD.pdf')

    # 图4 静态 FC 矩阵：队列分行、真实/预测共色标、差值单独色标
    fig, axes = plt.subplots(2, 3, figsize=(8.8, 5.4))
    fig.subplots_adjust(hspace=.36, wspace=.16)
    iu = np.triu_indices(data['HC']['group_fc']['true'].shape[0], 1)
    letters = (('a', 'b', 'c'), ('d', 'e', 'f'))
    for row, name in zip(range(2), ('HC', 'MDD')):
        group = data[name]['group_fc']
        diff = group['pred'] - group['true']
        vmax = max(float(np.abs(group['true']).max()), float(np.abs(group['pred']).max()), 0.1)
        dmax = max(float(np.abs(diff).max()), 1e-3)
        panels = ((group['true'], '真实 FC', 'RdBu_r', -vmax, vmax),
                  (group['pred'], '预测 FC', 'RdBu_r', -vmax, vmax),
                  (diff, '预测 - 真实', 'coolwarm', -dmax, dmax))
        for col, (matrix, title, cmap, vmin, vmaxi) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmaxi,
                           interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            title_text = f'({letters[row][col]}) {name} {title}'
            if col == 2:
                title_text += f'（边 MAE = {np.abs(diff[iu]).mean():.3f}）'
            ax.set_title(title_text, loc='left', fontsize=9, fontweight='bold', pad=6)
        fig.colorbar(axes[row, 0].images[0],
                     ax=[axes[row, 0], axes[row, 1]], shrink=.74, pad=.03, label='FC')
        fig.colorbar(axes[row, 2].images[0], ax=axes[row, 2], shrink=.74, pad=.03,
                     label='FC 差值')
    _save(fig, out_dir / '图4_静态功能连接矩阵对比.pdf', tight=False)

    # 图5 网络级 FC 矩阵：单元格数值 + 分行色标
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.6))
    fig.subplots_adjust(hspace=.36, wspace=.16)
    letters = (('a', 'b', 'c'), ('d', 'e', 'f'))
    for row, name in zip(range(2), ('HC', 'MDD')):
        group = data[name]['net_mat']
        names = group['names']
        diff = group['pred'] - group['true']
        vmax = max(0.30, float(np.abs(group['true']).max()),
                   float(np.abs(group['pred']).max()))
        dmax = max(float(np.abs(diff).max()), 1e-3)
        panels = ((group['true'], '真实网络 FC', 'RdBu_r', -0.05, vmax),
                  (group['pred'], '预测网络 FC', 'RdBu_r', -0.05, vmax),
                  (diff, '预测 - 真实', 'coolwarm', -dmax, dmax))
        for col, (matrix, title, cmap, vmin, vmaxi) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmaxi,
                           interpolation='nearest')
            scale = max(abs(vmin), abs(vmaxi))
            for i in range(len(names)):
                for j in range(len(names)):
                    value = float(matrix[i, j])
                    ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                            fontsize=6.0,
                            color='white' if abs(value) > 0.62 * scale else '#222222')
            ax.set_xticks(range(len(names)))
            ax.set_yticks(range(len(names)))
            ax.set_xticklabels(names, rotation=45, ha='right', fontsize=6.6)
            ax.set_yticklabels(names, fontsize=6.6)
            ax.set_title(f'({letters[row][col]}) {name} {title}', loc='left',
                         fontsize=9, fontweight='bold', pad=6)
        fig.colorbar(axes[row, 0].images[0],
                     ax=[axes[row, 0], axes[row, 1]], shrink=.74, pad=.03,
                     label='网络 FC')
        fig.colorbar(axes[row, 2].images[0], ax=axes[row, 2], shrink=.74, pad=.03,
                     label='FC 差值')
    _save(fig, out_dir / '图5_网络级功能连接矩阵对比.pdf', tight=False)

    # 图7 频谱保真：每列一个队列，PSD 只叠真实/预测两条线；频带功率用哑铃图
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6))
    for col, name in enumerate(('HC', 'MDD')):
        ax = axes[0, col]
        curve = data[name]['psd']
        freq = curve['freq']
        keep = freq > 0          # 去掉 DC 分量，避免对数轴被 1e-12 的零频拉满
        freq = freq[keep]
        true = np.maximum(curve['true'].mean(0)[keep], 1e-12)
        pred = np.maximum(curve['pred'].mean(0)[keep], 1e-12)
        ax.axvspan(0.010, 0.027, color='#F1E7DA', alpha=.60, lw=0)
        ax.axvspan(0.027, 0.073, color='#E3ECF6', alpha=.60, lw=0)
        ax.fill_between(freq, true, pred, color=colors[name], alpha=.12, lw=0)
        ax.semilogy(freq, true, color='#6E6E6E', lw=1.5, label='真实')
        ax.semilogy(freq, pred, color=colors[name], lw=1.7, label='预测')
        _plain_log_ticks(ax)
        ax.set_xlim(0, 0.25)
        ax.set_xlabel('频率（Hz）')
        ax.set_ylabel('功率（组平均，对数）')
        ax.set_title(f'({"ab"[col]}) {name} 组平均功率谱', loc='left',
                     fontsize=9.5, fontweight='bold', pad=7)
        ax.legend(loc='upper right', fontsize=7)
        _style_axis(ax, grid_axis='both')

        axb = axes[1, col]
        band = data[name]['band_power']
        y = np.arange(len(band))[::-1]
        true_b = band['真实相对功率'].to_numpy(dtype=float)
        pred_b = band['预测相对功率'].to_numpy(dtype=float)
        for yi, tv, pv in zip(y, true_b, pred_b):
            axb.plot([tv, pv], [yi, yi], color='#B0B0B0', lw=1.2, zorder=1)
        axb.scatter(true_b, y, facecolors='white', edgecolors='#6E6E6E',
                    s=42, lw=1.2, label='真实', zorder=3)
        axb.scatter(pred_b, y, color=colors[name], s=42, label='预测', zorder=4)
        axb.set_yticks(y)
        axb.set_yticklabels([_short_band(v) for v in band['频带']], fontsize=7.5)
        axb.set_xlim(0, 1.10)
        for yi, tv, pv in zip(y, true_b, pred_b):
            axb.text(1.015, yi, f'{pv - tv:+.2f}', va='center', ha='left',
                     fontsize=6.6, color='#444444')
        axb.set_xlabel('频带相对功率')
        axb.set_title(f'({"cd"[col]}) {name} 频带功率', loc='left',
                      fontsize=9.5, fontweight='bold', pad=7)
        axb.legend(loc='upper left', fontsize=7)
        _style_axis(axb, grid_axis='x')
    _save(fig, out_dir / '图7_频谱保真_HC_MDD.pdf')

    # 图6 动态 FC 变异性：六边形密度替代重叠散点，并叠加分箱中位数
    from matplotlib.colors import LinearSegmentedColormap
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
    for ax, name, letter in zip(axes, ('HC', 'MDD'), 'ab'):
        var_p = data[name]['dfc_var']['pred']
        var_t = data[name]['dfc_var']['true']
        cmap = LinearSegmentedColormap.from_list(
            name, ['#FFFFFF', '#D6E2F2' if name == 'HC' else '#F2DCD8', colors[name]])
        hb = ax.hexbin(var_t, var_p, gridsize=42, bins='log', cmap=cmap,
                       mincnt=1, linewidths=0)
        lo = float(min(var_t.min(), var_p.min()) * 0.94)
        hi = float(max(var_t.max(), var_p.max()) * 1.03)
        lim = [lo, hi]
        ax.plot(lim, lim, 'k--', lw=.8)
        quantiles = np.quantile(var_t, np.linspace(0, 1, 14))
        centers = (quantiles[:-1] + quantiles[1:]) / 2
        index = np.digitize(var_t, quantiles[1:-1])
        medians = np.array([np.median(var_p[index == k]) if np.any(index == k) else np.nan
                            for k in range(len(centers))])
        ax.plot(centers, medians, color='#111111', lw=1.2, label='分箱中位数')
        r = float(np.corrcoef(var_t, var_p)[0, 1])
        ratio = float(var_p.mean() / (var_t.mean() + EPS))
        ax.text(0.04, 0.96, f'r = {r:.3f}\n变异性比 = {ratio:.2f}',
                transform=ax.transAxes, va='top', fontsize=7.5)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel('真实 dFC 边变异性')
        ax.set_ylabel('预测 dFC 边变异性')
        ax.set_title(f'({letter}) {name} dFC 变异性（边级）', loc='left',
                     fontsize=9.5, fontweight='bold', pad=7)
        _style_axis(ax, grid_axis='both')
        cb = fig.colorbar(hb, ax=ax, fraction=.046, pad=.02)
        cb.set_label('边数（对数）', fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
    _save(fig, out_dir / '图6_动态功能连接变异性_HC_MDD.pdf')

    # 图9 队列对比：按“误差 / 相似性”拆开，避免不同量纲混在同一坐标轴
    stage_rows = (('H1_8', 'H1–8'), ('H17_32', 'H17–32'))
    groups = (('误差指标', (('mae', 'MAE'), ('rmse', 'RMSE'))),
              ('相似性指标', (('temporal_pcc', '时间 PCC'), ('fc_pcc', 'FC PCC'),
                              ('psd_shape_pcc', 'PSD PCC'), ('std_ratio', '标准差比'))))
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.4))
    for row, (stage, stage_label) in enumerate(stage_rows):
        for col, (group_label, metrics) in enumerate(groups):
            ax = axes[row, col]
            values = {}
            for name in ('HC', 'MDD'):
                frame = data[name]['stage_std']
                values[name] = [float(frame.loc[frame['阶段'] == stage,
                                               f'{metric}_mean'].iloc[0])
                                for metric, _ in metrics]
            x = np.arange(len(metrics))
            width = .36
            ax.bar(x - width / 2, values['HC'], width, color=colors['HC'],
                   edgecolor='white', lw=.6, label='HC', zorder=3)
            ax.bar(x + width / 2, values['MDD'], width, color=colors['MDD'],
                   edgecolor='white', lw=.6, label='MDD', zorder=3)
            for offset, name in zip((-width / 2, width / 2), ('HC', 'MDD')):
                for xi, value in zip(x + offset, values[name]):
                    ax.text(xi, value, f'{value:.3f}', ha='center', va='bottom',
                            fontsize=6.4, color='#333333')
            ax.set_xticks(x)
            ax.set_xticklabels([label for _, label in metrics],
                               rotation=22 if len(metrics) > 2 else 0,
                               ha='right' if len(metrics) > 2 else 'center',
                               fontsize=7.6)
            ax.set_ylabel('数值')
            ax.set_ylim(0, max(max(values['HC']), max(values['MDD'])) * 1.20)
            ax.set_title(f'({"abcd"[row * 2 + col]}) {stage_label} {group_label}',
                         loc='left', fontsize=9.5, fontweight='bold', pad=7)
            _style_axis(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2,
               bbox_to_anchor=(0.5, 1.03), fontsize=8)
    _save(fig, out_dir / '图9_队列对比核心指标.pdf')

    # 图8 振幅分布：上排直方图，下排分位-分位图，避免分布重叠时只看到轮廓
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.4))
    for col, name in enumerate(('HC', 'MDD')):
        values = data[name]['amplitude']
        both = np.concatenate([values['true'], values['pred']])
        lo, hi = np.quantile(both, [0.001, 0.999])
        bins = np.linspace(float(lo), float(hi), 80)

        ax = axes[0, col]
        ax.hist(values['true'], bins=bins, density=True, color='#9E9E9E',
                alpha=.45, lw=0, label='真实')
        ax.hist(values['pred'], bins=bins, density=True, histtype='step',
                color=colors[name], lw=1.5, label='预测')
        ax.axvline(float(values['true'].mean()), color='#6E6E6E', ls='--', lw=.8)
        ax.axvline(float(values['pred'].mean()), color=colors[name], ls='--', lw=.8)
        ax.set_xlabel('信号幅值（原始单位）')
        ax.set_ylabel('概率密度')
        ax.set_title(f'({"ab"[col]}) {name} 振幅分布', loc='left',
                     fontsize=9.5, fontweight='bold', pad=7)
        ax.legend(loc='upper right', fontsize=7)
        _style_axis(ax)

        axq = axes[1, col]
        qs = np.linspace(0.005, 0.995, 200)
        qt = np.quantile(values['true'], qs)
        qp = np.quantile(values['pred'], qs)
        axq.plot(qt, qp, color=colors[name], lw=1.6)
        lim = [float(min(qt.min(), qp.min())), float(max(qt.max(), qp.max()))]
        axq.plot(lim, lim, 'k--', lw=.8)
        axq.set_xlim(lim)
        axq.set_ylim(lim)
        axq.set_xlabel('真实分位数')
        axq.set_ylabel('预测分位数')
        axq.text(0.04, 0.96, f'分位 MAE = {np.mean(np.abs(qp - qt)):.3f}',
                 transform=axq.transAxes, va='top', fontsize=7.2)
        axq.set_title(f'({"cd"[col]}) {name} 分位-分位图', loc='left',
                      fontsize=9.5, fontweight='bold', pad=7)
        _style_axis(axq, grid_axis='both')
    _save(fig, out_dir / '图8_振幅分布_HC_MDD.pdf')


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def analyse_queue(queue, intermediate_dir, out_tables, out_figures, atlas_path):
    arrays = load_npz(intermediate_dir / '中间产物/预测数组_测试集.npz')
    official = load_json(intermediate_dir / '指标_测试集.json')
    pred = np.asarray(arrays['pred'], dtype=np.float32)
    target = np.asarray(arrays['target'], dtype=np.float32)
    mask = np.asarray(arrays['mask'])
    anchor = np.asarray(arrays['anchor'])
    previous = np.asarray(arrays['previous'])
    history_mean = np.asarray(arrays['history_mean'])
    subjects = arrays['subjects'].astype(str)
    horizon = pred.shape[-1]
    n_subjects = len(np.unique(subjects))

    atlas = pd.read_excel(atlas_path)
    network_names = atlas['对应网络'].astype(str).to_numpy()
    if network_names.size != pred.shape[1]:
        raise ValueError('图谱 ROI 数与预测通道数不一致')

    print(f'[{queue}] 计算逐时距指标…', flush=True)
    horizons = horizon_metrics(pred, target, mask, anchor)
    official_h = {
        'mae': 'mae', 'rmse': 'rmse', 'spatial_pcc': 'spatial_pcc', 'r2': 'r2',
        'variance_ratio': 'variance_ratio', 'delta_pcc': 'delta_pcc',
        'delta_mae_step': 'delta_mae_step',
        'direction_accuracy_step': 'direction_accuracy_step',
        'delta_magnitude_ratio': 'delta_magnitude_ratio',
        'direction_accuracy_anchor': 'direction_accuracy_anchor',
    }
    for ours, theirs in official_h.items():
        ref = official['horizon_metrics'].get(theirs)
        if ref is None:
            continue
        ref_mean = np.array([ref[f'H{i + 1}']['task_mean'] for i in range(horizon)])
        our_task = np.nanmean(horizons[ours], axis=0)
        if not np.allclose(ref_mean, our_task, rtol=1e-4, atol=1e-5, equal_nan=True):
            print(f'[{queue}] 警告：{ours} 与官方逐时距值不一致', flush=True)

    print(f'[{queue}] 计算分阶段标准指标…', flush=True)
    stage_std_arrays = stage_standard_metrics(pred, target, mask, anchor)
    stage_std = subject_stage_table(stage_std_arrays, subjects, STAGE_ORDER,
                                    ('mae', 'rmse', 'temporal_pcc', 'std_ratio',
                                     'delta_mae', 'delta_pcc', 'direction_accuracy',
                                     'acf1_error', 'psd_shape_pcc', 'log_psd_mae',
                                     'fc_mse', 'fc_pcc', 'freq_l1', 'temporal_spearman'))
    for metric in ('mae', 'rmse', 'temporal_pcc', 'std_ratio', 'delta_mae', 'delta_pcc',
                   'direction_accuracy', 'acf1_error', 'psd_shape_pcc', 'log_psd_mae',
                   'fc_mse', 'fc_pcc', 'freq_l1'):
        ref = official['trajectory_metrics'].get(metric, {})
        for stage in STAGE_ORDER:
            if stage not in ref:
                continue
            ours = float(stage_std.loc[stage_std['阶段'] == stage, f'{metric}_mean'].iloc[0])
            theirs = float(ref[stage]['mean'])
            if np.isfinite(ours) and np.isfinite(theirs) and abs(ours - theirs) > 2e-3:
                print(f'[{queue}] 警告：{metric}/{stage} 重算 {ours:.6f} 与官方 {theirs:.6f} 不一致',
                      flush=True)

    print(f'[{queue}] 计算分阶段扩展指标…', flush=True)
    stage_ext_arrays = stage_extended_metrics(pred, target, mask, anchor, network_names,
                                             need_band=True)
    stage_ext = subject_stage_table(stage_ext_arrays, subjects, MULTI_STAGE_ORDER,
                                    tuple(stage_ext_arrays.keys()))

    print(f'[{queue}] 计算静态 FC、网络与动态 FC…', flush=True)
    fc_scalars, group_fc_p, group_fc_t = static_fc_summary(pred, target)
    net_scalars, net_p, net_t, net_names = network_summary(pred, target, network_names)
    dfc_scalars, dfc_var_p, dfc_var_t = dynamic_fc_summary(pred, target)
    sim_p, sim_t = individual_fc_similarity(pred, target, subjects)
    freqs, psd_p, psd_t = psd_group_curve(pred, target)
    band_power = band_group_power(pred, target)
    rng = np.random.default_rng(2024)
    flat_p = pred[..., :].reshape(-1)
    flat_t = target[..., :].reshape(-1)
    if flat_p.size > 400000:
        pick = rng.choice(flat_p.size, size=400000, replace=False)
        amp_p, amp_t = flat_p[pick], flat_t[pick]
    else:
        amp_p, amp_t = flat_p, flat_t

    # ---- 表格 ----
    out_tables.mkdir(parents=True, exist_ok=True)
    core_metrics = ('mae', 'rmse', 'nrmse', 'bias', 'r2', 'spatial_pcc',
                    'spatial_spearman', 'cosine', 'willmott', 'variance_ratio', 'nmae')
    horizon_core = subject_horizon_table(horizons, subjects, horizon, core_metrics)
    horizon_core.to_csv(out_tables / f'逐时距核心指标_{queue}.csv', index=False,
                        encoding='utf-8-sig')
    delta_metrics = ('delta_mae_step', 'delta_pcc', 'delta_std_ratio',
                     'direction_accuracy_step', 'delta_magnitude_ratio')
    horizon_delta = subject_horizon_table(horizons, subjects, horizon, delta_metrics)
    horizon_delta.to_csv(out_tables / f'逐时距差分指标_{queue}.csv', index=False,
                         encoding='utf-8-sig')
    stage_std.to_csv(out_tables / f'分阶段标准指标_{queue}.csv', index=False,
                     encoding='utf-8-sig')
    stage_ext.to_csv(out_tables / f'分阶段扩展指标_{queue}.csv', index=False,
                     encoding='utf-8-sig')

    # 静态 FC 表
    rows = []
    for metric in fc_scalars:
        vals = subject_means(fc_scalars[metric], subjects)
        rows.append({'指标': metric, **describe(vals)})
    static_table = pd.DataFrame(rows)
    static_table.to_csv(out_tables / f'静态功能连接_{queue}.csv', index=False,
                        encoding='utf-8-sig')
    # 网络表
    rows = []
    for metric in net_scalars:
        vals = subject_means(net_scalars[metric], subjects)
        rows.append({'指标': metric, **describe(vals)})
    network_table = pd.DataFrame(rows)
    network_table.to_csv(out_tables / f'网络级连接_{queue}.csv', index=False,
                         encoding='utf-8-sig')
    pd.DataFrame(net_p, index=net_names, columns=net_names).to_csv(
        out_tables / f'网络级真实FC矩阵_{queue}.csv', encoding='utf-8-sig')
    pd.DataFrame(net_t, index=net_names, columns=net_names).to_csv(
        out_tables / f'网络级预测FC矩阵_{queue}.csv', encoding='utf-8-sig')
    pd.DataFrame(np.abs(net_p - net_t), index=net_names, columns=net_names).to_csv(
        out_tables / f'网络级FC绝对误差矩阵_{queue}.csv', encoding='utf-8-sig')
    # 动态 FC 表
    rows = []
    for metric in dfc_scalars:
        vals = subject_means(dfc_scalars[metric], subjects)
        rows.append({'指标': metric, **describe(vals)})
    dfc_table = pd.DataFrame(rows)
    dfc_table.to_csv(out_tables / f'动态功能连接_{queue}.csv', index=False,
                     encoding='utf-8-sig')
    band_power.to_csv(out_tables / f'频带相对功率_{queue}.csv', index=False,
                      encoding='utf-8-sig')
    # 个体 FC 群体代表性
    iss_table = pd.DataFrame([
        {'指标': '个体FC与留一群体均值相似度',
         '预测均值': float(sim_p.mean()), '预测标准差': float(sim_p.std(ddof=0)),
         '真实均值': float(sim_t.mean()), '真实标准差': float(sim_t.std(ddof=0)),
         '差值(预测−真实)': float((sim_p - sim_t).mean()),
         '配对t检验p': float(stats.ttest_rel(sim_p, sim_t).pvalue)}])
    iss_table.to_csv(out_tables / f'个体FC群体代表性_{queue}.csv', index=False,
                     encoding='utf-8-sig')

    # ---- 基线与检验 ----
    trials = baseline_trajectories(anchor, previous, history_mean, horizon)
    baseline_mae = {}
    baseline_stage = {}
    for name, traj in trials.items():
        bm = np.abs(traj - np.asarray(target, dtype=np.float64)).mean(1)
        baseline_mae[name] = np.nanmean(bm, axis=0)
        baseline_stage[name] = {stage: subject_means(
            bm[:, STAGE_BOUNDS[stage][0]:STAGE_BOUNDS[stage][1]].mean(1), subjects)
            for stage in MULTI_STAGE_ORDER}
    test_rows = []
    for baseline in trials:
        for stage in MULTI_STAGE_ORDER:
            model_stage = subject_means(
                stage_std_arrays['mae'][:, STAGE_ORDER.index(stage)], subjects)
            base_stage = baseline_stage[baseline][stage]
            result = paired_tests(model_stage, base_stage)
            model_mean = float(model_stage.mean())
            base_mean = float(base_stage.mean())
            test_rows.append({'基线': baseline, '阶段': stage,
                              '模型MAE': model_mean, '基线MAE': base_mean,
                              '相对降低(%)': 100.0 * (base_mean - model_mean) / (base_mean + EPS),
                              '配对差值均值': result['mean_difference'],
                              'Wilcoxon_p': result['wilcoxon_p'],
                              '配对t_p': result['ttest_p'], '被试数': result['n']})
    tests = pd.DataFrame(test_rows)
    tests['BH_q'] = bh_fdr(tests['Wilcoxon_p'].to_numpy())
    tests.to_csv(out_tables / f'基线对比与配对检验_{queue}.csv', index=False,
                 encoding='utf-8-sig')

    # 置信区间
    ci_rows = []
    for metric in ('mae', 'temporal_pcc', 'fc_pcc', 'psd_shape_pcc', 'std_ratio'):
        for stage in STAGE_ORDER:
            vals = subject_means(
                stage_std_arrays[metric][:, STAGE_ORDER.index(stage)], subjects)
            info = describe(vals)
            low, high = ci95(vals)
            ci_rows.append({'指标': metric, '阶段': stage, '均值': info['mean'],
                            '标准差': info['std'], '95%CI下限': low,
                            '95%CI上限': high, '被试数': info['n']})
    ci_table = pd.DataFrame(ci_rows)
    ci_table.to_csv(out_tables / f'核心指标置信区间_{queue}.csv', index=False,
                    encoding='utf-8-sig')

    return {
        'official': official, 'n_subjects': n_subjects, 'n_anchors': int(pred.shape[0]),
        'horizon': horizon, 'horizon_core': horizon_core, 'horizon_delta': horizon_delta,
        'stage_std': stage_std, 'stage_ext': stage_ext,
        'stage_std_arrays': stage_std_arrays, 'stage_ext_arrays': stage_ext_arrays,
        'static_fc': static_table, 'network': network_table,
        'dfc': dfc_table, 'band_power': band_power, 'iss': iss_table,
        'baseline_mae': baseline_mae, 'baseline_stage': baseline_stage,
        'tests': tests, 'ci': ci_table,
        'group_fc': {'pred': group_fc_p, 'true': group_fc_t},
        'net_mat': {'pred': net_p, 'true': net_t, 'names': net_names},
        'psd': {'freq': freqs, 'pred': psd_p, 'true': psd_t},
        'dfc_var': {'pred': dfc_var_p, 'true': dfc_var_t},
        'amplitude': {'pred': amp_p, 'true': amp_t},
        'fc_scalars': fc_scalars, 'net_scalars': net_scalars, 'dfc_scalars': dfc_scalars,
        'sim_p': sim_p, 'sim_t': sim_t,
        'subjects': subjects,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path('results/正式均值评估'),
                        help='正式均值评估根目录，需包含 HC/ 与 MDD/ 的中间产物/预测数组_测试集.npz 和指标_测试集.json')
    parser.add_argument('--atlas', type=Path,
                        default=default_data_root() / 'AAL116.xlsx')
    parser.add_argument('--queues', default='HC,MDD')
    ns = parser.parse_args()
    root = ns.root
    tables = root / '表格'
    figures = root / '图片'
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (root / '中间产物').mkdir(parents=True, exist_ok=True)
    data = {}
    for queue in [q.strip() for q in ns.queues.split(',') if q.strip()]:
        queue_dir = root / queue
        data[queue] = analyse_queue(queue, queue_dir, tables, figures, ns.atlas)
    # HC 与 MDD 核心指标独立样本检验
    compare_rows = []
    for metric in ('mae', 'rmse', 'temporal_pcc', 'fc_pcc', 'psd_shape_pcc', 'std_ratio'):
        for stage in MULTI_STAGE_ORDER:
            hc = subject_means(data['HC']['stage_std_arrays'][metric][
                :, STAGE_ORDER.index(stage)], data['HC']['subjects'])
            mdd = subject_means(data['MDD']['stage_std_arrays'][metric][
                :, STAGE_ORDER.index(stage)], data['MDD']['subjects'])
            diff, p = welch_test(mdd, hc)
            compare_rows.append({'指标': metric, '阶段': stage,
                                 'HC均值': float(hc.mean()), 'MDD均值': float(mdd.mean()),
                                 '差值(MDD−HC)': diff, 'Welch_p': p,
                                 'HC被试数': int(hc.size), 'MDD被试数': int(mdd.size)})
    compare = pd.DataFrame(compare_rows)
    compare['BH_q'] = bh_fdr(compare['Welch_p'].to_numpy())
    compare.to_csv(tables / 'HC_MDD队列对比.csv', index=False, encoding='utf-8-sig')
    data['compare'] = compare

    figure_data = {
        queue: {
            'horizon_core': data[queue]['horizon_core'],
            'baseline_mae': data[queue]['baseline_mae'],
            'stage_std': data[queue]['stage_std'],
            'group_fc': data[queue]['group_fc'],
            'net_mat': data[queue]['net_mat'],
            'psd': data[queue]['psd'],
            'band_power': data[queue]['band_power'],
            'dfc_var': data[queue]['dfc_var'],
            'amplitude': data[queue]['amplitude'],
        } for queue in ('HC', 'MDD')
    }
    make_figures(figure_data, figures)

    # 保存报告所需数据（去除大数组）
    serializable = {}
    for queue in ('HC', 'MDD'):
        item = data[queue]
        serializable[queue] = {
            'protocol': item['official']['protocol'],
            'n_subjects': item['n_subjects'], 'n_anchors': item['n_anchors'],
            'stage_std': item['stage_std'].to_dict('records'),
            'stage_ext': item['stage_ext'].to_dict('records'),
            'horizon_core': item['horizon_core'].to_dict('records'),
            'horizon_delta': item['horizon_delta'].to_dict('records'),
            'static_fc': item['static_fc'].to_dict('records'),
            'network': item['network'].to_dict('records'),
            'dfc': item['dfc'].to_dict('records'),
            'band_power': item['band_power'].to_dict('records'),
            'iss': item['iss'].to_dict('records'),
            'baseline_mae': {k: v.tolist() for k, v in item['baseline_mae'].items()},
            'tests': item['tests'].to_dict('records'),
            'ci': item['ci'].to_dict('records'),
            'net_mat_pred': item['net_mat']['pred'].tolist(),
            'net_mat_true': item['net_mat']['true'].tolist(),
            'net_names': item['net_mat']['names'],
        }
    serializable['compare'] = compare.to_dict('records')
    (root / '中间产物' / '报告数据.json').write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'完成：{root}', flush=True)


if __name__ == '__main__':
    main()
