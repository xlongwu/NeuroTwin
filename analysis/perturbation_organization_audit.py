# coding=utf-8
"""Q4 多尺度虚拟扰动传播组织、等能量对照、机制消融与非重叠跨窗复现审计模块。

严格遵循《脑动力学四大科学问题可解释性分析方案》第六节 Q4：
  1. 固定参照与严格非重叠分层抽样：从严格满足首尾 96-TR 窗不重叠（t_7 - t_0 >= 96）的独立测试被试中，
     按站点分层抽取 HC 32 人、MDD 32 人 × 8 锚点（按时间排序）；全程固定原始 RevIN 统计量、hc3 条件与采样噪声，
     显式断言零剂量精确重现，统计各条件超过 HC-train [p1, p99] 与 |z|>3 的输入比例，区分全剂量与域内剂量结论；
  2. 三类输入干预与精确对照：
     - 单脑区（116 ROI）：±0.02 SD 历史平移，排除源区自身，构建 H1-8/H9-16/H17-32 有向均值、ΔVar/ΔSVR、
       ΔC_lag1 源区×接收区矩阵，以距离分层、网络大小匹配的 1,000 次随机分区零模型及 Moran 空间零模型检验网内外组织；
     - 七功能网络：平移 ±0.5/±1.0 SD 与均值中心化缩放 0.5/0.75/1.25/1.5 倍，逐一配对等 ROI 数量且精确等 L2 能量
       随机脑区集合对照，分别检验正向与负向剂量单调性；
     - 频带与相位：Slow-5 [0.010, 0.027) Hz 与 Slow-4 [0.027, 0.073) Hz 缩放（0.5/0.75/1.25/1.5），逐一配对精确等
       L2 能量非目标频段对照，辅以保功率全频段相位打乱与四象限等功率相位对照，同步报告同/异频输出功率及短程/跨时距响应；
  3. 扰动下机制消融：在预设 10 组核心扰动上重复 Q1 的置零有符号图偏置与时间核消融（关闭局域旋转、零时间耦合），
     量化模块关闭前后扰动传播与三通道响应变化；
  4. 非重叠跨窗个体复现与跨窗 Top-1 靶点验证：扣除留一法群体均值响应向量后，在严格非重叠的窗 1（锚点 0）与窗 2
     （锚点 7）之间检验同人 vs 匹配异人相似度、各通道 8 锚点 ICC(2,1) 与 2,000 次 Bootstrap 95% CI、条件排名一致度，
     并用窗 1 选出的个体最强条件在窗 2 对比随机条件与群体最优条件；
  5. 与 Q3 健康常模衔接（仅入补充表 4E）：仅使用无需真实未来且通过 HC 留出校准的 9 维特征（不含 ΔPLS），
     报告相对 HC-train 健康参考的距离变化 ΔD，不作临床疗效或生物因果外推。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
import torch
from tqdm import tqdm

from analysis.aal_atlas import load_analysis_atlas
from analysis.interpretability import fixed_revin
from analysis.local_osc_multiscale_audit import _stratified_subject_subset
from analysis.local_osc_perturbation_audit import (
    PHASE_QUADRANTS,
    _apply_phase_quad,
    _apply_phase_shuffle,
    _extract_manifold_features,
    _manifold_distance,
    _moran_test_map,
    _network_f_stat,
)
from analysis.metadata_registry import align_subject_metadata, load_subject_metadata
from analysis.multiscale_interaction_audit import _boot_ci_mean, _paired_stats
from analysis.pathology_dynamics import anchor_cube, icc_absolute
from analysis.perturbation_report import aal_coordinates
from analysis.prob_eval import _bh_fdr, _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from analysis.shared_damping_train_ref import _build_split_loader
from analysis.shared_damping_val_scan import _cov_from_aux
from analysis.temporal_coupling_utils import VIEW_DEMO, VIEW_FULL, mapped_cond, sha256_file
from main import forecast_batch
from model import default_data_root
from models.temporal_calibration import lag_kernel, load_shared_damping_reference

RSN_ORDER: tuple[str, ...] = ('DMN', 'SN', 'FN', 'LN', 'DAN', 'SMN', 'VN')
SHIFT_DOSES: tuple[float, ...] = (-1.0, -0.5, 0.5, 1.0)
SCALE_FACTORS: tuple[float, ...] = (0.5, 0.75, 1.25, 1.5)
HORIZON_SEGS: tuple[tuple[str, int, int], ...] = (('H1-8', 0, 8), ('H9-16', 8, 16), ('H17-32', 16, 32))


def _boot_ci_icc(cube: np.ndarray, *, n_boot: int = 2000, seed: int = 20261226) -> tuple[float, float, float]:
    """对 [N, K] 锚点矩阵计算 ICC(2,1) 点估计及 2,000 次按被试 Bootstrap 95% CI。"""
    arr = np.asarray(cube, dtype=np.float64)
    pt = float(icc_absolute(arr).item())
    n = arr.shape[0]
    if n < 5 or not np.isfinite(pt):
        return pt, float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        vals[b] = float(icc_absolute(arr[idx[b]]).item())
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi)


def _collect_stratified_nonoverlap_anchors(
    loader,
    meta_df: pd.DataFrame,
    *,
    n_subjects: int = 32,
    seed: int = 20261226,
) -> dict:
    """从严格满足首尾 96-TR 窗不重叠 (t_7 - t_0 >= 96) 的被试中按站点分层抽取 n_subjects × 8 锚点。"""
    subj_records: dict[str, list[tuple[int, torch.Tensor]]] = defaultdict(list)
    for batch in loader:
        x_t, _, mask_t, _, _ = forecast_batch(batch, torch.device('cpu'))
        cutoffs = batch['cutoff']
        if torch.is_tensor(cutoffs):
            cutoffs = cutoffs.cpu().tolist()
        for i, sid in enumerate(batch['subj_id']):
            if bool((mask_t[i] > 0).all().item()):
                subj_records[str(sid)].append((int(cutoffs[i]), x_t[i]))

    eligible = []
    spans = {}
    for sid, recs in sorted(subj_records.items()):
        if len(recs) != 8:
            continue
        recs_sorted = sorted(recs, key=lambda r: r[0])
        span = recs_sorted[-1][0] - recs_sorted[0][0]
        if span >= 96:
            eligible.append(sid)
            spans[sid] = span
            subj_records[sid] = recs_sorted

    elig_arr = np.asarray(eligible, dtype=str)
    if len(elig_arr) < n_subjects:
        raise RuntimeError(f'严格非重叠被试数不足：eligible={len(elig_arr)} < {n_subjects}')
    sel_idx = _stratified_subject_subset(elig_arr, meta_df, target_n=n_subjects, seed=seed)
    sel_subjs = np.sort(elig_arr[sel_idx])

    xs, sids, cut_mat = [], [], []
    for sid in sel_subjs:
        recs = subj_records[str(sid)]
        cut_mat.append([r[0] for r in recs])
        for _, xt in recs:
            xs.append(xt)
            sids.append(str(sid))

    cut_arr = np.asarray(cut_mat, dtype=np.int64)
    min_span = int((cut_arr[:, -1] - cut_arr[:, 0]).min())
    assert min_span >= 96, f'非重叠抽样断言失败：min_span={min_span}'
    return {
        'subjects': sel_subjs,
        'x_all': torch.stack(xs, dim=0),   # [N*8, 116, 1, 64]
        'sids_all': sids,
        'cutoffs': cut_arr,                 # [N, 8]
        'eligible_total': int(len(elig_arr)),
        'min_span': min_span,
        'median_span': float(np.median(cut_arr[:, -1] - cut_arr[:, 0])),
    }


def _relative_lag_cov_change(
    L0: torch.Tensor, s0: torch.Tensor, rz0: torch.Tensor, wz0: torch.Tensor, ru0: torch.Tensor, wu0: torch.Tensor,
    L1: torch.Tensor, s1: torch.Tensor, rz1: torch.Tensor, wz1: torch.Tensor, ru1: torch.Tensor, wu1: torch.Tensor,
    *, lag: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回滞后-d 跨时距协方差矩阵相对 Frobenius 改变量 [B] 与逐 ROI 对角改变量 [B, F]。"""
    def _cd(L, s, rz, wz, ru, wu):
        kz = lag_kernel(rz, wz, lag)
        ku = lag_kernel(ru, wu, lag)
        shared = torch.matmul(L[:, :-lag].float() * kz[:, None, None, :], L[:, lag:].float().transpose(-1, -2)).mean(dim=1)
        loc = (s[:, :-lag].float() * s[:, lag:].float() * ku[:, None, :]).mean(dim=1)
        return shared + torch.diag_embed(loc)

    c0 = _cd(L0, s0, rz0, wz0, ru0, wu0)
    c1 = _cd(L1, s1, rz1, wz1, ru1, wu1)
    diff = c1 - c0
    rel_fro = diff.flatten(1).norm(dim=1) / c0.flatten(1).norm(dim=1).clamp_min(1e-8)
    diag_abs = torch.diagonal(diff, dim1=-2, dim2=-1).abs()  # [B, F]
    return rel_fro, diag_abs


def _distance_stratified_org_test(
    mat_sr: np.ndarray,
    nets: np.ndarray,
    coords: np.ndarray,
    *,
    n_perm: int = 1000,
    n_bins: int = 10,
    seed: int = 20261226,
) -> dict:
    """对 116×116 源区×接收区传播矩阵检验网内 vs 网间组织（排除对角线 + 距离分层 + 大小匹配随机分区零模型）。"""
    m = np.asarray(mat_sr, dtype=np.float64)
    n = m.shape[0]
    dist = cdist(coords, coords)
    off = ~np.eye(n, dtype=bool)
    rsn_set = set(RSN_ORDER)
    in_rsn = np.array([lbl in rsn_set for lbl in nets], dtype=bool)

    # Pre-bin all off-diagonal pairs into n_bins equal-frequency Euclidean distance strata
    d_off = dist[off]
    edges = np.quantile(d_off, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    bin_mat = np.digitize(dist, edges[1:-1])  # 0 .. n_bins-1

    def _calc_stats(lbls: np.ndarray) -> tuple[float, float, float, float, float]:
        rsn_m = np.array([x in rsn_set for x in lbls], dtype=bool)
        both_rsn = off & rsn_m[:, None] & rsn_m[None, :]
        same = both_rsn & (lbls[:, None] == lbls[None, :])
        diff_m = both_rsn & (lbls[:, None] != lbls[None, :])
        w_mean = float(m[same].mean())
        b_mean = float(m[diff_m].mean())
        raw_diff = w_mean - b_mean
        raw_ratio = w_mean / max(b_mean, 1e-12)
        # Distance-stratified weighted difference across distance bins
        num_d, den_d = 0.0, 0.0
        for b_i in range(n_bins):
            bm = bin_mat == b_i
            sm = same & bm
            dm = diff_m & bm
            ns = int(sm.sum())
            nd = int(dm.sum())
            if ns > 0 and nd > 0:
                num_d += ns * (float(m[sm].mean()) - float(m[dm].mean()))
                den_d += ns
        strat_diff = num_d / max(den_d, 1.0)
        return w_mean, b_mean, raw_diff, raw_ratio, strat_diff

    w_obs, b_obs, rdiff_obs, ratio_obs, sdiff_obs = _calc_stats(nets)
    rng = np.random.default_rng(seed)
    null_raw = np.empty(n_perm, dtype=np.float64)
    null_strat = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        perm_lbls = rng.permutation(nets)  # preserves exact size of every network & non-RSN set
        _, _, nr, _, ns_d = _calc_stats(perm_lbls)
        null_raw[k] = nr
        null_strat[k] = ns_d

    p_raw = float((np.sum(null_raw >= rdiff_obs - 1e-12) + 1) / (n_perm + 1))
    p_strat = float((np.sum(null_strat >= sdiff_obs - 1e-12) + 1) / (n_perm + 1))
    z_strat = float((sdiff_obs - null_strat.mean()) / max(null_strat.std(ddof=1), 1e-12))
    return {
        'within_mean': w_obs, 'between_mean': b_obs,
        'raw_diff': rdiff_obs, 'within_between_ratio': ratio_obs,
        'p_size_matched_perm': p_raw,
        'dist_strat_diff': sdiff_obs, 'dist_strat_z': z_strat, 'p_dist_strat_perm': p_strat,
    }


def _apply_roi_shift_delta(x: torch.Tensor, std: torch.Tensor, idxs: list[int], delta: float) -> torch.Tensor:
    dx = torch.zeros_like(x)
    dx[:, idxs, 0, :] = float(delta) * std[:, idxs, :]
    return dx


def _apply_roi_scale_delta(x: torch.Tensor, idxs: list[int], factor: float) -> torch.Tensor:
    dx = torch.zeros_like(x)
    seg = x[:, idxs, 0, :]
    mu = seg.mean(dim=-1, keepdim=True)
    dx[:, idxs, 0, :] = (float(factor) - 1.0) * (seg - mu)
    return dx


def _energy_matched_random_roi_delta(
    x: torch.Tensor,
    std: torch.Tensor,
    rand_idxs: list[int],
    kind: str,
    dose_or_factor: float,
    target_dx: torch.Tensor,
) -> torch.Tensor:
    """生成与目标网络扰动等 ROI 数量且每锚点精确等 L2 输入变化能量的随机 ROI 扰动增量。"""
    if kind == 'shift':
        raw = _apply_roi_shift_delta(x, std, rand_idxs, dose_or_factor)
    else:
        raw = _apply_roi_scale_delta(x, rand_idxs, dose_or_factor)
    tgt_e = target_dx.float().flatten(1).norm(dim=1).clamp_min(1e-12)
    raw_e = raw.float().flatten(1).norm(dim=1).clamp_min(1e-12)
    scale = (tgt_e / raw_e).view(-1, 1, 1, 1)
    return (raw.float() * scale).to(x.dtype)


def _band_scale_and_energy_matched_control(
    x: torch.Tensor,
    f_lo: float,
    f_hi: float,
    factor: float,
    *,
    tr: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对历史 [f_lo, f_hi) 频带施加 (factor - 1) 增量，并构造精确等 L2 能量非目标非直流频段对照增量。"""
    xg = x[:, :, 0, :].float()
    k = xg.shape[-1]
    xc = xg - xg.mean(dim=-1, keepdim=True)
    freqs = torch.fft.rfftfreq(k, d=tr, device=xg.device)
    band = (freqs >= f_lo) & (freqs < f_hi)
    other = (freqs > 0.0) & (~band)

    spec = torch.fft.rfft(xc, dim=-1)
    d_spec_tgt = spec * band.to(spec.dtype) * (float(factor) - 1.0)
    dx_tgt = torch.fft.irfft(d_spec_tgt, n=k, dim=-1).unsqueeze(2)  # [B, F, 1, K]

    # Non-target nonzero frequencies direction with identical sign as (factor - 1), rescaled to exact per-anchor L2 norm
    sgn = 1.0 if factor >= 1.0 else -1.0
    d_spec_oth = spec * other.to(spec.dtype) * sgn
    dx_oth = torch.fft.irfft(d_spec_oth, n=k, dim=-1).unsqueeze(2)
    tgt_n = dx_tgt.flatten(1).norm(dim=1).clamp_min(1e-12)
    oth_n = dx_oth.flatten(1).norm(dim=1).clamp_min(1e-12)
    dx_ctrl = dx_oth * (tgt_n / oth_n).view(-1, 1, 1, 1)
    return dx_tgt.to(x.dtype), dx_ctrl.to(x.dtype)


@torch.no_grad()
def fit_hc_train_reference_and_quantiles(
    hc_model,
    cal_obj,
    hc_tr_loader,
    hc_tr_owner,
    hc_args,
    hc_bundle: dict,
    nets: np.ndarray,
    device: torch.device,
) -> tuple[dict, float, float]:
    """严格仅在 HC-train 上拟合：(1) 9 维无未来依赖健康参考流形（补表 4E）; (2) 训练输入 [p1, p99] 范围阈值。"""
    f9_list = []
    q_samples = []
    rng = np.random.default_rng(20261226)
    for batch in tqdm(hc_tr_loader, desc='Q4-FitRef[HC-train]', leave=False):
        x, _, _, _, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, hc_tr_owner, hc_args, hc_bundle, VIEW_DEMO, device)
        _, aux_raw = hc_model(x, condition=cond, num_samples=0, return_temporal_logits=True)
        aux_cal = cal_obj(aux_raw)
        f9, _ = _extract_manifold_features(aux_cal, nets, x.shape[0])
        f9_list.append(f9)
        flat = x[:, :, 0, :].float().reshape(-1).cpu().numpy()
        take = rng.choice(flat, size=min(8192, flat.size), replace=False)
        q_samples.append(take)

    x9 = np.concatenate(f9_list, axis=0)
    mu = x9.mean(axis=0)
    sd = np.maximum(x9.std(axis=0), 1e-8)
    z = (x9 - mu) / sd
    pca = PCA(n_components=6).fit(z)
    proj = pca.transform(z)
    pc_sd = np.maximum(proj.std(axis=0), 1e-8)
    manifold9 = {
        'mean': mu, 'std': sd,
        'components': pca.components_, 'pc_std': pc_sd,
        'explained_var': float(pca.explained_variance_ratio_.sum()),
    }
    all_q = np.concatenate(q_samples, axis=0)
    p1, p99 = float(np.percentile(all_q, 1.0)), float(np.percentile(all_q, 99.0))
    return manifold9, p1, p99


@torch.no_grad()
def run_part1_npi_116roi(
    model,
    cal_obj,
    x_all: torch.Tensor,
    sids_all: list[str],
    owner,
    margs,
    bundle: dict,
    view: str,
    p1: float,
    p99: float,
    device: torch.device,
    *,
    delta_sd: float = 0.02,
    desc: str = '',
) -> dict:
    """Part 1: 116-ROI 单脑区 ±0.02 SD 线性微扰，输出源区×接收区三时距三通道矩阵与零剂量校验。"""
    n_tot = x_all.shape[0]
    bs = 128

    # Source × Receiver matrices (row = source j, col = receiver i)
    mat_mu_norm = {seg: np.zeros((116, 116), dtype=np.float64) for seg, _, _ in HORIZON_SEGS}
    mat_mu_sign = {seg: np.zeros((116, 116), dtype=np.float64) for seg, _, _ in HORIZON_SEGS}
    mat_dvar = np.zeros((116, 116), dtype=np.float64)
    mat_dsvr = np.zeros((116, 116), dtype=np.float64)
    mat_dc1 = np.zeros((116, 116), dtype=np.float64)

    sender_mu = np.zeros((n_tot, 116), dtype=np.float32)
    receiver_mu = np.zeros((n_tot, 116), dtype=np.float32)
    sender_dsvr = np.zeros((n_tot, 116), dtype=np.float32)
    receiver_dsvr = np.zeros((n_tot, 116), dtype=np.float32)
    sender_dc1 = np.zeros((n_tot, 116), dtype=np.float32)

    mirror_corrs = []
    ood_p_rates, ood_z_rates = [], []
    zero_dose_mu_err, zero_dose_cov_err = 0.0, 0.0

    for start in tqdm(range(0, n_tot, bs), desc=desc, leave=False):
        end = min(n_tot, start + bs)
        xb = x_all[start:end].to(device)
        b = end - start
        cond_b = mapped_cond({'subj_id': sids_all[start:end]}, owner, margs, bundle, view, device)
        mu0, aux0_raw = model(xb, condition=cond_b, num_samples=0, return_temporal_logits=True)
        mu0 = mu0.float()
        aux0_cal = cal_obj(aux0_raw)
        cov0 = _cov_from_aux(aux0_cal, b)
        ns = aux0_raw['norm_stats']
        mean_x = xb[:, :, 0, :].float().mean(dim=-1, keepdim=True)
        std_x = xb[:, :, 0, :].float().std(dim=-1, keepdim=True).clamp_min(1e-5)

        lr0 = cov0['L'].float().square().sum(dim=-1)       # [B, H, 116]
        dg0 = cov0['sigma'].float().square()               # [B, H, 116]
        var0 = (lr0 + dg0).mean(dim=1)                     # [B, 116]
        svr0 = (lr0 / (lr0 + dg0).clamp_min(1e-12)).mean(dim=1)  # [B, 116]

        # Explicit zero-dose reproduction check on first batch
        if start == 0:
            with fixed_revin(model, ns):
                mu_z, aux_z_raw = model(xb.clone(), condition=cond_b, num_samples=0, return_temporal_logits=True)
                cov_z = _cov_from_aux(cal_obj(aux_z_raw), b)
                zero_dose_mu_err = float((mu_z.float() - mu0).abs().max().item())
                zero_dose_cov_err = float((cov_z['L'].float() - cov0['L'].float()).abs().max().item())

        sr_h1 = torch.zeros((b, 116, 116), device=device, dtype=torch.float32)  # [B, source, receiver]
        sr_svr = torch.zeros((b, 116, 116), device=device, dtype=torch.float32)

        with fixed_revin(model, ns):
            for j in range(116):
                step_j = delta_sd * std_x[:, j, :]  # [B, 1]
                xp = xb.clone()
                xp[:, j, 0, :] = xp[:, j, 0, :] + step_j
                if start == 0 and j < 10:
                    vals = xp[:, j, 0, :].float()
                    ood_p_rates.append(float(((vals < p1) | (vals > p99)).float().mean().item()))
                    ood_z_rates.append(float((((vals - mean_x[:, j, :]) / std_x[:, j, :]).abs() > 3.0).float().mean().item()))

                mup, auxp_raw = model(xp, condition=cond_b, num_samples=0, return_temporal_logits=True)
                mup = mup.float()
                xm = xb.clone()
                xm[:, j, 0, :] = xm[:, j, 0, :] - step_j
                mum, _ = model(xm, condition=cond_b, num_samples=0)
                mum = mum.float()

                # Mirror linearity on H1-8
                dp1 = mup[:, :, :8] - mu0[:, :, :8]
                dm1 = mum[:, :, :8] - mu0[:, :, :8]
                af, bf = dp1.reshape(b, -1), (-dm1).reshape(b, -1)
                ac, bc = af - af.mean(1, keepdim=True), bf - bf.mean(1, keepdim=True)
                mc = (ac * bc).sum(dim=1) / (ac.norm(dim=1) * bc.norm(dim=1)).clamp_min(1e-8)
                mirror_corrs.append(mc.cpu().numpy())

                for seg, s0, e0 in HORIZON_SEGS:
                    dp = mup[:, :, s0:e0] - mu0[:, :, s0:e0]
                    dm = mum[:, :, s0:e0] - mu0[:, :, s0:e0]
                    norm_r = 0.5 * (dp.abs().mean(dim=-1) + dm.abs().mean(dim=-1))   # [B, 116_recv]
                    sign_r = 0.5 * (dp.mean(dim=-1) - dm.mean(dim=-1))               # [B, 116_recv]
                    mat_mu_norm[seg][j] += norm_r.sum(dim=0).double().cpu().numpy()
                    mat_mu_sign[seg][j] += sign_r.sum(dim=0).double().cpu().numpy()
                    if seg == 'H1-8':
                        sr_h1[:, j, :] = norm_r

                # Covariance & Cross-horizon lag-1 on +delta
                covp = _cov_from_aux(cal_obj(auxp_raw), b)
                lrp = covp['L'].float().square().sum(dim=-1)
                dgp = covp['sigma'].float().square()
                varp = (lrp + dgp).mean(dim=1)
                svrp = (lrp / (lrp + dgp).clamp_min(1e-12)).mean(dim=1)
                dvar_j = (varp - var0).abs()
                dsvr_j = (svrp - svr0).abs()
                mat_dvar[j] += dvar_j.sum(dim=0).double().cpu().numpy()
                mat_dsvr[j] += dsvr_j.sum(dim=0).double().cpu().numpy()
                sr_svr[:, j, :] = dsvr_j

                dc_rel, dc_diag = _relative_lag_cov_change(
                    cov0['L'], cov0['sigma'], cov0['rho_z'], cov0['omega_z'], cov0['rho_u'], cov0['omega_u'],
                    covp['L'], covp['sigma'], covp['rho_z'], covp['omega_z'], covp['rho_u'], covp['omega_u'],
                    lag=1,
                )
                sender_dc1[start:end, j] = dc_rel.cpu().numpy()
                mat_dc1[j] += dc_diag.sum(dim=0).double().cpu().numpy()

        # Row summary = source influence (excluding diagonal), Col summary = receiver sensitivity
        eye_m = torch.eye(116, device=device, dtype=torch.bool).unsqueeze(0)
        sr_h1_off = sr_h1.masked_fill(eye_m, 0.0)
        sr_svr_off = sr_svr.masked_fill(eye_m, 0.0)
        sender_mu[start:end] = (sr_h1_off.sum(dim=2) / 115.0).cpu().numpy()
        receiver_mu[start:end] = (sr_h1_off.sum(dim=1) / 115.0).cpu().numpy()
        sender_dsvr[start:end] = (sr_svr_off.sum(dim=2) / 115.0).cpu().numpy()
        receiver_dsvr[start:end] = (sr_svr_off.sum(dim=1) / 115.0).cpu().numpy()

    for seg in mat_mu_norm:
        mat_mu_norm[seg] /= float(n_tot)
        mat_mu_sign[seg] /= float(n_tot)
    mat_dvar /= float(n_tot)
    mat_dsvr /= float(n_tot)
    mat_dc1 /= float(n_tot)

    s_arr = np.asarray(sids_all, dtype=str)
    uniq, c_send_mu = anchor_cube(s_arr, sender_mu)
    _, c_recv_mu = anchor_cube(s_arr, receiver_mu)
    _, c_send_svr = anchor_cube(s_arr, sender_dsvr)
    _, c_recv_svr = anchor_cube(s_arr, receiver_dsvr)
    _, c_send_dc1 = anchor_cube(s_arr, sender_dc1)

    return {
        'subjects': uniq,
        'mat_mu_norm': mat_mu_norm,
        'mat_mu_sign': mat_mu_sign,
        'mat_dvar': mat_dvar,
        'mat_dsvr': mat_dsvr,
        'mat_dc1': mat_dc1,
        'sender_mu_cube': c_send_mu,        # [N, 8, 116]
        'receiver_mu_cube': c_recv_mu,      # [N, 8, 116]
        'sender_svr_cube': c_send_svr,
        'receiver_svr_cube': c_recv_svr,
        'sender_dc1_cube': c_send_dc1,
        'mirror_corr': float(np.mean(np.concatenate(mirror_corrs))),
        'ood_p_rate': float(np.mean(ood_p_rates)),
        'ood_z3_rate': float(np.mean(ood_z_rates)),
        'zero_dose_mu_err': zero_dose_mu_err,
        'zero_dose_cov_err': zero_dose_cov_err,
    }


@torch.no_grad()
def run_part2_and_part3_suite(
    hc_model,
    cal_obj,
    x_all: torch.Tensor,
    sids_all: list[str],
    owner,
    hc_args,
    hc_bundle: dict,
    atlas: pd.DataFrame,
    manifold9: dict,
    p1: float,
    p99: float,
    cohort: str,
    device: torch.device,
) -> dict:
    """Part 2 (七网络与频带相位 + 精确等能量对照 + 域外率 + 补表 4E) & Part 3 (扰动下机制消融)。"""
    nets = atlas['对应网络'].astype(str).to_numpy()
    names = atlas['micro命名'].astype(str).to_numpy()
    tr_sec = float(getattr(hc_args, 'tr_seconds', 2.0))
    n_tot = x_all.shape[0]
    bs = 128

    # Deterministic 3 random ROI subsets per network (exact same ROI count!)
    rng_sub = np.random.default_rng(20261226)
    net_idxs_map = {n: np.flatnonzero(nets == n).tolist() for n in RSN_ORDER}
    net_rand_sets: dict[str, list[list[int]]] = {}
    for n in RSN_ORDER:
        sz = len(net_idxs_map[n])
        net_rand_sets[n] = [sorted(rng_sub.choice(116, size=sz, replace=False).tolist()) for _ in range(3)]

    hub_rois = []
    for n in RSN_ORDER:
        ix = net_idxs_map[n][0]
        hub_rois.append((n, int(ix), str(names[ix])))

    # Build target condition specs: (cond_id, group_cat, kind, target_name, dose_val, has_ctrl)
    specs = []
    for n in RSN_ORDER:
        for d in SHIFT_DOSES:
            specs.append((f'NET::{n}::shift::{d:+.2f}', '七网络_平移', 'shift', n, d, True))
        for f in SCALE_FACTORS:
            specs.append((f'NET::{n}::scale::{f:.2f}', '七网络_缩放', 'scale', n, f, True))
    for bname, flo, fhi in (('Slow-5', 0.010, 0.027), ('Slow-4', 0.027, 0.073)):
        for f in SCALE_FACTORS:
            specs.append((f'BAND::{bname}::scale::{f:.2f}', '频带_缩放', f'{bname}_scale', bname, f, True))
    specs.append(('PHASE::全频段::phase_shuffle::0.00', '相位_打乱', 'phase_shuffle', '全脑相位打乱', 0.0, False))
    for n, ridx, rname in hub_rois:
        for qlbl, qrad in PHASE_QUADRANTS:
            specs.append((f'QUAD::{n}_{rname}::{qlbl}', '四象限_相位', qlbl, f'{n}:{rname}', 0.5, False))

    n_cond = len(specs)
    # Per-anchor arrays [N_tot, n_cond] for target AND matched control
    chan_names = ('dmu_h1', 'dmu_h2', 'dmu_h3', 'dmu_signed_h1', 'dvar_rel', 'dsvr_abs', 'dsvr_signed',
                  'dc1', 'dc2', 'ds5_out', 'ds4_out', 'dd9', 'ood_p', 'ood_z3', 'l2_energy')
    tgt_buf = {k: np.full((n_tot, n_cond), np.nan, dtype=np.float32) for k in chan_names}
    ctl_buf = {k: np.full((n_tot, n_cond), np.nan, dtype=np.float32) for k in chan_names}

    # Pre-specified 10 core perturbations for Part 3 mechanism ablation
    core10_ids = (
        [f'NET::{n}::shift::+0.50' for n in RSN_ORDER]
        + ['BAND::Slow-5::scale::1.50', 'BAND::Slow-4::scale::1.50', 'PHASE::全频段::phase_shuffle::0.00']
    )
    core10_map = {cid: i for i, cid in enumerate(core10_ids)}
    mech_arms = ('Full_完整校准', 'ZeroSignBias_去图偏置', 'Arm4_关闭局域旋转', 'Arm6_零时间耦合')
    mech_metrics = ('dmu_h1', 'dmu_h3', 'dsvr_abs', 'dc1', 'dc2', 'within_off_ratio')
    mech_buf = {
        (arm, m): np.full((n_tot, len(core10_ids)), np.nan, dtype=np.float32)
        for arm in mech_arms for m in mech_metrics
    }

    freqs_32 = torch.fft.rfftfreq(32, d=tr_sec, device=device)
    s5_sel = (freqs_32 >= 0.010) & (freqs_32 < 0.027)
    s4_sel = (freqs_32 >= 0.027) & (freqs_32 < 0.073)
    orig_enc_sign = [blk.attn_roi.beta_sign.detach().clone() for blk in hc_model.blocks]
    orig_loop_sign = hc_model.cpm_head.loop_core.beta_sign_steps.detach().clone()
    band_bounds = {'Slow-5': (0.010, 0.027), 'Slow-4': (0.027, 0.073)}
    quad_map = dict(PHASE_QUADRANTS)
    hub_idx_map = {f'{n}:{rname}': ridx for n, ridx, rname in hub_rois}

    def _eval_pert(xp: torch.Tensor, xb_orig: torch.Tensor, mean_x: torch.Tensor, std_x: torch.Tensor,
                   cond_b: dict, mu0: torch.Tensor, cov0: dict, tr0: torch.Tensor, svr0: torch.Tensor,
                   s5_0: torch.Tensor, s4_0: torch.Tensor, d9_0: np.ndarray, b_sz: int,
                   touched_rois: list[int] | None = None) -> tuple[dict, torch.Tensor, dict]:
        mup, auxp_raw = hc_model(xp, condition=cond_b, num_samples=0, return_temporal_logits=True)
        mup = mup.float()
        auxp_cal = cal_obj(auxp_raw)
        covp = _cov_from_aux(auxp_cal, b_sz)

        lrp = covp['L'].float().square().sum(dim=-1)
        dgp = covp['sigma'].float().square()
        trp = (lrp + dgp).mean(dim=(1, 2))
        svrp = (lrp / (lrp + dgp).clamp_min(1e-12)).mean(dim=(1, 2))
        dc1, _ = _relative_lag_cov_change(
            cov0['L'], cov0['sigma'], cov0['rho_z'], cov0['omega_z'], cov0['rho_u'], cov0['omega_u'],
            covp['L'], covp['sigma'], covp['rho_z'], covp['omega_z'], covp['rho_u'], covp['omega_u'], lag=1,
        )
        dc2, _ = _relative_lag_cov_change(
            cov0['L'], cov0['sigma'], cov0['rho_z'], cov0['omega_z'], cov0['rho_u'], cov0['omega_u'],
            covp['L'], covp['sigma'], covp['rho_z'], covp['omega_z'], covp['rho_u'], covp['omega_u'], lag=2,
        )
        psdp = torch.fft.rfft(mup - mup.mean(dim=-1, keepdim=True), dim=-1, norm='ortho').abs().square()
        ds5 = psdp[..., s5_sel].sum(dim=-1).mean(dim=-1) - s5_0
        ds4 = psdp[..., s4_sel].sum(dim=-1).mean(dim=-1) - s4_0
        f9_p, _ = _extract_manifold_features(auxp_cal, nets, b_sz)
        dd9 = (d9_0 - _manifold_distance(f9_p, manifold9)).astype(np.float32)

        # Input OOD rate evaluated on touched ROIs (or all ROIs for band/phase)
        if touched_rois is not None:
            v_chk = xp[:, touched_rois, 0, :].float()
            z_chk = ((v_chk - mean_x[:, touched_rois, :]) / std_x[:, touched_rois, :]).abs()
        else:
            v_chk = xp[:, :, 0, :].float()
            z_chk = ((v_chk - mean_x) / std_x).abs()
        ood_p = ((v_chk < p1) | (v_chk > p99)).float().mean(dim=(1, 2))
        ood_z = (z_chk > 3.0).float().mean(dim=(1, 2))
        l2_e = (xp.float() - xb_orig.float()).flatten(1).norm(dim=1)

        out = {
            'dmu_h1': (mup[:, :, :8] - mu0[:, :, :8]).abs().mean(dim=(1, 2)).cpu().numpy(),
            'dmu_h2': (mup[:, :, 8:16] - mu0[:, :, 8:16]).abs().mean(dim=(1, 2)).cpu().numpy(),
            'dmu_h3': (mup[:, :, 16:32] - mu0[:, :, 16:32]).abs().mean(dim=(1, 2)).cpu().numpy(),
            'dmu_signed_h1': (mup[:, :, :8] - mu0[:, :, :8]).mean(dim=(1, 2)).cpu().numpy(),
            'dvar_rel': ((trp - tr0) / tr0.clamp_min(1e-8)).cpu().numpy(),
            'dsvr_abs': (svrp - svr0).abs().cpu().numpy(),
            'dsvr_signed': (svrp - svr0).cpu().numpy(),
            'dc1': dc1.cpu().numpy(),
            'dc2': dc2.cpu().numpy(),
            'ds5_out': ds5.cpu().numpy(),
            'ds4_out': ds4.cpu().numpy(),
            'dd9': dd9,
            'ood_p': ood_p.cpu().numpy(),
            'ood_z3': ood_z.cpu().numpy(),
            'l2_energy': l2_e.cpu().numpy(),
        }
        return out, mup, covp

    for start in tqdm(range(0, n_tot, bs), desc=f'Q4-P2+P3[{cohort}]', leave=False):
        end = min(n_tot, start + bs)
        xb = x_all[start:end].to(device)
        b = end - start
        cond_b = mapped_cond({'subj_id': sids_all[start:end]}, owner, hc_args, hc_bundle, VIEW_DEMO, device)
        mu0, aux0_raw = hc_model(xb, condition=cond_b, num_samples=0, return_temporal_logits=True)
        mu0 = mu0.float()
        aux0_cal = cal_obj(aux0_raw)
        cov0 = _cov_from_aux(aux0_cal, b)
        ns = aux0_raw['norm_stats']
        mean_x = xb[:, :, 0, :].float().mean(dim=-1, keepdim=True)
        std_x = xb[:, :, 0, :].float().std(dim=-1, keepdim=True).clamp_min(1e-5)

        lr0 = cov0['L'].float().square().sum(dim=-1)
        dg0 = cov0['sigma'].float().square()
        tr0 = (lr0 + dg0).mean(dim=(1, 2))
        svr0 = (lr0 / (lr0 + dg0).clamp_min(1e-12)).mean(dim=(1, 2))
        psd0 = torch.fft.rfft(mu0 - mu0.mean(dim=-1, keepdim=True), dim=-1, norm='ortho').abs().square()
        s5_0 = psd0[..., s5_sel].sum(dim=-1).mean(dim=-1)
        s4_0 = psd0[..., s4_sel].sum(dim=-1).mean(dim=-1)
        f9_0, _ = _extract_manifold_features(aux0_cal, nets, b)
        d9_0 = _manifold_distance(f9_0, manifold9)

        # Baseline for ZeroSignBias arm (Part 3) under identical frozen baseline norm_stats
        for blk in hc_model.blocks:
            blk.attn_roi.beta_sign.zero_()
        hc_model.cpm_head.loop_core.beta_sign_steps.zero_()
        try:
            with fixed_revin(hc_model, ns):
                mu0_ns, aux0_ns_raw = hc_model(xb, condition=cond_b, num_samples=0, return_temporal_logits=True)
                mu0_ns = mu0_ns.float()
                cov0_ns = _cov_from_aux(cal_obj(aux0_ns_raw), b)
                lr0_ns = cov0_ns['L'].float().square().sum(dim=-1)
                dg0_ns = cov0_ns['sigma'].float().square()
                svr0_ns = (lr0_ns / (lr0_ns + dg0_ns).clamp_min(1e-12)).mean(dim=(1, 2))
        finally:
            for blk, orig in zip(hc_model.blocks, orig_enc_sign):
                blk.attn_roi.beta_sign.copy_(orig)
            hc_model.cpm_head.loop_core.beta_sign_steps.copy_(orig_loop_sign)

        with fixed_revin(hc_model, ns):
            for ci, (cid, cat, kind, tgt_name, dose_val, has_ctrl) in enumerate(specs):
                touched = None
                ctrl_x_list: list[torch.Tensor] = []
                if cat.startswith('七网络'):
                    ix = net_idxs_map[tgt_name]
                    touched = ix
                    dx = _apply_roi_shift_delta(xb, std_x, ix, dose_val) if kind == 'shift' else _apply_roi_scale_delta(xb, ix, dose_val)
                    xp = xb + dx
                    for rset in net_rand_sets[tgt_name]:
                        dx_c = _energy_matched_random_roi_delta(xb, std_x, rset, kind, dose_val, dx)
                        ctrl_x_list.append(xb + dx_c)
                elif cat == '频带_缩放':
                    flo, fhi = band_bounds[tgt_name]
                    dx_t, dx_c = _band_scale_and_energy_matched_control(xb, flo, fhi, dose_val, tr=tr_sec)
                    xp = xb + dx_t
                    ctrl_x_list.append(xb + dx_c)
                elif kind == 'phase_shuffle':
                    xp = _apply_phase_shuffle(xb)
                else:
                    ridx = hub_idx_map[tgt_name]
                    touched = [ridx]
                    xp = _apply_phase_quad(xb, ridx, quad_map[kind], dose_val)

                res_t, mup_t, covp_t = _eval_pert(xp, xb, mean_x, std_x, cond_b, mu0, cov0, tr0, svr0, s5_0, s4_0, d9_0, b, touched)
                for k in chan_names:
                    tgt_buf[k][start:end, ci] = res_t[k]

                if has_ctrl and ctrl_x_list:
                    acc = {k: np.zeros(b, dtype=np.float64) for k in chan_names}
                    for r_i, xc in enumerate(ctrl_x_list):
                        c_touched = net_rand_sets[tgt_name][r_i] if cat.startswith('七网络') else None
                        res_c, _, _ = _eval_pert(xc, xb, mean_x, std_x, cond_b, mu0, cov0, tr0, svr0, s5_0, s4_0, d9_0, b, c_touched)
                        for k in chan_names:
                            acc[k] += res_c[k]
                    for k in chan_names:
                        ctl_buf[k][start:end, ci] = (acc[k] / float(len(ctrl_x_list))).astype(np.float32)

                # Part 3: Mechanism Ablation on pre-specified 10 core perturbations
                if cid in core10_map:
                    p3_i = core10_map[cid]
                    # Compute within/off ratio for 7-network perturbations (NaN for global band/phase)
                    def _win_off(dmu_mat: torch.Tensor) -> np.ndarray:
                        if not cat.startswith('七网络'):
                            return np.full(b, np.nan, dtype=np.float32)
                        ix_t = torch.as_tensor(net_idxs_map[tgt_name], device=device, dtype=torch.long)
                        mask_in = torch.zeros(116, device=device, dtype=torch.bool)
                        mask_in[ix_t] = True
                        dm_roi = dmu_mat[:, :, :8].abs().mean(dim=-1)  # [B, 116]
                        w_v = dm_roi[:, mask_in].mean(dim=-1)
                        o_v = dm_roi[:, ~mask_in].mean(dim=-1).clamp_min(1e-8)
                        return (w_v / o_v).cpu().numpy()

                    # Arm 0: Full_完整校准
                    mech_buf[('Full_完整校准', 'dmu_h1')][start:end, p3_i] = res_t['dmu_h1']
                    mech_buf[('Full_完整校准', 'dmu_h3')][start:end, p3_i] = res_t['dmu_h3']
                    mech_buf[('Full_完整校准', 'dsvr_abs')][start:end, p3_i] = res_t['dsvr_abs']
                    mech_buf[('Full_完整校准', 'dc1')][start:end, p3_i] = res_t['dc1']
                    mech_buf[('Full_完整校准', 'dc2')][start:end, p3_i] = res_t['dc2']
                    mech_buf[('Full_完整校准', 'within_off_ratio')][start:end, p3_i] = _win_off(mup_t - mu0)

                    # Arm 4: 关闭局域旋转 (omega_u = 0, keeps single-frame mean & SVR strictly identical!)
                    z_wu = torch.zeros_like(cov0['omega_u'])
                    dc1_a4, _ = _relative_lag_cov_change(cov0['L'], cov0['sigma'], cov0['rho_z'], cov0['omega_z'], cov0['rho_u'], z_wu,
                                                         covp_t['L'], covp_t['sigma'], covp_t['rho_z'], covp_t['omega_z'], covp_t['rho_u'], z_wu, lag=1)
                    dc2_a4, _ = _relative_lag_cov_change(cov0['L'], cov0['sigma'], cov0['rho_z'], cov0['omega_z'], cov0['rho_u'], z_wu,
                                                         covp_t['L'], covp_t['sigma'], covp_t['rho_z'], covp_t['omega_z'], covp_t['rho_u'], z_wu, lag=2)
                    mech_buf[('Arm4_关闭局域旋转', 'dmu_h1')][start:end, p3_i] = res_t['dmu_h1']
                    mech_buf[('Arm4_关闭局域旋转', 'dmu_h3')][start:end, p3_i] = res_t['dmu_h3']
                    mech_buf[('Arm4_关闭局域旋转', 'dsvr_abs')][start:end, p3_i] = res_t['dsvr_abs']
                    mech_buf[('Arm4_关闭局域旋转', 'dc1')][start:end, p3_i] = dc1_a4.cpu().numpy()
                    mech_buf[('Arm4_关闭局域旋转', 'dc2')][start:end, p3_i] = dc2_a4.cpu().numpy()
                    mech_buf[('Arm4_关闭局域旋转', 'within_off_ratio')][start:end, p3_i] = _win_off(mup_t - mu0)

                    # Arm 6: 零时间耦合 (rho_z = 0, rho_u = 0 -> cross-horizon coupling strictly 0!)
                    mech_buf[('Arm6_零时间耦合', 'dmu_h1')][start:end, p3_i] = res_t['dmu_h1']
                    mech_buf[('Arm6_零时间耦合', 'dmu_h3')][start:end, p3_i] = res_t['dmu_h3']
                    mech_buf[('Arm6_零时间耦合', 'dsvr_abs')][start:end, p3_i] = res_t['dsvr_abs']
                    mech_buf[('Arm6_零时间耦合', 'dc1')][start:end, p3_i] = 0.0
                    mech_buf[('Arm6_零时间耦合', 'dc2')][start:end, p3_i] = 0.0
                    mech_buf[('Arm6_零时间耦合', 'within_off_ratio')][start:end, p3_i] = _win_off(mup_t - mu0)

                    # Arm 1: ZeroSignBias_去图偏置
                    for blk in hc_model.blocks:
                        blk.attn_roi.beta_sign.zero_()
                    hc_model.cpm_head.loop_core.beta_sign_steps.zero_()
                    try:
                        mup_ns, auxp_ns_raw = hc_model(xp, condition=cond_b, num_samples=0, return_temporal_logits=True)
                        mup_ns = mup_ns.float()
                        covp_ns = _cov_from_aux(cal_obj(auxp_ns_raw), b)
                    finally:
                        for blk, orig in zip(hc_model.blocks, orig_enc_sign):
                            blk.attn_roi.beta_sign.copy_(orig)
                        hc_model.cpm_head.loop_core.beta_sign_steps.copy_(orig_loop_sign)
                    lrp_ns = covp_ns['L'].float().square().sum(dim=-1)
                    dgp_ns = covp_ns['sigma'].float().square()
                    svrp_ns = (lrp_ns / (lrp_ns + dgp_ns).clamp_min(1e-12)).mean(dim=(1, 2))
                    dc1_ns, _ = _relative_lag_cov_change(
                        cov0_ns['L'], cov0_ns['sigma'], cov0_ns['rho_z'], cov0_ns['omega_z'], cov0_ns['rho_u'], cov0_ns['omega_u'],
                        covp_ns['L'], covp_ns['sigma'], covp_ns['rho_z'], covp_ns['omega_z'], covp_ns['rho_u'], covp_ns['omega_u'], lag=1,
                    )
                    dc2_ns, _ = _relative_lag_cov_change(
                        cov0_ns['L'], cov0_ns['sigma'], cov0_ns['rho_z'], cov0_ns['omega_z'], cov0_ns['rho_u'], cov0_ns['omega_u'],
                        covp_ns['L'], covp_ns['sigma'], covp_ns['rho_z'], covp_ns['omega_z'], covp_ns['rho_u'], covp_ns['omega_u'], lag=2,
                    )
                    mech_buf[('ZeroSignBias_去图偏置', 'dmu_h1')][start:end, p3_i] = (mup_ns[:, :, :8] - mu0_ns[:, :, :8]).abs().mean(dim=(1, 2)).cpu().numpy()
                    mech_buf[('ZeroSignBias_去图偏置', 'dmu_h3')][start:end, p3_i] = (mup_ns[:, :, 16:32] - mu0_ns[:, :, 16:32]).abs().mean(dim=(1, 2)).cpu().numpy()
                    mech_buf[('ZeroSignBias_去图偏置', 'dsvr_abs')][start:end, p3_i] = (svrp_ns - svr0_ns).abs().cpu().numpy()
                    mech_buf[('ZeroSignBias_去图偏置', 'dc1')][start:end, p3_i] = dc1_ns.cpu().numpy()
                    mech_buf[('ZeroSignBias_去图偏置', 'dc2')][start:end, p3_i] = dc2_ns.cpu().numpy()
                    mech_buf[('ZeroSignBias_去图偏置', 'within_off_ratio')][start:end, p3_i] = _win_off(mup_ns - mu0_ns)

    s_arr = np.asarray(sids_all, dtype=str)
    uniq = None
    tgt_cubes, ctl_cubes = {}, {}
    for k in chan_names:
        uniq, tgt_cubes[k] = anchor_cube(s_arr, tgt_buf[k])   # [N, 8, n_cond]
        _, ctl_cubes[k] = anchor_cube(s_arr, ctl_buf[k])
    mech_cubes = {}
    for key, arr in mech_buf.items():
        _, mech_cubes[key] = anchor_cube(s_arr, arr)          # [N, 8, 10]

    return {
        'subjects': uniq,
        'specs': specs,
        'tgt_cubes': tgt_cubes,
        'ctl_cubes': ctl_cubes,
        'core10_ids': core10_ids,
        'mech_cubes': mech_cubes,
    }


def _nonoverlap_repeatability_metrics(
    cube: np.ndarray,
    sites: np.ndarray,
    *,
    subtract_loo_group: bool = True,
    n_perm: int = 1000,
    seed: int = 20261226,
) -> dict:
    """对 [N, 8, C] 响应立方体在严格非重叠窗 1 (Anchor 0) 与窗 2 (Anchor 7) 上计算复现指标与跨窗 Top-1 检验。"""
    n, k_anc, c_dim = cube.shape
    v1 = cube[:, 0, :].astype(np.float64).copy()  # [N, C] Window 1
    v2 = cube[:, -1, :].astype(np.float64).copy() # [N, C] Window 2

    # Leave-one-subject-out group mean subtraction (strictly out-of-sample per subject!)
    if subtract_loo_group:
        tot1 = v1.sum(axis=0, keepdims=True)
        tot2 = v2.sum(axis=0, keepdims=True)
        w1 = v1 - (tot1 - v1) / max(n - 1, 1)
        w2 = v2 - (tot2 - v2) / max(n - 1, 1)
    else:
        w1, w2 = v1, v2

    # Row-standardized cosine / Pearson similarity matrix S[i, j] = corr(w1[i], w2[j])
    def _norm_rows(a: np.ndarray) -> np.ndarray:
        ac = a - a.mean(axis=1, keepdims=True)
        return ac / np.maximum(np.linalg.norm(ac, axis=1, keepdims=True), 1e-12)

    smat = _norm_rows(w1) @ _norm_rows(w2).T  # [N, N]
    diag = np.diag(smat)
    off_mask = ~np.eye(n, dtype=bool)
    same_site_mask = off_mask & (sites[:, None] == sites[None, :])

    # Same-site other similarity (for subjects with >=1 same-site peer) & global other similarity
    has_ss = same_site_mask.any(axis=1)
    other_ss = np.array([smat[i, same_site_mask[i]].mean() if has_ss[i] else np.nan for i in range(n)])
    other_all = np.array([smat[i, off_mask[i]].mean() for i in range(n)])

    idiff_ss = _boot_ci_mean(diag[has_ss] - other_ss[has_ss]) if has_ss.sum() >= 3 else (np.nan, np.nan, np.nan, int(has_ss.sum()))
    idiff_all = _boot_ci_mean(diag - other_all)
    self_ci = _boot_ci_mean(diag)
    top1_all = float(np.mean(np.argmax(smat, axis=1) == np.arange(n)))

    # 1,000 identity permutations (within-site where site count >= 2, plus global)
    rng = np.random.default_rng(seed)
    obs_idiff_all = float(np.mean(diag - other_all))
    null_g = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        p = rng.permutation(n)
        null_g[k] = float(np.mean(smat[np.arange(n), p]) - obs_idiff_all * 0.0 - np.mean(smat[off_mask]))
    # Exact null of I_diff under global permutation
    null_idiff = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        p = rng.permutation(n)
        d_p = smat[np.arange(n), p]
        o_p = (smat.sum(axis=1) - d_p) / max(n - 1, 1)
        null_idiff[k] = float(np.mean(d_p - o_p))
    p_perm = float((np.sum(null_idiff >= obs_idiff_all - 1e-12) + 1) / (n_perm + 1))

    # Within-subject condition rank consistency (Spearman rho between Window 1 and Window 2)
    rank_rhos = []
    for i in range(n):
        r, _ = stats.spearmanr(w1[i], w2[i])
        rank_rhos.append(float(r) if np.isfinite(r) else np.nan)
    rank_ci = _boot_ci_mean(np.asarray(rank_rhos))

    # Out-of-window Top-1 validation (avoiding double-dipping!):
    # Select best condition in Window 1 (v1 raw OR w1 residualized), evaluate strictly in Window 2!
    sel_raw = np.argmax(v1, axis=1)
    w2_sel_raw = v2[np.arange(n), sel_raw]
    w2_mean_raw = v2.mean(axis=1)
    # Out-of-sample group-top condition from other subjects' Window 1
    grp_top_raw = np.array([int(np.argmax((v1.sum(axis=0) - v1[i]) / max(n - 1, 1))) for i in range(n)])
    w2_grp_raw = v2[np.arange(n), grp_top_raw]
    top1_vs_rand_raw = _paired_stats(w2_sel_raw - w2_mean_raw)
    top1_vs_grp_raw = _paired_stats(w2_sel_raw - w2_grp_raw)

    # Also test Top-1 on group-mean-subtracted (personal-excess) response!
    sel_res = np.argmax(w1, axis=1)
    w2_sel_res = w2[np.arange(n), sel_res]
    w2_mean_res = w2.mean(axis=1)
    top1_vs_rand_res = _paired_stats(w2_sel_res - w2_mean_res)
    exact_top1_match_raw = float(np.mean(np.argmax(v1, axis=1) == np.argmax(v2, axis=1)))
    exact_top1_match_res = float(np.mean(np.argmax(w1, axis=1) == np.argmax(w2, axis=1)))

    # 8-anchor ICC(2,1) across conditions + subject-bootstrap CI on median ICC
    iccs_c = icc_absolute(cube)  # [C]
    icc_med = float(np.nanmedian(iccs_c))
    # Subject bootstrap for median ICC
    b_meds = np.empty(500, dtype=np.float64)
    for b in range(500):
        ii = rng.integers(0, n, size=n)
        b_meds[b] = float(np.nanmedian(icc_absolute(cube[ii])))
    icc_lo, icc_hi = np.nanpercentile(b_meds, [2.5, 97.5])

    return {
        'n': n, 'n_same_site': int(has_ss.sum()), 'n_cond': c_dim,
        'self_r': self_ci[0], 'self_ci_lo': self_ci[1], 'self_ci_hi': self_ci[2],
        'other_all_r': float(np.mean(other_all)),
        'other_ss_r': float(np.nanmean(other_ss)) if has_ss.any() else np.nan,
        'idiff_all': idiff_all[0], 'idiff_all_lo': idiff_all[1], 'idiff_all_hi': idiff_all[2],
        'idiff_ss': idiff_ss[0], 'idiff_ss_lo': idiff_ss[1], 'idiff_ss_hi': idiff_ss[2],
        'top1_id': top1_all, 'p_perm': p_perm,
        'rank_rho': rank_ci[0], 'rank_rho_lo': rank_ci[1], 'rank_rho_hi': rank_ci[2],
        'icc8_median': icc_med, 'icc8_ci_lo': float(icc_lo), 'icc8_ci_hi': float(icc_hi),
        'icc8_ge05_rate': float(np.mean(np.isfinite(iccs_c) & (iccs_c >= 0.5))),
        'oow_top1_vs_rand_raw': top1_vs_rand_raw,
        'oow_top1_vs_grp_raw': top1_vs_grp_raw,
        'oow_top1_vs_rand_res': top1_vs_rand_res,
        'exact_top1_match_raw': exact_top1_match_raw,
        'exact_top1_match_res': exact_top1_match_res,
        'sim_mat': smat.astype(np.float32),
        'iccs_per_cond': iccs_c.astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hc_ckpt', default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--cal_ref', default='checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json')
    parser.add_argument('--data_root', default=os.environ.get('DATA_ROOT', str(default_data_root())))
    parser.add_argument('--out_dir', type=Path, default=Path('results/脑动力学四大科学问题可解释性分析'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--n_subjects', type=int, default=32)
    parser.add_argument('--n_perm', type=int, default=1000)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tables = args.out_dir / '表格'
    notes = args.out_dir / '说明'
    inter = args.out_dir / '中间产物'
    for d in (tables, notes, inter):
        d.mkdir(parents=True, exist_ok=True)

    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    nets = atlas['对应网络'].astype(str).to_numpy()
    coords, aal_maps_path = aal_coordinates(atlas)
    meta_df = load_subject_metadata(Path(args.data_root))

    hc_sha = sha256_file(Path(args.hc_ckpt))
    mdd_sha = sha256_file(Path(args.mdd_ckpt))
    hc_model, hc_args, hc_bundle, _ = _load_prob_checkpoint(args.hc_ckpt, device)
    hc_tr_loader, hc_tr_owner, hc_split_h = _build_split_loader(hc_args, hc_bundle, 'train', args.data_root)
    hc_te_loader, hc_te_owner, _ = _build_cohort_loader_for_ckpt(hc_args, hc_bundle, 'test', args.data_root)

    mdd_model, mdd_args, mdd_bundle, _ = _load_prob_checkpoint(args.mdd_ckpt, torch.device('cpu'))
    mdd_te_loader, mdd_te_owner, mdd_split_h = _build_cohort_loader_for_ckpt(mdd_args, mdd_bundle, 'test', args.data_root)

    cal_hc = load_shared_damping_reference(
        args.cal_ref, ref_key='HC-train', alpha=0.0, enabled=True,
        model=hc_model, expected_sha256=hc_sha, expected_split_hash=hc_split_h,
    ).to(device)

    # Fit HC-train future-free 9-dim reference (for 补表 4E) & input [p1, p99] quantiles
    manifold9, p1_thr, p99_thr = fit_hc_train_reference_and_quantiles(
        hc_model, cal_hc, hc_tr_loader, hc_tr_owner, hc_args, hc_bundle, nets, device,
    )

    # Stratified N=32 strictly 96-TR non-overlapping subjects per cohort (chronologically sorted 8 anchors)
    hc_sel = _collect_stratified_nonoverlap_anchors(hc_te_loader, meta_df, n_subjects=args.n_subjects, seed=20261226)
    md_sel = _collect_stratified_nonoverlap_anchors(mdd_te_loader, meta_df, n_subjects=args.n_subjects, seed=20261227)

    hc_sites = align_subject_metadata(hc_sel['subjects'].tolist(), meta_df, strict=True)['Site_ID'].astype(str).to_numpy()
    md_sites = align_subject_metadata(md_sel['subjects'].tolist(), meta_df, strict=True)['Site_ID'].astype(str).to_numpy()

    # ── Part 1: 116-ROI NPI (HC frozen, MDD frozen HC-weight, MDD own-weight cross-check) ──
    npi_hc = run_part1_npi_116roi(hc_model, cal_hc, hc_sel['x_all'], hc_sel['sids_all'],
                                  hc_te_owner, hc_args, hc_bundle, VIEW_DEMO, p1_thr, p99_thr, device, desc='Q4-P1[HC_冻结]')
    npi_md_hc = run_part1_npi_116roi(hc_model, cal_hc, md_sel['x_all'], md_sel['sids_all'],
                                     mdd_te_owner, hc_args, hc_bundle, VIEW_DEMO, p1_thr, p99_thr, device, desc='Q4-P1[MDD_冻结HC权重]')

    # ── Part 2 & Part 3: Network + Band/Phase + Exact L2 Controls + Mechanism Ablation ──
    p23_hc = run_part2_and_part3_suite(hc_model, cal_hc, hc_sel['x_all'], hc_sel['sids_all'],
                                       hc_te_owner, hc_args, hc_bundle, atlas, manifold9, p1_thr, p99_thr, 'HC', device)
    p23_md = run_part2_and_part3_suite(hc_model, cal_hc, md_sel['x_all'], md_sel['sids_all'],
                                       mdd_te_owner, hc_args, hc_bundle, atlas, manifold9, p1_thr, p99_thr, 'MDD', device)

    del hc_model, cal_hc
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    # Cross-weight check on MDD own weight for 116-ROI NPI
    mdd_model = mdd_model.to(device)
    cal_mdd = load_shared_damping_reference(
        args.cal_ref, ref_key='MDD-train', alpha=0.0, enabled=True,
        model=mdd_model, expected_sha256=mdd_sha, expected_split_hash=mdd_split_h,
    ).to(device)
    npi_md_own = run_part1_npi_116roi(mdd_model, cal_mdd, md_sel['x_all'], md_sel['sids_all'],
                                      mdd_te_owner, mdd_args, mdd_bundle, VIEW_FULL, p1_thr, p99_thr, device, desc='Q4-P1[MDD_自权重]')
    del mdd_model, cal_mdd
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    # Assert exact zero-dose reproduction
    for tag_z, res_z in (('HC', npi_hc), ('MDD_HCw', npi_md_hc), ('MDD_own', npi_md_own)):
        assert res_z['zero_dose_mu_err'] < 1e-5, f'{tag_z} 零剂量均值偏差过大: {res_z["zero_dose_mu_err"]}'
        assert res_z['zero_dose_cov_err'] < 1e-5, f'{tag_z} 零剂量协方差偏差过大: {res_z["zero_dose_cov_err"]}'

    # ── Build Table 4A: 116-ROI Propagation Organization + Distance-Stratified Null + Moran ──
    rows_4a = []
    off_116 = ~np.eye(116, dtype=bool)
    xweight_r_h1 = float(stats.pearsonr(npi_md_hc['mat_mu_norm']['H1-8'][off_116], npi_md_own['mat_mu_norm']['H1-8'][off_116]).statistic)
    xgroup_r_h1 = float(stats.pearsonr(npi_hc['mat_mu_norm']['H1-8'][off_116], npi_md_hc['mat_mu_norm']['H1-8'][off_116]).statistic)

    for coh_lbl, npi in (('HC_冻结HC权重', npi_hc), ('MDD_冻结HC权重', npi_md_hc), ('MDD_自权重复核', npi_md_own)):
        send_map = np.nanmean(npi['sender_mu_cube'], axis=(0, 1))
        recv_map = np.nanmean(npi['receiver_mu_cube'], axis=(0, 1))
        m_send = _moran_test_map(send_map, coords, repeats=args.n_perm, seed=2024)
        m_recv = _moran_test_map(recv_map, coords, repeats=args.n_perm, seed=2025)
        f_send = _network_f_stat(send_map, nets)
        f_recv = _network_f_stat(recv_map, nets)
        p_moran_f_send = float((np.sum([_network_f_stat(s, nets) >= f_send - 1e-12 for s in m_send['surrogates']]) + 1) / (args.n_perm + 1))
        p_moran_f_recv = float((np.sum([_network_f_stat(s, nets) >= f_recv - 1e-12 for s in m_recv['surrogates']]) + 1) / (args.n_perm + 1))

        for r_lbl, mat in (
            ('均值传播_H1-8', npi['mat_mu_norm']['H1-8']),
            ('均值传播_H9-16', npi['mat_mu_norm']['H9-16']),
            ('均值传播_H17-32', npi['mat_mu_norm']['H17-32']),
            ('单帧总方差_ΔVar', npi['mat_dvar']),
            ('单帧共享方差比_ΔSVR', npi['mat_dsvr']),
            ('跨时距滞后1_ΔC1', npi['mat_dc1']),
        ):
            org = _distance_stratified_org_test(mat, nets, coords, n_perm=args.n_perm, seed=20261226)
            rows_4a.append({
                '队列与口径': coh_lbl, '读出通道与时距': r_lbl, '有效人数': int(len(npi['subjects'])),
                '网内传播均值': org['within_mean'], '网间传播均值': org['between_mean'],
                '网内外比值': org['within_between_ratio'], '原始网内外差': org['raw_diff'],
                '大小匹配随机分区p': org['p_size_matched_perm'],
                '距离分层网内外净差': org['dist_strat_diff'], '距离分层z值': org['dist_strat_z'],
                '距离分层零模型p': org['p_dist_strat_perm'],
                '镜像线性度r': npi['mirror_corr'],
                '源区Moran_I': m_send['moran_I'], '源区网络F_Moran_p': p_moran_f_send,
                '接收Moran_I': m_recv['moran_I'], '接收网络F_Moran_p': p_moran_f_recv,
                '超训练p1_99占比': npi['ood_p_rate'], '超3SD占比': npi['ood_z3_rate'],
                '零剂量最大均值误差': npi['zero_dose_mu_err'],
            })
    df_4a = pd.DataFrame(rows_4a)
    df_4a.to_csv(tables / '补表4A_单脑区116ROI传播组织与距离分层零模型.csv', index=False, encoding='utf-8-sig')

    # ── Build Table 4B: Network & Band/Phase Target vs Exact L2-Energy-Matched Control + Monotonicity ──
    rows_4b = []
    mono_rows = []
    for coh, p23 in (('HC', p23_hc), ('MDD', p23_md)):
        specs = p23['specs']
        tc, cc = p23['tgt_cubes'], p23['ctl_cubes']
        p_dmu_list, idx_has_ctrl = [], []
        for ci, (cid, cat, kind, tgt_name, dose_val, has_ctrl) in enumerate(specs):
            # Subject-averaged [N]
            m_h1 = np.nanmean(tc['dmu_h1'][:, :, ci], axis=1)
            m_h2 = np.nanmean(tc['dmu_h2'][:, :, ci], axis=1)
            m_h3 = np.nanmean(tc['dmu_h3'][:, :, ci], axis=1)
            m_vr = np.nanmean(tc['dvar_rel'][:, :, ci], axis=1)
            m_sv = np.nanmean(tc['dsvr_abs'][:, :, ci], axis=1)
            m_dc1 = np.nanmean(tc['dc1'][:, :, ci], axis=1)
            m_dc2 = np.nanmean(tc['dc2'][:, :, ci], axis=1)
            m_s5 = np.nanmean(tc['ds5_out'][:, :, ci], axis=1)
            m_s4 = np.nanmean(tc['ds4_out'][:, :, ci], axis=1)
            ood_p = float(np.nanmean(tc['ood_p'][:, :, ci]))
            ood_z = float(np.nanmean(tc['ood_z3'][:, :, ci]))
            e_t = float(np.nanmean(tc['l2_energy'][:, :, ci]))

            if has_ctrl:
                c_h1 = np.nanmean(cc['dmu_h1'][:, :, ci], axis=1)
                c_sv = np.nanmean(cc['dsvr_abs'][:, :, ci], axis=1)
                c_dc1 = np.nanmean(cc['dc1'][:, :, ci], axis=1)
                c_s5 = np.nanmean(cc['ds5_out'][:, :, ci], axis=1)
                c_s4 = np.nanmean(cc['ds4_out'][:, :, ci], axis=1)
                e_c = float(np.nanmean(cc['l2_energy'][:, :, ci]))
                st_h1 = _paired_stats(m_h1 - c_h1)
                st_sv = _paired_stats(m_sv - c_sv)
                st_dc = _paired_stats(m_dc1 - c_dc1)
                p_dmu_list.append(st_h1['p'])
                idx_has_ctrl.append(len(rows_4b))
            else:
                e_c = np.nan
                c_h1 = c_sv = c_dc1 = c_s5 = c_s4 = np.full_like(m_h1, np.nan)
                st_h1 = st_sv = st_dc = {'mean': np.nan, 'ci_lo': np.nan, 'ci_hi': np.nan, 'p': np.nan, 'cohens_dz': np.nan}

            rows_4b.append({
                '队列': coh, '条件ID': cid, '类别': cat, '类型': kind, '目标': tgt_name, '剂量': dose_val,
                '有效人数': int(len(m_h1)),
                '目标L2能量': e_t, '对照L2能量': e_c, '能量比': e_t / max(e_c, 1e-12) if np.isfinite(e_c) else np.nan,
                '超训练p1_99占比': ood_p, '超3SD占比': ood_z, '严格域内剂量': bool(ood_z < 0.05),
                '目标Δmu_H1_8': float(np.nanmean(m_h1)), '对照Δmu_H1_8': float(np.nanmean(c_h1)),
                'Δmu净差(目标减对照)': st_h1['mean'], 'Δmu净差CI下': st_h1['ci_lo'], 'Δmu净差CI上': st_h1['ci_hi'],
                'Δmu净差p': st_h1['p'], 'Δmu净差BH_q': np.nan,
                '目标Δmu_H9_16': float(np.nanmean(m_h2)), '目标Δmu_H17_32': float(np.nanmean(m_h3)),
                '目标ΔVar相对': float(np.nanmean(m_vr)),
                '目标|ΔSVR|': float(np.nanmean(m_sv)), '对照|ΔSVR|': float(np.nanmean(c_sv)),
                'ΔSVR净差': st_sv['mean'], 'ΔSVR净差p': st_sv['p'],
                '目标ΔC_lag1': float(np.nanmean(m_dc1)), '对照ΔC_lag1': float(np.nanmean(c_dc1)),
                'ΔC1净差': st_dc['mean'], 'ΔC1净差p': st_dc['p'],
                '目标ΔC_lag2': float(np.nanmean(m_dc2)),
                '目标输出ΔSlow5': float(np.nanmean(m_s5)), '对照输出ΔSlow5': float(np.nanmean(c_s5)),
                '目标输出ΔSlow4': float(np.nanmean(m_s4)), '对照输出ΔSlow4': float(np.nanmean(c_s4)),
            })
        q_c = _bh_fdr(np.asarray(p_dmu_list))
        for rpos, qv in zip(idx_has_ctrl, q_c):
            rows_4b[rpos]['Δmu净差BH_q'] = float(qv)

        # Positive & negative dose monotonicity checks separately (0 -> small -> large magnitude)
        id_to_idx = {s[0]: i for i, s in enumerate(specs)}
        for chan_lbl, ck in (('Δmu_H1_8', 'dmu_h1'), ('|ΔSVR|', 'dsvr_abs'), ('ΔC_lag1', 'dc1')):
            # Network shift (+0.5 vs +1.0; -0.5 vs -1.0) & scale (1.25 vs 1.50; 0.75 vs 0.50)
            for grp_lbl, pairs in (
                ('七网络平移_正向(+0.5→+1.0)', [(f'NET::{n}::shift::+0.50', f'NET::{n}::shift::+1.00') for n in RSN_ORDER]),
                ('七网络平移_负向(-0.5→-1.0)', [(f'NET::{n}::shift::-0.50', f'NET::{n}::shift::-1.00') for n in RSN_ORDER]),
                ('七网络缩放_正向(1.25→1.50)', [(f'NET::{n}::scale::1.25', f'NET::{n}::scale::1.50') for n in RSN_ORDER]),
                ('七网络缩放_负向(0.75→0.50)', [(f'NET::{n}::scale::0.75', f'NET::{n}::scale::0.50') for n in RSN_ORDER]),
                ('频带缩放_正向(1.25→1.50)', [(f'BAND::{b}::scale::1.25', f'BAND::{b}::scale::1.50') for b in ('Slow-5', 'Slow-4')]),
                ('频带缩放_负向(0.75→0.50)', [(f'BAND::{b}::scale::0.75', f'BAND::{b}::scale::0.50') for b in ('Slow-5', 'Slow-4')]),
            ):
                small_v = np.mean([np.nanmean(tc[ck][:, :, id_to_idx[a]], axis=1) for a, _ in pairs], axis=0)
                large_v = np.mean([np.nanmean(tc[ck][:, :, id_to_idx[b]], axis=1) for _, b in pairs], axis=0)
                st_m = _paired_stats(large_v - small_v)
                inc_rate = float(np.mean(large_v > small_v))
                mono_rows.append({
                    '队列': coh, '通道': chan_lbl, '方向与类别': grp_lbl, '有效人数': st_m['n'],
                    '小剂量均值': float(np.mean(small_v)), '大剂量均值': float(np.mean(large_v)),
                    '单调递增净差': st_m['mean'], 'CI下': st_m['ci_lo'], 'CI上': st_m['ci_hi'],
                    '单调递增被试占比': inc_rate, 'p值': st_m['p'],
                })

    df_4b = pd.DataFrame(rows_4b)
    df_4b.to_csv(tables / '补表4B_七网络与频带相位扰动及精确等能量对照.csv', index=False, encoding='utf-8-sig')
    df_mono = pd.DataFrame(mono_rows)

    # ── Build Table 4C: Mechanism Ablation under Perturbation ──
    rows_4c = []
    for coh, p23 in (('HC', p23_hc), ('MDD', p23_md)):
        mc = p23['mech_cubes']
        cids = p23['core10_ids']
        for p3_i, cid in enumerate(cids):
            for m_lbl in ('dmu_h1', 'dmu_h3', 'dsvr_abs', 'dc1', 'dc2', 'within_off_ratio'):
                ref_v = np.nanmean(mc[('Full_完整校准', m_lbl)][:, :, p3_i], axis=1)
                if not np.isfinite(ref_v).any():
                    continue
                for arm in ('ZeroSignBias_去图偏置', 'Arm4_关闭局域旋转', 'Arm6_零时间耦合'):
                    arm_v = np.nanmean(mc[(arm, m_lbl)][:, :, p3_i], axis=1)
                    st = _paired_stats(arm_v - ref_v)
                    rel_chg = (float(np.nanmean(arm_v)) - float(np.nanmean(ref_v))) / max(abs(float(np.nanmean(ref_v))), 1e-12)
                    rows_4c.append({
                        '队列': coh, '核心扰动条件': cid, '消融模块': arm, '读出指标': m_lbl,
                        '有效人数': st['n'], '完整校准均值': float(np.nanmean(ref_v)),
                        '消融后均值': float(np.nanmean(arm_v)), '相对变化率': rel_chg,
                        '配对差值': st['mean'], 'CI下': st['ci_lo'], 'CI上': st['ci_hi'], 'p值': st['p'],
                    })
    df_4c = pd.DataFrame(rows_4c)
    df_4c.to_csv(tables / '补表4C_扰动下模块消融机制定位.csv', index=False, encoding='utf-8-sig')

    # ── Build Table 4D: Non-Overlapping Cross-Window Repeatability & Out-of-Window Top-1 Validation ──
    rows_4d = []
    q4_cache: dict[str, np.ndarray] = {}
    for coh, npi, p23, sites_c in (('HC', npi_hc, p23_hc, hc_sites), ('MDD', npi_md_hc, p23_md, md_sites)):
        specs = p23['specs']
        net_band_idx = [i for i, s in enumerate(specs) if s[1].startswith('七网络') or s[1].startswith('频带') or s[1] == '相位_打乱']
        net_only_idx = [i for i, s in enumerate(specs) if s[1].startswith('七网络')]

        rep_items = [
            ('116ROI_接收敏感性_Δmu', npi['receiver_mu_cube']),
            ('116ROI_源区影响力_Δmu', npi['sender_mu_cube']),
            ('116ROI_接收敏感性_ΔSVR', npi['receiver_svr_cube']),
            ('116ROI_跨时距源影响_ΔC1', npi['sender_dc1_cube']),
            ('网络频带65条件_Δmu_H1_8', p23['tgt_cubes']['dmu_h1'][:, :, net_band_idx]),
            ('网络频带65条件_ΔVar相对', p23['tgt_cubes']['dvar_rel'][:, :, net_band_idx]),
            ('网络频带65条件_ΔSVR', p23['tgt_cubes']['dsvr_abs'][:, :, net_band_idx]),
            ('网络频带65条件_ΔC_lag1', p23['tgt_cubes']['dc1'][:, :, net_band_idx]),
            ('七网络56条件_Δmu_H1_8', p23['tgt_cubes']['dmu_h1'][:, :, net_only_idx]),
        ]
        for lbl, cube_in in rep_items:
            rm = _nonoverlap_repeatability_metrics(cube_in, sites_c, subtract_loo_group=True, n_perm=args.n_perm, seed=20261226)
            if lbl in ('116ROI_接收敏感性_Δmu', '网络频带65条件_Δmu_H1_8', '网络频带65条件_ΔC_lag1'):
                q4_cache[f'{coh}__sim__{lbl}'] = rm['sim_mat']
            rows_4d.append({
                '队列': coh, '特征与通道': lbl, '条件维度': rm['n_cond'], '非重叠人数': rm['n'], '同站配对人数': rm['n_same_site'],
                '同人跨窗r': rm['self_r'], '同人CI下': rm['self_ci_lo'], '同人CI上': rm['self_ci_hi'],
                '异人跨窗r': rm['other_all_r'], '同站异人r': rm['other_ss_r'],
                'I_diff(全异人)': rm['idiff_all'], 'I_diff_CI下': rm['idiff_all_lo'], 'I_diff_CI上': rm['idiff_all_hi'],
                'I_diff(同站异人)': rm['idiff_ss'], '置换p': rm['p_perm'], 'Top1识别率': rm['top1_id'],
                '8锚点ICC中位数': rm['icc8_median'], 'ICC_CI下': rm['icc8_ci_lo'], 'ICC_CI上': rm['icc8_ci_hi'],
                'ICC达0.5比例': rm['icc8_ge05_rate'],
                '个体排名Spearman_rho': rm['rank_rho'], '排名CI下': rm['rank_rho_lo'], '排名CI上': rm['rank_rho_hi'],
                '跨窗Top1胜随机(原始)': rm['oow_top1_vs_rand_raw']['mean'],
                '跨窗Top1胜随机p(原始)': rm['oow_top1_vs_rand_raw']['p'],
                '跨窗Top1胜群体最优(原始)': rm['oow_top1_vs_grp_raw']['mean'],
                '跨窗Top1胜群体p(原始)': rm['oow_top1_vs_grp_raw']['p'],
                '跨窗Top1胜随机(去群均)': rm['oow_top1_vs_rand_res']['mean'],
                '跨窗Top1胜随机p(去群均)': rm['oow_top1_vs_rand_res']['p'],
                '严格Top1命中率(去群均)': rm['exact_top1_match_res'],
                '随机机会': 1.0 / rm['n_cond'],
            })
    df_4d = pd.DataFrame(rows_4d)
    df_4d.to_csv(tables / '补表4D_非重叠跨窗个体复现与跨窗Top1验证.csv', index=False, encoding='utf-8-sig')

    # ── Build Supplementary Table 4E: Q3 Normative Reference Distance Shift (Future-Free Only, NO ΔPLS!) ──
    rows_4e = []
    for coh, p23 in (('HC', p23_hc), ('MDD', p23_md)):
        specs = p23['specs']
        dd_cube = p23['tgt_cubes']['dd9']  # [N, 8, n_cond]
        # Out-of-window Top-1 repeatability on network + band/phase conditions (excluding 4-quadrant phase hubs)
        q4e_idx = [i for i, s in enumerate(specs) if not s[1].startswith('四象限')]
        sub_dd = dd_cube[:, :, q4e_idx]
        sel_w1 = np.argmax(sub_dd[:, 0, :], axis=1)
        w2_sel = sub_dd[np.arange(sub_dd.shape[0]), -1, sel_w1]
        w2_avg = sub_dd[:, -1, :].mean(axis=1)
        oow_dd = _paired_stats(w2_sel - w2_avg)
        exact_m = float(np.mean(np.argmax(sub_dd[:, 0, :], axis=1) == np.argmax(sub_dd[:, -1, :], axis=1)))
        for ci in q4e_idx:
            cid, cat, kind, tgt_name, dose_val, _ = specs[ci]
            subj_dd = np.nanmean(dd_cube[:, :, ci], axis=1)
            st = _paired_stats(subj_dd)
            icc_pt, icc_lo, icc_hi = _boot_ci_icc(dd_cube[:, :, ci])
            rows_4e.append({
                '队列': coh, '条件ID': cid, '类别': cat, '目标': tgt_name, '剂量': dose_val,
                '有效人数': st['n'], '平均ΔD(正为靠近HC参考)': st['mean'],
                'ΔD_CI下': st['ci_lo'], 'ΔD_CI上': st['ci_hi'], '正向靠近比例': float(np.mean(subj_dd > 0.0)),
                '8锚点ICC': icc_pt, 'ICC_CI下': icc_lo, 'ICC_CI上': icc_hi,
                '跨窗Top1胜随机ΔD': oow_dd['mean'], '跨窗Top1精确命中率': exact_m, '随机机会': 1.0 / len(q4e_idx),
                '解释边界': '仅无未来依赖且留出校准合格的9维特征(不含ΔPLS); 仅表示模型输出靠近健康参考, 不推断生物因果或临床疗效',
            })
    df_4e = pd.DataFrame(rows_4e)
    df_4e.to_csv(tables / '补表4E_Q4健康参考流形距离推移补充表.csv', index=False, encoding='utf-8-sig')

    # Save rich arrays into Q4_缓存.npz for Main Figure 4
    q4_cache['hc_mat_h1'] = npi_hc['mat_mu_norm']['H1-8'].astype(np.float32)
    q4_cache['hc_mat_h3'] = npi_hc['mat_mu_norm']['H17-32'].astype(np.float32)
    q4_cache['hc_mat_dc1'] = npi_hc['mat_dc1'].astype(np.float32)
    q4_cache['mdd_mat_h1'] = npi_md_hc['mat_mu_norm']['H1-8'].astype(np.float32)
    q4_cache['nets'] = nets
    np.savez_compressed(inter / 'Q4_缓存.npz', **q4_cache)

    # ── Core Main Table 4 (主表4_Q4多尺度虚拟扰动组织与复现核心结果.csv) ──
    main_q4 = []
    # 1. Single-ROI 116-ROI spatial organization
    for coh_l in ('HC_冻结HC权重', 'MDD_冻结HC权重'):
        for ch_l in ('均值传播_H1-8', '均值传播_H9-16', '均值传播_H17-32', '单帧共享方差比_ΔSVR', '跨时距滞后1_ΔC1'):
            r = df_4a[(df_4a['队列与口径'] == coh_l) & (df_4a['读出通道与时距'] == ch_l)].iloc[0]
            main_q4.append({
                '分析模块': '1.单脑区传播组织(116ROI)', '队列与对象': f'{coh_l} | {ch_l}',
                '有效人数': int(r['有效人数']),
                '核心效应量': f"网内/网间={r['网内外比值']:.2f}x, 距离分层净差={r['距离分层网内外净差']:+.5f} (z={r['距离分层z值']:+.2f})",
                '95%CI或统计量': f"距离分层零模型p={r['距离分层零模型p']:.4f}, 大小匹配p={r['大小匹配随机分区p']:.4f}",
                '稳健性与说明': f"镜像线性r={r['镜像线性度r']:.4f}, 跨权重r={xweight_r_h1:.3f}, 跨队列r={xgroup_r_h1:.3f}, 零剂量误差={r['零剂量最大均值误差']:.1e}",
            })
    # 2. Equal-energy network & band selectivity (full vs strictly in-range)
    for coh in ('HC', 'MDD'):
        sub_net = df_4b[(df_4b['队列'] == coh) & (df_4b['类别'].str.startswith('七网络'))]
        sub_net_in = sub_net[sub_net['严格域内剂量']]
        n_sig_net = int((sub_net['Δmu净差BH_q'] < 0.05).sum())
        main_q4.append({
            '分析模块': '2.七网络等能量对照', '队列与对象': f'{coh} | 7网络×8条件(平移+缩放)',
            '有效人数': args.n_subjects,
            '核心效应量': f"Δmu净差均值={sub_net['Δmu净差(目标减对照)'].mean():+.5f} (显著={n_sig_net}/{len(sub_net)}); 域内子集={sub_net_in['Δmu净差(目标减对照)'].mean():+.5f} (n_cond={len(sub_net_in)})",
            '95%CI或统计量': f"ΔC1净差均值={sub_net['ΔC1净差'].mean():+.5f}; 能量比={sub_net['能量比'].mean():.4f}",
            '稳健性与说明': f"超训练[p1,p99]均值={sub_net['超训练p1_99占比'].mean()*100:.2f}%, 域内剂量均值={sub_net_in['超训练p1_99占比'].mean()*100:.2f}%",
        })
        for bn in ('Slow-5', 'Slow-4'):
            sb = df_4b[(df_4b['队列'] == coh) & (df_4b['目标'] == bn)]
            sb_hi = sb[sb['剂量'] == 1.5].iloc[0]
            main_q4.append({
                '分析模块': f'3.频带选择性({bn})', '队列与对象': f'{coh} | {bn} scale 1.5 vs 等能量异频对照',
                '有效人数': int(sb_hi['有效人数']),
                '核心效应量': f"Δmu净差={sb_hi['Δmu净差(目标减对照)']:+.5f}, ΔC1净差={sb_hi['ΔC1净差']:+.5f}; 输出ΔSlow5={sb_hi['目标输出ΔSlow5']:+.4f} vs ΔSlow4={sb_hi['目标输出ΔSlow4']:+.4f}",
                '95%CI或统计量': f"Δmu净差CI=[{sb_hi['Δmu净差CI下']:+.5f}, {sb_hi['Δmu净差CI上']:+.5f}], BH_q={sb_hi['Δmu净差BH_q']:.2e}",
                '稳健性与说明': f"能量比={sb_hi['能量比']:.4f}, 超3SD={sb_hi['超3SD占比']*100:.2f}%(域内={bool(sb_hi['严格域内剂量'])})",
            })
        # Dose monotonicity summary (positive & negative separately)
        m_sub = df_mono[(df_mono['队列'] == coh) & (df_mono['通道'] == 'Δmu_H1_8')]
        m_txt = '; '.join(f"{r['方向与类别']}: 递增率{r['单调递增被试占比']*100:.0f}%" for _, r in m_sub.iterrows())
        main_q4.append({
            '分析模块': '4.正负向剂量单调性', '队列与对象': f'{coh} | Δmu_H1-8 正负向分检',
            '有效人数': args.n_subjects,
            '核心效应量': m_txt,
            '95%CI或统计量': f"全通道中位递增被试占比={df_mono[df_mono['队列'] == coh]['单调递增被试占比'].median()*100:.1f}%",
            '稳健性与说明': '正负平移与缩放放大/衰减分别独立检验单调性',
        })
        # Mechanism ablation summary
        for arm in ('ZeroSignBias_去图偏置', 'Arm4_关闭局域旋转', 'Arm6_零时间耦合'):
            a_mu = df_4c[(df_4c['队列'] == coh) & (df_4c['消融模块'] == arm) & (df_4c['读出指标'] == 'dmu_h1')]
            a_dc = df_4c[(df_4c['队列'] == coh) & (df_4c['消融模块'] == arm) & (df_4c['读出指标'] == 'dc1')]
            a_wo = df_4c[(df_4c['队列'] == coh) & (df_4c['消融模块'] == arm) & (df_4c['读出指标'] == 'within_off_ratio')]
            main_q4.append({
                '分析模块': '5.扰动下机制消融', '队列与对象': f'{coh} | {arm} (10核心扰动)',
                '有效人数': args.n_subjects,
                '核心效应量': f"Δmu_H1相对变={a_mu['相对变化率'].mean()*100:+.1f}%, ΔC1相对变={a_dc['相对变化率'].mean()*100:+.1f}%, 网内外比相对变={a_wo['相对变化率'].mean()*100:+.1f}%",
                '95%CI或统计量': f"Δmu配对均值={a_mu['配对差值'].mean():+.5f}, ΔC1配对均值={a_dc['配对差值'].mean():+.5f}",
                '稳健性与说明': '保单帧边际时间核消融仅作用于跨时距通道，图偏置作用于均值与空间传播',
            })
        # Non-overlapping repeatability summary
        for lbl_r in ('116ROI_接收敏感性_Δmu', '116ROI_源区影响力_Δmu', '网络频带65条件_Δmu_H1_8', '网络频带65条件_ΔSVR', '网络频带65条件_ΔC_lag1'):
            rr = df_4d[(df_4d['队列'] == coh) & (df_4d['特征与通道'] == lbl_r)].iloc[0]
            main_q4.append({
                '分析模块': '6.非重叠跨窗个体复现', '队列与对象': f'{coh} | {lbl_r}',
                '有效人数': int(rr['非重叠人数']),
                '核心效应量': f"同人r={rr['同人跨窗r']:.3f}, I_diff={rr['I_diff(全异人)']:+.3f} (p={rr['置换p']:.4f}), Top1={rr['Top1识别率']*100:.1f}%, 8锚ICC中位={rr['8锚点ICC中位数']:.3f}",
                '95%CI或统计量': f"I_diff CI=[{rr['I_diff_CI下']:+.3f}, {rr['I_diff_CI上']:+.3f}], 排名rho={rr['个体排名Spearman_rho']:.3f}",
                '稳健性与说明': f"跨窗Top1胜随机(去群均)={rr['跨窗Top1胜随机(去群均)']:+.5f} (p={rr['跨窗Top1胜随机p(去群均)']:.4f}), 严格命中={rr['严格Top1命中率(去群均)']*100:.1f}% vs 机会{rr['随机机会']*100:.1f}%",
            })

    pd.DataFrame(main_q4).to_csv(tables / '主表4_Q4多尺度虚拟扰动组织与复现核心结果.csv', index=False, encoding='utf-8-sig')
    df_mono.to_csv(inter / 'Q4_剂量单调性明细.csv', index=False, encoding='utf-8-sig')

    q4_summary = {
        'hc_sha256': hc_sha, 'mdd_sha256': mdd_sha,
        'hc_split_hash': hc_split_h, 'mdd_split_hash': mdd_split_h,
        'hc_nonoverlap_eligible': hc_sel['eligible_total'], 'hc_selected': int(len(hc_sel['subjects'])),
        'hc_min_span_tr': hc_sel['min_span'], 'hc_median_span_tr': hc_sel['median_span'],
        'mdd_nonoverlap_eligible': md_sel['eligible_total'], 'mdd_selected': int(len(md_sel['subjects'])),
        'mdd_min_span_tr': md_sel['min_span'], 'mdd_median_span_tr': md_sel['median_span'],
        'hc_train_input_p1_p99': [p1_thr, p99_thr],
        'manifold9_explained_var': manifold9['explained_var'],
        'zero_dose_max_mu_err': {'HC': npi_hc['zero_dose_mu_err'], 'MDD_HCw': npi_md_hc['zero_dose_mu_err'], 'MDD_own': npi_md_own['zero_dose_mu_err']},
        'cross_weight_r_h1': xweight_r_h1, 'cross_group_r_h1': xgroup_r_h1,
    }
    (notes / 'Q4_实验摘要.json').write_text(json.dumps(q4_summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Q4 perturbation organization & repeatability audit complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
