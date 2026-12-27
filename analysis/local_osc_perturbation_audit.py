# coding=utf-8
"""Q4 多尺度扰动响应特性 V9 原生分析模块（Q4.1 三通道多尺度三维审计 + Q4.2 常模流形方向投影与靶点边界）。

严格遵循《局域复振子与共享阻尼校准可解释性分析方案》第三节 Q4：
  - 全程固定原始未扰动历史 RevIN 统计量（fixed_revin），防止输入扰动被实例归一化抵消；
  - Q4.1 Part A（116-ROI 生理线性微扰 NPI，δ=±0.02 SD，32 HC + 32 MDD 站点分层 × 8 锚点）：
    同步提取均值有向传播矩阵 E_ij、单帧协方差响应、V9 跨时距耦合响应 ΔC_{h,h+1}（附去校准对照）、
    ±δ 镜像线性度、网内/网间组织比、SPM12 MNI 质心 Moran 空间自相关零模型（1,000 次置换）、
    独立 HC/MDD 权重跨权重空间一致度、8 锚点 ICC(2,1) 与 MDD vs HC 组间检验；
  - Q4.1 Part B（32 站点分层扩样多尺度扰动：ROI 平移 / 7 网络平移缩放 / Slow-5 & Slow-4 频带与相位置乱 /
    四象限受控等功率 Hilbert 相位门控）：三通道响应的 8 锚点 ICC、四档剂量单调性、频带选择性与四象限梯度；
  - Q4.2（冻结 V9 HC 权重 + HC-train 校准参考）：在 HC-train 上拟合双口径健康常模流形（9 维高信度主口径
    与 17 维扩展敏感性口径），检验群体方向推移 ΔD、条件级 ICC 通过率与个体 Top-1 靶点折半重现率边界。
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
from scipy import signal, stats
from sklearn.decomposition import PCA
import torch
from tqdm import tqdm

from analysis.aal_atlas import load_analysis_atlas
from analysis.interpretability import fixed_revin
from analysis.local_osc_individuality_audit import _lag_cov_upper
from analysis.local_osc_multiscale_audit import _band_filter_history, _stratified_subject_subset
from analysis.metadata_registry import align_subject_metadata, load_subject_metadata
from analysis.normative_subtyping import build_nuisance_design
from analysis.pathology_dynamics import anchor_cube, icc_absolute, site_permutation
from analysis.perturbation_report import aal_coordinates, moran_surrogates, spatial_weight
from analysis.prob_eval import _bh_fdr, _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from analysis.shared_damping_train_ref import _build_split_loader
from analysis.shared_damping_val_scan import _cov_from_aux
from analysis.temporal_coupling_utils import VIEW_DEMO, VIEW_FULL, mapped_cond, sha256_file
from main import forecast_batch
from model import default_data_root
from models.temporal_calibration import lag_kernel, load_shared_damping_reference
from train.losses import _get_triu_indices, correlation_matrix

RSN_ORDER: tuple[str, ...] = ('DMN', 'SN', 'FN', 'LN', 'DAN', 'SMN', 'VN')
DOSES: tuple[float, ...] = (-1.0, -0.5, 0.5, 1.0)
PHASE_QUADRANTS: tuple[tuple[str, float], ...] = (
    ('波峰_0deg', 0.0),
    ('下降沿_90deg', 0.5 * math.pi),
    ('波谷_180deg', math.pi),
    ('上升沿_270deg', 1.5 * math.pi),
)


def _moran_i(values: np.ndarray, weight: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    xc = x - x.mean()
    denom = float(np.square(xc).sum())
    wsum = float(weight.sum())
    if denom <= 1e-12 or wsum <= 1e-12:
        return float('nan')
    num = float(xc @ weight @ xc)
    return float((len(x) / wsum) * (num / denom))


def _moran_test_map(values: np.ndarray, coords: np.ndarray, *, repeats: int = 1000, seed: int = 2024) -> dict:
    """对 116-ROI 脑图执行 Moran 空间自相关零模型检验（保留空间自相关的谱符号置换）。"""
    w = spatial_weight(coords)
    obs_i = _moran_i(values, w)
    # Compare against random spatial permutation for Moran's I significance
    rng = np.random.default_rng(seed)
    null_i = np.empty(repeats, dtype=np.float64)
    for k in range(repeats):
        null_i[k] = _moran_i(rng.permutation(values), w)
    p_moran = float((np.sum(null_i >= obs_i - 1e-12) + 1) / (repeats + 1))
    # Also compute Moran-preserving surrogate null for network F-ratio (organization beyond pure spatial smoothing!)
    surr, _ = moran_surrogates(values, coords, repeats=repeats, seed=seed)
    return {'moran_I': obs_i, 'moran_p': p_moran, 'surrogates': surr}


def _network_f_stat(values: np.ndarray, nets: np.ndarray) -> float:
    groups = [values[nets == n] for n in RSN_ORDER if np.any(nets == n)]
    if len(groups) < 2:
        return float('nan')
    return float(stats.f_oneway(*groups).statistic)


def _collect_stratified_anchors(
    loader,
    meta_df: pd.DataFrame,
    n_subjects: int = 32,
    seed: int = 20261225,
) -> tuple[np.ndarray, torch.Tensor, list[str]]:
    """从 test loader 抽取跨站点分层 n_subjects 人 × 完整 8 锚点张量 [N*8, 116, 1, 64]。"""
    all_sids = []
    batches = []
    for batch in loader:
        all_sids.extend(str(s) for s in batch['subj_id'])
        batches.append(batch)
    uniq = np.unique(np.asarray(all_sids, dtype=str))
    sel_idx = _stratified_subject_subset(uniq, meta_df, target_n=n_subjects, seed=seed)
    sel_subjs = uniq[sel_idx]
    sel_set = set(sel_subjs.tolist())

    xs, sids = [], []
    for batch in batches:
        x_t, _, mask_t, _, _ = forecast_batch(batch, torch.device('cpu'))
        for i, sid in enumerate(batch['subj_id']):
            s = str(sid)
            if s in sel_set:
                xs.append(x_t[i])
                sids.append(s)
    return sel_subjs, torch.stack(xs, dim=0), sids


def _relative_lag_cov_change(
    L0: torch.Tensor, s0: torch.Tensor, rz0: torch.Tensor, wz0: torch.Tensor, ru0: torch.Tensor, wu0: torch.Tensor,
    L1: torch.Tensor, s1: torch.Tensor, rz1: torch.Tensor, wz1: torch.Tensor, ru1: torch.Tensor, wu1: torch.Tensor,
) -> torch.Tensor:
    """计算跨 H 步平均滞后-1 协方差矩阵的相对 Frobenius 改变量 ||C1 - C0||_F / ||C0||_F ([B])。"""
    def _c1(L, s, rz, wz, ru, wu):
        kz = lag_kernel(rz, wz, 1)
        ku = lag_kernel(ru, wu, 1)
        shared = torch.matmul(L[:, :-1].float() * kz[:, None, None, :], L[:, 1:].float().transpose(-1, -2)).mean(dim=1)
        loc = (s[:, :-1].float() * s[:, 1:].float() * ku[:, None, :]).mean(dim=1)
        return shared + torch.diag_embed(loc)

    c0 = _c1(L0, s0, rz0, wz0, ru0, wu0)
    c1 = _c1(L1, s1, rz1, wz1, ru1, wu1)
    num = (c1 - c0).flatten(1).norm(dim=1)
    den = c0.flatten(1).norm(dim=1).clamp_min(1e-8)
    return num / den


def _extract_manifold_features(
    aux_cal: dict,
    nets: np.ndarray,
    b: int,
) -> tuple[np.ndarray, np.ndarray]:
    """从单次前向提取 Q4.2 双口径特征：9 维高信度主口径 与 17 维扩展口径。"""
    cov = _cov_from_aux(aux_cal, b)
    L = cov['L'].float()
    sigma = cov['sigma'].float()
    lr_v = L.square().sum(dim=-1)
    dg_v = sigma.square()
    svr_bf = (lr_v / (lr_v + dg_v).clamp_min(1e-12)).mean(dim=1).cpu().numpy()  # [B, 116]
    fz = cov['freq_z_hz'].float().cpu().numpy()                                 # [B, 8]
    rz = cov['rho_z'].float().cpu().numpy()                                     # [B, 8]
    dg_mean = dg_v.mean(dim=(1, 2)).cpu().numpy()

    net_svrs = np.column_stack([svr_bf[:, nets == n].mean(axis=1) for n in RSN_ORDER])  # [B, 7]
    f9 = np.column_stack([net_svrs, fz.mean(axis=1), rz.mean(axis=1)])                  # [B, 9]
    f17 = np.column_stack([net_svrs, fz, svr_bf.mean(axis=1), dg_mean])                 # [B, 17]
    return f9, f17


@torch.no_grad()
def fit_hc_train_manifolds(
    hc_model,
    cal_obj,
    hc_tr_loader,
    hc_tr_owner,
    hc_args,
    hc_bundle: dict,
    nets: np.ndarray,
    device: torch.device,
) -> dict:
    """严格仅在 HC-train 上拟合 Q4.2 双口径标准化 PCA 健康流形（9 维主口径 & 17 维扩展口径）。"""
    f9_list, f17_list = [], []
    for batch in tqdm(hc_tr_loader, desc='Q4.2-FitManifold[HC-train]', leave=False):
        x, _, _, _, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, hc_tr_owner, hc_args, hc_bundle, VIEW_DEMO, device)
        _, aux_raw = hc_model(x, condition=cond, num_samples=0, return_temporal_logits=True)
        aux_cal = cal_obj(aux_raw)
        f9, f17 = _extract_manifold_features(aux_cal, nets, x.shape[0])
        f9_list.append(f9)
        f17_list.append(f17)

    x9 = np.concatenate(f9_list, axis=0)
    x17 = np.concatenate(f17_list, axis=0)

    def _fit_one(arr: np.ndarray, n_comp: int) -> dict:
        mu = arr.mean(axis=0)
        sd = np.maximum(arr.std(axis=0), 1e-8)
        z = (arr - mu) / sd
        pca = PCA(n_components=min(n_comp, arr.shape[1])).fit(z)
        proj = pca.transform(z)
        pc_sd = np.maximum(proj.std(axis=0), 1e-8)
        return {
            'mean': mu, 'std': sd,
            'components': pca.components_,
            'pc_std': pc_sd,
            'explained_var': float(pca.explained_variance_ratio_.sum()),
        }

    return {
        '主口径_9维': _fit_one(x9, 6),
        '扩展口径_17维': _fit_one(x17, 10),
    }


def _manifold_distance(arr: np.ndarray, m_dict: dict) -> np.ndarray:
    """计算特征向量到 HC-train 标准化 PCA 流形中心的白化距离（[B]）。"""
    z = (arr - m_dict['mean']) / m_dict['std']
    proj = z @ m_dict['components'].T
    return np.sqrt(np.mean(np.square(proj / m_dict['pc_std']), axis=1))


@torch.no_grad()
def run_npi_116roi(
    model,
    cal_obj,
    x_all: torch.Tensor,
    sids_all: list[str],
    owner,
    margs,
    bundle: dict,
    view: str,
    device: torch.device,
    *,
    delta_sd: float = 0.02,
    desc: str = '',
) -> dict:
    """Part A：116-ROI 生理线性微扰（δ=±0.02 SD），输出三通道有向传播、镜像线性度与 8 锚点 ICC。"""
    n_tot = x_all.shape[0]
    bs = 128
    # Accumulate per-anchor Sender [N_tot, 116], Receiver [N_tot, 116], ΔC [N_tot, 116], ΔSVR [N_tot, 116]
    sender_mu = np.zeros((n_tot, 116), dtype=np.float32)
    receiver_mu = np.zeros((n_tot, 116), dtype=np.float32)
    dc_cal_arr = np.zeros((n_tot, 116), dtype=np.float32)
    dc_raw_arr = np.zeros((n_tot, 116), dtype=np.float32)
    dsvr_arr = np.zeros((n_tot, 116), dtype=np.float32)
    mirror_corrs = []
    ec_mu_sum = np.zeros((116, 116), dtype=np.float64)
    ec_dc_sum = np.zeros((116, 116), dtype=np.float64)

    for start in tqdm(range(0, n_tot, bs), desc=desc, leave=False):
        end = min(n_tot, start + bs)
        xb = x_all[start:end].to(device)
        b = end - start
        cond_b = mapped_cond({'subj_id': sids_all[start:end]}, owner, margs, bundle, view, device)
        mu0, aux0_raw = model(xb, condition=cond_b, num_samples=0, return_temporal_logits=True)
        mu0 = mu0.float()
        aux0_cal = cal_obj(aux0_raw)
        cov0_cal = _cov_from_aux(aux0_cal, b)
        cov0_raw = _cov_from_aux(aux0_raw, b)
        ns = aux0_raw['norm_stats']
        std_x = xb[:, :, 0, :].float().std(dim=-1).clamp_min(1e-5)  # [B, 116]

        lr0 = cov0_cal['L'].square().sum(dim=-1)
        dg0 = cov0_cal['sigma'].square()
        svr0 = (lr0 / (lr0 + dg0).clamp_min(1e-12)).mean(dim=(1, 2))  # [B]

        # Batch EC accumulator [B, 116_target, 116_source]
        ec_b = torch.zeros((b, 116, 116), device=device, dtype=torch.float32)

        with fixed_revin(model, ns):
            for j in range(116):
                step_j = delta_sd * std_x[:, j].unsqueeze(-1)  # [B, 1]
                # +delta
                xp = xb.clone()
                xp[:, j, 0, :] = xp[:, j, 0, :] + step_j
                mup, auxp_raw = model(xp, condition=cond_b, num_samples=0, return_temporal_logits=True)
                dmu_p = mup[:, :, :8].float() - mu0[:, :, :8]  # [B, 116, 8]
                # -delta
                xm = xb.clone()
                xm[:, j, 0, :] = xm[:, j, 0, :] - step_j
                mum, _ = model(xm, condition=cond_b, num_samples=0)
                dmu_m = mum[:, :, :8].float() - mu0[:, :, :8]

                # Mirror linearity correlation between +delta and -delta
                a_flat = dmu_p.reshape(b, -1)
                b_flat = (-dmu_m).reshape(b, -1)
                ac = a_flat - a_flat.mean(dim=1, keepdim=True)
                bc = b_flat - b_flat.mean(dim=1, keepdim=True)
                mcorr = (ac * bc).sum(dim=1) / (ac.norm(dim=1) * bc.norm(dim=1)).clamp_min(1e-8)
                mirror_corrs.append(mcorr.cpu().numpy())

                # Directed propagation intensity j -> i (short horizon H1-8)
                prop = 0.5 * (dmu_p.abs().mean(dim=-1) + dmu_m.abs().mean(dim=-1))  # [B, 116]
                ec_b[:, :, j] = prop

                # Covariance & V9 cross-horizon ΔC_{h,h+1} on +delta
                auxp_cal = cal_obj(auxp_raw)
                covp_cal = _cov_from_aux(auxp_cal, b)
                covp_raw = _cov_from_aux(auxp_raw, b)
                lrp = covp_cal['L'].square().sum(dim=-1)
                dgp = covp_cal['sigma'].square()
                svrp = (lrp / (lrp + dgp).clamp_min(1e-12)).mean(dim=(1, 2))
                dsvr_arr[start:end, j] = (svrp - svr0).abs().cpu().numpy()

                dc_c = _relative_lag_cov_change(
                    cov0_cal['L'], cov0_cal['sigma'], cov0_cal['rho_z'], cov0_cal['omega_z'], cov0_cal['rho_u'], cov0_cal['omega_u'],
                    covp_cal['L'], covp_cal['sigma'], covp_cal['rho_z'], covp_cal['omega_z'], covp_cal['rho_u'], covp_cal['omega_u'],
                )
                dc_r = _relative_lag_cov_change(
                    cov0_raw['L'], cov0_raw['sigma'], cov0_raw['rho_z'], cov0_raw['omega_z'], cov0_raw['rho_u'], cov0_raw['omega_u'],
                    covp_raw['L'], covp_raw['sigma'], covp_raw['rho_z'], covp_raw['omega_z'], covp_raw['rho_u'], covp_raw['omega_u'],
                )
                dc_cal_arr[start:end, j] = dc_c.cpu().numpy()
                dc_raw_arr[start:end, j] = dc_r.cpu().numpy()

                # Per-target ROI diagonal lag-1 cov sensitivity proxy for dual heatmap
                k0 = lag_kernel(cov0_cal['rho_u'], cov0_cal['omega_u'], 1)
                c0_diag = (cov0_cal['L'][:, :-1].float() * lag_kernel(cov0_cal['rho_z'], cov0_cal['omega_z'], 1)[:, None, None, :] * cov0_cal['L'][:, 1:].float()).sum(-1).mean(1) + (cov0_cal['sigma'][:, :-1] * cov0_cal['sigma'][:, 1:] * k0[:, None, :]).mean(1)
                c1_diag = (covp_cal['L'][:, :-1].float() * lag_kernel(covp_cal['rho_z'], covp_cal['omega_z'], 1)[:, None, None, :] * covp_cal['L'][:, 1:].float()).sum(-1).mean(1) + (covp_cal['sigma'][:, :-1] * covp_cal['sigma'][:, 1:] * k0[:, None, :]).mean(1)
                ec_dc_sum[:, j] += (c1_diag - c0_diag).abs().sum(dim=0).double().cpu().numpy()

        # Off-diagonal Sender (col mean) and Receiver (row mean)
        eye_m = torch.eye(116, device=device, dtype=torch.bool).unsqueeze(0)
        ec_off = ec_b.masked_fill(eye_m, 0.0)
        sender_mu[start:end] = (ec_off.sum(dim=1) / 115.0).cpu().numpy()
        receiver_mu[start:end] = (ec_off.sum(dim=2) / 115.0).cpu().numpy()
        ec_mu_sum += ec_b.sum(dim=0).double().cpu().numpy()

    s_arr = np.asarray(sids_all, dtype=str)
    uniq, send_cube = anchor_cube(s_arr, sender_mu)
    _, recv_cube = anchor_cube(s_arr, receiver_mu)
    _, dc_cube = anchor_cube(s_arr, dc_cal_arr)
    _, dc_raw_cube = anchor_cube(s_arr, dc_raw_arr)
    _, dsvr_cube = anchor_cube(s_arr, dsvr_arr)

    return {
        'subjects': uniq,
        'ec_mu_116': ec_mu_sum / float(n_tot),
        'ec_dc_116': ec_dc_sum / float(n_tot),
        'sender_cube': send_cube,         # [N, 8, 116]
        'receiver_cube': recv_cube,       # [N, 8, 116]
        'dc_cal_cube': dc_cube,           # [N, 8, 116]
        'dc_raw_cube': dc_raw_cube,       # [N, 8, 116]
        'dsvr_cube': dsvr_cube,           # [N, 8, 116]
        'mirror_corr_mean': float(np.mean(np.concatenate(mirror_corrs))),
    }


def _phase_quadrant_perturbation(x_roi: torch.Tensor, target_phase_rad: float, delta_sd: float = 0.5) -> torch.Tensor:
    """对单 ROI [B, 64] 施加严格等功率、末帧对齐目标象限相位的受控窄带 Slow-4 余弦微扰。"""
    b, k = x_roi.shape
    t = torch.arange(k, device=x_roi.device, dtype=torch.float32) - float(k - 1)  # ends at t=0
    # 0.045 Hz (Slow-4 center) cosine wave with exact phase at t=0, Gaussian envelope weighted toward end
    env = torch.exp(-0.5 * (t / 16.0).square())
    wave = torch.cos(2.0 * math.pi * 0.045 * (t * 2.0) + float(target_phase_rad)) * env
    wave = wave - wave.mean()
    wave = wave / wave.square().mean().sqrt().clamp_min(1e-8)  # unit RMS -> strictly equal power across all 4 quadrants!
    sd = x_roi.float().std(dim=-1, keepdim=True).clamp_min(1e-5)
    return (x_roi.float() + delta_sd * sd * wave.unsqueeze(0)).to(x_roi.dtype)


@torch.no_grad()
def run_multiscale_and_manifold_suite(
    hc_model,
    cal_obj,
    x_all: torch.Tensor,
    sids_all: list[str],
    owner,
    hc_args,
    hc_bundle: dict,
    atlas: pd.DataFrame,
    manifolds: dict,
    cohort: str,
    device: torch.device,
) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
    """Part B (Q4.1 多尺度三通道条件审计) + Q4.2 (面向 HC-train 流形方向投影与个体靶点边界)。"""
    nets = atlas['对应网络'].astype(str).to_numpy()
    names = atlas['micro命名'].astype(str).to_numpy()
    tr_sec = float(getattr(hc_args, 'tr_seconds', 2.0))
    n_tot = x_all.shape[0]
    bs = 128

    # Build 14 representative ROIs (2 per 7 networks) & 7 network hub ROIs (1 per network)
    rep_rois, hub_rois = [], []
    for net in RSN_ORDER:
        idxs = np.flatnonzero(nets == net)
        hub_rois.append((net, int(idxs[0]), str(names[idxs[0]])))
        rep_rois.append((net, int(idxs[0]), str(names[idxs[0]])))
        if len(idxs) > 1:
            rep_rois.append((net, int(idxs[len(idxs) // 2]), str(names[idxs[len(idxs) // 2]])))

    # Condition list: (cond_id, category, subtype, target_label, dose, apply_fn, in_q42)
    conditions = []
    # 1. ROI shifts (14 × 4 = 56)
    for net, ridx, rname in rep_rois:
        for d in DOSES:
            conditions.append((
                f'ROI::{rname}::shift::{d:+.1f}', 'ROI_平移缩放', 'shift', f'{net}:{rname}', d,
                lambda x, std, ri=ridx, dv=d: _apply_roi_shift(x, std, [ri], dv),
                False,
            ))
    # 2. 7-Network multi-dose shift & scale (7 × 2 × 4 = 56)
    for net in RSN_ORDER:
        idxs = np.flatnonzero(nets == net).tolist()
        for kind in ('shift', 'scale'):
            for d in DOSES:
                conditions.append((
                    f'NET::{net}::{kind}::{d:+.1f}', '七网络_多剂量', kind, net, d,
                    (lambda x, std, ix=idxs, dv=d: _apply_roi_shift(x, std, ix, dv))
                    if kind == 'shift' else
                    (lambda x, std, ix=idxs, dv=d: _apply_roi_scale(x, ix, dv)),
                    True,
                ))
    # 3. Band-selective Slow-5 / Slow-4 scale + Phase shuffle (9)
    for bname, flo, fhi in (('Slow-5', 0.010, 0.027), ('Slow-4', 0.027, 0.073)):
        for d in DOSES:
            conditions.append((
                f'BAND::{bname}::scale::{d:+.1f}', '频带选择性', f'{bname}_scale', bname, d,
                lambda x, std, fl=flo, fh=fhi, dv=d: _apply_band_scale(x, fl, fh, dv, tr_sec),
                True,
            ))
    conditions.append((
        'BAND::全频段::phase_shuffle::0.0', '频带选择性', 'phase_shuffle', '全脑相位打乱', 0.0,
        lambda x, std: _apply_phase_shuffle(x),
        True,
    ))
    # 4. 4-Quadrant equal-power Hilbert phase gating (7 hubs × 4 = 28)
    for net, ridx, rname in hub_rois:
        for qlbl, qrad in PHASE_QUADRANTS:
            conditions.append((
                f'PHASE::{net}_{rname}::{qlbl}', '四象限受控相位', qlbl, f'{net}:{rname}', 0.5,
                lambda x, std, ri=ridx, qr=qrad: _apply_phase_quad(x, ri, qr, 0.5),
                True,
            ))

    n_cond = len(conditions)
    # Per-anchor storage [N_tot, n_cond]
    dmu_arr = np.zeros((n_tot, n_cond), dtype=np.float32)
    dfc_arr = np.zeros((n_tot, n_cond), dtype=np.float32)
    dpsd_arr = np.zeros((n_tot, n_cond), dtype=np.float32)
    dtr_arr = np.zeros((n_tot, n_cond), dtype=np.float32)
    dsvr_arr = np.zeros((n_tot, n_cond), dtype=np.float32)
    dc_arr = np.zeros((n_tot, n_cond), dtype=np.float32)
    ds5_out = np.zeros((n_tot, n_cond), dtype=np.float32)
    ds4_out = np.zeros((n_tot, n_cond), dtype=np.float32)

    q42_idx = [ci for ci, c in enumerate(conditions) if c[6]]
    dd9_arr = np.zeros((n_tot, len(q42_idx)), dtype=np.float32)
    dd17_arr = np.zeros((n_tot, len(q42_idx)), dtype=np.float32)
    q42_map = {ci: pos for pos, ci in enumerate(q42_idx)}

    iu = _get_triu_indices(116, device)
    freqs_32 = torch.fft.rfftfreq(32, d=tr_sec, device=device)
    s5_sel = (freqs_32 >= 0.010) & (freqs_32 < 0.027)
    s4_sel = (freqs_32 >= 0.027) & (freqs_32 < 0.073)

    for start in tqdm(range(0, n_tot, bs), desc=f'Q4.1B+Q4.2[{cohort}]', leave=False):
        end = min(n_tot, start + bs)
        xb = x_all[start:end].to(device)
        b = end - start
        cond_b = mapped_cond({'subj_id': sids_all[start:end]}, owner, hc_args, hc_bundle, VIEW_DEMO, device)
        mu0, aux0_raw = hc_model(xb, condition=cond_b, num_samples=0, return_temporal_logits=True)
        mu0 = mu0.float()
        aux0_cal = cal_obj(aux0_raw)
        cov0 = _cov_from_aux(aux0_cal, b)
        ns = aux0_raw['norm_stats']
        std_x = xb[:, :, 0, :].float().std(dim=-1, keepdim=True).clamp_min(1e-5)

        fc0 = correlation_matrix(mu0)[:, iu[0], iu[1]]
        psd0 = torch.fft.rfft(mu0 - mu0.mean(dim=-1, keepdim=True), dim=-1, norm='ortho').abs().square()
        s5_0 = psd0[..., s5_sel].sum(dim=-1).mean(dim=-1)
        s4_0 = psd0[..., s4_sel].sum(dim=-1).mean(dim=-1)
        lr0 = cov0['L'].square().sum(dim=-1)
        dg0 = cov0['sigma'].square()
        tr0 = (lr0 + dg0).mean(dim=(1, 2))
        svr0 = (lr0 / (lr0 + dg0).clamp_min(1e-12)).mean(dim=(1, 2))

        f9_0, f17_0 = _extract_manifold_features(aux0_cal, nets, b)
        d9_0 = _manifold_distance(f9_0, manifolds['主口径_9维'])
        d17_0 = _manifold_distance(f17_0, manifolds['扩展口径_17维'])

        with fixed_revin(hc_model, ns):
            for ci, (_, _, _, _, _, fn, in_q42) in enumerate(conditions):
                xp = fn(xb, std_x)
                mup, auxp_raw = hc_model(xp, condition=cond_b, num_samples=0, return_temporal_logits=True)
                mup = mup.float()
                auxp_cal = cal_obj(auxp_raw)
                covp = _cov_from_aux(auxp_cal, b)

                dmu_arr[start:end, ci] = (mup[:, :, :8] - mu0[:, :, :8]).abs().mean(dim=(1, 2)).cpu().numpy()
                fcp = correlation_matrix(mup)[:, iu[0], iu[1]]
                dfc_arr[start:end, ci] = (fcp - fc0).abs().mean(dim=-1).cpu().numpy()
                psdp = torch.fft.rfft(mup - mup.mean(dim=-1, keepdim=True), dim=-1, norm='ortho').abs().square()
                dpsd_arr[start:end, ci] = (psdp[..., 1:] - psd0[..., 1:]).abs().mean(dim=(1, 2)).cpu().numpy()
                ds5_out[start:end, ci] = (psdp[..., s5_sel].sum(dim=-1).mean(dim=-1) - s5_0).cpu().numpy()
                ds4_out[start:end, ci] = (psdp[..., s4_sel].sum(dim=-1).mean(dim=-1) - s4_0).cpu().numpy()

                lrp = covp['L'].square().sum(dim=-1)
                dgp = covp['sigma'].square()
                trp = (lrp + dgp).mean(dim=(1, 2))
                svrp = (lrp / (lrp + dgp).clamp_min(1e-12)).mean(dim=(1, 2))
                dtr_arr[start:end, ci] = ((trp - tr0) / tr0.clamp_min(1e-8)).cpu().numpy()
                dsvr_arr[start:end, ci] = (svrp - svr0).cpu().numpy()
                dc_arr[start:end, ci] = _relative_lag_cov_change(
                    cov0['L'], cov0['sigma'], cov0['rho_z'], cov0['omega_z'], cov0['rho_u'], cov0['omega_u'],
                    covp['L'], covp['sigma'], covp['rho_z'], covp['omega_z'], covp['rho_u'], covp['omega_u'],
                ).cpu().numpy()

                if in_q42:
                    pos = q42_map[ci]
                    f9_p, f17_p = _extract_manifold_features(auxp_cal, nets, b)
                    dd9_arr[start:end, pos] = (d9_0 - _manifold_distance(f9_p, manifolds['主口径_9维'])).astype(np.float32)
                    dd17_arr[start:end, pos] = (d17_0 - _manifold_distance(f17_p, manifolds['扩展口径_17维'])).astype(np.float32)

    # Aggregate 8-anchor cubes & compute ICC, monotonicity & Q4.2 target reproducibility
    s_arr = np.asarray(sids_all, dtype=str)
    uniq, c_dmu = anchor_cube(s_arr, dmu_arr)
    _, c_dfc = anchor_cube(s_arr, dfc_arr)
    _, c_dpsd = anchor_cube(s_arr, dpsd_arr)
    _, c_dtr = anchor_cube(s_arr, dtr_arr)
    _, c_dsvr = anchor_cube(s_arr, dsvr_arr)
    _, c_dc = anchor_cube(s_arr, dc_arr)
    _, c_s5 = anchor_cube(s_arr, ds5_out)
    _, c_s4 = anchor_cube(s_arr, ds4_out)

    icc_dmu = icc_absolute(c_dmu)
    icc_dtr = icc_absolute(c_dtr)
    icc_dsvr = icc_absolute(c_dsvr)
    icc_dc = icc_absolute(c_dc)

    q41_rows = []
    for ci, (cid, cat, sub, tgt_lbl, dose, _, _) in enumerate(conditions):
        q41_rows.append({
            '队列': cohort, '条件ID': cid, '扰动大类': cat, '扰动类型': sub, '目标': tgt_lbl, '剂量': dose,
            '被试数': int(len(uniq)),
            '均值通道_Δmu均值': float(np.nanmean(c_dmu[:, :, ci])),
            '均值通道_Δmu_ICC': float(icc_dmu[ci]),
            '均值通道_ΔFC均值': float(np.nanmean(c_dfc[:, :, ci])),
            '均值通道_ΔPSD均值': float(np.nanmean(c_dpsd[:, :, ci])),
            '协方差通道_ΔtrΣ相对均值': float(np.nanmean(c_dtr[:, :, ci])),
            '协方差通道_ΔtrΣ_ICC': float(icc_dtr[ci]),
            '协方差通道_ΔSVR均值': float(np.nanmean(c_dsvr[:, :, ci])),
            '协方差通道_ΔSVR_ICC': float(icc_dsvr[ci]),
            '跨时距通道_ΔC相对均值': float(np.nanmean(c_dc[:, :, ci])),
            '跨时距通道_ΔC_ICC': float(icc_dc[ci]),
            '输出Slow5功率变化': float(np.nanmean(c_s5[:, :, ci])),
            '输出Slow4功率变化': float(np.nanmean(c_s4[:, :, ci])),
        })

    # Q4.2 manifold summary + per-condition rows
    _, c_dd9 = anchor_cube(s_arr, dd9_arr)
    _, c_dd17 = anchor_cube(s_arr, dd17_arr)
    icc_dd9 = icc_absolute(c_dd9)
    icc_dd17 = icc_absolute(c_dd17)

    q42_rows = []
    for cal_lbl, c_dd, icc_dd, exp_v in (
        ('主口径_9维高信度流形', c_dd9, icc_dd9, manifolds['主口径_9维']['explained_var']),
        ('扩展口径_17维流形', c_dd17, icc_dd17, manifolds['扩展口径_17维']['explained_var']),
    ):
        # Individual Top-1 target split-half match (first 4 anchors vs last 4 anchors)
        m_early = np.nanmean(c_dd[:, :4, :], axis=1)  # [N, U]
        m_late = np.nanmean(c_dd[:, 4:, :], axis=1)
        top1_match = float(np.mean(np.argmax(m_early, axis=1) == np.argmax(m_late, axis=1)))
        for pos, ci in enumerate(q42_idx):
            cid, cat, sub, tgt_lbl, dose, _, _ = conditions[ci]
            subj_dd = np.nanmean(c_dd[:, :, pos], axis=1)
            mean_v = float(np.nanmean(subj_dd))
            sd_v = float(np.nanstd(subj_dd, ddof=1))
            half_ci = float(stats.t.ppf(0.975, len(subj_dd) - 1) * sd_v / math.sqrt(len(subj_dd)))
            q42_rows.append({
                '队列': cohort, '流形口径': cal_lbl, '解释方差': exp_v,
                '条件ID': cid, '扰动大类': cat, '目标': tgt_lbl, '剂量': dose,
                '被试数': int(len(uniq)),
                '平均ΔD': mean_v, 'ΔD_SD': sd_v, 'ΔD_95CI下限': mean_v - half_ci, 'ΔD_95CI上限': mean_v + half_ci,
                '正向拉近比例': float(np.mean(subj_dd > 0.0)),
                'ΔD_ICC': float(icc_dd[pos]),
                '通过ICC门槛': bool(np.isfinite(icc_dd[pos]) and icc_dd[pos] >= 0.5),
                '个体Top1靶点折半重现率': top1_match,
                '随机机会': 1.0 / len(q42_idx),
            })

    cache_part = {
        f'{cohort}__icc_dmu': icc_dmu.astype(np.float32),
        f'{cohort}__icc_dc': icc_dc.astype(np.float32),
        f'{cohort}__icc_dtr': icc_dtr.astype(np.float32),
        f'{cohort}__cond_cats': np.asarray([c[1] for c in conditions], dtype=str),
    }
    return q41_rows, q42_rows, cache_part


def _apply_roi_shift(x: torch.Tensor, std: torch.Tensor, idxs: list[int], delta: float) -> torch.Tensor:
    xp = x.clone()
    xp[:, idxs, 0, :] = xp[:, idxs, 0, :] + float(delta) * std[:, idxs, :]
    return xp


def _apply_roi_scale(x: torch.Tensor, idxs: list[int], delta: float) -> torch.Tensor:
    # delta in {-1, -0.5, +0.5, +1} -> scale factor in {0.5, 0.75, 1.25, 1.5}
    factor = 1.0 + 0.5 * float(delta)
    xp = x.clone()
    seg = xp[:, idxs, 0, :]
    mu = seg.mean(dim=-1, keepdim=True)
    xp[:, idxs, 0, :] = mu + factor * (seg - mu)
    return xp


def _apply_band_scale(x: torch.Tensor, flo: float, fhi: float, delta: float, tr: float) -> torch.Tensor:
    factor = 0.5 * float(delta)  # additive scale delta_band = factor * x_band
    xp = x.clone()
    band = _band_filter_history(xp[:, :, 0, :], flo, fhi, tr=tr, keep_band=True)
    xp[:, :, 0, :] = xp[:, :, 0, :] + factor * band
    return xp


def _apply_phase_shuffle(x: torch.Tensor) -> torch.Tensor:
    xp = x.clone()
    xg = xp[:, :, 0, :].float()
    mu = xg.mean(dim=-1, keepdim=True)
    spec = torch.fft.rfft(xg - mu, dim=-1)
    gen = torch.Generator(device=x.device).manual_seed(20261225)
    rand_phi = torch.rand(spec.shape, device=x.device, generator=gen) * (2.0 * math.pi)
    rand_phi[..., 0] = 0.0
    if xg.shape[-1] % 2 == 0:
        rand_phi[..., -1] = 0.0
    shuf = torch.fft.irfft(spec.abs() * torch.exp(1j * rand_phi), n=xg.shape[-1], dim=-1) + mu
    xp[:, :, 0, :] = shuf.to(xp.dtype)
    return xp


def _apply_phase_quad(x: torch.Tensor, ridx: int, qrad: float, delta_sd: float) -> torch.Tensor:
    xp = x.clone()
    xp[:, ridx, 0, :] = _phase_quadrant_perturbation(xp[:, ridx, 0, :], qrad, delta_sd=delta_sd)
    return xp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hc_ckpt', default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--cal_ref', default='checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json')
    parser.add_argument('--data_root', default=os.environ.get('DATA_ROOT', str(default_data_root())))
    parser.add_argument('--out_dir', type=Path, default=Path('results/局域复振子校准可解释性分析'))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--n_subjects', type=int, default=32)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tables = args.out_dir / '表格'
    notes = args.out_dir / '说明'
    inter = args.out_dir / '中间产物'
    for d in (tables, notes, inter):
        d.mkdir(parents=True, exist_ok=True)

    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    nets = atlas['对应网络'].astype(str).to_numpy()
    coords, aal_map_path = aal_coordinates(atlas)
    meta_df = load_subject_metadata(Path(args.data_root))

    hc_sha = sha256_file(Path(args.hc_ckpt))
    mdd_sha = sha256_file(Path(args.mdd_ckpt))
    hc_model, hc_args, hc_bundle, _ = _load_prob_checkpoint(args.hc_ckpt, device)
    mdd_model, mdd_args, mdd_bundle, _ = _load_prob_checkpoint(args.mdd_ckpt, device)

    hc_tr_loader, hc_tr_owner, hc_split_h = _build_split_loader(hc_args, hc_bundle, 'train', args.data_root)
    hc_te_loader, hc_te_owner, _ = _build_cohort_loader_for_ckpt(hc_args, hc_bundle, 'test', args.data_root)
    mdd_te_loader, mdd_te_owner, mdd_split_h = _build_cohort_loader_for_ckpt(mdd_args, mdd_bundle, 'test', args.data_root)

    hc_cal = load_shared_damping_reference(
        args.cal_ref, ref_key='HC-train', alpha=0.0, enabled=True,
        model=hc_model, expected_sha256=hc_sha, expected_split_hash=hc_split_h,
    ).to(device)
    mdd_cal = load_shared_damping_reference(
        args.cal_ref, ref_key='MDD-train', alpha=0.0, enabled=True,
        model=mdd_model, expected_sha256=mdd_sha, expected_split_hash=mdd_split_h,
    ).to(device)

    # Stratified 32 HC + 32 MDD × 8 anchors
    hc_subjs, x_hc, sids_hc = _collect_stratified_anchors(hc_te_loader, meta_df, n_subjects=args.n_subjects, seed=20261225)
    md_subjs, x_md, sids_md = _collect_stratified_anchors(mdd_te_loader, meta_df, n_subjects=args.n_subjects, seed=20261225)

    # ── Part A: 116-ROI NPI impulse audit (HC weight on HC & MDD + MDD weight on MDD for cross-weight check)
    npi_hc_on_hc = run_npi_116roi(hc_model, hc_cal, x_hc, sids_hc, hc_te_owner, hc_args, hc_bundle, VIEW_DEMO, device, desc='Q4.1A-NPI[HCw->HC]')
    npi_hc_on_md = run_npi_116roi(hc_model, hc_cal, x_md, sids_md, mdd_te_owner, hc_args, hc_bundle, VIEW_DEMO, device, desc='Q4.1A-NPI[HCw->MDD]')
    npi_md_on_md = run_npi_116roi(mdd_model, mdd_cal, x_md, sids_md, mdd_te_owner, mdd_args, mdd_bundle, VIEW_FULL, device, desc='Q4.1A-NPI[MDDw->MDD]')

    # Organize Part A metrics: Moran null, within-vs-between network ratio, cross-weight rho, ICC, MDD vs HC test
    org_rows = []
    same_net = (nets[:, None] == nets[None, :]) & (~np.eye(116, dtype=bool))
    diff_net = (nets[:, None] != nets[None, :])
    for lbl, pack in (
        ('HC权重_HC队列', npi_hc_on_hc),
        ('HC权重_MDD队列', npi_hc_on_md),
        ('MDD权重_MDD队列', npi_md_on_md),
    ):
        ec_mu = pack['ec_mu_116']
        ec_dc = pack['ec_dc_116']
        recv_map = pack['receiver_cube'].mean(axis=(0, 1))
        send_map = pack['sender_cube'].mean(axis=(0, 1))
        recv_icc = icc_absolute(pack['receiver_cube'])
        send_icc = icc_absolute(pack['sender_cube'])
        dc_icc = icc_absolute(pack['dc_cal_cube'])
        dc_raw_icc = icc_absolute(pack['dc_raw_cube'])

        m_recv = _moran_test_map(recv_map, coords, repeats=1000, seed=2024)
        obs_f = _network_f_stat(recv_map, nets)
        surr_f = np.array([_network_f_stat(m_recv['surrogates'][k], nets) for k in range(1000)])
        p_net_moran = float((np.sum(surr_f >= obs_f - 1e-12) + 1) / 1001)

        w_in, w_out = float(ec_mu[same_net].mean()), float(ec_mu[diff_net].mean())
        dc_in, dc_out = float(ec_dc[same_net].mean()), float(ec_dc[diff_net].mean())
        org_rows.append({
            '场景': lbl, '被试数': int(len(pack['subjects'])),
            '镜像线性度相关': pack['mirror_corr_mean'],
            '均值网内传播': w_in, '均值网间传播': w_out, '均值网内外比值': w_in / max(w_out, 1e-12),
            '跨时距网内响应': dc_in, '跨时距网间响应': dc_out, '跨时距网内外比值': dc_in / max(dc_out, 1e-12),
            'Receiver_Moran_I': m_recv['moran_I'], 'Receiver_Moran_p': m_recv['moran_p'],
            'Receiver_7网F统计量': obs_f, 'Receiver_Moran零模型网络p': p_net_moran,
            'Receiver_ICC中位': float(np.nanmedian(recv_icc)), 'Receiver_ICC通过率': float(np.mean(recv_icc >= 0.5)),
            'Sender_ICC中位': float(np.nanmedian(send_icc)), 'Sender_ICC通过率': float(np.mean(send_icc >= 0.5)),
            'ΔC校准_ICC中位': float(np.nanmedian(dc_icc)), 'ΔC校准_ICC通过率': float(np.mean(dc_icc >= 0.5)),
            'ΔC未校准_ICC中位': float(np.nanmedian(dc_raw_icc)), 'ΔC未校准_ICC通过率': float(np.mean(dc_raw_icc >= 0.5)),
        })

    # Cross-weight spatial topology consistency & HC vs MDD Receiver group test (under frozen HC weight)
    cross_w_recv_rho = float(stats.spearmanr(
        npi_hc_on_md['receiver_cube'].mean(axis=(0, 1)),
        npi_md_on_md['receiver_cube'].mean(axis=(0, 1)),
    )[0])
    cross_w_ec_rho = float(stats.spearmanr(
        npi_hc_on_md['ec_mu_116'][~np.eye(116, dtype=bool)],
        npi_md_on_md['ec_mu_116'][~np.eye(116, dtype=bool)],
    )[0])
    m_hc_sub = align_subject_metadata(npi_hc_on_hc['subjects'].tolist(), meta_df, strict=True)
    m_md_sub = align_subject_metadata(npi_hc_on_md['subjects'].tolist(), meta_df, strict=True)
    m_comb = pd.concat([m_hc_sub, m_md_sub], ignore_index=True)
    g_comb = np.concatenate([np.zeros(len(m_hc_sub)), np.ones(len(m_md_sub))])
    recv_global = np.concatenate([
        npi_hc_on_hc['receiver_cube'].mean(axis=(1, 2)),
        npi_hc_on_md['receiver_cube'].mean(axis=(1, 2)),
    ])
    des_c = build_nuisance_design(
        m_comb['Age'].to_numpy(float), m_comb['Sex'].to_numpy(float),
        m_comb['Site_ID'].astype(str).to_numpy(), fd=m_comb['Mean_FD_Jenkinson'].to_numpy(float),
    )
    ok_c = np.isfinite(des_c).all(axis=1) & np.isfinite(recv_global)
    perm_recv = site_permutation(g_comb[ok_c], recv_global[ok_c], des_c[ok_c],
                                 m_comb['Site_ID'].astype(str).to_numpy()[ok_c], permutations=5000, seed=2024)

    # ── Part B & Q4.2: Fit HC-train manifold & run 149-condition suite on HC & MDD ──
    manifolds = fit_hc_train_manifolds(hc_model, hc_cal, hc_tr_loader, hc_tr_owner, hc_args, hc_bundle, nets, device)
    q41_hc, q42_hc, c_hc = run_multiscale_and_manifold_suite(
        hc_model, hc_cal, x_hc, sids_hc, hc_te_owner, hc_args, hc_bundle, atlas, manifolds, 'HC', device
    )
    q41_md, q42_md, c_md = run_multiscale_and_manifold_suite(
        hc_model, hc_cal, x_md, sids_md, mdd_te_owner, hc_args, hc_bundle, atlas, manifolds, 'MDD', device
    )

    df_q41 = pd.DataFrame(q41_hc + q41_md)
    df_q42 = pd.DataFrame(q42_hc + q42_md)

    # Compute 7-network × 7-network directed matrix for Fig 4(b) ring diagram
    net_mat_hc = np.zeros((7, 7), dtype=np.float64)
    net_mat_md = np.zeros((7, 7), dtype=np.float64)
    for i_n, n_tgt in enumerate(RSN_ORDER):
        for j_n, n_src in enumerate(RSN_ORDER):
            m_t = (nets == n_tgt)
            m_s = (nets == n_src)
            net_mat_hc[i_n, j_n] = float(npi_hc_on_hc['ec_mu_116'][np.ix_(m_t, m_s)].mean())
            net_mat_md[i_n, j_n] = float(npi_hc_on_md['ec_mu_116'][np.ix_(m_t, m_s)].mean())

    # Dose monotonicity & phase quadrant Friedman test summary
    mono_rows = []
    for cohort in ('HC', 'MDD'):
        sub_c = df_q41[df_q41['队列'] == cohort]
        # Network shift & scale dose monotonicity
        for cat_n in ('ROI_平移缩放', '七网络_多剂量', '频带选择性'):
            sc = sub_c[(sub_c['扰动大类'] == cat_n) & (sub_c['扰动类型'] != 'phase_shuffle')]
            rhos = []
            for (_, grp) in sc.groupby(['扰动类型', '目标']):
                if len(grp) == 4:
                    g_s = grp.sort_values('剂量')
                    # Response magnitude increases with |dose| or signed shift monotonically? Check |dose| vs Δmu and dose vs signed Slow power!
                    r = abs(float(stats.spearmanr(np.abs(g_s['剂量']), g_s['均值通道_Δmu均值'])[0]))
                    if np.isfinite(r):
                        rhos.append(r)
            mono_rows.append({
                '队列': cohort, '类别': cat_n,
                '条件数': int(len(sc)),
                '剂量绝对单调|rho|均值': float(np.mean(rhos)) if rhos else np.nan,
                'Δmu_ICC中位': float(sc['均值通道_Δmu_ICC'].median()),
                'Δmu_ICC通过率': float((sc['均值通道_Δmu_ICC'] >= 0.5).mean()),
                'ΔtrΣ_ICC中位': float(sc['协方差通道_ΔtrΣ_ICC'].median()),
                'ΔtrΣ_ICC通过率': float((sc['协方差通道_ΔtrΣ_ICC'] >= 0.5).mean()),
                'ΔC_ICC中位': float(sc['跨时距通道_ΔC_ICC'].median()),
                'ΔC_ICC通过率': float((sc['跨时距通道_ΔC_ICC'] >= 0.5).mean()),
            })
        # Phase quadrant summary
        sp = sub_c[sub_c['扰动大类'] == '四象限受控相位']
        q_means = {ql: float(sp[sp['扰动类型'] == ql]['均值通道_Δmu均值'].mean()) for ql, _ in PHASE_QUADRANTS}
        piv = sp.pivot_table(index='目标', columns='扰动类型', values='均值通道_Δmu均值').dropna()
        fr_p = float(stats.friedmanchisquare(*[piv[ql].to_numpy() for ql, _ in PHASE_QUADRANTS]).pvalue) if len(piv) >= 3 else np.nan
        mono_rows.append({
            '队列': cohort, '类别': '四象限受控相位',
            '条件数': int(len(sp)),
            '剂量绝对单调|rho|均值': fr_p,  # store Friedman p here & clarify in JSON/report
            'Δmu_ICC中位': float(sp['均值通道_Δmu_ICC'].median()),
            'Δmu_ICC通过率': float((sp['均值通道_Δmu_ICC'] >= 0.5).mean()),
            'ΔtrΣ_ICC中位': float(sp['协方差通道_ΔtrΣ_ICC'].median()),
            'ΔtrΣ_ICC通过率': float((sp['协方差通道_ΔtrΣ_ICC'] >= 0.5).mean()),
            'ΔC_ICC中位': float(sp['跨时距通道_ΔC_ICC'].median()),
            'ΔC_ICC通过率': float((sp['跨时距通道_ΔC_ICC'] >= 0.5).mean()),
        })

    pd.DataFrame(org_rows).to_csv(tables / 'Q4_三通道多尺度扰动组织与Moran检验.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(mono_rows).to_csv(tables / 'Q4_三十二站点扩样ICC与剂量单调性.csv', index=False, encoding='utf-8-sig')
    df_q41.to_csv(tables / 'Q4_逐条件三通道扰动明细.csv', index=False, encoding='utf-8-sig')
    df_q42.to_csv(tables / 'Q4_常模流形方向投影与靶点边界.csv', index=False, encoding='utf-8-sig')

    q4_cache = {
        'ec_mu_hc_116': npi_hc_on_hc['ec_mu_116'].astype(np.float32),
        'ec_dc_hc_116': npi_hc_on_hc['ec_dc_116'].astype(np.float32),
        'ec_mu_mdd_116': npi_hc_on_md['ec_mu_116'].astype(np.float32),
        'net_mat_hc_7x7': net_mat_hc.astype(np.float32),
        'net_mat_mdd_7x7': net_mat_md.astype(np.float32),
        'recv_hc_116': npi_hc_on_hc['receiver_cube'].mean(axis=(0, 1)).astype(np.float32),
        'recv_mdd_116': npi_hc_on_md['receiver_cube'].mean(axis=(0, 1)).astype(np.float32),
        'roi_networks': nets.astype(str),
        **c_hc, **c_md,
    }
    np.savez_compressed(inter / 'Q4_绘图缓存.npz', **q4_cache)

    q4_meta = {
        'n_subjects_per_cohort': int(args.n_subjects),
        'hc_sites_covered': int(m_hc_sub['Site_ID'].nunique()),
        'mdd_sites_covered': int(m_md_sub['Site_ID'].nunique()),
        'cross_weight_receiver_spearman': cross_w_recv_rho,
        'cross_weight_ec_spearman': cross_w_ec_rho,
        'mdd_vs_hc_global_receiver_r': float(perm_recv['r'][0]),
        'mdd_vs_hc_global_receiver_p': float(perm_recv['p'][0]),
        'manifolds': {k: {'explained_var': v['explained_var'], 'dim': int(v['components'].shape[0])} for k, v in manifolds.items()},
    }
    (notes / 'Q4_扰动审计摘要.json').write_text(json.dumps(q4_meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Q4 multiscale perturbation audit complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
