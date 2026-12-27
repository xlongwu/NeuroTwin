# coding=utf-8
"""Q2 个体动力学特异性与本人预测价值审计模块。

严格遵循《脑动力学四大科学问题可解释性分析方案》第四节 Q2：
  1. 严格非重叠 96-TR 独立双视图（核验首尾锚点 cutoff 差值 >= 96 TR，主检索仅纳入无重叠被试并报告人数；
     另作 8 锚点折半以便与旧结果对照），同步评估校准前缀尺度、历史窗口尺度、人口学与原始历史 FC 参照；
  2. 同人 vs 同站点匹配异人相似度矩阵（Mean FC32、Sample FC32、单帧 Σ_h、低秩载荷投影 P_h=U_h U_h^T、
     跨时距 C_lag1/C_lag2），报告同站点 I_diff、Top-1 与 1,000 次站点内置换零分布；
  3. 预注册协变量匹配（同站点、年龄、性别、头动最接近的前 K=3 供体，匹配在查看未来前完成），
     固定接收者历史、条件均值与真实未来，分别用“匹配他人”与“训练集群体均值”替换空间载荷 L_h、
     对角尺度 σ_h、共享振子 (ρ_z, ω_z) 及整组联合替换，另做静态局域核群体消融；
     以留出 lag 成对负对数似然优势为主，辅以未来 FC32 与 Energy Score，检验个体信息的预测价值；
  4. 统一冻结 HC 权重 + hc3 共享人口学复核（排除 MDD 临床条件捷径），输出 8 锚点 ICC(2,1) 与 95% CI。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import torch
from tqdm import tqdm

from analysis.aal_atlas import load_analysis_atlas
from analysis.local_osc_individuality_audit import (
    _cov_upper_vec,
    _lag_cov_upper,
    _subspace_proj_upper,
    _trait_state_icc_boot,
)
from analysis.metadata_registry import align_subject_metadata, load_subject_metadata
from analysis.multiscale_interaction_audit import _boot_ci_mean, _fc_upper_pcc, _paired_stats
from analysis.pathology_dynamics import anchor_cube, fc_edges
from analysis.prob_eval import _bh_fdr, _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from analysis.shared_damping_train_ref import _build_split_loader
from analysis.shared_damping_val_scan import FIT_LAGS, HELD_OUT_LAGS, _cov_from_aux
from analysis.temporal_coupling_utils import ALL_LAGS, VIEW_DEMO, VIEW_FULL, mapped_cond, sha256_file
from main import forecast_batch
from model import default_data_root
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from models.temporal_calibration import load_shared_damping_reference
from train.paired_horizon import paired_horizon_log_scores
from train.prob_losses import energy_score_per_horizon


def _energy_score_anchor(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """对 [B, S, F, H] 采样与 [B, F, H] 目标计算逐锚点平均 Energy Score ([B])。"""
    return energy_score_per_horizon(samples.float(), target.float()).mean(dim=-1)


def _within_site_fingerprint(
    a_in: np.ndarray,
    b_in: np.ndarray,
    sites: np.ndarray,
    *,
    n_perm: int = 1000,
    seed: int = 20261226,
) -> dict:
    """两视图 [N, D] 双向检索：报告整体与同站点 I_diff、Top-1 及 1,000 次站点内置换零分布。"""
    a = np.asarray(a_in, dtype=np.float64).copy()
    b = np.asarray(b_in, dtype=np.float64).copy()
    s_arr = np.asarray(sites, dtype=str)
    ok = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    a, b, s_arr = a[ok], b[ok], s_arr[ok]
    n = len(a)
    if n < 3:
        return {
            '有效人数': n, 'Top1_全集': np.nan, 'Top1_同站点': np.nan,
            '自相似度': np.nan, '全集异人相似度': np.nan, '同站点异人相似度': np.nan,
            'I_diff_全集': np.nan, 'I_diff_同站点': np.nan, 'I_diff_同站点CI下': np.nan, 'I_diff_同站点CI上': np.nan,
            '站点内置换I_diff_95分位': np.nan, 'p_perm_site': np.nan,
            'sim_matrix': np.zeros((0, 0), dtype=np.float32), 'sites_ordered': np.array([], dtype=str),
        }

    # Row-standardize safely; constant vectors carry zero distinguishing signal
    a_c = a - a.mean(axis=1, keepdims=True)
    b_c = b - b.mean(axis=1, keepdims=True)
    na = np.linalg.norm(a_c, axis=1, keepdims=True)
    nb = np.linalg.norm(b_c, axis=1, keepdims=True)
    a_n = np.divide(a_c, na, out=np.zeros_like(a_c), where=na > 1e-12)
    b_n = np.divide(b_c, nb, out=np.zeros_like(b_c), where=nb > 1e-12)
    sim = a_n @ b_n.T  # [N, N]

    def _top1(m: np.ndarray) -> float:
        tied = np.isclose(m, m.max(axis=1, keepdims=True), atol=1e-10, rtol=0.0)
        return float((tied.diagonal() / np.maximum(tied.sum(axis=1), 1)).mean())

    top1_all = 0.5 * (_top1(sim) + _top1(sim.T))
    diag = np.diag(sim)
    off = ~np.eye(n, dtype=bool)
    self_mean = float(diag.mean())
    other_all = float(sim[off].mean())

    # Same-site off-diagonal pairs (only subjects whose site has >= 2 subjects)
    same_site_mask = (s_arr[:, None] == s_arr[None, :]) & off
    per_subj_other_site = np.full(n, np.nan, dtype=np.float64)
    site_top1_vals = []
    for i in range(n):
        js = np.flatnonzero(same_site_mask[i])
        if js.size >= 1:
            per_subj_other_site[i] = float(sim[i, js].mean())
            pool = np.append(js, i)
            row_sub = sim[i, pool]
            max_v = row_sub.max()
            tied_s = np.isclose(row_sub, max_v, atol=1e-10, rtol=0.0)
            site_top1_vals.append(float(tied_s[-1]) / float(tied_s.sum()))
    valid_site_subj = np.isfinite(per_subj_other_site)
    per_subj_idiff_site = diag[valid_site_subj] - per_subj_other_site[valid_site_subj]
    idiff_site, idiff_lo, idiff_hi, _ = _boot_ci_mean(per_subj_idiff_site, n_boot=2000, seed=seed)
    other_site_mean = float(np.nanmean(per_subj_other_site)) if valid_site_subj.any() else np.nan
    top1_site = float(np.mean(site_top1_vals)) if site_top1_vals else np.nan

    # Within-site identity permutation null (1,000 perms)
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(s_arr == s) for s in np.unique(s_arr)]
    multi_blocks = [bk for bk in blocks if bk.size >= 2]
    null_idiff = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        perm = np.arange(n)
        for bk in multi_blocks:
            perm[bk] = rng.permutation(bk)
        vals_k = []
        for bk in multi_blocks:
            # For each i in bk, permuted self is sim[i, perm[i]], other is mean over bk \ {perm[i]}
            p_bk = perm[bk]
            sub_m = sim[np.ix_(bk, bk)]
            row_sum = sub_m.sum(axis=1)
            diag_p = sim[bk, p_bk]
            other_p = (row_sum - diag_p) / max(len(bk) - 1, 1)
            vals_k.append(diag_p - other_p)
        null_idiff[k] = float(np.concatenate(vals_k).mean()) if vals_k else 0.0
    p_perm = float((np.sum(null_idiff >= idiff_site - 1e-12) + 1) / (n_perm + 1)) if np.isfinite(idiff_site) else np.nan

    # Order similarity matrix by Site_ID for visualization
    order = np.argsort(s_arr, kind='stable')
    return {
        '有效人数': n,
        '同站点有效人数': int(valid_site_subj.sum()),
        'Top1_全集': top1_all,
        'Top1_同站点': top1_site,
        '自相似度': self_mean,
        '全集异人相似度': other_all,
        '同站点异人相似度': other_site_mean,
        'I_diff_全集': self_mean - other_all,
        'I_diff_同站点': idiff_site,
        'I_diff_同站点CI下': idiff_lo,
        'I_diff_同站点CI上': idiff_hi,
        '站点内置换I_diff_95分位': float(np.percentile(null_idiff, 95)),
        'p_perm_site': p_perm,
        'sim_matrix': sim[np.ix_(order, order)].astype(np.float32),
        'sites_ordered': s_arr[order],
    }


def _pre_register_same_site_donors(
    subjects: np.ndarray,
    meta_df: pd.DataFrame,
    *,
    k_donors: int = 3,
) -> tuple[dict[str, list[str]], dict]:
    """在查看未来前固定匹配规则：同站点内按标准化 (Age, Sex, Mean_FD) 最近邻选 K 个供体。"""
    mdf = align_subject_metadata(subjects.tolist(), meta_df, strict=True)
    sites = mdf['Site_ID'].astype(str).to_numpy()
    age = mdf['Age'].to_numpy(dtype=np.float64)
    sex = mdf['Sex'].to_numpy(dtype=np.float64)
    fd = mdf['Mean_FD_Jenkinson'].to_numpy(dtype=np.float64)

    # Standardize covariates using sample mean/std (purely demographic/FD covariates, zero future info)
    def _z(v: np.ndarray) -> np.ndarray:
        ok = np.isfinite(v)
        m = float(v[ok].mean()) if ok.any() else 0.0
        s = float(v[ok].std()) if ok.any() else 1.0
        return np.where(ok, (v - m) / max(s, 1e-8), 0.0)

    cov_mat = np.column_stack([_z(age), _z(sex), _z(fd)])
    donor_map: dict[str, list[str]] = {}
    age_gaps, fd_gaps, sex_matches = [], [], []

    for i, sid in enumerate(subjects):
        same = [j for j in range(len(subjects)) if j != i and sites[j] == sites[i]]
        if not same:
            continue
        dists = np.linalg.norm(cov_mat[same] - cov_mat[i], axis=1)
        # Deterministic tie-break by donor subject ID
        order = sorted(range(len(same)), key=lambda idx: (float(dists[idx]), str(subjects[same[idx]])))
        chosen_idx = [same[idx] for idx in order[:k_donors]]
        donor_map[str(sid)] = [str(subjects[j]) for j in chosen_idx]
        for j in chosen_idx:
            if np.isfinite(age[i]) and np.isfinite(age[j]):
                age_gaps.append(abs(age[i] - age[j]))
            if np.isfinite(fd[i]) and np.isfinite(fd[j]):
                fd_gaps.append(abs(fd[i] - fd[j]))
            if np.isfinite(sex[i]) and np.isfinite(sex[j]):
                sex_matches.append(float(sex[i] == sex[j]))

    diag = {
        'matched_receivers': len(donor_map),
        'total_subjects': len(subjects),
        'k_donors_target': k_donors,
        'mean_abs_age_gap': float(np.mean(age_gaps)) if age_gaps else np.nan,
        'mean_abs_fd_gap': float(np.mean(fd_gaps)) if fd_gaps else np.nan,
        'sex_match_rate': float(np.mean(sex_matches)) if sex_matches else np.nan,
    }
    return donor_map, diag


@torch.no_grad()
def compute_train_cov_group_means(
    model,
    cal_obj,
    train_loader,
    owner,
    margs,
    bundle: dict,
    view: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """严格仅在训练集估计空间载荷 L_h、对角尺度 σ_h、共享复振子 (ρ_z, ω_z) 群体参考均值。"""
    sum_L, sum_s, sum_rz, sum_wz = None, None, None, None
    n_tot = 0
    for batch in tqdm(train_loader, desc=f'Q2-TrainRef[{view}]', leave=False):
        x, _, _, _, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, owner, margs, bundle, view, device)
        b = x.shape[0]
        _, aux_raw = model(x, condition=cond, num_samples=0, return_temporal_logits=True)
        aux_cal = cal_obj(aux_raw)
        cov = _cov_from_aux(aux_cal, b)
        sum_L = cov['L'].double().sum(0) if sum_L is None else sum_L + cov['L'].double().sum(0)
        sum_s = cov['sigma'].double().sum(0) if sum_s is None else sum_s + cov['sigma'].double().sum(0)
        sum_rz = cov['rho_z'].double().sum(0) if sum_rz is None else sum_rz + cov['rho_z'].double().sum(0)
        sum_wz = cov['omega_z'].double().sum(0) if sum_wz is None else sum_wz + cov['omega_z'].double().sum(0)
        n_tot += b
    return {
        'L': (sum_L / n_tot).float().to(device),            # [H, F, r]
        'sigma': (sum_s / n_tot).float().to(device),        # [H, F]
        'rho_z': (sum_rz / n_tot).float().to(device),       # [r]
        'omega_z': (sum_wz / n_tot).float().to(device),     # [r]
        'n_train_anchors': n_tot,
    }


@torch.no_grad()
def run_q2_scenario(
    scenario_tag: str,
    ckpt_path: str,
    cal_ref_path: str,
    cal_ref_key: str,
    cohort_ckpt_for_loader: str,
    view: str,
    data_root: str,
    atlas: pd.DataFrame,
    meta_df: pd.DataFrame,
    device: torch.device,
    *,
    num_samples: int = 24,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    compute_icc: bool = True,
) -> dict:
    """运行单个 Q2 场景（HC自权重 / MDD自权重 / MDD统一HC权重+hc3）。"""
    nets = atlas['对应网络'].astype(str).to_numpy()
    ckpt_sha = sha256_file(Path(ckpt_path))
    model, margs, bundle, _ = _load_prob_checkpoint(ckpt_path, device)
    tr_loader, tr_owner, tr_split_h = _build_split_loader(margs, bundle, 'train', data_root)
    if cohort_ckpt_for_loader == ckpt_path:
        te_loader, te_owner, te_split_h = _build_cohort_loader_for_ckpt(margs, bundle, 'test', data_root)
    else:
        _, ld_args, ld_bundle, _ = _load_prob_checkpoint(cohort_ckpt_for_loader, torch.device('cpu'))
        te_loader, te_owner, te_split_h = _build_cohort_loader_for_ckpt(ld_args, ld_bundle, 'test', data_root)

    cal_obj = load_shared_damping_reference(
        cal_ref_path, ref_key=cal_ref_key, alpha=0.0, enabled=True,
        model=model, expected_sha256=ckpt_sha, expected_split_hash=tr_split_h,
    ).to(device)

    train_means = compute_train_cov_group_means(model, cal_obj, tr_loader, tr_owner, margs, bundle, view, device)

    # Pass 1: Extract full per-anchor features + store per-subject covariance/trajectory parameters for replacement
    subj_list: list[str] = []
    cutoffs: list[int] = []
    fp_buf: dict[str, list[np.ndarray]] = defaultdict(list)
    icc_buf: dict[str, list[np.ndarray]] = defaultdict(list)

    # Keep anchor tensors on CPU (FP32) for exact paired matched-other & group replacement
    store_mu, store_tgt, store_mask = [], [], []
    store_L, store_sigma, store_rz, store_wz, store_ru, store_wu = [], [], [], [], [], []
    store_cal_stats = []

    for bi, batch in enumerate(tqdm(te_loader, desc=f'Q2-Extract[{scenario_tag}]', leave=False)):
        x, target, mask, _, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, te_owner, margs, bundle, view, device)
        b, f, h = target.shape
        tgt = target.float()
        xh = x[:, :, 0, :].float()

        mu, aux_raw = model(x, condition=cond, num_samples=0, return_tokens=True, return_temporal_logits=True)
        mu = mu.float()
        aux_cal = cal_obj(aux_raw)
        cov = _cov_from_aux(aux_cal, b)
        L = cov['L'].float()
        sigma = cov['sigma'].float()
        rz = cov['rho_z'].float()
        wz = cov['omega_z'].float()
        ru = cov['rho_u'].float()
        wu = cov['omega_u'].float()

        gen = torch.Generator(device=device).manual_seed(int(sample_seed) + bi)
        samps = reparameterized_complex_ar1_sample(
            mu, L, sigma, rz, ru, wz, num_samples=num_samples, omega_u=wu, generator=gen,
        ).float()

        # Fingerprint features across levels & input references
        # Input ref 1: shared 32-TR calibration prefix mean & std
        if 'calibration_bold' in batch:
            cb = batch['calibration_bold'][:, :, 0, :].float()  # [B, F, 32]
            cal_vec = torch.cat([cb.mean(dim=-1), cb.std(dim=-1)], dim=-1).cpu().numpy()
        else:
            cal_vec = np.zeros((b, 2 * f), dtype=np.float32)
        store_cal_stats.append(cal_vec)
        fp_buf['参照_共享校准前缀统计'].append(cal_vec)
        # Input ref 2: anchor-specific history RevIN mean & std (window-varying scale)
        hist_scale = torch.cat([xh.mean(dim=-1), xh.std(dim=-1)], dim=-1).cpu().numpy()
        fp_buf['参照_单窗历史均值标准差'].append(hist_scale)
        # Input ref 3: observed raw history FC64
        fp_buf['参照_真实历史FC64'].append(fc_edges(xh.cpu().numpy()))

        # Model representations
        fp_buf['均值轨迹_FC32'].append(fc_edges(mu.cpu().numpy()))
        # Per-sample FC32 averaged over S=24 trajectories (consistent with protocol)
        smp_fc = fc_edges(samps.cpu().numpy()).mean(axis=1)
        fp_buf['采样轨迹_FC32'].append(smp_fc)
        sigma_mat = model.covariance_matrices(L, sigma).mean(dim=1)  # [B, F, F]
        fp_buf['单帧空间协方差_Σ'].append(_cov_upper_vec(sigma_mat))
        fp_buf['低秩载荷投影_P=UU^T'].append(_subspace_proj_upper(L))
        fp_buf['跨时距协方差_C_lag1'].append(_lag_cov_upper(L, sigma, rz, wz, ru, wu, 1))
        fp_buf['跨时距协方差_C_lag2'].append(_lag_cov_upper(L, sigma, rz, wz, ru, wu, 2))
        fp_buf['共享复振子参数'].append(torch.cat([rz, cov['freq_z_hz'].float()], dim=-1).cpu().numpy())

        # Scalar ICC features for Q3/Q4 eligibility
        if compute_icc:
            lr_v = L.square().sum(dim=-1)
            dg_v = sigma.square()
            svr_bf = (lr_v / (lr_v + dg_v).clamp_min(1e-12)).mean(dim=1).cpu().numpy()
            icc_buf['全脑_SVR'].append(svr_bf.mean(axis=1))
            for net in ('DMN', 'SN', 'FN', 'LN', 'DAN', 'SMN', 'VN'):
                icc_buf[f'{net}_SVR'].append(svr_bf[:, nets == net].mean(axis=1))
            icc_buf['结构化方差_||L||^2'].append(lr_v.mean(dim=(1, 2)).cpu().numpy())
            icc_buf['局灶方差_σ^2'].append(dg_v.mean(dim=(1, 2)).cpu().numpy())
            icc_buf['共享振子主频均值'].append(cov['freq_z_hz'].float().mean(dim=-1).cpu().numpy())
            icc_buf['共享振子阻尼均值'].append(rz.mean(dim=-1).cpu().numpy())
            icc_buf['振荡门控_gate'].append(aux_raw['oscillation_gate'].float().mean(dim=(1, 2)).cpu().numpy())

            cov_ind = {'L': L, 'sigma': sigma, 'rho_z': torch.zeros_like(rz), 'omega_z': torch.zeros_like(wz),
                       'rho_u': torch.zeros_like(ru), 'omega_u': torch.zeros_like(wu)}
            s_ind, c_ind = paired_horizon_log_scores(mu, tgt, cov_ind, mask, lags=ALL_LAGS, chunk_size=256)
            s_cal, c_cal = paired_horizon_log_scores(mu, tgt, cov, mask, lags=ALL_LAGS, chunk_size=256)
            p_ind = (s_ind / c_ind.clamp_min(1)).masked_fill(c_ind == 0, float('nan'))
            p_cal = (s_cal / c_cal.clamp_min(1)).masked_fill(c_cal == 0, float('nan'))
            dpls = (p_cal - p_ind).cpu().numpy()
            icc_buf['ΔPLS_lag1'].append(dpls[:, 0])
            icc_buf['ΔPLS_lag2'].append(dpls[:, 1])
            icc_buf['ΔPLS_lag4'].append(dpls[:, 2])
            icc_buf['ΔPLS_留出均值'].append(np.nanmean(dpls[:, 3:], axis=1))

        subj_list.extend(str(s) for s in batch['subj_id'])
        cutoffs.extend(int(c) for c in batch['cutoff'].tolist())
        store_mu.append(mu.cpu())
        store_tgt.append(tgt.cpu())
        store_mask.append(mask.cpu())
        store_L.append(L.cpu())
        store_sigma.append(sigma.cpu())
        store_rz.append(rz.cpu())
        store_wz.append(wz.cpu())
        store_ru.append(ru.cpu())
        store_wu.append(wu.cpu())

    subj_arr = np.asarray(subj_list, dtype=str)
    cut_arr = np.asarray(cutoffs, dtype=int)
    uniq, cut_cube = anchor_cube(subj_arr, cut_arr)  # [N, 8]
    n_subj = len(uniq)
    mdf = align_subject_metadata(uniq.tolist(), meta_df, strict=True)
    sites = mdf['Site_ID'].astype(str).to_numpy()

    # Exact 96-TR non-overlap mask on Anchor 0 vs Anchor 7: (t7 - 63) > (t0 + 32) <=> t7 - t0 >= 96
    span_gap = cut_cube[:, 7] - cut_cube[:, 0]
    nonov_mask = span_gap >= 96
    n_nonov = int(nonov_mask.sum())

    # Demographic-only input reference (Age, Sex, Site one-hot — identical across views, explicitly audited!)
    age = mdf['Age'].to_numpy(dtype=np.float64)
    sex = mdf['Sex'].to_numpy(dtype=np.float64)
    age_z = np.where(np.isfinite(age), (age - np.nanmean(age)) / max(float(np.nanstd(age)), 1e-8), 0.0)
    sex_z = np.where(np.isfinite(sex), sex, 0.0)
    site_oh = pd.get_dummies(pd.Series(sites), dtype=float).to_numpy()
    demo_vec = np.column_stack([age_z, sex_z, site_oh])

    # ── Step 1 & 2: Non-Overlapping 96-TR Primary Retrieval + 8-Anchor Split-Half ──
    fp_rows = []
    sim_matrices = {}
    for layer_name, chunks in fp_buf.items():
        all_v = np.concatenate(chunks, axis=0)
        _, cube = anchor_cube(subj_arr, all_v)  # [N, 8, D]
        # Primary: strictly non-overlapping 96-TR (Anchor 0 vs Anchor 7)
        res_no = _within_site_fingerprint(
            cube[nonov_mask, 0], cube[nonov_mask, 7], sites[nonov_mask], n_perm=1000, seed=20261226,
        )
        # Secondary: 8-anchor split-half (0..3 vs 4..7) on full test set
        res_sh = _within_site_fingerprint(
            cube[:, :4].mean(axis=1), cube[:, 4:].mean(axis=1), sites, n_perm=1000, seed=20261226 + 7,
        )
        fp_rows.append({
            '场景': scenario_tag, '表征层级': layer_name,
            '非重叠96TR人数': res_no['有效人数'], '非重叠同站人数': res_no['同站点有效人数'],
            '非重叠_Top1全集': res_no['Top1_全集'], '非重叠_Top1同站点': res_no['Top1_同站点'],
            '非重叠_自相似': res_no['自相似度'], '非重叠_同站异人相似': res_no['同站点异人相似度'],
            '非重叠_I_diff同站点': res_no['I_diff_同站点'],
            '非重叠_I_diffCI下': res_no['I_diff_同站点CI下'], '非重叠_I_diffCI上': res_no['I_diff_同站点CI上'],
            '非重叠_置换95分位': res_no['站点内置换I_diff_95分位'], '非重叠_p_perm_site': res_no['p_perm_site'],
            '折半人数': res_sh['有效人数'], '折半_Top1全集': res_sh['Top1_全集'],
            '折半_I_diff全集': res_sh['I_diff_全集'], '折半_I_diff同站点': res_sh['I_diff_同站点'],
        })
        if layer_name in ('参照_真实历史FC64', '均值轨迹_FC32', '采样轨迹_FC32', '单帧空间协方差_Σ', '低秩载荷投影_P=UU^T', '跨时距协方差_C_lag1'):
            sim_matrices[layer_name] = res_no['sim_matrix']
            sim_matrices['sites_ordered'] = res_no['sites_ordered']

    # Also add Demographic-only reference row explicitly
    res_demo = _within_site_fingerprint(demo_vec[nonov_mask], demo_vec[nonov_mask], sites[nonov_mask], n_perm=500, seed=20261226)
    fp_rows.append({
        '场景': scenario_tag, '表征层级': '参照_仅人口学(年龄性别站点)',
        '非重叠96TR人数': res_demo['有效人数'], '非重叠同站人数': res_demo['同站点有效人数'],
        '非重叠_Top1全集': res_demo['Top1_全集'], '非重叠_Top1同站点': res_demo['Top1_同站点'],
        '非重叠_自相似': res_demo['自相似度'], '非重叠_同站异人相似': res_demo['同站点异人相似度'],
        '非重叠_I_diff同站点': res_demo['I_diff_同站点'],
        '非重叠_I_diffCI下': res_demo['I_diff_同站点CI下'], '非重叠_I_diffCI上': res_demo['I_diff_同站点CI上'],
        '非重叠_置换95分位': res_demo['站点内置换I_diff_95分位'], '非重叠_p_perm_site': res_demo['p_perm_site'],
        '折半人数': n_subj, '折半_Top1全集': np.nan, '折半_I_diff全集': np.nan, '折半_I_diff同站点': np.nan,
    })

    # ── Step 3 & 4: Self vs Matched-Other vs Training-Group Component Replacement & Predictive Value ──
    # Re-index stored anchor tensors into [N_subj, 8, ...]
    idx_by_subj = {s: np.flatnonzero(subj_arr == s) for s in uniq}
    all_mu = torch.cat(store_mu, dim=0)
    all_tgt = torch.cat(store_tgt, dim=0)
    all_mask = torch.cat(store_mask, dim=0)
    all_L = torch.cat(store_L, dim=0)
    all_sig = torch.cat(store_sigma, dim=0)
    all_rz = torch.cat(store_rz, dim=0)
    all_wz = torch.cat(store_wz, dim=0)
    all_ru = torch.cat(store_ru, dim=0)
    all_wu = torch.cat(store_wu, dim=0)

    # Pre-register same-site matched donors (K=3) BEFORE touching any future outcome
    donor_map, match_diag = _pre_register_same_site_donors(uniq, meta_df, k_donors=3)
    matched_subjs = sorted(donor_map.keys())
    subj_to_pos = {s: i for i, s in enumerate(uniq)}

    # Precompute each donor's subject-level mean parameters (averaged across their 8 anchors -> [H, F, r], [H, F], [r], [r])
    subj_L_mean = torch.stack([all_L[idx_by_subj[s]].mean(dim=0) for s in uniq], dim=0)        # [N, H, F, r]
    subj_sig_mean = torch.stack([all_sig[idx_by_subj[s]].mean(dim=0) for s in uniq], dim=0)    # [N, H, F]
    subj_rz_mean = torch.stack([all_rz[idx_by_subj[s]].mean(dim=0) for s in uniq], dim=0)      # [N, r]
    subj_wz_mean = torch.stack([all_wz[idx_by_subj[s]].mean(dim=0) for s in uniq], dim=0)      # [N, r]

    def _eval_distribution(mu_b, tgt_b, mask_b, L_b, sig_b, rz_b, wz_b, ru_b, wu_b, seed_offset: int) -> tuple[float, float, float]:
        """在给定参数下重建合法分布，返回 (留出PLS_lag358均值, 采样未来FC32, Energy Score) 跨锚点均值。"""
        cov_d = {'L': L_b, 'sigma': sig_b, 'rho_z': rz_b, 'omega_z': wz_b, 'rho_u': ru_b, 'omega_u': wu_b}
        sums, cnts = paired_horizon_log_scores(mu_b, tgt_b, cov_d, mask_b, lags=HELD_OUT_LAGS, chunk_size=256)
        pls_ho = (sums / cnts.clamp_min(1)).masked_fill(cnts == 0, float('nan')).nanmean().item()
        gen_d = torch.Generator(device=device).manual_seed(int(sample_seed) + seed_offset)
        samps_d = reparameterized_complex_ar1_sample(
            mu_b, L_b, sig_b, rz_b, ru_b, wz_b, num_samples=num_samples, omega_u=wu_b, generator=gen_d,
        ).float()
        fc32_d = float(_fc_upper_pcc(samps_d, tgt_b).mean().item())
        es_d = float(_energy_score_anchor(samps_d, tgt_b).mean().item())
        return float(pls_ho), fc32_d, es_d

    # Components to test: (arm_key, component_label, donor_type)
    comp_specs = [
        ('L_matched', '空间载荷 L_h', '匹配他人(K<=3)'),
        ('sigma_matched', '对角尺度 σ_h', '匹配他人(K<=3)'),
        ('osc_matched', '共享复振子 (ρ_z,ω_z)', '匹配他人(K<=3)'),
        ('joint_matched', '整组联合 (L,σ,ρ_z,ω_z)', '匹配他人(K<=3)'),
        ('L_group', '空间载荷 L_h', '训练集群体均值'),
        ('sigma_group', '对角尺度 σ_h', '训练集群体均值'),
        ('osc_group', '共享复振子 (ρ_z,ω_z)', '训练集群体均值'),
        ('joint_group', '整组联合 (L,σ,ρ_z,ω_z)', '训练集群体均值'),
        ('local_ablate', '静态局域复振子 (ρ_u=0,ω_u=0)', '群体消融对照'),
    ]
    adv_pls: dict[str, list[float]] = {k: [] for k, _, _ in comp_specs}
    adv_fc: dict[str, list[float]] = {k: [] for k, _, _ in comp_specs}
    adv_es: dict[str, list[float]] = {k: [] for k, _, _ in comp_specs}
    self_pls_list, self_fc_list, self_es_list = [], [], []

    for r_idx, sid in enumerate(tqdm(matched_subjs, desc=f'Q2-Replace[{scenario_tag}]', leave=False)):
        anc = idx_by_subj[sid]
        mu_r = all_mu[anc].to(device)
        tgt_r = all_tgt[anc].to(device)
        mask_r = all_mask[anc].to(device)
        L_r = all_L[anc].to(device)
        sig_r = all_sig[anc].to(device)
        rz_r = all_rz[anc].to(device)
        wz_r = all_wz[anc].to(device)
        ru_r = all_ru[anc].to(device)
        wu_r = all_wu[anc].to(device)
        b_anc = mu_r.shape[0]

        # Self baseline (same underlying noise seed per receiver!)
        p0, f0, e0 = _eval_distribution(mu_r, tgt_r, mask_r, L_r, sig_r, rz_r, wz_r, ru_r, wu_r, r_idx)
        self_pls_list.append(p0)
        self_fc_list.append(f0)
        self_es_list.append(e0)

        # Matched-other replacements: average delta across K donors WITHIN receiver first!
        d_ids = donor_map[sid]
        for comp_key, mode in (('L_matched', 'L'), ('sigma_matched', 'sigma'),
                               ('osc_matched', 'osc'), ('joint_matched', 'joint')):
            dp_k, df_k, de_k = [], [], []
            for did in d_ids:
                dp = subj_to_pos[did]
                Ld = subj_L_mean[dp].unsqueeze(0).expand(b_anc, -1, -1, -1).to(device) if mode in ('L', 'joint') else L_r
                sd = subj_sig_mean[dp].unsqueeze(0).expand(b_anc, -1, -1).to(device) if mode in ('sigma', 'joint') else sig_r
                rzd = subj_rz_mean[dp].unsqueeze(0).expand(b_anc, -1).to(device) if mode in ('osc', 'joint') else rz_r
                wzd = subj_wz_mean[dp].unsqueeze(0).expand(b_anc, -1).to(device) if mode in ('osc', 'joint') else wz_r
                p1, f1, e1 = _eval_distribution(mu_r, tgt_r, mask_r, Ld, sd, rzd, wzd, ru_r, wu_r, r_idx)
                dp_k.append(p1 - p0)   # positive = self better (lower NLL)
                df_k.append(f0 - f1)   # positive = self better (higher FC32)
                de_k.append(e1 - e0)   # positive = self better (lower ES)
            adv_pls[comp_key].append(float(np.mean(dp_k)))
            adv_fc[comp_key].append(float(np.mean(df_k)))
            adv_es[comp_key].append(float(np.mean(de_k)))

        # Training-group mean replacements
        Lg = train_means['L'].unsqueeze(0).expand(b_anc, -1, -1, -1)
        sg = train_means['sigma'].unsqueeze(0).expand(b_anc, -1, -1)
        rzg = train_means['rho_z'].unsqueeze(0).expand(b_anc, -1)
        wzg = train_means['omega_z'].unsqueeze(0).expand(b_anc, -1)
        for comp_key, Lu, su, rzu, wzu in (
            ('L_group', Lg, sig_r, rz_r, wz_r),
            ('sigma_group', L_r, sg, rz_r, wz_r),
            ('osc_group', L_r, sig_r, rzg, wzg),
            ('joint_group', Lg, sg, rzg, wzg),
        ):
            p1, f1, e1 = _eval_distribution(mu_r, tgt_r, mask_r, Lu, su, rzu, wzu, ru_r, wu_r, r_idx)
            adv_pls[comp_key].append(p1 - p0)
            adv_fc[comp_key].append(f0 - f1)
            adv_es[comp_key].append(e1 - e0)

        # Static local oscillator group ablation
        p1, f1, e1 = _eval_distribution(mu_r, tgt_r, mask_r, L_r, sig_r, rz_r, wz_r,
                                        torch.zeros_like(ru_r), torch.zeros_like(wu_r), r_idx)
        adv_pls['local_ablate'].append(p1 - p0)
        adv_fc['local_ablate'].append(f0 - f1)
        adv_es['local_ablate'].append(e1 - e0)

    rep_rows = []
    # BH-FDR within each donor_type family across components
    for fam_donor in ('匹配他人(K<=3)', '训练集群体均值', '群体消融对照'):
        fam_specs = [sp for sp in comp_specs if sp[2] == fam_donor]
        p_fam = []
        start_r = len(rep_rows)
        for ckey, clbl, dtyp in fam_specs:
            st_p = _paired_stats(np.asarray(adv_pls[ckey]))
            st_f = _paired_stats(np.asarray(adv_fc[ckey]))
            st_e = _paired_stats(np.asarray(adv_es[ckey]))
            win_p = float(np.mean(np.asarray(adv_pls[ckey]) > 0.0))
            p_fam.append(st_p['p'])
            rep_rows.append({
                '场景': scenario_tag, '替换组件': clbl, '对照来源': dtyp, '有效接收者数': st_p['n'],
                '本人留出PLS基准': float(np.mean(self_pls_list)),
                '本人留出PLS优势(正=本人优)': st_p['mean'], 'PLS优势CI下': st_p['ci_lo'], 'PLS优势CI上': st_p['ci_hi'],
                'PLS优势dz': st_p['cohens_dz'], 'PLS优势胜率': win_p, 'PLS优势p': st_p['p'], '组件族BH_q': np.nan,
                '本人FC32优势(正=本人优)': st_f['mean'], 'FC32优势CI下': st_f['ci_lo'], 'FC32优势CI上': st_f['ci_hi'],
                '本人ES优势(正=本人优)': st_e['mean'], 'ES优势CI下': st_e['ci_lo'], 'ES优势CI上': st_e['ci_hi'],
            })
        q_fam = _bh_fdr(np.asarray(p_fam))
        for j in range(len(fam_specs)):
            rep_rows[start_r + j]['组件族BH_q'] = float(q_fam[j])

    # 8-anchor ICC table
    icc_rows = []
    if compute_icc:
        for fk, chunks in icc_buf.items():
            _, cube = anchor_cube(subj_arr, np.concatenate(chunks, axis=0))
            st_i = _trait_state_icc_boot(cube, n_boot=2000, seed=20261226)
            icc_rows.append({'场景': scenario_tag, '特征': fk, **st_i})

    del model, cal_obj
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return {
        'scenario': scenario_tag,
        'ckpt_sha256': ckpt_sha,
        'train_split_hash': tr_split_h,
        'test_split_hash': te_split_h,
        'n_total': n_subj,
        'n_nonov_96tr': n_nonov,
        'match_diag': match_diag,
        'fp_rows': fp_rows,
        'rep_rows': rep_rows,
        'icc_rows': icc_rows,
        'sim_matrices': sim_matrices,
        'adv_pls_arrays': {k: np.asarray(v, dtype=np.float32) for k, v in adv_pls.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hc_ckpt', default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--cal_ref', default='checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json')
    parser.add_argument('--data_root', default=os.environ.get('DATA_ROOT', str(default_data_root())))
    parser.add_argument('--out_dir', type=Path, default=Path('results/脑动力学四大科学问题可解释性分析'))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--num_samples', type=int, default=24)
    parser.add_argument('--sample_seed', type=int, default=DEFAULT_SAMPLE_SEED)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tables = args.out_dir / '表格'
    notes = args.out_dir / '说明'
    inter = args.out_dir / '中间产物'
    for d in (tables, notes, inter):
        d.mkdir(parents=True, exist_ok=True)

    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    meta_df = load_subject_metadata(Path(args.data_root))

    r_hc = run_q2_scenario(
        'HC_自权重_hc3', args.hc_ckpt, args.cal_ref, 'HC-train', args.hc_ckpt, VIEW_DEMO,
        args.data_root, atlas, meta_df, device, num_samples=args.num_samples, sample_seed=args.sample_seed, compute_icc=True,
    )
    r_mdd = run_q2_scenario(
        'MDD_自权重_完整条件', args.mdd_ckpt, args.cal_ref, 'MDD-train', args.mdd_ckpt, VIEW_FULL,
        args.data_root, atlas, meta_df, device, num_samples=args.num_samples, sample_seed=args.sample_seed, compute_icc=True,
    )
    r_mdd_hc3 = run_q2_scenario(
        'MDD_统一HC权重_hc3', args.hc_ckpt, args.cal_ref, 'HC-train', args.mdd_ckpt, VIEW_DEMO,
        args.data_root, atlas, meta_df, device, num_samples=args.num_samples, sample_seed=args.sample_seed, compute_icc=False,
    )

    df_2a = pd.DataFrame(r_hc['fp_rows'] + r_mdd['fp_rows'])
    df_2a.to_csv(tables / '补表2A_非重叠96TR与折半个体指纹及输入参照.csv', index=False, encoding='utf-8-sig')

    df_2b = pd.DataFrame(r_hc['rep_rows'] + r_mdd['rep_rows'])
    df_2b.to_csv(tables / '补表2B_本人匹配他人与群体组件替换预测价值.csv', index=False, encoding='utf-8-sig')

    # Table 2C: Unified HC-weight + hc3 check + 8-anchor ICC table
    df_2c_icc = pd.DataFrame(r_hc['icc_rows'] + r_mdd['icc_rows'])
    df_2c_hc3_fp = pd.DataFrame(r_mdd_hc3['fp_rows'])
    df_2c_hc3_rep = pd.DataFrame(r_mdd_hc3['rep_rows'])
    # Save unified ICC & hc3 comparison clearly in 补表2C (and separate hc3 replacement rows in 补表2B!)
    df_2b_all = pd.DataFrame(r_hc['rep_rows'] + r_mdd['rep_rows'] + r_mdd_hc3['rep_rows'])
    df_2b_all.to_csv(tables / '补表2B_本人匹配他人与群体组件替换预测价值.csv', index=False, encoding='utf-8-sig')
    df_2a_all = pd.DataFrame(r_hc['fp_rows'] + r_mdd['fp_rows'] + r_mdd_hc3['fp_rows'])
    df_2a_all.to_csv(tables / '补表2A_非重叠96TR与折半个体指纹及输入参照.csv', index=False, encoding='utf-8-sig')
    df_2c_icc.to_csv(tables / '补表2C_统一HC权重hc3复核与八锚点ICC.csv', index=False, encoding='utf-8-sig')

    # Core Main Table 2
    main_q2 = []
    for tag, res in (('HC_自权重_hc3', r_hc), ('MDD_自权重_完整条件', r_mdd), ('MDD_统一HC权重_hc3', r_mdd_hc3)):
        fp_idx = pd.DataFrame(res['fp_rows']).set_index('表征层级')
        rep_df = pd.DataFrame(res['rep_rows'])
        for lyr in ('参照_真实历史FC64', '均值轨迹_FC32', '采样轨迹_FC32', '单帧空间协方差_Σ', '低秩载荷投影_P=UU^T', '跨时距协方差_C_lag1'):
            rw = fp_idx.loc[lyr]
            main_q2.append({
                '场景': tag, '类别': '非重叠96TR识别', '指标或组件': lyr, '有效人数': int(rw['非重叠96TR人数']),
                '核心效应量': f"同站I_diff={rw['非重叠_I_diff同站点']:+.3f}, Top1全集={rw['非重叠_Top1全集']*100:.1f}%, Top1同站={rw['非重叠_Top1同站点']*100:.1f}%",
                '95%CI或统计量': f"95%CI=[{rw['非重叠_I_diffCI下']:+.3f}, {rw['非重叠_I_diffCI上']:+.3f}], p_site={rw['非重叠_p_perm_site']:.4f}",
                '对照或稳健性': f"8锚点折半Top1={rw['折半_Top1全集']*100:.1f}%, 同站置换95分位={rw['非重叠_置换95分位']:+.3f}",
            })
        for _, rw in rep_df[rep_df['对照来源'] == '匹配他人(K<=3)'].iterrows():
            main_q2.append({
                '场景': tag, '类别': '匹配他人替换预测价值', '指标或组件': rw['替换组件'], '有效人数': int(rw['有效接收者数']),
                '核心效应量': f"本人留出PLS优势={rw['本人留出PLS优势(正=本人优)']:+.4f} (胜率={rw['PLS优势胜率']*100:.1f}%, dz={rw['PLS优势dz']:+.2f})",
                '95%CI或统计量': f"95%CI=[{rw['PLS优势CI下']:+.4f}, {rw['PLS优势CI上']:+.4f}], BH_q={rw['组件族BH_q']:.2e}",
                '对照或稳健性': f"FC32优势={rw['本人FC32优势(正=本人优)']:+.4f}, ES优势={rw['本人ES优势(正=本人优)']:+.4f}",
            })
    pd.DataFrame(main_q2).to_csv(tables / '主表2_Q2个体特异性识别与预测价值核心结果.csv', index=False, encoding='utf-8-sig')

    cache_q2 = {}
    for pref, res in (('HC', r_hc), ('MDD', r_mdd), ('MDD_hc3', r_mdd_hc3)):
        for k, m in res['sim_matrices'].items():
            cache_q2[f'{pref}__sim__{k}'] = m
        for k, arr in res['adv_pls_arrays'].items():
            cache_q2[f'{pref}__adv_pls__{k}'] = arr
    np.savez_compressed(inter / 'Q2_缓存.npz', **cache_q2)

    q2_meta = {
        tag: {
            'ckpt_sha256': res['ckpt_sha256'], 'train_split_hash': res['train_split_hash'],
            'test_split_hash': res['test_split_hash'], 'n_total': res['n_total'],
            'n_nonov_96tr': res['n_nonov_96tr'], 'match_diag': res['match_diag'],
        }
        for tag, res in (('HC_自权重_hc3', r_hc), ('MDD_自权重_完整条件', r_mdd), ('MDD_统一HC权重_hc3', r_mdd_hc3))
    }
    (notes / 'Q2_实验摘要.json').write_text(json.dumps(q2_meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Q2 individual dynamics value audit complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
