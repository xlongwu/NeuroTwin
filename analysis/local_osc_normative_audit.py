# coding=utf-8
"""Q3 MDD 健康常模偏离特征 V9 原生分析模块（Q3.1 负控与网络回路收敛 + Q3.2 跨时距/振子/稳定谱偏离与四重稳健性）。

严格遵循《局域复振子与共享阻尼校准可解释性分析方案》第三节 Q3：
  - 唯一防泄露口径：全程冻结 V9 HC 预训练权重 + 对应同种子 HC-train 共享阻尼参考 (alpha=0.0) + hc3 仅共享人口学视角；
  - 协变量常模严格仅在 HC-train 上拟合（控制 Age + Sex + Site_ID + Mean_FD_Jenkinson），先过独立 HC-test 负控校准；
  - 组间统计采用 10,000 次站点保持 Freedman-Lane 置换 + 预注册检验族内 BH-FDR；
  - 同步输出校准前/后对照、控制全脑 SVR PC1 共同因子对照、网络×时间半偏 R² 联合归因，
    以及仅 TR=2.0 s、低头动、留一站点（LOSO）与三随机种子（2024/2025/2026）四重稳健性复核。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import pickle
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
import torch
from tqdm import tqdm

from analysis.aal_atlas import load_analysis_atlas
from analysis.interpretability import fixed_revin
from analysis.mechanistic_features import woodbury_decomposition
from analysis.metadata_registry import align_subject_metadata, load_subject_metadata
from analysis.normative_markers import calibration_pvalues, fit_gaussian_reference, normative_z
from analysis.normative_subtyping import FDNormativeReference, build_nuisance_design, cohens_d_and_cliffs_delta
from analysis.pathology_dynamics import anchor_cube, autocorrelation_markers, icc_absolute, residualize, site_permutation
from analysis.prob_eval import _bh_fdr, _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from analysis.shared_damping_train_ref import _build_split_loader
from analysis.shared_damping_val_scan import _cov_from_aux
from analysis.temporal_coupling_utils import ALL_LAGS, VIEW_DEMO, mapped_cond, sha256_file
from main import forecast_batch
from model import default_data_root
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from models.temporal_calibration import load_shared_damping_reference
from train.paired_horizon import paired_horizon_log_scores

RSN_ORDER: tuple[str, ...] = ('DMN', 'SN', 'FN', 'LN', 'DAN', 'SMN', 'VN')


def _site_eta_squared(y: np.ndarray, sites: np.ndarray) -> float:
    ok = np.isfinite(y)
    y = y[ok]
    s = sites[ok]
    if len(y) < 5:
        return float('nan')
    grand = y.mean()
    ss_tot = float(np.square(y - grand).sum())
    if ss_tot <= 1e-12:
        return float('nan')
    ss_bet = 0.0
    for u in np.unique(s):
        g = y[s == u]
        ss_bet += len(g) * float((g.mean() - grand) ** 2)
    return float(ss_bet / ss_tot)


def _normative_z_from_hc_train(
    y_train: np.ndarray,
    des_train: np.ndarray,
    ok_train: np.ndarray,
    y_eval: np.ndarray,
    des_eval: np.ndarray,
    ok_eval: np.ndarray,
) -> np.ndarray:
    """在 HC-train 拟合线性高斯常模并返回目标样本常模 z 值。"""
    y_tr = y_train[:, None] if y_train.ndim == 1 else y_train
    y_ev = y_eval[:, None] if y_eval.ndim == 1 else y_eval
    ok_tr = ok_train & np.isfinite(y_tr).all(axis=1)
    beta, sigma, _ = fit_gaussian_reference(des_train[ok_tr], y_tr[ok_tr])
    z = np.full_like(y_ev, np.nan, dtype=np.float64)
    ok_e = ok_eval & np.isfinite(y_ev).all(axis=1)
    if ok_e.any():
        z[ok_e] = normative_z(y_ev[ok_e], des_eval[ok_e], beta, sigma)
    return z[:, 0] if y_train.ndim == 1 else z


@torch.no_grad()
def extract_hc_normative_features(
    hc_model,
    cal_obj,
    loader,
    owner,
    hc_args,
    hc_bundle: dict,
    atlas: pd.DataFrame,
    device: torch.device,
    *,
    num_samples: int = 24,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    compute_acw: bool = True,
    desc: str = '',
) -> dict:
    """冻结 HC 权重 + hc3 共享人口学口径，一次性提取校准前后全部 Q3 逐锚点与逐被试特征。"""
    nets = atlas['对应网络'].astype(str).to_numpy()
    w_freqs = hc_model.phase_forecast.physical_frequencies_hz().detach().cpu().numpy()

    buf: dict[str, list[np.ndarray]] = defaultdict(list)
    svr_roi_chunks = []
    subj_list: list[str] = []

    for bi, batch in enumerate(tqdm(loader, desc=desc, leave=False)):
        x, target, mask, _, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, owner, hc_args, hc_bundle, VIEW_DEMO, device)
        b, f, h = target.shape
        tgt = target.float()
        xh = x[:, :, 0, :].float()

        mu, aux_raw = hc_model(x, condition=cond, num_samples=0, return_temporal_logits=True)
        mu = mu.float()
        aux_cal = cal_obj(aux_raw)

        cov_raw = _cov_from_aux(aux_raw, b)
        cov_cal = _cov_from_aux(aux_cal, b)
        L = cov_cal['L'].float()
        sigma = cov_cal['sigma'].float()
        rz_cal, rz_raw = cov_cal['rho_z'].float(), cov_raw['rho_z'].float()
        wz = cov_cal['omega_z'].float()
        fz = cov_cal['freq_z_hz'].float()
        ru = cov_cal['rho_u'].float()
        wu = cov_cal['omega_u'].float()

        # Spatial variance decomposition & SVR (invariant to shared damping calibration)
        lr_v = L.square().sum(dim=-1)       # [B, H, F]
        dg_v = sigma.square()               # [B, H, F]
        svr_bf = (lr_v / (lr_v + dg_v).clamp_min(1e-12)).mean(dim=1).cpu().numpy()  # [B, F]
        wb = woodbury_decomposition(mu, tgt, L, sigma)

        svr_roi_chunks.append(svr_bf.astype(np.float32))
        buf['局灶方差_sigma2'].append(dg_v.mean(dim=(1, 2)).cpu().numpy())
        buf['结构化方差_L2'].append(lr_v.mean(dim=(1, 2)).cpu().numpy())
        buf['全脑_SVR'].append(svr_bf.mean(axis=1))
        buf['Woodbury_D_net2'].append(wb['dm2_net'].mean(dim=-1).cpu().numpy())
        buf['Woodbury_D_orth2'].append(wb['dm2_orth'].mean(dim=-1).cpu().numpy())
        for net in RSN_ORDER:
            buf[f'{net}_SVR'].append(svr_bf[:, nets == net].mean(axis=1))

        # Exact paired-horizon ΔPLS_d = PLS_d - PLS_indep_d (calibrated & uncalibrated)
        cov_ind = {
            'L': L, 'sigma': sigma,
            'rho_z': torch.zeros_like(rz_cal), 'omega_z': torch.zeros_like(wz),
            'rho_u': torch.zeros_like(ru), 'omega_u': torch.zeros_like(wu),
        }
        s_ind, c_ind = paired_horizon_log_scores(mu, tgt, cov_ind, mask, lags=ALL_LAGS, chunk_size=256)
        pls_ind = (s_ind / c_ind.clamp_min(1)).masked_fill(c_ind == 0, float('nan'))

        s_cal, c_cal = paired_horizon_log_scores(mu, tgt, cov_cal, mask, lags=ALL_LAGS, chunk_size=256)
        pls_cal = (s_cal / c_cal.clamp_min(1)).masked_fill(c_cal == 0, float('nan'))
        dpls_cal = (pls_cal - pls_ind).cpu().numpy()

        s_raw, c_raw = paired_horizon_log_scores(mu, tgt, cov_raw, mask, lags=ALL_LAGS, chunk_size=256)
        pls_raw = (s_raw / c_raw.clamp_min(1)).masked_fill(c_raw == 0, float('nan'))
        dpls_raw = (pls_raw - pls_ind).cpu().numpy()

        for j_lag, lag in enumerate(ALL_LAGS):
            buf[f'ΔPLS_lag{lag}_校准'].append(dpls_cal[:, j_lag])
            buf[f'ΔPLS_lag{lag}_未校准'].append(dpls_raw[:, j_lag])

        # Shared complex oscillator modes (8 freq + 8 rho cal/raw + means)
        fz_np = fz.cpu().numpy()
        rz_c_np = rz_cal.cpu().numpy()
        rz_r_np = rz_raw.cpu().numpy()
        buf['OscFreq_均值'].append(fz_np.mean(axis=1))
        buf['OscRho_均值_校准'].append(rz_c_np.mean(axis=1))
        buf['OscRho_均值_未校准'].append(rz_r_np.mean(axis=1))
        for mi in range(fz_np.shape[1]):
            buf[f'OscFreq_M{mi+1}'].append(fz_np[:, mi])
            buf[f'OscRho_M{mi+1}_校准'].append(rz_c_np[:, mi])

        # Wavelet Slow-5 / Slow-4 relative energy
        x_norm, _ = hc_model.rev_norm(x, 'norm')
        st_m = hc_model.multiscale_encoder(x_norm[:, :, 0, :])
        _, _, spec_sum = hc_model.phase_forecast(x_norm[:, :, 0, :], st_m, return_spectral_summary=True)
        rel_p = spec_sum[:, :3 * len(w_freqs)].float().cpu().numpy().reshape(b, 3, len(w_freqs)).mean(axis=1)
        buf['小波_Slow5占比'].append(rel_p[:, w_freqs < 0.027].sum(axis=1))
        buf['小波_Slow4占比'].append(rel_p[:, (w_freqs >= 0.027) & (w_freqs < 0.073)].sum(axis=1))

        # S=24 calibrated ensemble continuation ACW / lag1 (only needed when compute_acw=True)
        if compute_acw:
            gen = torch.Generator(device=device).manual_seed(int(sample_seed) + bi)
            samps = reparameterized_complex_ar1_sample(
                mu, L, sigma, rz_cal, ru, wz, num_samples=num_samples, omega_u=wu, generator=gen
            ).float().cpu().numpy()
            xh_np = xh.cpu().numpy()
            seq_ens = np.concatenate([np.broadcast_to(xh_np[:, None], (b, num_samples, f, 64)), samps], axis=-1)
            m_ens = autocorrelation_markers(seq_ens)
            with np.errstate(invalid='ignore'):
                buf['系综延拓_ACW50'].append(np.nanmean(m_ens['ACW50'], axis=(1, 2)))
                buf['系综延拓_ACW0'].append(np.nanmean(m_ens['ACW0'], axis=(1, 2)))
                buf['系综延拓_lag1'].append(np.nanmean(m_ens['lag1'], axis=(1, 2)))

        subj_list.extend(str(s) for s in batch['subj_id'])

    subj_arr = np.asarray(subj_list, dtype=str)
    uniq, inv = np.unique(subj_arr, return_inverse=True)
    n_subj = len(uniq)
    feat_subj = {}
    feat_icc = {}
    can_cube = all((subj_arr == s).sum() == 8 for s in uniq)
    for k, chunks in buf.items():
        v = np.concatenate(chunks, axis=0)
        if can_cube:
            _, cube = anchor_cube(subj_arr, v)
            feat_subj[k] = np.nanmean(cube, axis=1)
            feat_icc[k] = float(icc_absolute(cube).item())
        else:
            feat_subj[k] = np.array([float(np.nanmean(v[inv == i])) for i in range(n_subj)], dtype=np.float64)
            feat_icc[k] = float('nan')

    svr_roi_all = np.concatenate(svr_roi_chunks, axis=0)
    if can_cube:
        _, svr_cube = anchor_cube(subj_arr, svr_roi_all)  # [N, 8, 116]
        svr_roi_subj = np.nanmean(svr_cube, axis=1)
    else:
        svr_roi_subj = np.stack([np.nanmean(svr_roi_all[inv == i], axis=0) for i in range(n_subj)], axis=0)

    return {
        'subjects': uniq,
        'features': feat_subj,
        'icc': feat_icc,
        'svr_roi': svr_roi_subj,
    }


@torch.no_grad()
def compute_stability_spectrum(
    hc_model,
    loader,
    owner,
    hc_args,
    hc_bundle: dict,
    device: torch.device,
    *,
    anchor_indices: tuple[int, ...] = (0, 2, 5, 7),
    delta_sd: float = 0.02,
    desc: str = '',
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """计算冻结 HC 替代脑短程线性响应矩阵 J ∈ R^{116×116} 的主导稳定谱特征值（4 锚点）。"""
    sel_x, sel_sid = [], []
    cnt_map: dict[str, int] = defaultdict(int)
    anchor_set = set(anchor_indices)
    for batch in loader:
        x_t, _, mask_t, _, _ = forecast_batch(batch, torch.device('cpu'))
        for i, sid in enumerate(batch['subj_id']):
            s = str(sid)
            idx_a = cnt_map[s]
            cnt_map[s] += 1
            if idx_a in anchor_set and bool((mask_t[i] > 0).all().item()):
                sel_x.append(x_t[i])
                sel_sid.append(s)

    n_tot = len(sel_x)
    x_all = torch.stack(sel_x, dim=0)  # [N_tot, 116, 1, 64]
    max_re_list = np.full(n_tot, np.nan, dtype=np.float64)
    mean_log_list = np.full(n_tot, np.nan, dtype=np.float64)
    bs = 256

    for start in tqdm(range(0, n_tot, bs), desc=desc, leave=False):
        end = min(n_tot, start + bs)
        xb = x_all[start:end].to(device)
        sids_b = sel_sid[start:end]
        cond_b = mapped_cond({'subj_id': sids_b}, owner, hc_args, hc_bundle, VIEW_DEMO, device)
        mu0, aux0 = hc_model(xb, condition=cond_b, num_samples=0)
        mu0_h1 = mu0[:, :, 0].float()  # [B, 116]
        ns = aux0['norm_stats']
        std_last = xb[:, :, 0, :].float().std(dim=-1).clamp_min(1e-5)  # [B, 116]
        j_mat = torch.empty((end - start, 116, 116), device=device, dtype=torch.float32)

        with fixed_revin(hc_model, ns):
            for roi_j in range(116):
                xp = xb.clone()
                step_j = delta_sd * std_last[:, roi_j]
                xp[:, roi_j, 0, -1] = xp[:, roi_j, 0, -1] + step_j
                mup, _ = hc_model(xp, condition=cond_b, num_samples=0)
                j_mat[:, :, roi_j] = (mup[:, :, 0].float() - mu0_h1) / step_j.unsqueeze(-1).clamp_min(1e-6)

        j_np = j_mat.cpu().numpy().astype(np.float64)
        for bi_local in range(end - start):
            eigs = np.linalg.eigvals(j_np[bi_local])
            mags = np.abs(eigs)
            max_re_list[start + bi_local] = float(np.max(np.real(eigs)))
            mean_log_list[start + bi_local] = float(np.mean(np.log(np.maximum(mags, 1e-6))))

    s_arr = np.asarray(sel_sid, dtype=str)
    uniq = np.unique(s_arr)
    k_a = len(anchor_indices)
    c_re = np.stack([max_re_list[s_arr == s] for s in uniq], axis=0)
    c_lg = np.stack([mean_log_list[s_arr == s] for s in uniq], axis=0)
    feats = {
        '稳定谱_最大实部': np.nanmean(c_re, axis=1),
        '稳定谱_平均对数收缩率': np.nanmean(c_lg, axis=1),
    }
    iccs = {
        '稳定谱_最大实部': float(icc_absolute(c_re).item()) if c_re.shape[1] == k_a else float('nan'),
        '稳定谱_平均对数收缩率': float(icc_absolute(c_lg).item()) if c_lg.shape[1] == k_a else float('nan'),
    }
    return uniq, feats, iccs


def _run_group_test(
    y: np.ndarray,
    group_mdd: np.ndarray,
    age: np.ndarray,
    sex: np.ndarray,
    sites: np.ndarray,
    fd: np.ndarray,
    extra_cov: Optional[np.ndarray] = None,
    *,
    permutations: int = 10000,
    seed: int = 2024,
) -> dict:
    ok = np.isfinite(y) & np.isfinite(age) & np.isfinite(sex) & np.isfinite(fd)
    if extra_cov is not None:
        ok = ok & np.isfinite(extra_cov)
    if ok.sum() < 20:
        return {'n': int(ok.sum()), 'hc_mean': np.nan, 'mdd_mean': np.nan, 'diff': np.nan,
                'cohens_d': np.nan, 'partial_r': np.nan, 'p_perm': np.nan}
    y_o, g_o = y[ok], group_mdd[ok]
    des = build_nuisance_design(age[ok], sex[ok], sites[ok], fd=fd[ok])
    if extra_cov is not None:
        des = np.column_stack([des, extra_cov[ok]])
    perm = site_permutation(g_o, y_o, des, sites[ok], permutations=permutations, seed=seed)
    hc_v, md_v = y_o[g_o == 0], y_o[g_o == 1]
    cd, _ = cohens_d_and_cliffs_delta(hc_v, md_v)
    return {
        'n': int(ok.sum()),
        'hc_mean': float(hc_v.mean()), 'mdd_mean': float(md_v.mean()),
        'diff': float(md_v.mean() - hc_v.mean()),
        'cohens_d': cd,
        'partial_r': float(perm['r'][0]),
        'p_perm': float(perm['p'][0]),
    }


def _bootstrap_partial_r_samples(
    y: np.ndarray,
    group_mdd: np.ndarray,
    age: np.ndarray,
    sex: np.ndarray,
    sites: np.ndarray,
    fd: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 20261225,
) -> np.ndarray:
    """被试级重抽样偏相关分布，用于图 3(a) 后验/重抽样密度森林图。"""
    ok = np.isfinite(y) & np.isfinite(age) & np.isfinite(sex) & np.isfinite(fd)
    des = build_nuisance_design(age[ok], sex[ok], sites[ok], fd=fd[ok])
    xr = residualize(group_mdd[ok].astype(float), des)
    yr = residualize(y[ok].astype(float), des)
    n = len(xr)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = xr[idx], yr[idx]
        xb = xb - xb.mean()
        yb = yb - yb.mean()
        denom = np.sqrt(np.square(xb).sum() * np.square(yb).sum())
        out[bi] = float((xb * yb).sum() / denom) if denom > 1e-12 else np.nan
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hc_ckpt', default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt',
                        help='仅用于构建同划分 MDD-test loader，不加载 MDD 权重做常模推理')
    parser.add_argument('--cal_ref', default='checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json')
    parser.add_argument('--seed1_hc', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-1_2025/HC/pretrain_best.pt')
    parser.add_argument('--seed1_cal_ref', default='results/局域复振子校准性能评估/中间产物/Seed-1_2025_校准参考/说明/共享阻尼校准参考.json')
    parser.add_argument('--seed2_hc', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-2_2026/HC/pretrain_best.pt')
    parser.add_argument('--seed2_cal_ref', default='results/局域复振子校准性能评估/中间产物/Seed-2_2026_校准参考/说明/共享阻尼校准参考.json')
    parser.add_argument('--data_root', default=os.environ.get('DATA_ROOT', str(default_data_root())))
    parser.add_argument('--out_dir', type=Path, default=Path('results/局域复振子校准可解释性分析'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--stage', default='all',
                        choices=('all', 'main', 'stab_hc', 'stab_mdd', 'seeds', 'analyze'),
                        help='独立进程分阶段执行（避免多线程 DataLoader fork 死锁）并持久化各阶段缓存')
    parser.add_argument('--num_samples', type=int, default=24)
    parser.add_argument('--sample_seed', type=int, default=DEFAULT_SAMPLE_SEED)
    parser.add_argument('--permutations', type=int, default=10000)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tables = args.out_dir / '表格'
    notes = args.out_dir / '说明'
    inter = args.out_dir / '中间产物'
    for d in (tables, notes, inter):
        d.mkdir(parents=True, exist_ok=True)

    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    nets = atlas['对应网络'].astype(str).to_numpy()
    meta_df = load_subject_metadata(Path(args.data_root))
    hc_sha = sha256_file(Path(args.hc_ckpt))

    p_main = inter / 'Q3_stage_main.pkl'
    p_st_hc = inter / 'Q3_stage_stab_hc.pkl'
    p_st_md = inter / 'Q3_stage_stab_mdd.pkl'
    p_seeds = inter / 'Q3_stage_seeds.pkl'

    stages = ('main', 'stab_hc', 'stab_mdd', 'seeds', 'analyze') if args.stage == 'all' else (args.stage,)

    if 'main' in stages and not p_main.is_file():
        hc_model, hc_args, hc_bundle, _ = _load_prob_checkpoint(args.hc_ckpt, device)
        hc_tr_loader, hc_tr_owner, hc_split_h = _build_split_loader(hc_args, hc_bundle, 'train', args.data_root)
        hc_te_loader, hc_te_owner, _ = _build_cohort_loader_for_ckpt(hc_args, hc_bundle, 'test', args.data_root)
        _, mdd_args, mdd_bundle, _ = _load_prob_checkpoint(args.mdd_ckpt, torch.device('cpu'))
        mdd_te_loader, mdd_te_owner, mdd_split_h = _build_cohort_loader_for_ckpt(mdd_args, mdd_bundle, 'test', args.data_root)
        cal_obj = load_shared_damping_reference(
            args.cal_ref, ref_key='HC-train', alpha=0.0, enabled=True,
            model=hc_model, expected_sha256=hc_sha, expected_split_hash=hc_split_h,
        ).to(device)
        tr_pack = extract_hc_normative_features(
            hc_model, cal_obj, hc_tr_loader, hc_tr_owner, hc_args, hc_bundle, atlas, device,
            num_samples=args.num_samples, sample_seed=args.sample_seed, compute_acw=True, desc='Q3[HC-train]',
        )
        hc_pack = extract_hc_normative_features(
            hc_model, cal_obj, hc_te_loader, hc_te_owner, hc_args, hc_bundle, atlas, device,
            num_samples=args.num_samples, sample_seed=args.sample_seed, compute_acw=True, desc='Q3[HC-test]',
        )
        md_pack = extract_hc_normative_features(
            hc_model, cal_obj, mdd_te_loader, mdd_te_owner, hc_args, hc_bundle, atlas, device,
            num_samples=args.num_samples, sample_seed=args.sample_seed, compute_acw=True, desc='Q3[MDD-test]',
        )
        with p_main.open('wb') as f:
            pickle.dump({
                'tr_pack': tr_pack, 'hc_pack': hc_pack, 'md_pack': md_pack,
                'hc_split_h': hc_split_h, 'mdd_split_h': mdd_split_h,
            }, f)
        del hc_model, cal_obj
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        print(f'[Q3 stage=main] saved -> {p_main}', flush=True)

    if 'stab_hc' in stages and not p_st_hc.is_file():
        hc_model, hc_args, hc_bundle, _ = _load_prob_checkpoint(args.hc_ckpt, device)
        hc_te_loader, hc_te_owner, _ = _build_cohort_loader_for_ckpt(hc_args, hc_bundle, 'test', args.data_root)
        hc_st = compute_stability_spectrum(hc_model, hc_te_loader, hc_te_owner, hc_args, hc_bundle, device, desc='Q3-Stab[HC-test]')
        with p_st_hc.open('wb') as f:
            pickle.dump(hc_st, f)
        del hc_model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        print(f'[Q3 stage=stab_hc] saved -> {p_st_hc}', flush=True)

    if 'stab_mdd' in stages and not p_st_md.is_file():
        hc_model, hc_args, hc_bundle, _ = _load_prob_checkpoint(args.hc_ckpt, device)
        _, mdd_args, mdd_bundle, _ = _load_prob_checkpoint(args.mdd_ckpt, torch.device('cpu'))
        mdd_te_loader, mdd_te_owner, _ = _build_cohort_loader_for_ckpt(mdd_args, mdd_bundle, 'test', args.data_root)
        md_st = compute_stability_spectrum(hc_model, mdd_te_loader, mdd_te_owner, hc_args, hc_bundle, device, desc='Q3-Stab[MDD-test]')
        with p_st_md.open('wb') as f:
            pickle.dump(md_st, f)
        del hc_model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        print(f'[Q3 stage=stab_mdd] saved -> {p_st_md}', flush=True)

    if 'seeds' in stages and not p_seeds.is_file():
        _, mdd_args, mdd_bundle, _ = _load_prob_checkpoint(args.mdd_ckpt, torch.device('cpu'))
        mdd_te_loader, mdd_te_owner, _ = _build_cohort_loader_for_ckpt(mdd_args, mdd_bundle, 'test', args.data_root)
        seed_feat_maps = {}
        for s_tag, s_ckpt, s_ref in (
            ('Seed-1_2025', args.seed1_hc, args.seed1_cal_ref),
            ('Seed-2_2026', args.seed2_hc, args.seed2_cal_ref),
        ):
            if Path(s_ckpt).is_file() and Path(s_ref).is_file():
                s_sha = sha256_file(Path(s_ckpt))
                s_mdl, s_args, s_bnd, _ = _load_prob_checkpoint(s_ckpt, device)
                s_tr_l, s_tr_o, s_sh = _build_split_loader(s_args, s_bnd, 'train', args.data_root)
                s_hc_l, s_hc_o, _ = _build_cohort_loader_for_ckpt(s_args, s_bnd, 'test', args.data_root)
                s_cal = load_shared_damping_reference(
                    s_ref, ref_key='HC-train', alpha=0.0, enabled=True,
                    model=s_mdl, expected_sha256=s_sha, expected_split_hash=s_sh,
                ).to(device)
                s_tr_p = extract_hc_normative_features(s_mdl, s_cal, s_tr_l, s_tr_o, s_args, s_bnd, atlas, device, compute_acw=False, desc=f'Q3-{s_tag}[HC-tr]')
                s_hc_p = extract_hc_normative_features(s_mdl, s_cal, s_hc_l, s_hc_o, s_args, s_bnd, atlas, device, compute_acw=False, desc=f'Q3-{s_tag}[HC-te]')
                s_md_p = extract_hc_normative_features(s_mdl, s_cal, mdd_te_loader, mdd_te_owner, s_args, s_bnd, atlas, device, compute_acw=False, desc=f'Q3-{s_tag}[MDD-te]')
                seed_feat_maps[s_tag] = (s_tr_p, s_hc_p, s_md_p)
                del s_mdl, s_cal
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
        with p_seeds.open('wb') as f:
            pickle.dump(seed_feat_maps, f)
        print(f'[Q3 stage=seeds] saved -> {p_seeds}', flush=True)

    if 'analyze' not in stages:
        return

    with p_main.open('rb') as f:
        m_dat = pickle.load(f)
    tr_pack, hc_pack, md_pack = m_dat['tr_pack'], m_dat['hc_pack'], m_dat['md_pack']
    hc_split_h, mdd_split_h = m_dat['hc_split_h'], m_dat['mdd_split_h']
    with p_st_hc.open('rb') as f:
        hc_st_s, hc_st_f, hc_st_icc = pickle.load(f)
    with p_st_md.open('rb') as f:
        md_st_s, md_st_f, md_st_icc = pickle.load(f)
    with p_seeds.open('rb') as f:
        seed_feat_maps = pickle.load(f)

    assert np.array_equal(hc_st_s, hc_pack['subjects']) and np.array_equal(md_st_s, md_pack['subjects'])
    for k in hc_st_f:
        hc_pack['features'][k] = hc_st_f[k]
        md_pack['features'][k] = md_st_f[k]
        hc_pack['icc'][k] = hc_st_icc[k]
        md_pack['icc'][k] = md_st_icc[k]

    # Align covariates for HC-train, HC-test, MDD-test
    m_tr = align_subject_metadata(tr_pack['subjects'].tolist(), meta_df, strict=True)
    m_hc = align_subject_metadata(hc_pack['subjects'].tolist(), meta_df, strict=True)
    m_md = align_subject_metadata(md_pack['subjects'].tolist(), meta_df, strict=True)
    m_all = pd.concat([m_hc, m_md], ignore_index=True)

    def _cov_arrays(mdf: pd.DataFrame):
        age = mdf['Age'].to_numpy(dtype=np.float64)
        sex = mdf['Sex'].to_numpy(dtype=np.float64)
        fd = mdf['Mean_FD_Jenkinson'].to_numpy(dtype=np.float64)
        sites = mdf['Site_ID'].astype(str).to_numpy()
        tr2 = mdf['Is_TR_2s'].to_numpy(dtype=bool)
        lm = mdf['Uniform_LowMotion_Pass'].to_numpy(dtype=bool)
        return age, sex, fd, sites, tr2, lm

    age_tr, sex_tr, fd_tr, site_tr, _, _ = _cov_arrays(m_tr)
    age_hc, sex_hc, fd_hc, site_hc, _, _ = _cov_arrays(m_hc)
    age_md, sex_md, fd_md, site_md, _, _ = _cov_arrays(m_md)
    age_all, sex_all, fd_all, site_all, tr2_all, lm_all = _cov_arrays(m_all)
    group_mdd = np.concatenate([np.zeros(len(hc_pack['subjects'])), np.ones(len(md_pack['subjects']))])

    norm_ref = FDNormativeReference.fit(age_tr, sex_tr, fd_tr, site_tr, np.ones(len(age_tr), dtype=bool), use_fd=True)
    des_tr, ok_tr = norm_ref.transform(age_tr, sex_tr, fd_tr, site_tr)
    des_hc, ok_hc = norm_ref.transform(age_hc, sex_hc, fd_hc, site_hc)
    des_md, ok_md = norm_ref.transform(age_md, sex_md, fd_md, site_md)
    des_all = np.vstack([des_hc, des_md])
    ok_all = np.concatenate([ok_hc, ok_md])

    # ── Q3.1-A: HC-test Negative Control Calibration & Site Variance Audit ──
    families = {
        '空间协同_全脑与7网络SVR': ['全脑_SVR'] + [f'{n}_SVR' for n in RSN_ORDER],
        '空间正交分解_Woodbury': ['局灶方差_sigma2', '结构化方差_L2', 'Woodbury_D_net2', 'Woodbury_D_orth2'],
        '跨时距依赖_ΔPLS': [f'ΔPLS_lag{d}_校准' for d in ALL_LAGS],
        '共享复振子主频': ['OscFreq_均值'] + [f'OscFreq_M{i}' for i in range(1, 9)],
        '共享复振子阻尼': ['OscRho_均值_校准'] + [f'OscRho_M{i}_校准' for i in range(1, 9)],
        '慢波小波占比': ['小波_Slow5占比', '小波_Slow4占比'],
        '系综延拓时间尺度': ['系综延拓_ACW50', '系综延拓_ACW0', '系综延拓_lag1'],
    }
    neg_rows = []
    z_all_map: dict[str, np.ndarray] = {}
    for fam_name, keys in families.items():
        p_means, p_vars, m_zs, s_zs = [], [], [], []
        for k in keys:
            y_tr_k = tr_pack['features'][k]
            y_hc_k = hc_pack['features'][k]
            y_md_k = md_pack['features'][k]
            y_ev_k = np.concatenate([y_hc_k, y_md_k])
            z_ev = _normative_z_from_hc_train(y_tr_k, des_tr, ok_tr, y_ev_k, des_all, ok_all)
            z_all_map[k] = z_ev
            z_hc_only = z_ev[:len(hc_pack['subjects'])]
            z_fin = z_hc_only[np.isfinite(z_hc_only)]
            m_zs.append(float(z_fin.mean()))
            s_zs.append(float(z_fin.std(ddof=1)))
            cp = calibration_pvalues(z_fin[:, None])
            p_means.append(float(cp[0, 0]))
            p_vars.append(float(cp[0, 1]))
        qm = _bh_fdr(np.asarray(p_means))
        qv = _bh_fdr(np.asarray(p_vars))
        neg_rows.append({
            '分析类型': 'HC-test负控校准', '指标族或特征': fam_name, '特征数': len(keys),
            'HC_test均值z平均': float(np.mean(m_zs)), 'HC_test标准差z平均': float(np.mean(s_zs)),
            '均值假阳性数(q<0.05)': int(np.sum(qm < 0.05)), '方差假阳性数(q<0.05)': int(np.sum(qv < 0.05)),
            '站点方差解释率eta2': np.nan, '头动偏相关r': np.nan,
        })

    # Site eta^2 & head motion audit on raw features in combined test set
    for k in ('局灶方差_sigma2', '结构化方差_L2', '全脑_SVR', 'DMN_SVR', 'Woodbury_D_net2',
              'Woodbury_D_orth2', 'ΔPLS_lag2_校准', 'OscFreq_M6', '系综延拓_ACW50'):
        y_raw = np.concatenate([hc_pack['features'][k], md_pack['features'][k]])
        eta2 = _site_eta_squared(y_raw, site_all)
        ok_f = np.isfinite(y_raw) & np.isfinite(fd_all) & np.isfinite(age_all) & np.isfinite(sex_all)
        des_nosite = build_nuisance_design(age_all[ok_f], sex_all[ok_f], site_all[ok_f], fd=None)
        r_fd = float(stats.pearsonr(residualize(fd_all[ok_f], des_nosite), residualize(y_raw[ok_f], des_nosite))[0])
        neg_rows.append({
            '分析类型': '站点与头动方差审计', '指标族或特征': k, '特征数': 1,
            'HC_test均值z平均': np.nan, 'HC_test标准差z平均': np.nan,
            '均值假阳性数(q<0.05)': np.nan, '方差假阳性数(q<0.05)': np.nan,
            '站点方差解释率eta2': eta2, '头动偏相关r': r_fd,
        })
    pd.DataFrame(neg_rows).to_csv(tables / 'Q3_HC负控校准与站点方差审计.csv', index=False, encoding='utf-8-sig')

    # Fit global SVR PC1 strictly on HC-train 7-network SVR
    tr_7svr = np.column_stack([tr_pack['features'][f'{n}_SVR'] for n in RSN_ORDER])
    ev_7svr = np.column_stack([np.concatenate([hc_pack['features'][f'{n}_SVR'], md_pack['features'][f'{n}_SVR']]) for n in RSN_ORDER])
    pca_svr = PCA(n_components=1).fit(tr_7svr)
    svr_pc1_ev = pca_svr.transform(ev_7svr)[:, 0]
    svr_pc1_var = float(pca_svr.explained_variance_ratio_[0])

    # ── Q3.1-B: 7-Network Spatial Deviation & ROI-vs-Circuit Extreme Convergence ──
    net_rows = []
    p_raw_7, p_pc1_7 = [], []
    for net in RSN_ORDER:
        k = f'{net}_SVR'
        z_k = z_all_map[k]
        res_raw = _run_group_test(z_k, group_mdd, age_all, sex_all, site_all, fd_all, permutations=args.permutations, seed=2024)
        res_pc1 = _run_group_test(z_k, group_mdd, age_all, sex_all, site_all, fd_all, extra_cov=svr_pc1_ev, permutations=args.permutations, seed=2024)
        p_raw_7.append(res_raw['p_perm'])
        p_pc1_7.append(res_pc1['p_perm'])
        net_rows.append({
            '分析项': '七网络SVR组间偏离', '网络': net, '方向与阈值': '均值z',
            'HC_ICC': hc_pack['icc'][k], 'MDD_ICC': md_pack['icc'][k],
            'HC均值或比例': res_raw['hc_mean'], 'MDD均值或比例': res_raw['mdd_mean'],
            '组差_MDD减HC': res_raw['diff'], '偏相关r': res_raw['partial_r'], 'p_perm': res_raw['p_perm'],
            'BH_q_7net': np.nan, '控SVR_PC1偏相关r': res_pc1['partial_r'], '控SVR_PC1_p': res_pc1['p_perm'],
            '控SVR_PC1_q': np.nan, 'SVR_PC1解释方差': svr_pc1_var,
        })
    q_raw_7 = _bh_fdr(np.asarray(p_raw_7))
    q_pc1_7 = _bh_fdr(np.asarray(p_pc1_7))
    for i in range(len(RSN_ORDER)):
        net_rows[i]['BH_q_7net'] = float(q_raw_7[i])
        net_rows[i]['控SVR_PC1_q'] = float(q_pc1_7[i])

    # 116-ROI normative z for extreme convergence (|z|>1.96 and |z|>2.6, positive & negative separated)
    z_roi_all = _normative_z_from_hc_train(
        tr_pack['svr_roi'], des_tr, ok_tr,
        np.vstack([hc_pack['svr_roi'], md_pack['svr_roi']]), des_all, ok_all,
    )  # [N_all, 116]
    n_hc = len(hc_pack['subjects'])
    for thr in (1.96, 2.6):
        for sign_lbl, cond_fn in (('负向极端(z<-τ)', lambda arr, t=thr: arr < -t), ('正向极端(z>+τ)', lambda arr, t=thr: arr > t)):
            ext = cond_fn(z_roi_all)  # [N_all, 116]
            ok_z = np.isfinite(z_roi_all).all(axis=1)
            # Max single-ROI prevalence in MDD vs HC
            hc_roi_rate = ext[:n_hc][ok_z[:n_hc]].mean(axis=0)
            md_roi_rate = ext[n_hc:][ok_z[n_hc:]].mean(axis=0)
            net_rows.append({
                '分析项': '单ROI极值重合上限', '网络': '116-ROI最大单区', '方向与阈值': f'{sign_lbl}|τ={thr}',
                'HC_ICC': np.nan, 'MDD_ICC': np.nan,
                'HC均值或比例': float(hc_roi_rate.max()), 'MDD均值或比例': float(md_roi_rate.max()),
                '组差_MDD减HC': float(md_roi_rate.max() - hc_roi_rate.max()),
                '偏相关r': np.nan, 'p_perm': np.nan, 'BH_q_7net': np.nan,
                '控SVR_PC1偏相关r': np.nan, '控SVR_PC1_p': np.nan, '控SVR_PC1_q': np.nan, 'SVR_PC1解释方差': np.nan,
            })
            # Network-level circuit convergence (>=1 extreme ROI in network)
            conv_p = []
            start_idx = len(net_rows)
            for net in RSN_ORDER:
                hit = ext[:, nets == net].any(axis=1).astype(np.float64)
                hit[~ok_z] = np.nan
                res_c = _run_group_test(hit, group_mdd, age_all, sex_all, site_all, fd_all, permutations=args.permutations, seed=2024)
                conv_p.append(res_c['p_perm'])
                net_rows.append({
                    '分析项': '七网络回路极值收敛(>=1ROI)', '网络': net, '方向与阈值': f'{sign_lbl}|τ={thr}',
                    'HC_ICC': np.nan, 'MDD_ICC': np.nan,
                    'HC均值或比例': res_c['hc_mean'], 'MDD均值或比例': res_c['mdd_mean'],
                    '组差_MDD减HC': res_c['diff'], '偏相关r': res_c['partial_r'], 'p_perm': res_c['p_perm'],
                    'BH_q_7net': np.nan, '控SVR_PC1偏相关r': np.nan, '控SVR_PC1_p': np.nan, '控SVR_PC1_q': np.nan, 'SVR_PC1解释方差': np.nan,
                })
            conv_q = _bh_fdr(np.asarray(conv_p))
            for i in range(len(RSN_ORDER)):
                net_rows[start_idx + i]['BH_q_7net'] = float(conv_q[i])

    pd.DataFrame(net_rows).to_csv(tables / 'Q3_七网络空间偏离与回路收敛.csv', index=False, encoding='utf-8-sig')

    # ── Q3.2: Pre-registered Timescale Families + Calibration Check + 4-Fold Robustness ──
    # Major sites (N >= 10 in combined test set) for LOSO
    s_counts = pd.Series(site_all).value_counts()
    loso_sites = s_counts[s_counts >= 10].index.tolist()

    # Pre-registered families definition
    prereg_specs = [
        # Family A1: Primary short-lag ΔPLS (2-test primary family)
        ('主族A1_短程跨时距ΔPLS(2项)', 'ΔPLS_lag2_校准', 'ΔPLS_lag2_未校准'),
        ('主族A1_短程跨时距ΔPLS(2项)', 'ΔPLS_lag1_校准', 'ΔPLS_lag1_未校准'),
        # Family A2: Extended lags ΔPLS (4-test extended family)
        ('扩展族A2_中长程ΔPLS(4项)', 'ΔPLS_lag4_校准', 'ΔPLS_lag4_未校准'),
        ('扩展族A2_中长程ΔPLS(4项)', 'ΔPLS_lag3_校准', 'ΔPLS_lag3_未校准'),
        ('扩展族A2_中长程ΔPLS(4项)', 'ΔPLS_lag5_校准', 'ΔPLS_lag5_未校准'),
        ('扩展族A2_中长程ΔPLS(4项)', 'ΔPLS_lag8_校准', 'ΔPLS_lag8_未校准'),
        # Family B1: 8 Shared Oscillator Frequencies
        *[('主族B1_共享复振子主频(8模态)', f'OscFreq_M{i}', None) for i in range(1, 9)],
        # Family B2: Shared Oscillator Damping
        ('主族B2_共享复振子阻尼', 'OscRho_均值_校准', 'OscRho_均值_未校准'),
        # Family C: Slow bands, ACW & Stability Spectrum
        ('主族C_慢波与时间尺度稳定谱', '小波_Slow5占比', None),
        ('主族C_慢波与时间尺度稳定谱', '小波_Slow4占比', None),
        ('主族C_慢波与时间尺度稳定谱', '系综延拓_ACW50', None),
        ('主族C_慢波与时间尺度稳定谱', '系综延拓_ACW0', None),
        ('主族C_慢波与时间尺度稳定谱', '系综延拓_lag1', None),
        ('主族C_慢波与时间尺度稳定谱', '稳定谱_最大实部', None),
        ('主族C_慢波与时间尺度稳定谱', '稳定谱_平均对数收缩率', None),
        # Network benchmark anchor for unified comparison
        ('空间协同参照_DMN', 'DMN_SVR', None),
        ('空间协同参照_全脑', '全脑_SVR', None),
    ]

    ts_rows = []
    q3_cache: dict[str, np.ndarray] = {}
    for fam, key, uncal_key in prereg_specs:
        if key in z_all_map:
            y_eval = z_all_map[key]
        else:
            # Stability spectrum (no HC-train computed -> evaluate directly on raw test values controlling covariates!)
            y_eval = np.concatenate([hc_pack['features'][key], md_pack['features'][key]])

        r_main = _run_group_test(y_eval, group_mdd, age_all, sex_all, site_all, fd_all, permutations=args.permutations, seed=2024)
        # Uncalibrated comparator
        if uncal_key is not None:
            z_unc = _normative_z_from_hc_train(
                tr_pack['features'][uncal_key], des_tr, ok_tr,
                np.concatenate([hc_pack['features'][uncal_key], md_pack['features'][uncal_key]]), des_all, ok_all,
            )
            r_unc = _run_group_test(z_unc, group_mdd, age_all, sex_all, site_all, fd_all, permutations=2000, seed=2024)
        else:
            r_unc = {'partial_r': np.nan, 'p_perm': np.nan}

        # TR=2.0s & Low-motion sensitivity
        r_tr2 = _run_group_test(y_eval[tr2_all], group_mdd[tr2_all], age_all[tr2_all], sex_all[tr2_all], site_all[tr2_all], fd_all[tr2_all], permutations=args.permutations, seed=2024)
        r_lm = _run_group_test(y_eval[lm_all], group_mdd[lm_all], age_all[lm_all], sex_all[lm_all], site_all[lm_all], fd_all[lm_all], permutations=args.permutations, seed=2024)

        # LOSO robustness (drop each major site in turn)
        loso_rs = []
        for s_drop in loso_sites:
            keep = (site_all != s_drop)
            rl = _run_group_test(y_eval[keep], group_mdd[keep], age_all[keep], sex_all[keep], site_all[keep], fd_all[keep], permutations=500, seed=2024)
            if np.isfinite(rl['partial_r']):
                loso_rs.append(rl['partial_r'])
        if loso_rs:
            same_sign = int(np.sum(np.sign(loso_rs) == np.sign(r_main['partial_r'])))
            loso_min = float(min(loso_rs, key=lambda v: abs(v)))
            loso_str = f'{same_sign}/{len(loso_rs)}'
        else:
            loso_min, loso_str = np.nan, ''

        # Seed-1 & Seed-2 replication
        s_r = {'Seed-1_2025': np.nan, 'Seed-2_2026': np.nan}
        s_p = {'Seed-1_2025': np.nan, 'Seed-2_2026': np.nan}
        for s_tag, (strp, shcp, smdp) in seed_feat_maps.items():
            if key in strp['features']:
                z_s = _normative_z_from_hc_train(
                    strp['features'][key], des_tr, ok_tr,
                    np.concatenate([shcp['features'][key], smdp['features'][key]]), des_all, ok_all,
                )
                rs_d = _run_group_test(z_s, group_mdd, age_all, sex_all, site_all, fd_all, permutations=2000, seed=2024)
                s_r[s_tag], s_p[s_tag] = rs_d['partial_r'], rs_d['p_perm']

        hc_icc = hc_pack['icc'].get(key, np.nan)
        md_icc = md_pack['icc'].get(key, np.nan)
        icc_pass = bool(np.isfinite(hc_icc) and np.isfinite(md_icc) and hc_icc >= 0.5 and md_icc >= 0.5)

        ts_rows.append({
            '检验族': fam, '指标': key, '通过ICC门槛': icc_pass,
            'HC_ICC': hc_icc, 'MDD_ICC': md_icc,
            'HC均值': r_main['hc_mean'], 'MDD均值': r_main['mdd_mean'],
            '组差_MDD减HC': r_main['diff'], 'Cohens_d': r_main['cohens_d'],
            '偏相关r': r_main['partial_r'], 'p_perm': r_main['p_perm'], '族内BH_q': np.nan,
            '未校准偏相关r': r_unc['partial_r'], '未校准p': r_unc['p_perm'],
            'TR2s_r': r_tr2['partial_r'], 'TR2s_p': r_tr2['p_perm'],
            '低头动_r': r_lm['partial_r'], '低头动_p': r_lm['p_perm'],
            'LOSO最小幅值r': loso_min, 'LOSO同向比例': loso_str,
            'Seed1_r': s_r['Seed-1_2025'], 'Seed1_p': s_p['Seed-1_2025'],
            'Seed2_r': s_r['Seed-2_2026'], 'Seed2_p': s_p['Seed-2_2026'],
        })

        # Save bootstrap partial-r distribution & HC/MDD z arrays for Fig 3
        if key in ('ΔPLS_lag2_校准', 'ΔPLS_lag1_校准', 'OscFreq_M6', 'OscFreq_M2', 'OscFreq_M3',
                   'OscFreq_均值', 'OscRho_均值_校准', 'DMN_SVR', '全脑_SVR',
                   '系综延拓_ACW50', '稳定谱_最大实部'):
            q3_cache[f'boot_r__{key}'] = _bootstrap_partial_r_samples(
                y_eval, group_mdd, age_all, sex_all, site_all, fd_all, n_boot=1000, seed=20261225
            ).astype(np.float32)
            q3_cache[f'z_hc__{key}'] = y_eval[:n_hc].astype(np.float32)
            q3_cache[f'z_mdd__{key}'] = y_eval[n_hc:].astype(np.float32)

    df_ts = pd.DataFrame(ts_rows)
    # Within-family BH-FDR correction (strictly pre-registered families!)
    for fam_name, grp_idx in df_ts.groupby('检验族').groups.items():
        pvals = df_ts.loc[grp_idx, 'p_perm'].to_numpy(dtype=np.float64)
        ok_p = np.isfinite(pvals)
        if ok_p.any():
            qs = _bh_fdr(pvals[ok_p])
            idx_list = list(grp_idx)
            for pos, qv in zip(np.flatnonzero(ok_p), qs):
                df_ts.at[idx_list[pos], '族内BH_q'] = float(qv)
    df_ts.to_csv(tables / 'Q3_预注册时间尺度偏离与四重稳健性.csv', index=False, encoding='utf-8-sig')

    # ── Q3.2 Joint Network × Temporal Regression Semi-Partial R² Decomposition ──
    # Pick top significant shared osc freq mode dynamically from OscFreq_M1..M8 (or M6 if tied)
    osc_sub = df_ts[df_ts['检验族'] == '主族B1_共享复振子主频(8模态)'].sort_values('p_perm')
    top_osc = str(osc_sub.iloc[0]['指标'])
    joint_keys = ['DMN_SVR', 'ΔPLS_lag2_校准', 'ΔPLS_lag1_校准', top_osc]
    ok_j = np.isfinite(age_all) & np.isfinite(sex_all) & np.isfinite(fd_all) & np.isfinite(svr_pc1_ev)
    for jk in joint_keys:
        ok_j = ok_j & np.isfinite(z_all_map[jk])
    des_j = build_nuisance_design(age_all[ok_j], sex_all[ok_j], site_all[ok_j], fd=fd_all[ok_j])
    y_g = residualize(group_mdd[ok_j].astype(float), des_j)
    X_cols = [residualize(z_all_map[jk][ok_j], des_j) for jk in joint_keys]
    X_cols.append(residualize(svr_pc1_ev[ok_j], des_j))
    col_names = joint_keys + ['全脑SVR_PC1']
    X_mat = np.column_stack(X_cols)
    # Standardize columns for interpretable beta
    X_mat = (X_mat - X_mat.mean(axis=0)) / np.maximum(X_mat.std(axis=0), 1e-12)
    y_g = (y_g - y_g.mean()) / max(y_g.std(), 1e-12)
    beta_full, *_ = np.linalg.lstsq(X_mat, y_g, rcond=None)
    resid_full = y_g - X_mat @ beta_full
    ss_tot = float(np.square(y_g).sum())
    ss_res_full = float(np.square(resid_full).sum())
    r2_full = 1.0 - ss_res_full / ss_tot
    df_err = len(y_g) - X_mat.shape[1] - 1
    s2 = ss_res_full / max(df_err, 1)
    cov_b = s2 * np.linalg.pinv(X_mat.T @ X_mat)

    joint_rows = []
    for ci, cname in enumerate(col_names):
        X_red = np.delete(X_mat, ci, axis=1)
        b_red, *_ = np.linalg.lstsq(X_red, y_g, rcond=None)
        r2_red = 1.0 - float(np.square(y_g - X_red @ b_red).sum()) / ss_tot
        semi_r2 = max(r2_full - r2_red, 0.0)
        se = float(np.sqrt(max(cov_b[ci, ci], 1e-15)))
        t_val = float(beta_full[ci] / se)
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=max(df_err, 1)))
        joint_rows.append({
            '自变量': cname, '标准化beta': float(beta_full[ci]), 't值': t_val, 'p值': p_val,
            '半偏R2': semi_r2, '全模型R2': r2_full, '有效被试数': int(ok_j.sum()),
        })
    pd.DataFrame(joint_rows).to_csv(tables / 'Q3_网络与时间偏离联合回归分解.csv', index=False, encoding='utf-8-sig')

    np.savez_compressed(inter / 'Q3_绘图缓存.npz', **q3_cache)
    q3_meta = {
        'hc_ckpt': args.hc_ckpt, 'hc_sha256': hc_sha,
        'hc_split_hash': hc_split_h, 'mdd_split_hash': mdd_split_h,
        'cal_ref': args.cal_ref, 'cal_ref_key': 'HC-train',
        'n_hc_train': int(len(tr_pack['subjects'])),
        'n_hc_test': int(n_hc), 'n_mdd_test': int(len(md_pack['subjects'])),
        'n_tr2s': int(tr2_all.sum()), 'n_low_motion': int(lm_all.sum()),
        'loso_sites': loso_sites, 'svr_pc1_var_ratio': svr_pc1_var,
        'top_osc_mode': top_osc,
    }
    (notes / 'Q3_常模审计摘要.json').write_text(json.dumps(q3_meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Q3 normative deviation audit complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
