# coding=utf-8
"""Q3 MDD 相对健康常模的空间与时间联合偏离审计模块。

严格遵循《脑动力学四大科学问题可解释性分析方案》第五节 Q3：
  1. 健康标尺与留出校准：全程冻结 V9 HC 权重 + HC-train 共享阻尼参考 (alpha=0.0) + hc3 共享人口学；
     仅在 HC-train 拟合线性高斯常模（控 Age + Sex + Site_ID + Mean_FD_Jenkinson）与七网络 PC1；
     分别在 HC-val 与 HC-test 检查中心、离散度、95% 尾部覆盖率与站点残差，明确单列缺少健康参考的站点；
  2. 空间主分析：全脑与七网络 SVR 组间偏离（10,000 次站点内 Freedman-Lane 置换 + 7 网 BH-FDR），
     同时执行两种共同因子控制（HC-train 七网络 PC1 与排除目标网络的其余六网络均值），
     并用真实历史 FC64 复核同口径方向；
  3. 时间主分析：全脑 ΔPLS（主族 lag 1/2；lag 4 与留出 lag 3/5/8 分列），补充共享复振子频率/阻尼
     与观测 BOLD 轨迹 ACF(lag 1..8)，核验时间评分差异是否对应可见的动力学变化；
  4. 网络 × 时间联合定位：按七大功能网络切片提取同一模型的精确边际分布 (mu_n, L_n, sigma_n, rho_u_n, omega_u_n)
     重新计算每维网络边际 ΔPLS_{n,d}，检验组别×网络与组别×lag 交互，对 7 网络 × lag 1/2 共 14 单元统一 BH-FDR；
     将全脑 SVR、网络剩余偏差与时间特征分块进入同一协变量回归模型，报告各块独立半偏 R² 与 2,000 次 Bootstrap 95% CI，
     并完成未校准时间核、仅 TR=2.0 s、低头动、逐站点剔除（LOSO）与三随机种子方向复核。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
import torch
from tqdm import tqdm

from analysis.aal_atlas import load_analysis_atlas
from analysis.local_osc_normative_audit import _normative_z_from_hc_train, _run_group_test, _site_eta_squared
from analysis.metadata_registry import align_subject_metadata, load_subject_metadata
from analysis.multiscale_interaction_audit import _acf_lags_1_to_8, _boot_ci_mean
from analysis.normative_markers import calibration_pvalues
from analysis.normative_subtyping import FDNormativeReference, build_nuisance_design
from analysis.pathology_dynamics import anchor_cube, icc_absolute, residualize, site_permutation
from analysis.prob_eval import _bh_fdr, _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from analysis.shared_damping_train_ref import _build_split_loader
from analysis.shared_damping_val_scan import _cov_from_aux
from analysis.temporal_coupling_utils import ALL_LAGS, VIEW_DEMO, mapped_cond, sha256_file
from main import forecast_batch
from model import default_data_root
from models.temporal_calibration import load_shared_damping_reference
from train.paired_horizon import paired_horizon_log_scores

RSN_ORDER: tuple[str, ...] = ('DMN', 'SN', 'FN', 'LN', 'DAN', 'SMN', 'VN')


def _mean_within_fc(series_bfk: torch.Tensor, idx_list: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """计算 [B, F, K] 真实历史全脑平均正/有符号 FC 及各网络内部平均 FC。"""
    xc = series_bfk.float() - series_bfk.float().mean(dim=-1, keepdim=True)
    xn = xc / xc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    mat = torch.matmul(xn, xn.transpose(-1, -2))  # [B, F, F]
    f = mat.shape[-1]
    iu = torch.triu_indices(f, f, offset=1, device=mat.device)
    all_fc = mat[:, iu[0], iu[1]].mean(dim=-1).cpu().numpy()
    net_fcs = []
    for idx in idx_list:
        t_idx = torch.as_tensor(idx, device=mat.device, dtype=torch.long)
        sub = mat.index_select(1, t_idx).index_select(2, t_idx)
        m = len(idx)
        ju = torch.triu_indices(m, m, offset=1, device=mat.device)
        net_fcs.append(sub[:, ju[0], ju[1]].mean(dim=-1).cpu().numpy())
    return all_fc, net_fcs


@torch.no_grad()
def extract_q3_features(
    hc_model,
    cal_obj,
    loader,
    owner,
    hc_args,
    hc_bundle: dict,
    atlas: pd.DataFrame,
    device: torch.device,
    *,
    include_uncal: bool = True,
    desc: str = '',
) -> dict:
    """提取全脑/7网络 SVR、真实历史 FC64、观测 ACF(1..8)、共享振子参数及逐网络边际 ΔPLS。"""
    nets = atlas['对应网络'].astype(str).to_numpy()
    net_indices = [np.flatnonzero(nets == n) for n in RSN_ORDER]
    net_idx_tensors = [torch.as_tensor(idx, device=device, dtype=torch.long) for idx in net_indices]

    buf: dict[str, list[np.ndarray]] = defaultdict(list)
    subj_list: list[str] = []

    for batch in tqdm(loader, desc=desc, leave=False):
        x, target, mask, _, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, owner, hc_args, hc_bundle, VIEW_DEMO, device)
        b = target.shape[0]
        tgt = target.float()
        xh = x[:, :, 0, :].float()

        mu, aux_raw = hc_model(x, condition=cond, num_samples=0, return_temporal_logits=True)
        mu = mu.float()
        aux_cal = cal_obj(aux_raw)

        cov_raw = _cov_from_aux(aux_raw, b)
        cov_cal = _cov_from_aux(aux_cal, b)
        L = cov_cal['L'].float()
        sigma = cov_cal['sigma'].float()
        rz_c, rz_r = cov_cal['rho_z'].float(), cov_raw['rho_z'].float()
        wz = cov_cal['omega_z'].float()
        fz = cov_cal['freq_z_hz'].float()
        ru = cov_cal['rho_u'].float()
        wu = cov_cal['omega_u'].float()

        # 1. Whole-brain & 7-network SVR
        lr_v = L.square().sum(dim=-1)
        dg_v = sigma.square()
        svr_bf = (lr_v / (lr_v + dg_v).clamp_min(1e-12)).mean(dim=1).cpu().numpy()  # [B, 116]
        buf['全脑_SVR'].append(svr_bf.mean(axis=1))
        for net, idx in zip(RSN_ORDER, net_indices):
            buf[f'{net}_SVR'].append(svr_bf[:, idx].mean(axis=1))

        # 2. Observed history FC64 & observed future ACF(1..8)
        all_fc, net_fcs = _mean_within_fc(xh, net_indices)
        buf['全脑_真实历史FC64'].append(all_fc)
        for net, nfc in zip(RSN_ORDER, net_fcs):
            buf[f'{net}_真实历史FC64'].append(nfc)

        acf_obs = _acf_lags_1_to_8(torch.cat([xh, tgt], dim=-1))  # [B, 116, 8] on full 96-TR real BOLD
        acf_all = torch.nanmean(acf_obs, dim=1).cpu().numpy()      # [B, 8]
        for lag_i in (1, 2, 3, 4, 5, 8):
            buf[f'观测ACF_lag{lag_i}'].append(acf_all[:, lag_i - 1])

        # 3. Shared oscillator parameters
        fz_np = fz.cpu().numpy()
        rz_c_np = rz_c.cpu().numpy()
        buf['OscFreq_均值'].append(fz_np.mean(axis=1))
        buf['OscRho_均值_校准'].append(rz_c_np.mean(axis=1))
        for mi in range(fz_np.shape[1]):
            buf[f'OscFreq_M{mi+1}'].append(fz_np[:, mi])

        # 4. Whole-brain ΔPLS (calibrated + optional uncalibrated)
        def _dpls_subset(mu_s, tgt_s, L_s, sig_s, rz_s, wz_s, ru_s, wu_s, lags_use=ALL_LAGS):
            c_ind = {'L': L_s, 'sigma': sig_s, 'rho_z': torch.zeros_like(rz_s), 'omega_z': torch.zeros_like(wz_s),
                     'rho_u': torch.zeros_like(ru_s), 'omega_u': torch.zeros_like(wu_s)}
            c_ful = {'L': L_s, 'sigma': sig_s, 'rho_z': rz_s, 'omega_z': wz_s, 'rho_u': ru_s, 'omega_u': wu_s}
            si, ci = paired_horizon_log_scores(mu_s, tgt_s, c_ind, mask, lags=lags_use, chunk_size=1024)
            sf, cf = paired_horizon_log_scores(mu_s, tgt_s, c_ful, mask, lags=lags_use, chunk_size=1024)
            pi = (si / ci.clamp_min(1)).masked_fill(ci == 0, float('nan'))
            pf = (sf / cf.clamp_min(1)).masked_fill(cf == 0, float('nan'))
            return (pf - pi).cpu().numpy()  # [B, len(lags_use)]

        dpls_wb_cal = _dpls_subset(mu, tgt, L, sigma, rz_c, wz, ru, wu)
        for ji, lag in enumerate(ALL_LAGS):
            buf[f'全脑_ΔPLS_lag{lag}_校准'].append(dpls_wb_cal[:, ji])
        if include_uncal:
            dpls_wb_raw = _dpls_subset(mu, tgt, L, sigma, rz_r, wz, ru, wu)
            for ji, lag in enumerate(ALL_LAGS):
                buf[f'全脑_ΔPLS_lag{lag}_未校准'].append(dpls_wb_raw[:, ji])

        # 5. Exact per-network marginal joint ΔPLS_{n, d} (recomputed over exact network ROI slice!)
        for net, tidx in zip(RSN_ORDER, net_idx_tensors):
            mu_n = mu.index_select(1, tidx)
            tgt_n = tgt.index_select(1, tidx)
            L_n = L.index_select(2, tidx)
            sig_n = sigma.index_select(2, tidx)
            ru_n = ru.index_select(1, tidx)
            wu_n = wu.index_select(1, tidx)
            dpls_n = _dpls_subset(mu_n, tgt_n, L_n, sig_n, rz_c, wz, ru_n, wu_n)
            for ji, lag in enumerate(ALL_LAGS):
                buf[f'{net}_ΔPLS_lag{lag}_校准'].append(dpls_n[:, ji])
            if include_uncal:
                dpls_n_r = _dpls_subset(mu_n, tgt_n, L_n, sig_n, rz_r, wz, ru_n, wu_n, lags_use=(1, 2))
                for ji, lag in enumerate((1, 2)):
                    buf[f'{net}_ΔPLS_lag{lag}_未校准'].append(dpls_n_r[:, ji])

        subj_list.extend(str(s) for s in batch['subj_id'])

    subj_arr = np.asarray(subj_list, dtype=str)
    uniq, inv = np.unique(subj_arr, return_inverse=True)
    n_subj = len(uniq)
    can_cube = all((subj_arr == s).sum() == 8 for s in uniq)
    feats, iccs = {}, {}
    for k, chunks in buf.items():
        v = np.concatenate(chunks, axis=0)
        if can_cube:
            _, cube = anchor_cube(subj_arr, v)
            feats[k] = np.nanmean(cube, axis=1)
            iccs[k] = float(icc_absolute(cube).item())
        else:
            feats[k] = np.array([float(np.nanmean(v[inv == i])) for i in range(n_subj)], dtype=np.float64)
            iccs[k] = float('nan')
    return {'subjects': uniq, 'features': feats, 'icc': iccs}


def _bootstrap_r_ci(
    y: np.ndarray,
    group_mdd: np.ndarray,
    age: np.ndarray,
    sex: np.ndarray,
    sites: np.ndarray,
    fd: np.ndarray,
    extra_cov: Optional[np.ndarray] = None,
    *,
    n_boot: int = 2000,
    seed: int = 20261226,
) -> tuple[float, float, np.ndarray]:
    ok = np.isfinite(y) & np.isfinite(age) & np.isfinite(sex) & np.isfinite(fd)
    if extra_cov is not None:
        ok = ok & np.isfinite(extra_cov)
    if ok.sum() < 20:
        return np.nan, np.nan, np.array([], dtype=np.float64)
    des = build_nuisance_design(age[ok], sex[ok], sites[ok], fd=fd[ok])
    if extra_cov is not None:
        des = np.column_stack([des, extra_cov[ok]])
    xr = residualize(group_mdd[ok].astype(float), des)
    yr = residualize(y[ok].astype(float), des)
    n = len(xr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb = xr[idx]
    yb = yr[idx]
    xb = xb - xb.mean(axis=1, keepdims=True)
    yb = yb - yb.mean(axis=1, keepdims=True)
    num = (xb * yb).sum(axis=1)
    den = np.sqrt(np.square(xb).sum(axis=1) * np.square(yb).sum(axis=1))
    rs = np.divide(num, den, out=np.full(n_boot, np.nan), where=den > 1e-12)
    lo, hi = np.nanpercentile(rs, [2.5, 97.5])
    return float(lo), float(hi), rs


def _block_semi_partial_r2(
    y_res: np.ndarray,
    blocks: dict[str, np.ndarray],
    *,
    n_boot: int = 2000,
    seed: int = 20261226,
) -> list[dict]:
    """三块特征进入同一协变量残差化回归模型，计算每块独立半偏 ΔR²、F 检验与 2,000 次 Bootstrap 95% CI。"""
    names = list(blocks.keys())
    mats = [blocks[k] for k in names]
    X_full = np.column_stack(mats)
    n = len(y_res)

    def _r2(X: np.ndarray, y: np.ndarray) -> float:
        yc = y - y.mean()
        ss_tot = float(np.square(yc).sum())
        if ss_tot <= 1e-12:
            return 0.0
        beta, *_ = np.linalg.lstsq(X, yc, rcond=None)
        ss_res = float(np.square(yc - X @ beta).sum())
        return max(0.0, 1.0 - ss_res / ss_tot)

    r2_full = _r2(X_full, y_res)
    p_full = X_full.shape[1]
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))

    rows = []
    col_starts = np.cumsum([0] + [m.shape[1] for m in mats])
    for bi, bname in enumerate(names):
        c0, c1 = int(col_starts[bi]), int(col_starts[bi + 1])
        df_blk = c1 - c0
        X_red = np.delete(X_full, np.arange(c0, c1), axis=1)
        r2_only = _r2(mats[bi], y_res)
        r2_red = _r2(X_red, y_res)
        sr2 = max(0.0, r2_full - r2_red)
        df_err = max(n - p_full - 1, 1)
        f_stat = (sr2 / max(df_blk, 1)) / max((1.0 - r2_full) / df_err, 1e-12)
        p_val = float(stats.f.sf(f_stat, df_blk, df_err))

        # 2,000-bootstrap 95% CI for unique semi-partial R²
        b_sr2 = np.empty(n_boot, dtype=np.float64)
        for k in range(n_boot):
            ii = boot_idx[k]
            b_sr2[k] = max(0.0, _r2(X_full[ii], y_res[ii]) - _r2(X_red[ii], y_res[ii]))
        lo, hi = np.percentile(b_sr2, [2.5, 97.5])
        rows.append({
            '回归块': bname, '块维度df': df_blk, '有效人数': n,
            '单独解释R2': r2_only, '全模型R2': r2_full,
            '独立半偏R2': sr2, '半偏R2_CI下': float(lo), '半偏R2_CI上': float(hi),
            '共享重叠R2(单独减独立)': max(0.0, r2_only - sr2),
            'F统计量': float(f_stat), 'p值': p_val,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hc_ckpt', default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt',
                        help='仅用于构造 MDD-test loader，不加载 MDD 权重')
    parser.add_argument('--cal_ref', default='checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json')
    parser.add_argument('--seed1_hc', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-1_2025/HC/pretrain_best.pt')
    parser.add_argument('--seed1_cal', default='results/局域复振子校准性能评估/中间产物/Seed-1_2025_校准参考/说明/共享阻尼校准参考.json')
    parser.add_argument('--seed2_hc', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-2_2026/HC/pretrain_best.pt')
    parser.add_argument('--seed2_cal', default='results/局域复振子校准性能评估/中间产物/Seed-2_2026_校准参考/说明/共享阻尼校准参考.json')
    parser.add_argument('--data_root', default=os.environ.get('DATA_ROOT', str(default_data_root())))
    parser.add_argument('--out_dir', type=Path, default=Path('results/脑动力学四大科学问题可解释性分析'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--permutations', type=int, default=10000)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tables = args.out_dir / '表格'
    notes = args.out_dir / '说明'
    inter = args.out_dir / '中间产物'
    for d in (tables, notes, inter):
        d.mkdir(parents=True, exist_ok=True)

    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    meta_df = load_subject_metadata(Path(args.data_root))

    hc_sha = sha256_file(Path(args.hc_ckpt))
    hc_model, hc_args, hc_bundle, _ = _load_prob_checkpoint(args.hc_ckpt, device)
    tr_loader, tr_owner, hc_split_h = _build_split_loader(hc_args, hc_bundle, 'train', args.data_root)
    val_loader, val_owner, _ = _build_split_loader(hc_args, hc_bundle, 'val', args.data_root)
    hc_te_loader, hc_te_owner, _ = _build_cohort_loader_for_ckpt(hc_args, hc_bundle, 'test', args.data_root)
    _, mdd_args, mdd_bundle, _ = _load_prob_checkpoint(args.mdd_ckpt, torch.device('cpu'))
    mdd_te_loader, mdd_te_owner, mdd_split_h = _build_cohort_loader_for_ckpt(mdd_args, mdd_bundle, 'test', args.data_root)

    cal_obj = load_shared_damping_reference(
        args.cal_ref, ref_key='HC-train', alpha=0.0, enabled=True,
        model=hc_model, expected_sha256=hc_sha, expected_split_hash=hc_split_h,
    ).to(device)

    raw_cache_path = inter / 'Q3_特征提取缓存.pt'
    if raw_cache_path.is_file():
        saved_raw = torch.load(raw_cache_path, map_location='cpu', weights_only=False)
        tr_pack, val_pack, hc_pack, md_pack, seed_packs = (
            saved_raw['tr_pack'], saved_raw['val_pack'], saved_raw['hc_pack'], saved_raw['md_pack'], saved_raw['seed_packs']
        )
    else:
        tr_pack = extract_q3_features(hc_model, cal_obj, tr_loader, tr_owner, hc_args, hc_bundle, atlas, device, include_uncal=True, desc='Q3[HC-train]')
        val_pack = extract_q3_features(hc_model, cal_obj, val_loader, val_owner, hc_args, hc_bundle, atlas, device, include_uncal=False, desc='Q3[HC-val]')
        hc_pack = extract_q3_features(hc_model, cal_obj, hc_te_loader, hc_te_owner, hc_args, hc_bundle, atlas, device, include_uncal=True, desc='Q3[HC-test]')
        md_pack = extract_q3_features(hc_model, cal_obj, mdd_te_loader, mdd_te_owner, hc_args, hc_bundle, atlas, device, include_uncal=True, desc='Q3[MDD-test]')
        del hc_model, cal_obj
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        # Multi-seed HC direction replication (Seed-1 & Seed-2 on HC-test & MDD-test with exact covariate control)
        seed_packs = {}
        for s_tag, s_ckpt, s_ref in (('Seed-1_2025', args.seed1_hc, args.seed1_cal), ('Seed-2_2026', args.seed2_hc, args.seed2_cal)):
            if Path(s_ckpt).is_file() and Path(s_ref).is_file():
                s_sha = sha256_file(Path(s_ckpt))
                s_mdl, s_args, s_bnd, _ = _load_prob_checkpoint(s_ckpt, device)
                s_hc_l, s_hc_o, s_sh = _build_cohort_loader_for_ckpt(s_args, s_bnd, 'test', args.data_root)
                s_cal = load_shared_damping_reference(
                    s_ref, ref_key='HC-train', alpha=0.0, enabled=True,
                    model=s_mdl, expected_sha256=s_sha, expected_split_hash=s_sh,
                ).to(device)
                shc_p = extract_q3_features(s_mdl, s_cal, s_hc_l, s_hc_o, s_args, s_bnd, atlas, device, include_uncal=False, desc=f'Q3-{s_tag}[HC-te]')
                smd_p = extract_q3_features(s_mdl, s_cal, mdd_te_loader, mdd_te_owner, s_args, s_bnd, atlas, device, include_uncal=False, desc=f'Q3-{s_tag}[MDD-te]')
                seed_packs[s_tag] = (shc_p, smd_p)
                del s_mdl, s_cal
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
        torch.save({'tr_pack': tr_pack, 'val_pack': val_pack, 'hc_pack': hc_pack, 'md_pack': md_pack, 'seed_packs': seed_packs}, raw_cache_path)

    # Align metadata & fit HC-train normative reference
    def _cov(subjs):
        m = align_subject_metadata(subjs.tolist(), meta_df, strict=True)
        return (
            m['Age'].to_numpy(np.float64),
            m['Sex'].to_numpy(np.float64),
            m['Mean_FD_Jenkinson'].to_numpy(np.float64),
            m['Site_ID'].astype(str).to_numpy(),
            m['Is_TR_2s'].to_numpy(bool),
            m['Uniform_LowMotion_Pass'].to_numpy(bool),
        )

    age_tr, sex_tr, fd_tr, site_tr, _, _ = _cov(tr_pack['subjects'])
    age_va, sex_va, fd_va, site_va, _, _ = _cov(val_pack['subjects'])
    age_hc, sex_hc, fd_hc, site_hc, tr2_hc, lm_hc = _cov(hc_pack['subjects'])
    age_md, sex_md, fd_md, site_md, tr2_md, lm_md = _cov(md_pack['subjects'])

    age_all = np.concatenate([age_hc, age_md])
    sex_all = np.concatenate([sex_hc, sex_md])
    fd_all = np.concatenate([fd_hc, fd_md])
    site_all = np.concatenate([site_hc, site_md])
    tr2_all = np.concatenate([tr2_hc, tr2_md])
    lm_all = np.concatenate([lm_hc, lm_md])
    n_hc = len(hc_pack['subjects'])
    group_mdd = np.concatenate([np.zeros(n_hc), np.ones(len(md_pack['subjects']))])

    norm_ref = FDNormativeReference.fit(age_tr, sex_tr, fd_tr, site_tr, np.ones(len(age_tr), bool), use_fd=True)
    des_tr, ok_tr = norm_ref.transform(age_tr, sex_tr, fd_tr, site_tr)
    des_va, ok_va = norm_ref.transform(age_va, sex_va, fd_va, site_va)
    des_hc, ok_hc = norm_ref.transform(age_hc, sex_hc, fd_hc, site_hc)
    des_md, ok_md = norm_ref.transform(age_md, sex_md, fd_md, site_md)
    des_all = np.vstack([des_hc, des_md])
    ok_all = np.concatenate([ok_hc, ok_md])

    # Missing-site audit (sites present in val/test but absent in HC-train)
    train_sites_set = set(norm_ref.sites.tolist())
    missing_hc_val = sorted(set(site_va.tolist()) - train_sites_set)
    missing_hc_te = sorted(set(site_hc.tolist()) - train_sites_set)
    missing_md_te = sorted(set(site_md.tolist()) - train_sites_set)

    # ── Step 1: HC-val & HC-test Holdout Calibration Audit (补表3A) ──
    all_keys = sorted(tr_pack['features'].keys())
    z_val_map: dict[str, np.ndarray] = {}
    z_all_map: dict[str, np.ndarray] = {}
    for k in all_keys:
        if k in val_pack['features']:
            z_val_map[k] = _normative_z_from_hc_train(tr_pack['features'][k], des_tr, ok_tr, val_pack['features'][k], des_va, ok_va)
        y_ev = np.concatenate([hc_pack['features'][k], md_pack['features'][k]])
        z_all_map[k] = _normative_z_from_hc_train(tr_pack['features'][k], des_tr, ok_tr, y_ev, des_all, ok_all)

    cal_check_keys = (
        ['全脑_SVR'] + [f'{n}_SVR' for n in RSN_ORDER]
        + [f'全脑_ΔPLS_lag{d}_校准' for d in ALL_LAGS]
        + [f'{n}_ΔPLS_lag{d}_校准' for n in RSN_ORDER for d in (1, 2)]
        + ['OscFreq_均值', 'OscFreq_M6', 'OscRho_均值_校准', '全脑_真实历史FC64', '观测ACF_lag1', '观测ACF_lag2']
    )
    rows_3a = []
    for split_lbl, z_src, s_vec in (('HC-val', z_val_map, site_va), ('HC-test', {k: v[:n_hc] for k, v in z_all_map.items()}, site_hc)):
        pm_list, pv_list = [], []
        s_idx = len(rows_3a)
        for k in cal_check_keys:
            zf = z_src[k]
            ok = np.isfinite(zf)
            zv = zf[ok]
            cp = calibration_pvalues(zv[:, None])
            tail95 = float(np.mean(np.abs(zv) <= 1.96)) if zv.size else np.nan
            site_res_eta2 = _site_eta_squared(zv, s_vec[ok]) if zv.size > 10 else np.nan
            pm_list.append(float(cp[0, 0]))
            pv_list.append(float(cp[0, 1]))
            rows_3a.append({
                '留出划分': split_lbl, '指标': k, '有效人数': int(zv.size),
                '均值z': float(zv.mean()) if zv.size else np.nan,
                '标准差z': float(zv.std(ddof=1)) if zv.size > 1 else np.nan,
                '95%中心覆盖率(|z|<=1.96)': tail95,
                '均值p': float(cp[0, 0]), '均值q': np.nan,
                '方差p': float(cp[0, 1]), '方差q': np.nan,
                '残余站点eta2': site_res_eta2, '校准合格': False,
            })
        qm = _bh_fdr(np.asarray(pm_list))
        qv = _bh_fdr(np.asarray(pv_list))
        for j in range(len(cal_check_keys)):
            rows_3a[s_idx + j]['均值q'] = float(qm[j])
            rows_3a[s_idx + j]['方差q'] = float(qv[j])
            rows_3a[s_idx + j]['校准合格'] = bool(qm[j] >= 0.05 and qv[j] >= 0.05)
    df_3a = pd.DataFrame(rows_3a)
    df_3a.to_csv(tables / '补表3A_HC留出常模校准与缺失站点审计.csv', index=False, encoding='utf-8-sig')

    # Fit HC-train 7-network SVR PC1
    tr_7svr = np.column_stack([tr_pack['features'][f'{n}_SVR'] for n in RSN_ORDER])
    ev_7svr_raw = np.column_stack([np.concatenate([hc_pack['features'][f'{n}_SVR'], md_pack['features'][f'{n}_SVR']]) for n in RSN_ORDER])
    pca_svr = PCA(n_components=1).fit(tr_7svr)
    svr_pc1_ev = pca_svr.transform(ev_7svr_raw)[:, 0]
    svr_pc1_var = float(pca_svr.explained_variance_ratio_[0])

    # ── Step 2: Spatial Primary Analysis (Whole-Brain + 7-Net SVR + Dual Common Controls + Real FC64) ──
    rows_3b = []
    p_raw_7, p_pc1_7, p_lono_7, p_fc_7 = [], [], [], []
    # Whole-brain SVR & FC64 first
    for k_wb, tag_wb in (('全脑_SVR', '全脑_SVR'), ('全脑_真实历史FC64', '全脑_真实历史FC64')):
        r_wb = _run_group_test(z_all_map[k_wb], group_mdd, age_all, sex_all, site_all, fd_all, permutations=args.permutations, seed=2024)
        lo_wb, hi_wb, _ = _bootstrap_r_ci(z_all_map[k_wb], group_mdd, age_all, sex_all, site_all, fd_all)
        rows_3b.append({
            '网络或范围': tag_wb, '有效人数': r_wb['n'], 'HC_ICC': hc_pack['icc'][k_wb], 'MDD_ICC': md_pack['icc'][k_wb],
            '原始偏相关r': r_wb['partial_r'], '原始CI下': lo_wb, '原始CI上': hi_wb, '原始Cohens_d': r_wb['cohens_d'],
            '原始p_perm': r_wb['p_perm'], '原始BH_q_7网': np.nan,
            '控PC1偏相关r': np.nan, '控PC1_CI下': np.nan, '控PC1_CI上': np.nan, '控PC1_p': np.nan, '控PC1_q': np.nan,
            '控其余6网均值r': np.nan, '控其余6网_p': np.nan, '控其余6网_q': np.nan,
            '真实历史FC64偏相关r': np.nan, '真实历史FC64_p': np.nan, '真实历史FC64_q': np.nan,
        })

    net_start = len(rows_3b)
    q3_cache: dict[str, np.ndarray] = {}
    for net in RSN_ORDER:
        k_svr = f'{net}_SVR'
        k_fc = f'{net}_真实历史FC64'
        z_net = z_all_map[k_svr]
        # Leave-one-network-out mean SVR z across the other 6 networks
        other_6 = np.nanmean(np.column_stack([z_all_map[f'{m}_SVR'] for m in RSN_ORDER if m != net]), axis=1)

        r_raw = _run_group_test(z_net, group_mdd, age_all, sex_all, site_all, fd_all, permutations=args.permutations, seed=2024)
        lo_raw, hi_raw, boot_raw = _bootstrap_r_ci(z_net, group_mdd, age_all, sex_all, site_all, fd_all)
        r_pc1 = _run_group_test(z_net, group_mdd, age_all, sex_all, site_all, fd_all, extra_cov=svr_pc1_ev, permutations=args.permutations, seed=2024)
        lo_pc1, hi_pc1, boot_pc1 = _bootstrap_r_ci(z_net, group_mdd, age_all, sex_all, site_all, fd_all, extra_cov=svr_pc1_ev)
        r_lono = _run_group_test(z_net, group_mdd, age_all, sex_all, site_all, fd_all, extra_cov=other_6, permutations=args.permutations, seed=2024)
        r_fc = _run_group_test(z_all_map[k_fc], group_mdd, age_all, sex_all, site_all, fd_all, permutations=args.permutations, seed=2024)

        q3_cache[f'boot_svr_raw__{net}'] = boot_raw.astype(np.float32)
        q3_cache[f'boot_svr_pc1__{net}'] = boot_pc1.astype(np.float32)
        q3_cache[f'z_hc_svr__{net}'] = z_net[:n_hc].astype(np.float32)
        q3_cache[f'z_mdd_svr__{net}'] = z_net[n_hc:].astype(np.float32)

        p_raw_7.append(r_raw['p_perm'])
        p_pc1_7.append(r_pc1['p_perm'])
        p_lono_7.append(r_lono['p_perm'])
        p_fc_7.append(r_fc['p_perm'])
        rows_3b.append({
            '网络或范围': net, '有效人数': r_raw['n'], 'HC_ICC': hc_pack['icc'][k_svr], 'MDD_ICC': md_pack['icc'][k_svr],
            '原始偏相关r': r_raw['partial_r'], '原始CI下': lo_raw, '原始CI上': hi_raw, '原始Cohens_d': r_raw['cohens_d'],
            '原始p_perm': r_raw['p_perm'], '原始BH_q_7网': np.nan,
            '控PC1偏相关r': r_pc1['partial_r'], '控PC1_CI下': lo_pc1, '控PC1_CI上': hi_pc1, '控PC1_p': r_pc1['p_perm'], '控PC1_q': np.nan,
            '控其余6网均值r': r_lono['partial_r'], '控其余6网_p': r_lono['p_perm'], '控其余6网_q': np.nan,
            '真实历史FC64偏相关r': r_fc['partial_r'], '真实历史FC64_p': r_fc['p_perm'], '真实历史FC64_q': np.nan,
        })

    qr7, qp7, ql7, qf7 = _bh_fdr(np.asarray(p_raw_7)), _bh_fdr(np.asarray(p_pc1_7)), _bh_fdr(np.asarray(p_lono_7)), _bh_fdr(np.asarray(p_fc_7))
    for i in range(len(RSN_ORDER)):
        rows_3b[net_start + i]['原始BH_q_7网'] = float(qr7[i])
        rows_3b[net_start + i]['控PC1_q'] = float(qp7[i])
        rows_3b[net_start + i]['控其余6网_q'] = float(ql7[i])
        rows_3b[net_start + i]['真实历史FC64_q'] = float(qf7[i])
    df_3b = pd.DataFrame(rows_3b)
    df_3b.to_csv(tables / '补表3B_全脑与七网络SVR及双方式共同因子控制.csv', index=False, encoding='utf-8-sig')

    # ── Step 3 & 4: Whole-Brain & Exact Per-Network Marginal ΔPLS + Group×Net / Group×Lag Interaction + 14-Cell BH-FDR ──
    s_counts = pd.Series(site_all).value_counts()
    loso_sites = s_counts[s_counts >= 10].index.tolist()

    def _eval_with_robustness(key: str, uncal_key: Optional[str] = None) -> dict:
        z_ev = z_all_map[key]
        rm = _run_group_test(z_ev, group_mdd, age_all, sex_all, site_all, fd_all, permutations=args.permutations, seed=2024)
        lo, hi, _ = _bootstrap_r_ci(z_ev, group_mdd, age_all, sex_all, site_all, fd_all)
        r_unc = _run_group_test(z_all_map[uncal_key], group_mdd, age_all, sex_all, site_all, fd_all, permutations=2000, seed=2024)['partial_r'] if uncal_key else np.nan
        r_tr2 = _run_group_test(z_ev[tr2_all], group_mdd[tr2_all], age_all[tr2_all], sex_all[tr2_all], site_all[tr2_all], fd_all[tr2_all], permutations=2000, seed=2024)['partial_r']
        r_lm = _run_group_test(z_ev[lm_all], group_mdd[lm_all], age_all[lm_all], sex_all[lm_all], site_all[lm_all], fd_all[lm_all], permutations=2000, seed=2024)['partial_r']
        loso_rs = [_run_group_test(z_ev[site_all != sd], group_mdd[site_all != sd], age_all[site_all != sd], sex_all[site_all != sd], site_all[site_all != sd], fd_all[site_all != sd], permutations=200, seed=2024)['partial_r'] for sd in loso_sites]
        loso_same = int(np.sum(np.sign(loso_rs) == np.sign(rm['partial_r'])))
        loso_min = float(min(loso_rs, key=lambda v: abs(v)))
        s_rs = {}
        for s_tag, (shcp, smdp) in seed_packs.items():
            if key in shcp['features']:
                ys_raw = np.concatenate([shcp['features'][key], smdp['features'][key]])
                s_rs[s_tag] = _run_group_test(ys_raw, group_mdd, age_all, sex_all, site_all, fd_all, permutations=1000, seed=2024)['partial_r']
        return {
            **rm, 'ci_lo': lo, 'ci_hi': hi, 'r_uncal': r_unc, 'r_tr2': r_tr2, 'r_lm': r_lm,
            'loso_same': f'{loso_same}/{len(loso_rs)}', 'loso_min': loso_min,
            'seed1_r': s_rs.get('Seed-1_2025', np.nan), 'seed2_r': s_rs.get('Seed-2_2026', np.nan),
        }

    rows_3c = []
    # Whole-brain lags (primary lag 1,2 + extended lag 4,3,5,8)
    wb_p_primary = []
    wb_start = len(rows_3c)
    for lag in ALL_LAGS:
        k = f'全脑_ΔPLS_lag{lag}_校准'
        ku = f'全脑_ΔPLS_lag{lag}_未校准'
        ev = _eval_with_robustness(k, ku)
        fam = '全脑主族(lag1-2)' if lag in (1, 2) else ('全脑拟合(lag4)' if lag == 4 else '全脑留出(lag3/5/8)')
        if lag in (1, 2):
            wb_p_primary.append(ev['p_perm'])
        q3_cache[f'z_hc_wb_dpls_lag{lag}'] = z_all_map[k][:n_hc].astype(np.float32)
        q3_cache[f'z_mdd_wb_dpls_lag{lag}'] = z_all_map[k][n_hc:].astype(np.float32)
        rows_3c.append({
            '层级': '全脑', '检验族': fam, 'lag': lag, '有效人数': ev['n'],
            'HC_ICC': hc_pack['icc'][k], 'MDD_ICC': md_pack['icc'][k],
            'HC均值z': ev['hc_mean'], 'MDD均值z': ev['mdd_mean'],
            '偏相关r': ev['partial_r'], 'CI下': ev['ci_lo'], 'CI上': ev['ci_hi'],
            'Cohens_d': ev['cohens_d'], 'p_perm': ev['p_perm'], 'BH_q': np.nan,
            '未校准r': ev['r_uncal'], 'TR2s_r': ev['r_tr2'], '低头动_r': ev['r_lm'],
            'LOSO同向': ev['loso_same'], 'LOSO最小r': ev['loso_min'],
            'Seed1_r': ev['seed1_r'], 'Seed2_r': ev['seed2_r'],
        })
    q_wb2 = _bh_fdr(np.asarray(wb_p_primary))
    rows_3c[wb_start]['BH_q'] = float(q_wb2[0])
    rows_3c[wb_start + 1]['BH_q'] = float(q_wb2[1])

    # 7 networks × all 6 lags (unified 14-cell BH-FDR on 7 networks × {lag 1, lag 2}!)
    p_14 = []
    idx_14 = []
    for net in RSN_ORDER:
        for lag in ALL_LAGS:
            k = f'{net}_ΔPLS_lag{lag}_校准'
            ku = f'{net}_ΔPLS_lag{lag}_未校准' if lag in (1, 2) else None
            ev = _eval_with_robustness(k, ku)
            fam = '网络×lag主族(14单元)' if lag in (1, 2) else '网络×lag扩展'
            if lag in (1, 2):
                p_14.append(ev['p_perm'])
                idx_14.append(len(rows_3c))
            rows_3c.append({
                '层级': net, '检验族': fam, 'lag': lag, '有效人数': ev['n'],
                'HC_ICC': hc_pack['icc'][k], 'MDD_ICC': md_pack['icc'][k],
                'HC均值z': ev['hc_mean'], 'MDD均值z': ev['mdd_mean'],
                '偏相关r': ev['partial_r'], 'CI下': ev['ci_lo'], 'CI上': ev['ci_hi'],
                'Cohens_d': ev['cohens_d'], 'p_perm': ev['p_perm'], 'BH_q': np.nan,
                '未校准r': ev['r_uncal'], 'TR2s_r': ev['r_tr2'], '低头动_r': ev['r_lm'],
                'LOSO同向': ev['loso_same'], 'LOSO最小r': ev['loso_min'],
                'Seed1_r': ev['seed1_r'], 'Seed2_r': ev['seed2_r'],
            })
    q_14 = _bh_fdr(np.asarray(p_14))
    for rpos, qv in zip(idx_14, q_14):
        rows_3c[rpos]['BH_q'] = float(qv)

    df_3c = pd.DataFrame(rows_3c)
    df_3c.to_csv(tables / '补表3C_网络内边际逐Lag_DeltaPLS与14单元校正.csv', index=False, encoding='utf-8-sig')

    # Group × Lag & Group × Network formal interaction tests
    # (1) Group × Lag: within-subject contrast (lag2 - lag1) on whole-brain ΔPLS
    lag_diff_21 = z_all_map['全脑_ΔPLS_lag2_校准'] - z_all_map['全脑_ΔPLS_lag1_校准']
    inter_glag_21 = _run_group_test(lag_diff_21, group_mdd, age_all, sex_all, site_all, fd_all, permutations=args.permutations, seed=2024)
    lag_diff_42 = z_all_map['全脑_ΔPLS_lag4_校准'] - z_all_map['全脑_ΔPLS_lag2_校准']
    inter_glag_42 = _run_group_test(lag_diff_42, group_mdd, age_all, sex_all, site_all, fd_all, permutations=args.permutations, seed=2024)

    # (2) Group × Network on lag2 marginal ΔPLS: omnibus within-site permutation of max |r| across (net - mean_7nets)
    mat_net_l2 = np.column_stack([z_all_map[f'{n}_ΔPLS_lag2_校准'] for n in RSN_ORDER])
    net_centered_l2 = mat_net_l2 - np.nanmean(mat_net_l2, axis=1, keepdims=True)
    ok_gn = np.isfinite(net_centered_l2).all(axis=1) & np.isfinite(age_all) & np.isfinite(sex_all) & np.isfinite(fd_all)
    des_gn = build_nuisance_design(age_all[ok_gn], sex_all[ok_gn], site_all[ok_gn], fd=fd_all[ok_gn])
    perm_gn = site_permutation(group_mdd[ok_gn], net_centered_l2[ok_gn], des_gn, site_all[ok_gn], permutations=args.permutations, seed=2024)
    gnet_min_p = float(np.nanmin(perm_gn['p']))
    gnet_q = _bh_fdr(perm_gn['p'])

    # ── Auxiliary Temporal Checks: Oscillator Freq/Damping & Observed ACF(lag 1,2,4,8) ──
    aux_temp_rows = []
    for k_aux, lbl_aux in (
        ('OscFreq_均值', '共享振子主频均值'),
        ('OscFreq_M6', '共享振子主频M6'),
        ('OscRho_均值_校准', '共享振子阻尼均值'),
        ('观测ACF_lag1', '观测BOLD_ACF_lag1'),
        ('观测ACF_lag2', '观测BOLD_ACF_lag2'),
        ('观测ACF_lag4', '观测BOLD_ACF_lag4'),
        ('观测ACF_lag8', '观测BOLD_ACF_lag8'),
    ):
        ev = _eval_with_robustness(k_aux, None)
        aux_temp_rows.append({
            '分析类别': '辅助动力学对照', '项目': lbl_aux, '有效人数': ev['n'],
            '效应量_偏相关r或半偏R2': ev['partial_r'], 'CI下': ev['ci_lo'], 'CI上': ev['ci_hi'],
            'p值': ev['p_perm'], '稳健性说明': f"TR2s={ev['r_tr2']:+.3f}, 低头动={ev['r_lm']:+.3f}, LOSO={ev['loso_same']}, Seed1/2={ev['seed1_r']:+.3f}/{ev['seed2_r']:+.3f}",
        })

    # ── Block Joint Regression (Block1: Global SVR PC1; Block2: 7-Net Residual SVR; Block3: Temporal ΔPLS+Osc) ──
    ok_blk = np.isfinite(age_all) & np.isfinite(sex_all) & np.isfinite(fd_all) & np.isfinite(svr_pc1_ev)
    svr_z_7 = np.column_stack([z_all_map[f'{n}_SVR'] for n in RSN_ORDER])
    temp_mat = np.column_stack([
        z_all_map['全脑_ΔPLS_lag1_校准'], z_all_map['全脑_ΔPLS_lag2_校准'],
        z_all_map['OscFreq_均值'], z_all_map['OscRho_均值_校准'],
    ])
    ok_blk = ok_blk & np.isfinite(svr_z_7).all(axis=1) & np.isfinite(temp_mat).all(axis=1)
    des_blk = build_nuisance_design(age_all[ok_blk], sex_all[ok_blk], site_all[ok_blk], fd=fd_all[ok_blk])
    y_blk = residualize(group_mdd[ok_blk].astype(float), des_blk)
    b1 = residualize(svr_pc1_ev[ok_blk, None], des_blk)
    # Orthogonalize 7-net SVR residual block against b1 (drop 1 col to avoid collinearity)
    s7_res = residualize(svr_z_7[ok_blk], des_blk)
    b2 = residualize(s7_res[:, :-1], np.column_stack([np.ones(len(b1)), b1]))
    b3 = residualize(temp_mat[ok_blk], des_blk)
    blk_rows = _block_semi_partial_r2(
        y_blk,
        {'块1_全脑共享方差(SVR_PC1)': b1, '块2_七网络剩余空间偏差(6df)': b2, '块3_时间特征(ΔPLS1/2+共享振子)': b3},
        n_boot=2000, seed=20261226,
    )
    df_3d = pd.DataFrame(blk_rows)
    df_3d.to_csv(tables / '补表3D_空间时间分块回归与四重稳健性复核.csv', index=False, encoding='utf-8-sig')

    # Save HC-val/HC-test calibration z arrays for Fig 3(a)
    for k_c in ('全脑_SVR', '全脑_ΔPLS_lag2_校准', 'OscFreq_M6'):
        q3_cache[f'z_hcval__{k_c}'] = z_val_map[k_c].astype(np.float32)
        q3_cache[f'z_hctest__{k_c}'] = z_all_map[k_c][:n_hc].astype(np.float32)
        q3_cache[f'z_mddtest__{k_c}'] = z_all_map[k_c][n_hc:].astype(np.float32)

    # ── Core Main Table 3 ──
    main_q3 = []
    # Row 1: Calibration check summary
    c_te = df_3a[df_3a['留出划分'] == 'HC-test']
    c_va = df_3a[df_3a['留出划分'] == 'HC-val']
    main_q3.append({
        '分析模块': '1.健康标尺留出校准', '检验项': 'HC-val / HC-test 独立校准',
        '有效人数': f"val={int(ok_va.sum())}/test={int(ok_hc.sum())}",
        '核心效应量': f"HC-test 合格={int(c_te['校准合格'].sum())}/{len(c_te)}, 均值z={c_te['均值z'].mean():+.3f}, SD={c_te['标准差z'].mean():.3f}",
        '95%CI或统计量': f"95%中心覆盖={c_te['95%中心覆盖率(|z|<=1.96)'].mean()*100:.1f}%, HC-val合格={int(c_va['校准合格'].sum())}/{len(c_va)}",
        '稳健性与说明': f"缺失HC参照站点: val={missing_hc_val or '无'}, HC-test={missing_hc_te or '无'}, MDD-test={missing_md_te or '无'}",
    })
    # Spatial whole-brain & top networks
    wb_svr_r = df_3b[df_3b['网络或范围'] == '全脑_SVR'].iloc[0]
    wb_fc_r = df_3b[df_3b['网络或范围'] == '全脑_真实历史FC64'].iloc[0]
    n_sig_raw = int((df_3b[df_3b['网络或范围'].isin(RSN_ORDER)]['原始BH_q_7网'] < 0.05).sum())
    n_sig_pc1 = int((df_3b[df_3b['网络或范围'].isin(RSN_ORDER)]['控PC1_q'] < 0.05).sum())
    n_sig_lono = int((df_3b[df_3b['网络或范围'].isin(RSN_ORDER)]['控其余6网_q'] < 0.05).sum())
    main_q3.append({
        '分析模块': '2.空间主分析(SVR)', '检验项': '全脑SVR与双方式共同因子控制',
        '有效人数': str(int(wb_svr_r['有效人数'])),
        '核心效应量': f"全脑SVR r={wb_svr_r['原始偏相关r']:+.3f} (p={wb_svr_r['原始p_perm']:.4f}); 原始显著网络={n_sig_raw}/7; 控PC1后={n_sig_pc1}/7; 控其余6网均值后={n_sig_lono}/7",
        '95%CI或统计量': f"全脑SVR 95%CI=[{wb_svr_r['原始CI下']:+.3f}, {wb_svr_r['原始CI上']:+.3f}]; SVR PC1方差占比={svr_pc1_var*100:.1f}%",
        '稳健性与说明': f"真实历史FC64全脑方向 r={wb_fc_r['原始偏相关r']:+.3f} (p={wb_fc_r['原始p_perm']:.4f})",
    })
    # Temporal lead lags
    for lag in (1, 2, 4, 3, 5, 8):
        rw = df_3c[(df_3c['层级'] == '全脑') & (df_3c['lag'] == lag)].iloc[0]
        main_q3.append({
            '分析模块': '3.时间主分析(全脑ΔPLS)', '检验项': f"全脑 ΔPLS lag{lag} ({rw['检验族']})",
            '有效人数': str(int(rw['有效人数'])),
            '核心效应量': f"r={rw['偏相关r']:+.4f} (d={rw['Cohens_d']:+.3f}, ICC={rw['HC_ICC']:.2f}/{rw['MDD_ICC']:.2f})",
            '95%CI或统计量': f"95%CI=[{rw['CI下']:+.4f}, {rw['CI上']:+.4f}], p={rw['p_perm']:.4f}" + (f", BH_q={rw['BH_q']:.4f}" if pd.notna(rw['BH_q']) else ''),
            '稳健性与说明': f"未校准={rw['未校准r']:+.3f}, TR2s={rw['TR2s_r']:+.3f}, 低头动={rw['低头动_r']:+.3f}, LOSO={rw['LOSO同向']}, Seed1/2={rw['Seed1_r']:+.3f}/{rw['Seed2_r']:+.3f}",
        })
    # Network × Lag 14-cell summary & interaction
    sub14 = df_3c[df_3c['检验族'] == '网络×lag主族(14单元)']
    n_sig14 = int((sub14['BH_q'] < 0.05).sum())
    top14 = sub14.sort_values('p_perm').iloc[0]
    main_q3.append({
        '分析模块': '4.网络×时间联合定位', '检验项': '7网络×lag1/2 边际ΔPLS(14单元)与交互',
        '有效人数': str(int(top14['有效人数'])),
        '核心效应量': f"14单元BH显著={n_sig14}/14; 最强={top14['层级']}_lag{int(top14['lag'])} r={top14['偏相关r']:+.3f} (q={top14['BH_q']:.4f})",
        '95%CI或统计量': f"组×lag(2-1) r={inter_glag_21['partial_r']:+.3f} (p={inter_glag_21['p_perm']:.4f}); 组×网络(lag2) min_q={float(np.nanmin(gnet_q)):.4f}",
        '稳健性与说明': f"组×lag(4-2) r={inter_glag_42['partial_r']:+.3f} (p={inter_glag_42['p_perm']:.4f})",
    })
    # 3-block regression & aux temporal
    for _, br in df_3d.iterrows():
        main_q3.append({
            '分析模块': '5.分块联合回归归因', '检验项': br['回归块'],
            '有效人数': str(int(br['有效人数'])),
            '核心效应量': f"独立半偏R²={br['独立半偏R2']*100:.2f}% (单独R²={br['单独解释R2']*100:.2f}%, 共享重叠={br['共享重叠R2(单独减独立)']*100:.2f}%)",
            '95%CI或统计量': f"95%CI=[{br['半偏R2_CI下']*100:.2f}%, {br['半偏R2_CI上']*100:.2f}%], F={br['F统计量']:.2f}, p={br['p值']:.4f}",
            '稳健性与说明': f"全模型三块合计 R²={br['全模型R2']*100:.2f}%",
        })
    for ar in aux_temp_rows:
        main_q3.append({
            '分析模块': '6.观测ACF与共享振子对照', '检验项': ar['项目'],
            '有效人数': str(int(ar['有效人数'])),
            '核心效应量': f"偏相关 r={ar['效应量_偏相关r或半偏R2']:+.4f}",
            '95%CI或统计量': f"95%CI=[{ar['CI下']:+.4f}, {ar['CI上']:+.4f}], p={ar['p值']:.4f}",
            '稳健性与说明': ar['稳健性说明'],
        })

    pd.DataFrame(main_q3).to_csv(tables / '主表3_Q3抑郁症常模空间与时间联合偏离核心结果.csv', index=False, encoding='utf-8-sig')
    np.savez_compressed(inter / 'Q3_缓存.npz', **q3_cache)
    q3_summary = {
        'hc_sha256': hc_sha, 'hc_split_hash': hc_split_h, 'mdd_split_hash': mdd_split_h,
        'n_hc_train': int(len(tr_pack['subjects'])), 'n_hc_val': int(len(val_pack['subjects'])),
        'n_hc_test': int(n_hc), 'n_mdd_test': int(len(md_pack['subjects'])),
        'missing_sites': {'HC-val': missing_hc_val, 'HC-test': missing_hc_te, 'MDD-test': missing_md_te},
        'svr_pc1_var_ratio': svr_pc1_var,
        'group_x_lag_2_vs_1': inter_glag_21, 'group_x_lag_4_vs_2': inter_glag_42,
        'group_x_net_lag2_min_p': gnet_min_p, 'group_x_net_lag2_min_q': float(np.nanmin(gnet_q)),
    }
    (notes / 'Q3_实验摘要.json').write_text(json.dumps(q3_summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Q3 normative joint deviation audit complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
