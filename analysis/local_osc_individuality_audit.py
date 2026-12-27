# coding=utf-8
"""Q2 个体特异性与非平均化 V9 原生分析模块（Q2.1 四层级指纹与组件替换 + Q2.2 特质-状态分解与时间尺度梯度）。

严格遵循《局域复振子与共享阻尼校准可解释性分析方案》第三节 Q2：
  - Q2.1：四层级（轨迹拓扑 / 单帧不确定性几何 / 跨时距耦合 C_{h,h+d} / 条件共享振子与小波谱）
          双向个体指纹检索、1,000 次身份置换零分布、无时间重叠首尾锚点（Anchor 0 vs 7）复核、
          校准跨被试方差与秩次守恒验证，以及严格基于训练集群体均值的组件级替换反事实
          （含“固定个体空间载荷 L_h、仅替换共享时间参数”独立时间身份检验）；
  - Q2.2：全部候选机制指标的 8 锚点特质–状态方差分解与 ICC(2,1) >= 0.5 硬准入清单（2,000 次 Bootstrap CI），
          以及 96 TR（真实 vs 均值延拓 vs S=24 校准系综延拓）的 7 网络与感觉-联合皮层（S-A）时间尺度梯度。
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
import torch.nn.functional as F
from tqdm import tqdm

from analysis.aal_atlas import load_analysis_atlas
from analysis.local_osc_multiscale_audit import _stratified_subject_subset
from analysis.mechanistic_features import woodbury_decomposition
from analysis.metadata_registry import load_subject_metadata
from analysis.pathology_dynamics import anchor_cube, autocorrelation_markers, fc_edges, fingerprint, icc_absolute
from analysis.prob_eval import _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from analysis.shared_damping_train_ref import _build_split_loader
from analysis.shared_damping_val_scan import FIT_LAGS, HELD_OUT_LAGS, _cov_from_aux
from analysis.temporal_coupling_utils import ALL_LAGS, VIEW_DEMO, VIEW_FULL, mapped_cond, sha256_file
from main import forecast_batch
from model import default_data_root
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from models.temporal_calibration import lag_kernel, load_shared_damping_reference
from train.paired_horizon import paired_horizon_log_scores
from train.prob_losses import low_rank_gaussian_nll_per_horizon


def _fingerprint_two_views(a_in: np.ndarray, b_in: np.ndarray, *, n_perm: int = 1000, seed: int = 20261225) -> dict:
    """对两视角 [N, D] 表征计算双向 Top-1 识别率、I_diff 及随机身份置换零分布。"""
    a = np.asarray(a_in, dtype=np.float64).copy()
    b = np.asarray(b_in, dtype=np.float64).copy()
    ok = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < 3:
        return {'识别率': np.nan, '自相似度': np.nan, '他人相似度': np.nan, 'I_diff': np.nan,
                '置换I_diff均值': np.nan, '置换I_diff_95分位': np.nan, 'p_perm': np.nan, '被试数': n}
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-15)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-15)
    sim = a @ b.T

    def _acc(m: np.ndarray) -> float:
        tied = np.isclose(m, m.max(axis=1, keepdims=True), atol=1e-10, rtol=0)
        return float((tied.diagonal() / tied.sum(axis=1)).mean())

    acc = 0.5 * (_acc(sim) + _acc(sim.T))
    off = ~np.eye(n, dtype=bool)
    self_s = float(np.diag(sim).mean())
    other_s = float(sim[off].mean())
    idiff = self_s - other_s

    rng = np.random.default_rng(seed)
    null_idiff = np.empty(n_perm, dtype=np.float64)
    rows_idx = np.arange(n)
    tot_sum = float(sim.sum())
    denom_off = float(n * (n - 1))
    for k in range(n_perm):
        perm = rng.permutation(n)
        diag_p = float(sim[rows_idx, perm].sum())
        self_p = diag_p / n
        other_p = (tot_sum - diag_p) / denom_off
        null_idiff[k] = self_p - other_p
    p_perm = float((np.sum(null_idiff >= idiff - 1e-12) + 1) / (n_perm + 1))
    return {
        '识别率': acc, '自相似度': self_s, '他人相似度': other_s, 'I_diff': idiff,
        '置换I_diff均值': float(null_idiff.mean()),
        '置换I_diff_95分位': float(np.percentile(null_idiff, 95)),
        'p_perm': p_perm, '被试数': n,
    }


def _fingerprint_cube_full(cube: np.ndarray, *, n_perm: int = 1000, seed: int = 20261225) -> dict:
    """cube: [N, 8, D] -> 前 4 vs 后 4 折半检索 + 严格无重叠首尾锚点 (0 vs 7) 复核。"""
    half = _fingerprint_two_views(cube[:, :4].mean(axis=1), cube[:, 4:].mean(axis=1), n_perm=n_perm, seed=seed)
    end2end = _fingerprint_two_views(cube[:, 0], cube[:, 7], n_perm=200, seed=seed + 17)
    return {
        **half,
        '首尾锚点_识别率': end2end['识别率'],
        '首尾锚点_I_diff': end2end['I_diff'],
    }


def _trait_state_icc_boot(cube_n8: np.ndarray, *, n_boot: int = 2000, seed: int = 20261225) -> dict:
    """对 [N, 8] 数据计算双向随机效应特质方差占比、ICC(2,1) 与 2,000 次被试级 Bootstrap 95% CI。"""
    z = np.asarray(cube_n8, dtype=np.float64)
    z = z[np.isfinite(z).all(axis=1)]
    n, k = z.shape
    if n < 5 or k < 2:
        return {'被试数': n, '特质方差占比': np.nan, '状态方差占比': np.nan,
                'ICC': np.nan, 'ICC_95CI下限': np.nan, 'ICC_95CI上限': np.nan, '通过门槛': False}
    grand = z.mean()
    row = z.mean(axis=1)
    col = z.mean(axis=0)
    msr = k * np.square(row - grand).sum() / (n - 1)
    msc = n * np.square(col - grand).sum() / (k - 1)
    mse = np.square(z - row[:, None] - col[None, :] + grand).sum() / ((n - 1) * (k - 1))
    var_trait = max((msr - mse) / k, 0.0)
    var_anchor = max((msc - mse) / n, 0.0)
    var_state = max(mse + var_anchor, 0.0)
    tot = var_trait + var_state
    trait_share = float(var_trait / tot) if tot > 1e-15 else np.nan
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    icc = float((msr - mse) / denom) if denom > 1e-15 else np.nan

    rng = np.random.default_rng(seed)
    boot_iccs = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        zb = z[rng.integers(0, n, size=n)]
        gb, rb, cb = zb.mean(), zb.mean(axis=1), zb.mean(axis=0)
        msrb = k * np.square(rb - gb).sum() / (n - 1)
        mscb = n * np.square(cb - gb).sum() / (k - 1)
        mseb = np.square(zb - rb[:, None] - cb[None, :] + gb).sum() / ((n - 1) * (k - 1))
        db = msrb + (k - 1) * mseb + k * (mscb - mseb) / n
        boot_iccs[b_i] = (msrb - mseb) / db if db > 1e-15 else np.nan
    lo, hi = np.nanpercentile(boot_iccs, [2.5, 97.5])
    return {
        '被试数': n,
        '特质方差占比': trait_share,
        '状态方差占比': float(1.0 - trait_share) if np.isfinite(trait_share) else np.nan,
        'ICC': icc,
        'ICC_95CI下限': float(lo),
        'ICC_95CI上限': float(hi),
        '通过门槛': bool(np.isfinite(icc) and icc >= 0.5),
    }


def _cov_upper_vec(mat: torch.Tensor) -> np.ndarray:
    """mat: [B, F, F] -> 上三角含对角向量 [B, F*(F+1)/2] (float32)。"""
    f = mat.shape[-1]
    iu = torch.triu_indices(f, f, offset=0, device=mat.device)
    return mat[:, iu[0], iu[1]].float().cpu().numpy()


def _subspace_proj_upper(L: torch.Tensor) -> np.ndarray:
    """L: [B, H, F, r] -> 取每步正交基投影矩阵 P_h=U_h U_h^T 跨 H 均值，返回上三角含对角 [B, F*(F+1)/2]。"""
    b, h, f, r = L.shape
    # QR on [B*H, F, r] is fast and strictly orthogonal
    q, _ = torch.linalg.qr(L.float().reshape(b * h, f, r), mode='reduced')  # [B*H, F, r]
    proj = torch.matmul(q, q.transpose(-1, -2)).reshape(b, h, f, f).mean(dim=1)
    return _cov_upper_vec(proj)


def _lag_cov_upper(L: torch.Tensor, sigma: torch.Tensor, rz: torch.Tensor, wz: torch.Tensor,
                   ru: torch.Tensor, wu: torch.Tensor, lag: int) -> np.ndarray:
    """计算跨 H 步平均解析滞后协方差 C_{h,h+d} 上三角含对角 [B, F*(F+1)/2]。"""
    kz = lag_kernel(rz, wz, lag)   # [B, r]
    ku = lag_kernel(ru, wu, lag)   # [B, F]
    Lh = L[:, :-lag].float()       # [B, H-d, F, r]
    Lt = L[:, lag:].float()        # [B, H-d, F, r]
    sh = sigma[:, :-lag].float()   # [B, H-d, F]
    st = sigma[:, lag:].float()    # [B, H-d, F]
    shared = torch.matmul(Lh * kz[:, None, None, :], Lt.transpose(-1, -2)).mean(dim=1)  # [B, F, F]
    local_diag = (sh * st * ku[:, None, :]).mean(dim=1)  # [B, F]
    c_mat = shared + torch.diag_embed(local_diag)
    return _cov_upper_vec(c_mat)


@torch.no_grad()
def compute_train_component_means(
    base_model,
    cal_obj,
    train_loader,
    owner,
    margs,
    bundle: dict,
    cohort: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """严格仅在 train 划分上计算组件级群体均值（ΔA、cond、L_h、rho_z_cal、omega_z）。"""
    view = VIEW_DEMO if cohort == 'HC' else VIEW_FULL
    sum_da = None
    sum_cond = None
    sum_L = None
    sum_rz = None
    sum_wz = None
    n_tot = 0

    for batch in tqdm(train_loader, desc=f'Q2.1-TrainMeans[{cohort}]', leave=False):
        x, _, _, _, _ = forecast_batch(batch, device)
        cond_in = mapped_cond(batch, owner, margs, bundle, view, device)
        b = x.shape[0]

        # Capture scaled ΔA directly from SoftAnatomicalPrior inputs
        x_norm, _ = base_model.rev_norm(x, 'norm')
        nodes = x_norm[:, :, 0, :]
        z = base_model.sc_prior.node_norm(nodes)
        da = torch.matmul(base_model.sc_prior.dp(z), base_model.sc_prior.dq(z).transpose(-1, -2)) / (base_model.sc_prior.delta_rank ** 0.5)
        da = 0.5 * (da + da.transpose(-1, -2)) * F.softplus(base_model.sc_prior.delta_scale)

        _, aux_raw = base_model(x, condition=cond_in, num_samples=0, return_temporal_logits=True)
        aux_cal = cal_obj(aux_raw)
        cov = _cov_from_aux(aux_cal, b)
        c_emb = aux_raw['condition_embedding'].float()

        sum_da = da.double().sum(dim=0) if sum_da is None else sum_da + da.double().sum(dim=0)
        sum_cond = c_emb.double().sum(dim=0) if sum_cond is None else sum_cond + c_emb.double().sum(dim=0)
        sum_L = cov['L'].double().sum(dim=0) if sum_L is None else sum_L + cov['L'].double().sum(dim=0)
        sum_rz = cov['rho_z'].double().sum(dim=0) if sum_rz is None else sum_rz + cov['rho_z'].double().sum(dim=0)
        sum_wz = cov['omega_z'].double().sum(dim=0) if sum_wz is None else sum_wz + cov['omega_z'].double().sum(dim=0)
        n_tot += b

    return {
        'mean_da': (sum_da / n_tot).float().to(device),       # [F, F]
        'mean_cond': (sum_cond / n_tot).float().to(device),   # [C]
        'mean_L': (sum_L / n_tot).float().to(device),         # [H, F, r]
        'mean_rz': (sum_rz / n_tot).float().to(device),       # [r]
        'mean_wz': (sum_wz / n_tot).float().to(device),       # [r]
        'n_train_anchors': n_tot,
    }


@torch.no_grad()
def forward_with_mean_replacement(
    base_model,
    cal_obj,
    x: torch.Tensor,
    cond_in: dict,
    train_means: dict[str, torch.Tensor],
    arm: str,
) -> tuple[torch.Tensor, dict]:
    """执行组件级群体均值替换前向（arm ∈ {full, replace_da, replace_cond, replace_L, replace_osc}）。"""
    b = x.shape[0]
    if arm == 'replace_da':
        # Monkey-patch SoftAnatomicalPrior forward temporarily via exact computation
        orig_fwd = base_model.sc_prior.forward
        mean_da_b = train_means['mean_da'].unsqueeze(0).expand(b, -1, -1)

        def _patched_prior(h, sc_matrix, adj_norm=None):
            from models.common import prepare_sc_matrix
            from models.graph_prior import symmetric_sinkhorn
            nodes = h.mean(dim=2)
            z = base_model.sc_prior.node_norm(nodes)
            a_func = base_model.sc_prior._functional_graph(nodes, normed=z)
            lam = base_model.sc_prior._mix_lambda(nodes)
            if adj_norm is None:
                _, adj_norm = prepare_sc_matrix(sc_matrix, h)
            a = lam * adj_norm.to(dtype=h.dtype) + (1.0 - lam) * a_func
            a = (a + mean_da_b.to(dtype=a.dtype)).clamp_min(0.0)
            eye = base_model.sc_prior._eye.to(dtype=a.dtype)
            a = symmetric_sinkhorn(a + base_model.sc_prior.self_loop_eps * eye,
                                   iters=base_model.sc_prior.sinkhorn_iters, eps=base_model.sc_prior.eps)
            return {'A_eff': a, 'A_func': a_func, 'mode': base_model.sc_prior.mode, 'lambda': lam}

        base_model.sc_prior.forward = _patched_prior
        try:
            mu, aux_raw = base_model(x, condition=cond_in, num_samples=0, return_temporal_logits=True)
        finally:
            base_model.sc_prior.forward = orig_fwd
        return mu.float(), cal_obj(aux_raw)

    if arm == 'replace_cond':
        orig_prep = base_model._prepare_condition
        mean_c = train_means['mean_cond'].unsqueeze(0).expand(b, -1)
        base_model._prepare_condition = lambda condition, condition_epoch=None: mean_c
        try:
            mu, aux_raw = base_model(x, condition=cond_in, num_samples=0, return_temporal_logits=True)
        finally:
            base_model._prepare_condition = orig_prep
        return mu.float(), cal_obj(aux_raw)

    mu, aux_raw = base_model(x, condition=cond_in, num_samples=0, return_temporal_logits=True)
    aux_cal = dict(cal_obj(aux_raw))
    if arm == 'replace_L':
        aux_cal['L'] = train_means['mean_L'].unsqueeze(0).expand(b, -1, -1, -1).clone()
    elif arm == 'replace_osc':
        aux_cal['rho_z'] = train_means['mean_rz'].unsqueeze(0).expand(b, -1).clone()
        aux_cal['omega_z'] = train_means['mean_wz'].unsqueeze(0).expand(b, -1).clone()
    return mu.float(), aux_cal


@torch.no_grad()
def run_cohort_q2(
    base_model,
    cal_obj,
    test_loader,
    test_owner,
    train_loader,
    train_owner,
    margs,
    bundle: dict,
    atlas: pd.DataFrame,
    meta_df: pd.DataFrame,
    cohort: str,
    device: torch.device,
    *,
    num_samples: int = 24,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    replace_n: int = 64,
) -> tuple[list[dict], list[dict], list[dict], list[dict], dict[str, np.ndarray], dict]:
    """运行单队列完整 Q2.1 与 Q2.2 分析。"""
    view = VIEW_DEMO if cohort == 'HC' else VIEW_FULL
    nets = atlas['对应网络'].astype(str).to_numpy()
    uniq_nets = list(dict.fromkeys(nets.tolist()))
    max_rho = float(base_model.cov_head.max_rho)
    a_z_base = base_model.cov_head.rho_z_logits.detach().float().to(device)

    # Buffers for full-test fingerprint & trait-state
    fp_buf: dict[str, list[np.ndarray]] = defaultdict(list)
    ts_buf: dict[str, list[np.ndarray]] = defaultdict(list)
    acw_buf: dict[str, list[np.ndarray]] = defaultdict(list)
    da_raw_list, da_cal_list = [], []
    subj_list: list[str] = []

    # Cache batches on CPU for 64-subject replacement experiment without re-loading disk
    raw_batches = []

    for bi, batch in enumerate(tqdm(test_loader, desc=f'Q2-Full[{cohort}]', leave=False)):
        raw_batches.append(batch)
        x, target, mask, anchor, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, test_owner, margs, bundle, view, device)
        b, f, h = target.shape
        tgt = target.float()
        x_hist = x[:, :, 0, :].float()          # [B, F, 64]
        ht = x_hist[..., -32:]                  # [B, F, 32]
        complete = (mask > 0).all(dim=-1)

        mu, aux_raw = base_model(x, condition=cond, num_samples=0, return_tokens=True, return_temporal_logits=True)
        mu = mu.float()
        aux_cal = cal_obj(aux_raw)
        cov_cal = _cov_from_aux(aux_cal, b)
        L = cov_cal['L'].float()
        sigma = cov_cal['sigma'].float()
        rz = cov_cal['rho_z'].float()
        wz = cov_cal['omega_z'].float()
        fz = cov_cal['freq_z_hz'].float()
        ru = cov_cal['rho_u'].float()
        wu = cov_cal['omega_u'].float()

        # Calibration variance & rank preservation check in logit space
        rz_raw = aux_raw['rho_z'].float()
        da_raw = torch.logit((rz_raw / max_rho).clamp(1e-5, 1.0 - 1e-5)) - a_z_base.unsqueeze(0)
        da_cal = torch.logit((rz / max_rho).clamp(1e-5, 1.0 - 1e-5)) - a_z_base.unsqueeze(0)
        da_raw_list.append(da_raw.cpu().numpy())
        da_cal_list.append(da_cal.cpu().numpy())

        gen = torch.Generator(device=device).manual_seed(int(sample_seed) + bi)
        samples = reparameterized_complex_ar1_sample(
            mu, L, sigma, rz, ru, wz, num_samples=num_samples, omega_u=wu, generator=gen
        ).float()  # [B, S, F, 32]

        # ── Q2.1 Four-level fingerprint features ─────────────────────────
        xh_np = x_hist.cpu().numpy()
        mu_np = mu.cpu().numpy()
        ht_np = ht.cpu().numpy()
        samp_np = samples.cpu().numpy()

        fp_buf['层级1_真实历史FC'].append(fc_edges(xh_np))
        fp_buf['层级1_均值预测FC32'].append(fc_edges(mu_np))
        fp_buf['层级1_均值预测FC64'].append(fc_edges(np.concatenate([ht_np, mu_np], axis=-1)))
        # Ensemble mean FC32 & FC64
        ens_fc32 = np.mean([fc_edges(samp_np[:, s]) for s in range(num_samples)], axis=0)
        ens_fc64 = np.mean([fc_edges(np.concatenate([ht_np, samp_np[:, s]], axis=-1)) for s in range(num_samples)], axis=0)
        fp_buf['层级1_系综平均FC32'].append(ens_fc32)
        fp_buf['层级1_系综平均FC64'].append(ens_fc64)

        # Level 2: Single-frame Sigma_h & Grassmann L_h projector
        sig_mat = (torch.matmul(L, L.transpose(-1, -2)) + torch.diag_embed(sigma.square())).mean(dim=1)
        fp_buf['层级2_预测空间协方差Σ'].append(_cov_upper_vec(sig_mat))
        fp_buf['层级2_低秩载荷子空间L'].append(_subspace_proj_upper(L))

        # Level 3: Analytical cross-horizon covariance C_{h,h+1} & C_{h,h+2}
        fp_buf['层级3_跨时距协方差C_lag1'].append(_lag_cov_upper(L, sigma, rz, wz, ru, wu, lag=1))
        fp_buf['层级3_跨时距协方差C_lag2'].append(_lag_cov_upper(L, sigma, rz, wz, ru, wu, lag=2))

        # Level 4: Shared oscillator params & spectral summary
        osc_vec = torch.cat([rz, fz], dim=-1).cpu().numpy()
        fp_buf['层级4_共享复振子参数'].append(osc_vec)
        fp_buf['层级4_共享阻尼偏移Δa_z'].append(da_cal.cpu().numpy())
        # Compute spectral_summary cleanly from phase_forecast
        x_norm, _ = base_model.rev_norm(x, 'norm')
        state_m = base_model.multiscale_encoder(x_norm[:, :, 0, :])
        _, _, spec_sum = base_model.phase_forecast(x_norm[:, :, 0, :], state_m, return_spectral_summary=True)
        fp_buf['层级4_小波物理谱摘要'].append(spec_sum.float().cpu().numpy())

        # ── Q2.2 Trait-State readouts ────────────────────────────────────
        nll_bh, _ = low_rank_gaussian_nll_per_horizon(mu, tgt, L, sigma, per_dim=True)
        wb = woodbury_decomposition(mu, tgt, L, sigma)
        lr_v = L.square().sum(dim=-1)       # [B, H, F]
        dg_v = sigma.square()               # [B, H, F]
        svr_bf = (lr_v / (lr_v + dg_v).clamp_min(1e-12)).mean(dim=1).cpu().numpy()  # [B, F]

        # Pure lag dependency ΔPLS_d = PLS_d - PLS_indep_d (and gain = -ΔPLS_d)
        sums_a, cnts_a = paired_horizon_log_scores(mu, tgt, cov_cal, mask, lags=ALL_LAGS, chunk_size=256)
        pls_a = (sums_a / cnts_a.clamp_min(1)).masked_fill(cnts_a == 0, float('nan'))
        cov_ind = {'L': L, 'sigma': sigma, 'rho_z': torch.zeros_like(rz), 'omega_z': torch.zeros_like(wz),
                   'rho_u': torch.zeros_like(ru), 'omega_u': torch.zeros_like(wu)}
        sums_i, cnts_i = paired_horizon_log_scores(mu, tgt, cov_ind, mask, lags=ALL_LAGS, chunk_size=256)
        pls_i = (sums_i / cnts_i.clamp_min(1)).masked_fill(cnts_i == 0, float('nan'))
        dpls = (pls_a - pls_i).cpu().numpy()  # [B, 6]

        # Wavelet Slow-5 / Slow-4 relative energy (first 13*3 bins in spectral_summary: 3 scales × 13 modes)
        w_freqs = base_model.phase_forecast.physical_frequencies_hz().detach().cpu().numpy()
        rel_p = spec_sum[:, :3 * len(w_freqs)].float().cpu().numpy().reshape(b, 3, len(w_freqs)).mean(axis=1)
        s5_ratio = rel_p[:, w_freqs < 0.027].sum(axis=1)
        s4_ratio = rel_p[:, (w_freqs >= 0.027) & (w_freqs < 0.073)].sum(axis=1)

        # 96-TR ACW / lag1 (True vs Mean vs Ensemble continuation)
        seq_true = np.concatenate([xh_np, tgt.cpu().numpy()], axis=-1)   # [B, F, 96]
        seq_mean = np.concatenate([xh_np, mu_np], axis=-1)
        m_true = autocorrelation_markers(seq_true)
        m_mean = autocorrelation_markers(seq_mean)
        # Ensemble continuation across first 12 samples for speed & low variance (or all 24 - 24 is fast via FFT!)
        seq_ens = np.concatenate([np.broadcast_to(xh_np[:, None], (b, num_samples, f, 64)), samp_np], axis=-1)
        m_ens_all = autocorrelation_markers(seq_ens)
        with np.errstate(invalid='ignore'):
            ens_lag1 = np.nanmean(m_ens_all['lag1'], axis=1)
            ens_acw50 = np.nanmean(m_ens_all['ACW50'], axis=1)
            ens_acw0 = np.nanmean(m_ens_all['ACW0'], axis=1)

        acw_buf['true_lag1'].append(m_true['lag1'])
        acw_buf['true_ACW50'].append(m_true['ACW50'])
        acw_buf['true_ACW0'].append(m_true['ACW0'])
        acw_buf['mean_lag1'].append(m_mean['lag1'])
        acw_buf['mean_ACW50'].append(m_mean['ACW50'])
        acw_buf['mean_ACW0'].append(m_mean['ACW0'])
        acw_buf['ens_lag1'].append(ens_lag1)
        acw_buf['ens_ACW50'].append(ens_acw50)
        acw_buf['ens_ACW0'].append(ens_acw0)

        ts_buf['瞬时预测残差MAE'].append((tgt - mu).abs().mean(dim=(1, 2)).cpu().numpy())
        ts_buf['单帧Woodbury_NLL'].append(nll_bh.mean(dim=-1).cpu().numpy())
        ts_buf['结构化方差||L||^2'].append(lr_v.mean(dim=(1, 2)).cpu().numpy())
        ts_buf['局灶方差σ^2'].append(dg_v.mean(dim=(1, 2)).cpu().numpy())
        ts_buf['全脑SVR'].append(svr_bf.mean(axis=1))
        ts_buf['Woodbury_D_net^2'].append(wb['dm2_net'].mean(dim=-1).cpu().numpy())
        ts_buf['Woodbury_D_orth^2'].append(wb['dm2_orth'].mean(dim=-1).cpu().numpy())
        ts_buf['共享振子主频均值'].append(fz.mean(dim=-1).cpu().numpy())
        ts_buf['共享振子阻尼均值'].append(rz.mean(dim=-1).cpu().numpy())
        ts_buf['振荡门控gate均值'].append(aux_raw['oscillation_gate'].float().mean(dim=(1, 2)).cpu().numpy())
        ts_buf['小波Slow5能量占比'].append(s5_ratio)
        ts_buf['小波Slow4能量占比'].append(s4_ratio)
        ts_buf['ΔPLS_lag1'].append(dpls[:, 0])
        ts_buf['ΔPLS_lag2'].append(dpls[:, 1])
        ts_buf['ΔPLS_lag4'].append(dpls[:, 2])
        ts_buf['ΔPLS_留出均值'].append(np.nanmean(dpls[:, 3:], axis=1))
        ts_buf['系综延拓_ACW50'].append(np.nanmean(ens_acw50, axis=1))
        ts_buf['系综延拓_ACW0'].append(np.nanmean(ens_acw0, axis=1))
        ts_buf['系综延拓_lag1'].append(np.nanmean(ens_lag1, axis=1))
        for net in uniq_nets:
            ts_buf[f'网络SVR_{net}'].append(svr_bf[:, nets == net].mean(axis=1))
        for m_idx in range(fz.shape[1]):
            ts_buf[f'共享振子主频_M{m_idx+1}'].append(fz[:, m_idx].cpu().numpy())
            ts_buf[f'共享振子阻尼_M{m_idx+1}'].append(rz[:, m_idx].cpu().numpy())

        subj_list.extend(str(s) for s in batch['subj_id'])

    subj_arr = np.asarray(subj_list, dtype=str)

    # Verify calibration preserves Δa_z variance & rank strictly (r = 1.000)
    da_raw_all = np.concatenate(da_raw_list, axis=0)
    da_cal_all = np.concatenate(da_cal_list, axis=0)
    var_ret = float(np.mean(da_cal_all.var(axis=0) / np.maximum(da_raw_all.var(axis=0), 1e-12)))
    rank_corr = float(np.mean([stats.spearmanr(da_raw_all[:, j], da_cal_all[:, j])[0] for j in range(da_raw_all.shape[1])]))

    # ── Summarize Q2.1 Four-level fingerprints ───────────────────────────
    fp_rows = []
    cache_out: dict[str, np.ndarray] = {}
    for layer_name, chunks in fp_buf.items():
        mat = np.concatenate(chunks, axis=0)
        uniq_s, cube = anchor_cube(subj_arr, mat)
        res_fp = _fingerprint_cube_full(cube, n_perm=1000, seed=20261225)
        fp_rows.append({'队列': cohort, '表征层级': layer_name, **res_fp})
        # Save self vs other similarity distributions for Fig 2(a) boxplot
        a = cube[:, :4].mean(axis=1).astype(np.float64)
        b_v = cube[:, 4:].mean(axis=1).astype(np.float64)
        a -= a.mean(axis=1, keepdims=True)
        b_v -= b_v.mean(axis=1, keepdims=True)
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-15)
        b_v /= np.maximum(np.linalg.norm(b_v, axis=1, keepdims=True), 1e-15)
        sm = a @ b_v.T
        off = ~np.eye(len(uniq_s), dtype=bool)
        cache_out[f'{cohort}__fp_self__{layer_name}'] = np.diag(sm).astype(np.float32)
        cache_out[f'{cohort}__fp_other__{layer_name}'] = sm[off].reshape(len(uniq_s), -1).mean(axis=1).astype(np.float32)

    # ── Q2.1 Component-level population-mean replacement (N=64 stratified) ──
    train_means = compute_train_component_means(base_model, cal_obj, train_loader, train_owner, margs, bundle, cohort, device)
    uniq_all = np.unique(subj_arr)
    sel_idx = _stratified_subject_subset(uniq_all, meta_df, target_n=replace_n, seed=20261225)
    sel_set = set(uniq_all[sel_idx].tolist())

    rep_arms = ('完整未替换', '替换ΔA为群体均值', '替换条件c为群体均值', '替换载荷L为群体均值', '固定载荷仅替共享振子')
    arm_key_map = {
        '完整未替换': 'full',
        '替换ΔA为群体均值': 'replace_da',
        '替换条件c为群体均值': 'replace_cond',
        '替换载荷L为群体均值': 'replace_L',
        '固定载荷仅替共享振子': 'replace_osc',
    }
    rep_rows = []
    for arm_lbl in rep_arms:
        akey = arm_key_map[arm_lbl]
        rb_fc_m, rb_fc_e, rb_sig, rb_cl1 = [], [], [], []
        rb_pls_ho, rb_mae = [], []
        rb_subjs = []
        for bi, batch in enumerate(tqdm(raw_batches, desc=f'Q2.1-Rep[{cohort}/{arm_lbl}]', leave=False)):
            sids = [str(s) for s in batch['subj_id']]
            keep = [i for i, s in enumerate(sids) if s in sel_set]
            if not keep:
                continue
            x, target, mask, _, _ = forecast_batch(batch, device)
            k_t = torch.tensor(keep, device=device, dtype=torch.long)
            xk, tk, mk = x[k_t], target[k_t].float(), mask[k_t]
            sub_sids = [sids[i] for i in keep]
            cond_k = mapped_cond({'subj_id': sub_sids}, test_owner, margs, bundle, view, device)

            mu_k, aux_k = forward_with_mean_replacement(base_model, cal_obj, xk, cond_k, train_means, akey)
            cov_k = _cov_from_aux(aux_k, len(keep))
            Lk, sk = cov_k['L'].float(), cov_k['sigma'].float()
            rzk, wzk = cov_k['rho_z'].float(), cov_k['omega_z'].float()
            ruk, wuk = cov_k['rho_u'].float(), cov_k['omega_u'].float()

            gen = torch.Generator(device=device).manual_seed(int(sample_seed) + bi)
            samp_k = reparameterized_complex_ar1_sample(
                mu_k, Lk, sk, rzk, ruk, wzk, num_samples=num_samples, omega_u=wuk, generator=gen
            ).float()

            rb_fc_m.append(fc_edges(mu_k.cpu().numpy()))
            s_np = samp_k.cpu().numpy()
            rb_fc_e.append(np.mean([fc_edges(s_np[:, s]) for s in range(num_samples)], axis=0))
            sig_m = (torch.matmul(Lk, Lk.transpose(-1, -2)) + torch.diag_embed(sk.square())).mean(dim=1)
            rb_sig.append(_cov_upper_vec(sig_m))
            rb_cl1.append(_lag_cov_upper(Lk, sk, rzk, wzk, ruk, wuk, lag=1))

            sums_k, cnts_k = paired_horizon_log_scores(mu_k, tk, cov_k, mk, lags=HELD_OUT_LAGS, chunk_size=256)
            pls_ho_k = (sums_k / cnts_k.clamp_min(1)).masked_fill(cnts_k == 0, float('nan')).nanmean(dim=-1)
            rb_pls_ho.append(pls_ho_k.cpu().numpy())
            rb_mae.append((tk - mu_k).abs().mean(dim=(1, 2)).cpu().numpy())
            rb_subjs.extend(sub_sids)

        rs_arr = np.asarray(rb_subjs, dtype=str)
        _, c_fcm = anchor_cube(rs_arr, np.concatenate(rb_fc_m, axis=0))
        _, c_fce = anchor_cube(rs_arr, np.concatenate(rb_fc_e, axis=0))
        _, c_sig = anchor_cube(rs_arr, np.concatenate(rb_sig, axis=0))
        _, c_cl1 = anchor_cube(rs_arr, np.concatenate(rb_cl1, axis=0))
        _, c_pls = anchor_cube(rs_arr, np.concatenate(rb_pls_ho, axis=0))
        _, c_mae = anchor_cube(rs_arr, np.concatenate(rb_mae, axis=0))
        rep_rows.append({
            '队列': cohort, '替换臂': arm_lbl, '被试数': int(c_fcm.shape[0]),
            'I_diff_均值FC32': fingerprint(c_fcm)['I_diff'],
            'I_diff_系综FC32': fingerprint(c_fce)['I_diff'],
            'I_diff_空间协方差Σ': fingerprint(c_sig)['I_diff'],
            'I_diff_跨时距C_lag1': fingerprint(c_cl1)['I_diff'],
            'Top1_跨时距C_lag1': fingerprint(c_cl1)['识别率'],
            'PLS_heldout': float(np.nanmean(c_pls)),
            'MAE_H1_32': float(np.nanmean(c_mae)),
        })

    # Compute relative collapse ratio vs 完整未替换
    base_rep = rep_rows[0]
    for r in rep_rows:
        for k in ('I_diff_均值FC32', 'I_diff_系综FC32', 'I_diff_空间协方差Σ', 'I_diff_跨时距C_lag1'):
            bv = base_rep[k]
            r[f'塌缩比_{k}'] = float((bv - r[k]) / bv) if abs(bv) > 1e-12 else np.nan

    # ── Summarize Q2.2 Trait-State ICC admission table ───────────────────
    ts_rows = []
    for feat_name, chunks in ts_buf.items():
        vals = np.concatenate(chunks, axis=0)
        _, cube = anchor_cube(subj_arr, vals)
        stat_d = _trait_state_icc_boot(cube, n_boot=2000, seed=20261225)
        ts_rows.append({'队列': cohort, '特征': feat_name, **stat_d})

    # ── Summarize Q2.2 S-A Cortical Timescale Hierarchy ──────────────────
    acw_rows = []
    # Subject-level [N_subj, 116] maps for true, mean, ens
    subj_maps = {}
    for key, chunks in acw_buf.items():
        _, cube = anchor_cube(subj_arr, np.concatenate(chunks, axis=0))  # [N, 8, 116]
        with np.errstate(invalid='ignore'):
            subj_maps[key] = np.nanmean(cube, axis=1)  # [N, 116]

    for metric_lbl in ('lag1', 'ACW50', 'ACW0'):
        t_mat = subj_maps[f'true_{metric_lbl}']
        for mode_lbl, prefix in (('真实96TR', 'true'), ('均值延拓96TR', 'mean'), ('系综延拓96TR', 'ens')):
            m_mat = subj_maps[f'{prefix}_{metric_lbl}']
            # Within-subject 116-ROI Spearman rho vs True
            rhos = []
            for i in range(t_mat.shape[0]):
                ok = np.isfinite(t_mat[i]) & np.isfinite(m_mat[i])
                if ok.sum() >= 20:
                    rhos.append(float(stats.spearmanr(t_mat[i, ok], m_mat[i, ok])[0]))
            mae_roi = float(np.nanmean(np.abs(m_mat - t_mat)))
            # S-A gradient: (DMN+FN) - (SMN+VN)
            assoc_m = np.isin(nets, ['DMN', 'FN'])
            sens_m = np.isin(nets, ['SMN', 'VN'])
            sa_diff = np.nanmean(m_mat[:, assoc_m], axis=1) - np.nanmean(m_mat[:, sens_m], axis=1)
            acw_rows.append({
                '队列': cohort, '指标': metric_lbl, '序列类型': mode_lbl, '网络': '全脑与SA梯度',
                '均值': float(np.nanmean(m_mat)), '跨被试SD': float(np.nanstd(np.nanmean(m_mat, axis=1), ddof=1)),
                '被试内ROI排序rho': float(np.nanmean(rhos)) if rhos else np.nan,
                '相对真实MAE': mae_roi,
                '联合减感觉SA梯度': float(np.nanmean(sa_diff)),
            })
            for net in uniq_nets:
                nv = np.nanmean(m_mat[:, nets == net], axis=1)
                acw_rows.append({
                    '队列': cohort, '指标': metric_lbl, '序列类型': mode_lbl, '网络': net,
                    '均值': float(np.nanmean(nv)), '跨被试SD': float(np.nanstd(nv, ddof=1)),
                    '被试内ROI排序rho': np.nan, '相对真实MAE': float(np.nanmean(np.abs(m_mat[:, nets == net] - t_mat[:, nets == net]))),
                    '联合减感觉SA梯度': np.nan,
                })
                if metric_lbl == 'ACW50':
                    cache_out[f'{cohort}__acw50__{prefix}__{net}'] = nv.astype(np.float32)

    meta_out = {
        'cohort': cohort,
        'n_test_subjects': int(len(uniq_all)),
        'replace_subset_n': int(len(sel_set)),
        'cal_delta_a_var_retention': var_ret,
        'cal_delta_a_rank_corr': rank_corr,
    }
    return fp_rows, rep_rows, ts_rows, acw_rows, cache_out, meta_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hc_ckpt', default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--cal_ref', default='checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json')
    parser.add_argument('--data_root', default=os.environ.get('DATA_ROOT', str(default_data_root())))
    parser.add_argument('--out_dir', type=Path, default=Path('results/局域复振子校准可解释性分析'))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--num_samples', type=int, default=24)
    parser.add_argument('--sample_seed', type=int, default=DEFAULT_SAMPLE_SEED)
    parser.add_argument('--replace_n', type=int, default=64)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tables = args.out_dir / '表格'
    notes = args.out_dir / '说明'
    inter = args.out_dir / '中间产物'
    for d in (tables, notes, inter):
        d.mkdir(parents=True, exist_ok=True)

    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    meta_df = load_subject_metadata(Path(args.data_root))

    all_fp, all_rep, all_ts, all_acw = [], [], [], []
    q2_cache: dict[str, np.ndarray] = {}
    q2_meta: dict = {}

    for cohort, ckpt, ref_key in (
        ('HC', args.hc_ckpt, 'HC-train'),
        ('MDD', args.mdd_ckpt, 'MDD-train'),
    ):
        sha = sha256_file(Path(ckpt))
        base_model, margs, bundle, _ = _load_prob_checkpoint(ckpt, device)
        test_loader, test_owner, split_h = _build_cohort_loader_for_ckpt(margs, bundle, 'test', args.data_root)
        train_loader, train_owner, _ = _build_split_loader(margs, bundle, 'train', args.data_root)
        cal_obj = load_shared_damping_reference(
            args.cal_ref, ref_key=ref_key, alpha=0.0, enabled=True,
            model=base_model, expected_sha256=sha, expected_split_hash=split_h,
        ).to(device)

        fp_r, rep_r, ts_r, acw_r, c_out, m_out = run_cohort_q2(
            base_model, cal_obj, test_loader, test_owner, train_loader, train_owner,
            margs, bundle, atlas, meta_df, cohort, device,
            num_samples=args.num_samples, sample_seed=args.sample_seed, replace_n=args.replace_n,
        )
        all_fp.extend(fp_r)
        all_rep.extend(rep_r)
        all_ts.extend(ts_r)
        all_acw.extend(acw_r)
        q2_cache.update(c_out)
        q2_meta[cohort] = m_out

        del base_model, cal_obj
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    pd.DataFrame(all_fp).to_csv(tables / 'Q2_四层级个体指纹与无重叠核验.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(all_rep).to_csv(tables / 'Q2_组件群体均值替换反事实.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(all_ts).to_csv(tables / 'Q2_特质状态方差分解与ICC准入表.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(all_acw).to_csv(tables / 'Q2_个体化皮层时间尺度层级.csv', index=False, encoding='utf-8-sig')
    np.savez_compressed(inter / 'Q2_绘图缓存.npz', **q2_cache)
    (notes / 'Q2_个体性审计摘要.json').write_text(json.dumps(q2_meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Q2 individuality audit complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
