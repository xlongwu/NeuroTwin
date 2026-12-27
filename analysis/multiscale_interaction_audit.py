# coding=utf-8
"""Q1 时空交互与振荡协同多时间尺度表征审计模块。

严格遵循《脑动力学四大科学问题可解释性分析方案》第三节 Q1：
  1. 真实动力学参照：按七大功能网络计算观测、条件均值、校准采样轨迹（S=24, 同底噪）的
     8-TR 滑窗方差、lag 1–8 自相关与未来 FC32，并列呈现均值与采样相对观测的偏差；
  2. 均值路径四条件配对交互实验：固定完整模型的融合系数 alpha(h)、gate 与 RevIN 统计，
     比较 (完整, 置零有符号图偏置, 关闭均值振荡分支, 同时关闭两者) 在 H1–8/H9–16/H17–32
     的 MAE 增量（主）及空间/时间 PCC（辅），计算交互效应 Δ_inter 并跨三时距 BH-FDR 校正；
  3. 频带移除 + 等能量其他频率对照：在 64-TR 历史上分别移除 Slow-5 [0.010, 0.027) Hz、
     Slow-4 [0.027, 0.073) Hz 及其精确等能量非目标频段对照（固定原历史归一化统计、记录实际
     移除能量），比较各网络四条件交互效应的变化；
  4. 七臂保单帧边际时间核消融复核：逐臂验证均值、单帧协方差与单帧 NLL 偏差 < 1e-6，
     将留出 lag 3/5/8 与拟合 lag 1/2/4 分列，报告采样 ACF(1–8) 与 PSD 误差及 2,000 次
     被试级 Bootstrap 95% CI，同步核查 TR=2.0 s、低头动及三随机种子方向一致性。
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
import torch
from tqdm import tqdm

from analysis.aal_atlas import load_analysis_atlas
from analysis.interpretability import fixed_revin
from analysis.metadata_registry import align_subject_metadata, load_subject_metadata
from analysis.prob_eval import _bh_fdr, _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from analysis.shared_damping_val_scan import FIT_LAGS, HELD_OUT_LAGS, _cov_from_aux
from analysis.temporal_coupling_utils import (
    ALL_LAGS,
    VIEW_DEMO,
    VIEW_FULL,
    mapped_cond,
    sha256_file,
)
from main import forecast_batch
from model import default_data_root
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from models.temporal_calibration import load_shared_damping_reference, shuffle_sample_time
from train.paired_horizon import paired_horizon_log_scores
from train.prob_losses import low_rank_gaussian_nll_per_horizon

RSN_ORDER: tuple[str, ...] = ('DMN', 'SN', 'FN', 'LN', 'DAN', 'SMN', 'VN')
HORIZON_SEGMENTS: tuple[tuple[str, int, int], ...] = (
    ('H1-8', 0, 8),
    ('H9-16', 8, 16),
    ('H17-32', 16, 32),
)


def _boot_ci_mean(vals: np.ndarray, *, n_boot: int = 2000, seed: int = 20261226) -> tuple[float, float, float, int]:
    """2,000 次被试级 Bootstrap 95% 区间。"""
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n < 3:
        return (float(v.mean()) if n else float('nan')), float('nan'), float('nan'), n
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi), n


def _paired_stats(diff: np.ndarray, *, n_boot: int = 2000, seed: int = 20261226) -> dict:
    v = np.asarray(diff, dtype=np.float64)
    v = v[np.isfinite(v)]
    mean, lo, hi, n = _boot_ci_mean(v, n_boot=n_boot, seed=seed)
    if n < 5 or np.allclose(v, 0.0, atol=1e-12):
        p_val = float('nan')
        dz = float('nan')
    else:
        p_val = float(stats.wilcoxon(v, zero_method='wilcox', alternative='two-sided').pvalue)
        sd = float(v.std(ddof=1))
        dz = float(mean / sd) if sd > 1e-12 else float('nan')
    return {'n': n, 'mean': mean, 'ci_lo': lo, 'ci_hi': hi, 'cohens_dz': dz, 'p': p_val}


def _subj_average(vals: np.ndarray, inv: np.ndarray, n_subj: int) -> np.ndarray:
    """将锚点级 [N_anc, ...] 按被试等权平均为 [N_subj, ...]。"""
    out_shape = (n_subj,) + vals.shape[1:]
    out = np.full(out_shape, np.nan, dtype=np.float64)
    for i in range(n_subj):
        sub = vals[inv == i]
        with np.errstate(invalid='ignore'):
            out[i] = np.nanmean(sub, axis=0)
    return out


def _sliding_var_8tr(seq: torch.Tensor) -> torch.Tensor:
    """对 [..., F, H] 计算 8-TR 滑窗无偏方差均值 -> [..., F]。"""
    win = seq.float().unfold(dimension=-1, size=8, step=1)  # [..., F, H-7, 8]
    return win.var(dim=-1, unbiased=True).mean(dim=-1)


def _acf_lags_1_to_8(seq: torch.Tensor) -> torch.Tensor:
    """对 [..., F, T] 计算 lag 1..8 有偏自相关（FFT 去均值归一化）-> [..., F, 8]。"""
    x = seq.float()
    x = x - x.mean(dim=-1, keepdim=True)
    t_len = x.shape[-1]
    spec = torch.fft.rfft(x, n=2 * t_len, dim=-1)
    acf = torch.fft.irfft(spec.real.square() + spec.imag.square(), n=2 * t_len, dim=-1)[..., :9]
    denom = acf[..., :1].clamp_min(1e-12)
    valid = acf[..., 0] > 1e-10
    res = acf[..., 1:9] / denom
    return res.masked_fill(~valid.unsqueeze(-1), float('nan'))


def _fc_upper_pcc(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """计算 [B, F, T]（或 [B, S, F, T]）相对 target [B, F, T] 的未来 FC32 上三角 Pearson 相关。"""
    def _corr_upper(z: torch.Tensor) -> torch.Tensor:
        zc = z.float() - z.float().mean(dim=-1, keepdim=True)
        zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        mat = torch.matmul(zn, zn.transpose(-1, -2))
        f = mat.shape[-1]
        iu = torch.triu_indices(f, f, offset=1, device=mat.device)
        return mat[..., iu[0], iu[1]]

    ut = _corr_upper(target)  # [B, E]
    up = _corr_upper(pred)    # [B, E] or [B, S, E]
    if up.ndim == 3:
        ut = ut.unsqueeze(1)
    up_c = up - up.mean(dim=-1, keepdim=True)
    ut_c = ut - ut.mean(dim=-1, keepdim=True)
    num = (up_c * ut_c).sum(dim=-1)
    den = (up_c.norm(dim=-1) * ut_c.norm(dim=-1)).clamp_min(1e-8)
    r = num / den
    return r.mean(dim=-1) if r.ndim == 2 else r


def _segment_metrics(pred: torch.Tensor, tgt: torch.Tensor, s0: int, e0: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """在 [s0:e0] 时距段上返回逐锚点 (MAE [B], Spatial_PCC [B], Temporal_PCC [B])。"""
    p = pred[..., s0:e0].float()
    y = tgt[..., s0:e0].float()
    mae = (p - y).abs().mean(dim=(1, 2))
    # Spatial PCC: Pearson across ROIs at each h, averaged over h
    ps = p - p.mean(dim=1, keepdim=True)
    ys = y - y.mean(dim=1, keepdim=True)
    sp = ((ps * ys).sum(dim=1) / (ps.norm(dim=1) * ys.norm(dim=1)).clamp_min(1e-8)).mean(dim=-1)
    # Temporal PCC: Pearson across time per ROI, averaged over ROIs
    pt = p - p.mean(dim=-1, keepdim=True)
    yt = y - y.mean(dim=-1, keepdim=True)
    tp = ((pt * yt).sum(dim=-1) / (pt.norm(dim=-1) * yt.norm(dim=-1)).clamp_min(1e-8)).mean(dim=-1)
    return mae, sp, tp


def _psd_shape_pcc_and_err(pred_samps: torch.Tensor, tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """计算采样轨迹 [B, S, F, H] 相对真实未来 [B, F, H] 的逐轨平均 PSD 形状相关与归一化谱 L1 误差。"""
    def _norm_psd(z: torch.Tensor) -> torch.Tensor:
        zc = z.float() - z.float().mean(dim=-1, keepdim=True)
        p = torch.fft.rfft(zc, dim=-1).abs().square()[..., 1:]  # drop DC
        return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    pt = _norm_psd(tgt).unsqueeze(1)  # [B, 1, F, Nf]
    ps = _norm_psd(pred_samps)        # [B, S, F, Nf]
    err = (ps - pt).abs().mean(dim=(-1, -2)).mean(dim=1)  # [B]
    psc = ps - ps.mean(dim=-1, keepdim=True)
    ptc = pt - pt.mean(dim=-1, keepdim=True)
    pcc = ((psc * ptc).sum(dim=-1) / (psc.norm(dim=-1) * ptc.norm(dim=-1)).clamp_min(1e-8)).mean(dim=-1).mean(dim=1)
    return pcc, err


def _remove_band_and_energy_matched_control(
    x_in: torch.Tensor,
    f_lo: float,
    f_hi: float,
    *,
    tr: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """对 [B, F, 1, K] 历史信号做零相移频带移除 + 精确等能量非目标频段衰减对照。

    返回:
      x_band_rm:   移除 [f_lo, f_hi) 后的历史张量 [B, F, 1, K]
      x_ctrl_rm:   保留 [f_lo, f_hi)、仅等能量衰减其余非直流频段后的对照张量 [B, F, 1, K]
      band_e_frac: 实际被移除频段占总交流能量比例 [B, F]
      ctrl_e_frac: 对照实际被移除交流能量比例 [B, F]（用于核验精确等能量）
    """
    xg = x_in[:, :, 0, :].float()
    k = xg.shape[-1]
    mean = xg.mean(dim=-1, keepdim=True)
    xc = xg - mean
    freqs = torch.fft.rfftfreq(k, d=tr, device=xg.device)
    band = (freqs >= f_lo) & (freqs < f_hi)
    non_dc = freqs > 0.0
    other = non_dc & (~band)

    spec = torch.fft.rfft(xc, dim=-1)
    # Parseval weights (DC & Nyquist count 1, interior frequencies count 2)
    w = torch.full((spec.shape[-1],), 2.0, device=xg.device, dtype=torch.float32)
    w[0] = 1.0
    if k % 2 == 0:
        w[-1] = 1.0
    pwr = (spec.real.square() + spec.imag.square()) * w.view(1, 1, -1)

    e_tot = pwr[..., non_dc].sum(dim=-1).clamp_min(1e-12)        # [B, F]
    e_band = pwr[..., band].sum(dim=-1)                          # [B, F]
    e_other = pwr[..., other].sum(dim=-1).clamp_min(1e-12)       # [B, F]

    # Target removal: zero out band bins
    spec_rm = spec * (~band).to(spec.dtype)
    x_rm = (torch.fft.irfft(spec_rm, n=k, dim=-1) + mean).unsqueeze(2).to(x_in.dtype)

    # Energy-matched control: zero out non-target bins sequentially (with exact fractional attenuation on the boundary bin)
    # so BOTH removed spectral energy AND time-domain L2 difference ||x_ctrl - x_orig||_2^2 match e_band!
    other_idx = torch.nonzero(other, as_tuple=False).squeeze(-1)  # [M]
    pwr_other = pwr.index_select(-1, other_idx)                   # [B, F, M]
    cum_other = torch.cumsum(pwr_other, dim=-1)                   # [B, F, M]
    prev_cum = torch.cat([torch.zeros_like(cum_other[..., :1]), cum_other[..., :-1]], dim=-1)
    # Target removed power on each bin m: clamp(e_band - prev_cum, 0, pwr_other)
    need_m = (e_band.unsqueeze(-1) - prev_cum).clamp(min=0.0)
    frac_rm = (need_m / pwr_other.clamp_min(1e-12)).clamp(0.0, 1.0)
    # For bins with frac_rm == 1 -> keep_scale = 0 (exact zero: both power & L2 diff match 100%)
    # For the single partial boundary bin -> set keep_scale = 1 - sqrt(frac_rm) so time-domain L2 diff matches exactly!
    keep_other = 1.0 - torch.sqrt(frac_rm)
    scale_vec = torch.ones_like(pwr)
    scale_vec.index_copy_(-1, other_idx, keep_other)
    spec_ctrl = spec * scale_vec.to(spec.dtype)
    x_ctrl = (torch.fft.irfft(spec_ctrl, n=k, dim=-1) + mean).unsqueeze(2).to(x_in.dtype)

    # Verify exact time-domain L2 energy removed relative to total AC energy
    e_time_tot = xc.square().sum(dim=-1).clamp_min(1e-12)
    band_frac = (x_rm[:, :, 0, :].float() - xg).square().sum(dim=-1) / e_time_tot
    ctrl_frac = (x_ctrl[:, :, 0, :].float() - xg).square().sum(dim=-1) / e_time_tot
    return x_rm, x_ctrl, band_frac, ctrl_frac


@torch.no_grad()
def _four_arm_mean_predictions(
    model,
    x_input: torch.Tensor,
    cond_in: dict,
    *,
    ref_norm_stats,
    ref_alpha: torch.Tensor,
    ref_gate: torch.Tensor,
    orig_enc_sign: list[torch.Tensor],
    orig_loop_sign: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """在严格固定 (ref_norm_stats, ref_alpha, ref_gate) 下运行均值路径四条件配对实验。

    条件定义（严格保持融合权重 alpha(h)、gate 不重分配）：
      - full:      有符号图偏置开 + 均值振荡分支开
      - no_sign:   有符号图偏置置零 + 均值振荡分支开
      - no_osc:    有符号图偏置开 + 关闭均值振荡分支 (phase_features=0, oscillation=0)
      - no_both:   有符号图偏置置零 + 关闭均值振荡分支
    """
    def _eval_once(*, zero_sign: bool, zero_osc: bool) -> torch.Tensor:
        if zero_sign:
            for blk in model.blocks:
                blk.attn_roi.beta_sign.zero_()
            model.cpm_head.loop_core.beta_sign_steps.zero_()
        try:
            with fixed_revin(model, ref_norm_stats):
                x_norm, _ = model.rev_norm(x_input, 'norm')
                x_grid = x_norm[:, :, 0, :]
                c_emb = model._prepare_condition(cond_in, None)
                tokens, graph, log_adj, signed_adj = model._encode_with_signed(x_grid)
                state = model.multiscale_encoder(x_grid)
                phase_features, oscillation, _ = model.phase_forecast(
                    x_grid, state, return_spectral_summary=True)
                if zero_osc:
                    pf_used = torch.zeros_like(phase_features)
                    osc_used = torch.zeros_like(oscillation)
                else:
                    pf_used = phase_features
                    osc_used = oscillation
                cpm_raw, _ = model.cpm_head(
                    tokens, model.patch_embed.roi_embed, c_emb, state, pf_used,
                    adj=graph['A_eff'], log_adj=log_adj, signed_adj=signed_adj,
                    return_features=True, return_loop_preds=False,
                )
                return model._fuse_and_denorm(cpm_raw, ref_alpha, osc_used, ref_gate, ref_norm_stats).float()
        finally:
            if zero_sign:
                for blk, orig in zip(model.blocks, orig_enc_sign):
                    blk.attn_roi.beta_sign.copy_(orig)
                model.cpm_head.loop_core.beta_sign_steps.copy_(orig_loop_sign)

    return {
        'full': _eval_once(zero_sign=False, zero_osc=False),
        'no_sign': _eval_once(zero_sign=True, zero_osc=False),
        'no_osc': _eval_once(zero_sign=False, zero_osc=True),
        'no_both': _eval_once(zero_sign=True, zero_osc=True),
    }


@torch.no_grad()
def run_q1_cohort(
    ckpt_path: str,
    cal_ref_path: str,
    cohort: str,
    data_root: str,
    atlas: pd.DataFrame,
    meta_df: pd.DataFrame,
    device: torch.device,
    *,
    num_samples: int = 24,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    full_band_and_kernel: bool = True,
) -> dict:
    """运行单个队列（或复核随机种子）的完整 Q1 审计。"""
    ref_key = 'HC-train' if cohort == 'HC' else 'MDD-train'
    view = VIEW_DEMO if cohort == 'HC' else VIEW_FULL
    nets = atlas['对应网络'].astype(str).to_numpy()
    net_masks = {n: torch.from_numpy(nets == n).to(device) for n in RSN_ORDER}

    ckpt_sha = sha256_file(Path(ckpt_path))
    model, margs, bundle, _ = _load_prob_checkpoint(ckpt_path, device)
    loader, owner, split_hash = _build_cohort_loader_for_ckpt(margs, bundle, 'test', data_root)
    cal_obj = load_shared_damping_reference(
        cal_ref_path, ref_key=ref_key, alpha=0.0, enabled=True,
        model=model, expected_sha256=ckpt_sha, expected_split_hash=split_hash,
    ).to(device)

    orig_enc_sign = [blk.attn_roi.beta_sign.detach().clone() for blk in model.blocks]
    orig_loop_sign = model.cpm_head.loop_core.beta_sign_steps.detach().clone()

    subj_list: list[str] = []
    # Buffers for Step 1 (Real dynamics reference per 7 networks + whole brain)
    ref_buf: dict[str, list[np.ndarray]] = defaultdict(list)
    # Buffers for Step 2 (4-arm factorial interaction across 3 horizons & 7 networks)
    fact_buf: dict[str, list[np.ndarray]] = defaultdict(list)
    # Buffers for Step 3 (Band removal & energy-matched control interaction shift)
    band_buf: dict[str, list[np.ndarray]] = defaultdict(list)
    # Buffers for Step 4 (7-arm marginal-preserving kernel ablation)
    kern_buf: dict[str, list[np.ndarray]] = defaultdict(list)
    kern_invar_max: dict[str, dict[str, float]] = defaultdict(lambda: {'mu': 0.0, 'cov': 0.0, 'nll': 0.0})

    for bi, batch in enumerate(tqdm(loader, desc=f'Q1[{cohort}]', leave=False)):
        x, target, mask, _, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, owner, margs, bundle, view, device)
        b, f, h = target.shape
        tgt = target.float()
        subj_list.extend(str(s) for s in batch['subj_id'])

        # Reference full forward (uncalibrated raw + calibrated temporal)
        mu_full, aux_raw = model(
            x, condition=cond, num_samples=0,
            return_tokens=True, return_future_features=True, return_temporal_logits=True,
        )
        mu_full = mu_full.float()
        aux_cal = cal_obj(aux_raw)
        cov_raw = _cov_from_aux(aux_raw, b)
        cov_cal = _cov_from_aux(aux_cal, b)
        ref_norm_stats = aux_raw['norm_stats']
        ref_alpha = model._horizon_alpha(aux_raw['cpm_prediction']).detach()
        ref_gate = aux_raw['oscillation_gate'].detach()

        L = cov_cal['L'].float()
        sigma = cov_cal['sigma'].float()
        rz_cal, rz_raw = cov_cal['rho_z'].float(), cov_raw['rho_z'].float()
        wz = cov_cal['omega_z'].float()
        ru = cov_cal['rho_u'].float()
        wu = cov_cal['omega_u'].float()

        # ── Step 1: Real Dynamics Reference (Observed vs Mean vs Calibrated Samples) ──
        if full_band_and_kernel:
            gen0 = torch.Generator(device=device).manual_seed(int(sample_seed) + bi)
            samps_full = reparameterized_complex_ar1_sample(
                mu_full, L, sigma, rz_cal, ru, wz, num_samples=num_samples, omega_u=wu, generator=gen0,
            ).float()  # [B, S, F, H]

            var_obs = _sliding_var_8tr(tgt)                                     # [B, F]
            var_mu = _sliding_var_8tr(mu_full)                                  # [B, F]
            var_smp = _sliding_var_8tr(samps_full).mean(dim=1)                  # [B, F]

            acf_obs = _acf_lags_1_to_8(tgt)                                     # [B, F, 8]
            acf_mu = _acf_lags_1_to_8(mu_full)                                  # [B, F, 8]
            acf_smp = _acf_lags_1_to_8(samps_full).mean(dim=1)                  # [B, F, 8]

            # Whole-brain future FC32
            ref_buf['ALL__fc32_mu'].append(_fc_upper_pcc(mu_full, tgt).cpu().numpy())
            ref_buf['ALL__fc32_smp'].append(_fc_upper_pcc(samps_full, tgt).cpu().numpy())
            ref_buf['ALL__var_obs'].append(var_obs.mean(dim=-1).cpu().numpy())
            ref_buf['ALL__var_mu'].append(var_mu.mean(dim=-1).cpu().numpy())
            ref_buf['ALL__var_smp'].append(var_smp.mean(dim=-1).cpu().numpy())
            ref_buf['ALL__acf_obs'].append(torch.nanmean(acf_obs, dim=1).cpu().numpy())
            ref_buf['ALL__acf_mu'].append(torch.nanmean(acf_mu, dim=1).cpu().numpy())
            ref_buf['ALL__acf_smp'].append(torch.nanmean(acf_smp, dim=1).cpu().numpy())

            for net, nmask in net_masks.items():
                ref_buf[f'{net}__var_obs'].append(var_obs[:, nmask].mean(dim=-1).cpu().numpy())
                ref_buf[f'{net}__var_mu'].append(var_mu[:, nmask].mean(dim=-1).cpu().numpy())
                ref_buf[f'{net}__var_smp'].append(var_smp[:, nmask].mean(dim=-1).cpu().numpy())
                ref_buf[f'{net}__acf_obs'].append(torch.nanmean(acf_obs[:, nmask, :], dim=1).cpu().numpy())
                ref_buf[f'{net}__acf_mu'].append(torch.nanmean(acf_mu[:, nmask, :], dim=1).cpu().numpy())
                ref_buf[f'{net}__acf_smp'].append(torch.nanmean(acf_smp[:, nmask, :], dim=1).cpu().numpy())
                if int(nmask.sum().item()) >= 4:
                    ref_buf[f'{net}__fc32_mu'].append(_fc_upper_pcc(mu_full[:, nmask, :], tgt[:, nmask, :]).cpu().numpy())
                    ref_buf[f'{net}__fc32_smp'].append(_fc_upper_pcc(samps_full[:, :, nmask, :], tgt[:, nmask, :]).cpu().numpy())

        # ── Step 2: Mean-Path 4-Condition Paired Interaction Experiment ──
        arms = _four_arm_mean_predictions(
            model, x, cond,
            ref_norm_stats=ref_norm_stats, ref_alpha=ref_alpha, ref_gate=ref_gate,
            orig_enc_sign=orig_enc_sign, orig_loop_sign=orig_loop_sign,
        )
        # Verify full arm matches exact forward prediction
        if bi == 0:
            max_rebuild = float((arms['full'] - mu_full).abs().max().item())
            if max_rebuild > 1e-4:
                raise RuntimeError(f'四条件 full 臂未与完整前向对齐: max|diff|={max_rebuild}')

        for seg_lbl, s0, e0 in HORIZON_SEGMENTS:
            m_f, sp_f, tp_f = _segment_metrics(arms['full'], tgt, s0, e0)
            m_s, sp_s, tp_s = _segment_metrics(arms['no_sign'], tgt, s0, e0)
            m_o, sp_o, tp_o = _segment_metrics(arms['no_osc'], tgt, s0, e0)
            m_b, sp_b, tp_b = _segment_metrics(arms['no_both'], tgt, s0, e0)

            fact_buf[f'{seg_lbl}__mae_full'].append(m_f.cpu().numpy())
            fact_buf[f'{seg_lbl}__mae_cost_sign_on'].append((m_s - m_f).cpu().numpy())
            fact_buf[f'{seg_lbl}__mae_cost_sign_off'].append((m_b - m_o).cpu().numpy())
            fact_buf[f'{seg_lbl}__mae_cost_osc_on'].append((m_o - m_f).cpu().numpy())
            fact_buf[f'{seg_lbl}__mae_cost_both'].append((m_b - m_f).cpu().numpy())
            fact_buf[f'{seg_lbl}__mae_inter'].append(((m_s - m_f) - (m_b - m_o)).cpu().numpy())

            fact_buf[f'{seg_lbl}__spcc_cost_sign_on'].append((sp_f - sp_s).cpu().numpy())
            fact_buf[f'{seg_lbl}__spcc_cost_sign_off'].append((sp_o - sp_b).cpu().numpy())
            fact_buf[f'{seg_lbl}__spcc_inter'].append(((sp_f - sp_s) - (sp_o - sp_b)).cpu().numpy())

            fact_buf[f'{seg_lbl}__tpcc_cost_sign_on'].append((tp_f - tp_s).cpu().numpy())
            fact_buf[f'{seg_lbl}__tpcc_cost_sign_off'].append((tp_o - tp_b).cpu().numpy())
            fact_buf[f'{seg_lbl}__tpcc_inter'].append(((tp_f - tp_s) - (tp_o - tp_b)).cpu().numpy())

            # Per-network MAE interaction in each horizon
            if full_band_and_kernel:
                for net, nmask in net_masks.items():
                    nf = (arms['full'][:, nmask, s0:e0] - tgt[:, nmask, s0:e0]).abs().mean(dim=(1, 2))
                    ns = (arms['no_sign'][:, nmask, s0:e0] - tgt[:, nmask, s0:e0]).abs().mean(dim=(1, 2))
                    no = (arms['no_osc'][:, nmask, s0:e0] - tgt[:, nmask, s0:e0]).abs().mean(dim=(1, 2))
                    nb = (arms['no_both'][:, nmask, s0:e0] - tgt[:, nmask, s0:e0]).abs().mean(dim=(1, 2))
                    fact_buf[f'{seg_lbl}__{net}__cost_sign_on'].append((ns - nf).cpu().numpy())
                    fact_buf[f'{seg_lbl}__{net}__cost_osc_on'].append((no - nf).cpu().numpy())
                    fact_buf[f'{seg_lbl}__{net}__inter'].append(((ns - nf) - (nb - no)).cpu().numpy())

        # ── Step 3: Band Removal vs Energy-Matched Non-Target Control Interaction Shift ──
        if full_band_and_kernel:
            base_inter_h132 = {}
            for net, nmask in net_masks.items():
                nf = (arms['full'][:, nmask, :] - tgt[:, nmask, :]).abs().mean(dim=(1, 2))
                ns = (arms['no_sign'][:, nmask, :] - tgt[:, nmask, :]).abs().mean(dim=(1, 2))
                no = (arms['no_osc'][:, nmask, :] - tgt[:, nmask, :]).abs().mean(dim=(1, 2))
                nb = (arms['no_both'][:, nmask, :] - tgt[:, nmask, :]).abs().mean(dim=(1, 2))
                base_inter_h132[net] = (ns - nf) - (nb - no)
            base_inter_all = ((arms['no_sign'] - tgt).abs().mean(dim=(1, 2)) - (arms['full'] - tgt).abs().mean(dim=(1, 2))) - (
                (arms['no_both'] - tgt).abs().mean(dim=(1, 2)) - (arms['no_osc'] - tgt).abs().mean(dim=(1, 2))
            )

            for b_name, f_lo, f_hi in (('Slow-5', 0.010, 0.027), ('Slow-4', 0.027, 0.073)):
                x_rm, x_ct, e_rm, e_ct = _remove_band_and_energy_matched_control(x, f_lo, f_hi, tr=2.0)
                band_buf[f'{b_name}__energy_rm'].append(e_rm.mean(dim=-1).cpu().numpy())
                band_buf[f'{b_name}__energy_ctrl'].append(e_ct.mean(dim=-1).cpu().numpy())

                for mode_tag, x_mod in (('band_rm', x_rm), ('energy_ctrl', x_ct)):
                    # Keep original history norm_stats, alpha, gate strictly fixed!
                    arms_m = _four_arm_mean_predictions(
                        model, x_mod, cond,
                        ref_norm_stats=ref_norm_stats, ref_alpha=ref_alpha, ref_gate=ref_gate,
                        orig_enc_sign=orig_enc_sign, orig_loop_sign=orig_loop_sign,
                    )
                    m_full_m = (arms_m['full'] - tgt).abs().mean(dim=(1, 2))
                    inter_m = ((arms_m['no_sign'] - tgt).abs().mean(dim=(1, 2)) - m_full_m) - (
                        (arms_m['no_both'] - tgt).abs().mean(dim=(1, 2)) - (arms_m['no_osc'] - tgt).abs().mean(dim=(1, 2))
                    )
                    band_buf[f'{b_name}__{mode_tag}__ALL__mae_full'].append(m_full_m.cpu().numpy())
                    band_buf[f'{b_name}__{mode_tag}__ALL__inter'].append(inter_m.cpu().numpy())
                    band_buf[f'{b_name}__{mode_tag}__ALL__delta_inter'].append((inter_m - base_inter_all).cpu().numpy())

                    for net, nmask in net_masks.items():
                        nf = (arms_m['full'][:, nmask, :] - tgt[:, nmask, :]).abs().mean(dim=(1, 2))
                        ns = (arms_m['no_sign'][:, nmask, :] - tgt[:, nmask, :]).abs().mean(dim=(1, 2))
                        no = (arms_m['no_osc'][:, nmask, :] - tgt[:, nmask, :]).abs().mean(dim=(1, 2))
                        nb = (arms_m['no_both'][:, nmask, :] - tgt[:, nmask, :]).abs().mean(dim=(1, 2))
                        im_n = (ns - nf) - (nb - no)
                        band_buf[f'{b_name}__{mode_tag}__{net}__inter'].append(im_n.cpu().numpy())
                        band_buf[f'{b_name}__{mode_tag}__{net}__delta_inter'].append((im_n - base_inter_h132[net]).cpu().numpy())

        # ── Step 4: Marginal-Preserving 5 Core + 2 Aux Time-Kernel Ablation Arms ──
        if full_band_and_kernel:
            nll_ref = low_rank_gaussian_nll_per_horizon(mu_full, tgt, L, sigma, per_dim=True)[0].mean(dim=-1)  # [B]
            cov_ref = model.covariance_matrices(L, sigma)
            acf_obs_b = _acf_lags_1_to_8(tgt)  # [B, F, 8]
            z_zero_r = torch.zeros_like(rz_cal)
            z_zero_f = torch.zeros_like(ru)
            kernel_arms = [
                ('Arm0_完整校准', rz_cal, wz, ru, wu, False),
                ('Arm1_未校准', rz_raw, wz, ru, wu, False),
                ('Arm2_仅共享复振子', rz_cal, wz, z_zero_f, z_zero_f, False),
                ('Arm3_仅局域复振子', z_zero_r, z_zero_r, ru, wu, False),
                ('Arm4_关闭局域旋转', rz_cal, wz, ru, z_zero_f, False),
                ('Arm5_关闭共享旋转', rz_cal, z_zero_r, ru, wu, False),
                ('Arm6_零时间耦合', z_zero_r, z_zero_r, z_zero_f, z_zero_f, True),
            ]
            for arm_name, rz_a, wz_a, ru_a, wu_a, do_shuf in kernel_arms:
                cov_a = {'L': L, 'sigma': sigma, 'rho_z': rz_a, 'omega_z': wz_a, 'rho_u': ru_a, 'omega_u': wu_a}
                # Strictly verify single-frame mean, Sigma_h, and NLL invariance
                nll_a = low_rank_gaussian_nll_per_horizon(mu_full, tgt, cov_a['L'], cov_a['sigma'], per_dim=True)[0].mean(dim=-1)
                cov_mat_a = model.covariance_matrices(cov_a['L'], cov_a['sigma'])
                kern_invar_max[arm_name]['nll'] = max(kern_invar_max[arm_name]['nll'], float((nll_a - nll_ref).abs().max().item()))
                kern_invar_max[arm_name]['cov'] = max(kern_invar_max[arm_name]['cov'], float((cov_mat_a - cov_ref).abs().max().item()))

                sums, cnts = paired_horizon_log_scores(mu_full, tgt, cov_a, mask, lags=ALL_LAGS, chunk_size=256)
                pls = (sums / cnts.clamp_min(1)).masked_fill(cnts == 0, float('nan'))  # [B, 6]
                for li, lag in enumerate(ALL_LAGS):
                    kern_buf[f'{arm_name}__pls_lag{lag}'].append(pls[:, li].cpu().numpy())
                kern_buf[f'{arm_name}__pls_fit'].append(pls[:, :len(FIT_LAGS)].nanmean(dim=-1).cpu().numpy())
                kern_buf[f'{arm_name}__pls_heldout'].append(pls[:, len(FIT_LAGS):].nanmean(dim=-1).cpu().numpy())

                # Paired underlying noise seed across all arms!
                gen_a = torch.Generator(device=device).manual_seed(int(sample_seed) + bi)
                if do_shuf:
                    s_base = reparameterized_complex_ar1_sample(
                        mu_full, L, sigma, rz_cal, ru, wz, num_samples=num_samples, omega_u=wu, generator=gen_a,
                    ).float()
                    gen_shuf = torch.Generator(device=device).manual_seed(int(sample_seed) + 999 + bi)
                    s_arm = shuffle_sample_time(s_base, generator=gen_shuf).float()
                else:
                    s_arm = reparameterized_complex_ar1_sample(
                        mu_full, L, sigma, rz_a, ru_a, wz_a, num_samples=num_samples, omega_u=wu_a, generator=gen_a,
                    ).float()

                acf_arm = _acf_lags_1_to_8(s_arm).mean(dim=1)  # [B, F, 8]
                acf_err = torch.nanmean((acf_arm - acf_obs_b).abs(), dim=(1, 2))  # [B]
                acf1_err = torch.nanmean((acf_arm[..., 0] - acf_obs_b[..., 0]).abs(), dim=-1)
                psd_pcc_all, psd_err_all = _psd_shape_pcc_and_err(s_arm, tgt)
                psd_pcc_far, psd_err_far = _psd_shape_pcc_and_err(s_arm[..., 16:], tgt[..., 16:])

                kern_buf[f'{arm_name}__acf_err_1_8'].append(acf_err.cpu().numpy())
                kern_buf[f'{arm_name}__acf1_err'].append(acf1_err.cpu().numpy())
                kern_buf[f'{arm_name}__psd_pcc_h1_32'].append(psd_pcc_all.cpu().numpy())
                kern_buf[f'{arm_name}__psd_err_h1_32'].append(psd_err_all.cpu().numpy())
                kern_buf[f'{arm_name}__psd_pcc_h17_32'].append(psd_pcc_far.cpu().numpy())
                kern_buf[f'{arm_name}__psd_err_h17_32'].append(psd_err_far.cpu().numpy())

    subj_arr = np.asarray(subj_list, dtype=str)
    uniq, inv = np.unique(subj_arr, return_inverse=True)
    n_subj = len(uniq)
    mdf = align_subject_metadata(uniq.tolist(), meta_df, strict=True)
    tr2_mask = mdf['Is_TR_2s'].to_numpy(dtype=bool)
    lm_mask = mdf['Uniform_LowMotion_Pass'].to_numpy(dtype=bool)

    def _agg_dict(d: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
        return {k: _subj_average(np.concatenate(v, axis=0), inv, n_subj) for k, v in d.items()}

    del model, cal_obj
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return {
        'cohort': cohort,
        'ckpt_sha256': ckpt_sha,
        'split_hash': split_hash,
        'subjects': uniq,
        'tr2_mask': tr2_mask,
        'lm_mask': lm_mask,
        'ref': _agg_dict(ref_buf),
        'fact': _agg_dict(fact_buf),
        'band': _agg_dict(band_buf),
        'kern': _agg_dict(kern_buf),
        'kern_invar': dict(kern_invar_max),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hc_ckpt', default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--cal_ref', default='checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json')
    parser.add_argument('--seed1_hc', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-1_2025/HC/pretrain_best.pt')
    parser.add_argument('--seed1_mdd', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-1_2025/MDD/finetune_best.pt')
    parser.add_argument('--seed1_cal', default='results/局域复振子校准性能评估/中间产物/Seed-1_2025_校准参考/说明/共享阻尼校准参考.json')
    parser.add_argument('--seed2_hc', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-2_2026/HC/pretrain_best.pt')
    parser.add_argument('--seed2_mdd', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-2_2026/MDD/finetune_best.pt')
    parser.add_argument('--seed2_cal', default='results/局域复振子校准性能评估/中间产物/Seed-2_2026_校准参考/说明/共享阻尼校准参考.json')
    parser.add_argument('--data_root', default=os.environ.get('DATA_ROOT', str(default_data_root())))
    parser.add_argument('--out_dir', type=Path, default=Path('results/脑动力学四大科学问题可解释性分析'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num_samples', type=int, default=24)
    parser.add_argument('--sample_seed', type=int, default=DEFAULT_SAMPLE_SEED)
    parser.add_argument('--band_only', action='store_true', help='仅复算步3频带移除与精确等L2能量对照（更新补表1C与主表1对应行）')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tables = args.out_dir / '表格'
    notes = args.out_dir / '说明'
    inter = args.out_dir / '中间产物'
    for d in (tables, notes, inter):
        d.mkdir(parents=True, exist_ok=True)

    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    meta_df = load_subject_metadata(Path(args.data_root))

    if args.band_only:
        rows_1c = []
        for coh, ckpt_p in (('HC', args.hc_ckpt), ('MDD', args.mdd_ckpt)):
            nets = atlas['对应网络'].astype(str).to_numpy()
            net_masks = {n: torch.as_tensor(nets == n, device=device, dtype=torch.bool) for n in RSN_ORDER}
            ckpt_sha = sha256_file(Path(ckpt_p))
            model, margs, bundle, _ = _load_prob_checkpoint(ckpt_p, device)
            te_loader, te_owner, split_hash = _build_cohort_loader_for_ckpt(margs, bundle, 'test', args.data_root)
            view = VIEW_DEMO if coh == 'HC' else VIEW_FULL
            tr_sec = float(getattr(margs, 'tr_seconds', 2.0))
            orig_enc_sign = [blk.attn_roi.beta_sign.detach().clone() for blk in model.blocks]
            orig_loop_sign = model.cpm_head.loop_core.beta_sign_steps.detach().clone()
            band_buf: dict[str, list[np.ndarray]] = defaultdict(list)
            subj_list: list[str] = []
            with torch.no_grad():
                for batch in tqdm(te_loader, desc=f'Q1-BandOnly[{coh}]', leave=False):
                    x, target, _, _, _ = forecast_batch(batch, device)
                    cond = mapped_cond(batch, te_owner, margs, bundle, view, device)
                    tgt = target.float()
                    mu_full, aux_raw = model(
                        x, condition=cond, num_samples=0,
                        return_tokens=True, return_future_features=True, return_temporal_logits=True,
                    )
                    ref_ns = aux_raw['norm_stats']
                    ref_alpha = model._horizon_alpha(aux_raw['cpm_prediction']).detach()
                    ref_gate = aux_raw['oscillation_gate'].detach()
                    arms0 = _four_arm_mean_predictions(
                        model, x, cond, ref_norm_stats=ref_ns, ref_alpha=ref_alpha, ref_gate=ref_gate,
                        orig_enc_sign=orig_enc_sign, orig_loop_sign=orig_loop_sign,
                    )
                    inter_base = {}
                    c_on_all = (arms0['no_sign'] - tgt).abs().mean(dim=(1, 2)) - (arms0['full'] - tgt).abs().mean(dim=(1, 2))
                    c_off_all = (arms0['no_both'] - tgt).abs().mean(dim=(1, 2)) - (arms0['no_osc'] - tgt).abs().mean(dim=(1, 2))
                    inter_base['ALL'] = c_on_all - c_off_all
                    for net, nm in net_masks.items():
                        con = (arms0['no_sign'][:, nm] - tgt[:, nm]).abs().mean(dim=(1, 2)) - (arms0['full'][:, nm] - tgt[:, nm]).abs().mean(dim=(1, 2))
                        cof = (arms0['no_both'][:, nm] - tgt[:, nm]).abs().mean(dim=(1, 2)) - (arms0['no_osc'][:, nm] - tgt[:, nm]).abs().mean(dim=(1, 2))
                        inter_base[net] = con - cof
                    for b_name, f_lo, f_hi in (('Slow-5', 0.010, 0.027), ('Slow-4', 0.027, 0.073)):
                        x_rm, x_ct, ef_rm, ef_ct = _remove_band_and_energy_matched_control(x, f_lo, f_hi, tr=tr_sec)
                        band_buf[f'{b_name}__energy_rm'].append(ef_rm.mean(dim=-1).cpu().numpy())
                        band_buf[f'{b_name}__energy_ctrl'].append(ef_ct.mean(dim=-1).cpu().numpy())
                        for tag_x, x_alt in (('band_rm', x_rm), ('energy_ctrl', x_ct)):
                            arms_x = _four_arm_mean_predictions(
                                model, x_alt, cond, ref_norm_stats=ref_ns, ref_alpha=ref_alpha, ref_gate=ref_gate,
                                orig_enc_sign=orig_enc_sign, orig_loop_sign=orig_loop_sign,
                            )
                            con_x = (arms_x['no_sign'] - tgt).abs().mean(dim=(1, 2)) - (arms_x['full'] - tgt).abs().mean(dim=(1, 2))
                            cof_x = (arms_x['no_both'] - tgt).abs().mean(dim=(1, 2)) - (arms_x['no_osc'] - tgt).abs().mean(dim=(1, 2))
                            band_buf[f'{b_name}__{tag_x}__ALL__delta_inter'].append(((con_x - cof_x) - inter_base['ALL']).cpu().numpy())
                            for net, nm in net_masks.items():
                                con_n = (arms_x['no_sign'][:, nm] - tgt[:, nm]).abs().mean(dim=(1, 2)) - (arms_x['full'][:, nm] - tgt[:, nm]).abs().mean(dim=(1, 2))
                                cof_n = (arms_x['no_both'][:, nm] - tgt[:, nm]).abs().mean(dim=(1, 2)) - (arms_x['no_osc'][:, nm] - tgt[:, nm]).abs().mean(dim=(1, 2))
                                band_buf[f'{b_name}__{tag_x}__{net}__delta_inter'].append(((con_n - cof_n) - inter_base[net]).cpu().numpy())
                    subj_list.extend(str(s) for s in batch['subj_id'])
            subj_arr = np.asarray(subj_list, dtype=str)
            uniq, inv = np.unique(subj_arr, return_inverse=True)
            bd = {k: _subj_average(np.concatenate(v, axis=0), inv, len(uniq)) for k, v in band_buf.items()}
            for b_name in ('Slow-5', 'Slow-4'):
                e_rm_m = float(np.nanmean(bd[f'{b_name}__energy_rm']))
                e_ct_m = float(np.nanmean(bd[f'{b_name}__energy_ctrl']))
                p_net_cmp = []
                start_1c = len(rows_1c)
                for net in ('ALL',) + RSN_ORDER:
                    d_rm = bd[f'{b_name}__band_rm__{net}__delta_inter']
                    d_ct = bd[f'{b_name}__energy_ctrl__{net}__delta_inter']
                    st_rm, st_ct, st_vs = _paired_stats(d_rm), _paired_stats(d_ct), _paired_stats(d_rm - d_ct)
                    if net != 'ALL':
                        p_net_cmp.append(st_vs['p'])
                    rows_1c.append({
                        '队列': coh, '目标频带': b_name, '网络': '全脑' if net == 'ALL' else net, '有效人数': st_vs['n'],
                        '移除目标频带能量占比': e_rm_m, '等能量对照移除占比': e_ct_m,
                        '目标移除_交互变化': st_rm['mean'], '目标移除_CI下': st_rm['ci_lo'], '目标移除_CI上': st_rm['ci_hi'],
                        '等能量对照_交互变化': st_ct['mean'], '等能量对照_CI下': st_ct['ci_lo'], '等能量对照_CI上': st_ct['ci_hi'],
                        '频带特异净差(目标减对照)': st_vs['mean'], '净差CI下': st_vs['ci_lo'], '净差CI上': st_vs['ci_hi'],
                        '净差dz': st_vs['cohens_dz'], '净差p': st_vs['p'], '七网络BH_q': np.nan,
                    })
                q7 = _bh_fdr(np.asarray(p_net_cmp))
                for j in range(len(RSN_ORDER)):
                    rows_1c[start_1c + 1 + j]['七网络BH_q'] = float(q7[j])
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        df_1c = pd.DataFrame(rows_1c)
        df_1c.to_csv(tables / '补表1C_频带移除与等能量对照交互变化.csv', index=False, encoding='utf-8-sig')
        # Sync rows 3.频带输入对照 in 主表1
        m1_path = tables / '主表1_Q1时空交互与振荡协同核心结果.csv'
        if m1_path.is_file():
            df_m1 = pd.read_csv(m1_path)
            for coh in ('HC', 'MDD'):
                for bn in ('Slow-5', 'Slow-4'):
                    row_c = df_1c[(df_1c['队列'] == coh) & (df_1c['目标频带'] == bn) & (df_1c['网络'] == '全脑')].iloc[0]
                    mask_r = (df_m1['队列'] == coh) & (df_m1['分析子项'] == f'3.频带输入对照({bn})')
                    df_m1.loc[mask_r, '核心效应量'] = f"净差={row_c['频带特异净差(目标减对照)']:+.5f} (目标={row_c['目标移除_交互变化']:+.5f}, 对照={row_c['等能量对照_交互变化']:+.5f})"
                    df_m1.loc[mask_r, '95%CI或统计量'] = f"95%CI=[{row_c['净差CI下']:+.5f}, {row_c['净差CI上']:+.5f}], p={row_c['净差p']:.2e}"
                    df_m1.loc[mask_r, '稳健性与说明'] = f"移除能量占比: 目标={row_c['移除目标频带能量占比']*100:.1f}% vs 对照={row_c['等能量对照移除占比']*100:.1f}%"
            df_m1.to_csv(m1_path, index=False, encoding='utf-8-sig')
        print(f'Q1 band-only exact energy-matched refresh complete -> {tables}', flush=True)
        return

    hc_res = run_q1_cohort(args.hc_ckpt, args.cal_ref, 'HC', args.data_root, atlas, meta_df, device,
                           num_samples=args.num_samples, sample_seed=args.sample_seed, full_band_and_kernel=True)
    md_res = run_q1_cohort(args.mdd_ckpt, args.cal_ref, 'MDD', args.data_root, atlas, meta_df, device,
                           num_samples=args.num_samples, sample_seed=args.sample_seed, full_band_and_kernel=True)

    # Multi-seed direction replication for Step 2 (4-arm factorial interaction)
    seed_fact: dict[tuple[str, str], dict] = {}
    for s_tag, hc_c, md_c, s_cal in (
        ('Seed-1_2025', args.seed1_hc, args.seed1_mdd, args.seed1_cal),
        ('Seed-2_2026', args.seed2_hc, args.seed2_mdd, args.seed2_cal),
    ):
        if Path(hc_c).is_file() and Path(s_cal).is_file():
            seed_fact[(s_tag, 'HC')] = run_q1_cohort(hc_c, s_cal, 'HC', args.data_root, atlas, meta_df, device,
                                                     full_band_and_kernel=False)
        if Path(md_c).is_file() and Path(s_cal).is_file():
            seed_fact[(s_tag, 'MDD')] = run_q1_cohort(md_c, s_cal, 'MDD', args.data_root, atlas, meta_df, device,
                                                      full_band_and_kernel=False)

    # ── Table 1A: 真实与生成动力学参照（七网络 + 全脑）──
    rows_1a = []
    cache_q1: dict[str, np.ndarray] = {}
    for res in (hc_res, md_res):
        coh = res['cohort']
        r = res['ref']
        cache_q1[f'{coh}__acf_obs_all'] = r['ALL__acf_obs'].astype(np.float32)  # [N, 8]
        cache_q1[f'{coh}__acf_mu_all'] = r['ALL__acf_mu'].astype(np.float32)
        cache_q1[f'{coh}__acf_smp_all'] = r['ALL__acf_smp'].astype(np.float32)
        for net in ('ALL',) + RSN_ORDER:
            vo, vm, vs = r[f'{net}__var_obs'], r[f'{net}__var_mu'], r[f'{net}__var_smp']
            ao, am, as_ = r[f'{net}__acf_obs'], r[f'{net}__acf_mu'], r[f'{net}__acf_smp']
            v_mo = _boot_ci_mean(vm - vo)
            v_so = _boot_ci_mean(vs - vo)
            a1_mo = _boot_ci_mean(am[:, 0] - ao[:, 0])
            a1_so = _boot_ci_mean(as_[:, 0] - ao[:, 0])
            a_mae_m = _boot_ci_mean(np.nanmean(np.abs(am - ao), axis=1))
            a_mae_s = _boot_ci_mean(np.nanmean(np.abs(as_ - ao), axis=1))
            fcm = _boot_ci_mean(r[f'{net}__fc32_mu']) if f'{net}__fc32_mu' in r else (np.nan, np.nan, np.nan, 0)
            fcs = _boot_ci_mean(r[f'{net}__fc32_smp']) if f'{net}__fc32_smp' in r else (np.nan, np.nan, np.nan, 0)
            rows_1a.append({
                '队列': coh, '网络': '全脑' if net == 'ALL' else net, '有效人数': v_mo[3],
                '观测8TR方差': float(np.nanmean(vo)), '均值8TR方差': float(np.nanmean(vm)), '采样8TR方差': float(np.nanmean(vs)),
                '均值方差偏差': v_mo[0], '均值方差偏差_CI下': v_mo[1], '均值方差偏差_CI上': v_mo[2],
                '采样方差偏差': v_so[0], '采样方差偏差_CI下': v_so[1], '采样方差偏差_CI上': v_so[2],
                '观测ACF1': float(np.nanmean(ao[:, 0])), '均值ACF1偏差': a1_mo[0], '采样ACF1偏差': a1_so[0],
                '均值ACF1至8绝对误差': a_mae_m[0], '采样ACF1至8绝对误差': a_mae_s[0],
                '均值未来FC32': fcm[0], '采样未来FC32': fcs[0],
            })
    pd.DataFrame(rows_1a).to_csv(tables / '补表1A_真实与生成动力学参照_七网络.csv', index=False, encoding='utf-8-sig')

    # ── Table 1B: 均值路径四条件配对交互（三时距联合校正 + 七网络 + 稳健性）──
    rows_1b = []
    for res in (hc_res, md_res):
        coh = res['cohort']
        f = res['fact']
        tr2, lm = res['tr2_mask'], res['lm_mask']
        p_mae_3 = []
        seg_start_idx = len(rows_1b)
        for seg_lbl, _, _ in HORIZON_SEGMENTS:
            st_on = _paired_stats(f[f'{seg_lbl}__mae_cost_sign_on'])
            st_off = _paired_stats(f[f'{seg_lbl}__mae_cost_sign_off'])
            st_osc = _paired_stats(f[f'{seg_lbl}__mae_cost_osc_on'])
            st_both = _paired_stats(f[f'{seg_lbl}__mae_cost_both'])
            st_int = _paired_stats(f[f'{seg_lbl}__mae_inter'])
            st_sp = _paired_stats(f[f'{seg_lbl}__spcc_inter'])
            st_tp = _paired_stats(f[f'{seg_lbl}__tpcc_inter'])
            st_tr2 = _paired_stats(f[f'{seg_lbl}__mae_inter'][tr2])
            st_lm = _paired_stats(f[f'{seg_lbl}__mae_inter'][lm])
            s1_m = float(np.nanmean(seed_fact[('Seed-1_2025', coh)]['fact'][f'{seg_lbl}__mae_inter'])) if ('Seed-1_2025', coh) in seed_fact else np.nan
            s2_m = float(np.nanmean(seed_fact[('Seed-2_2026', coh)]['fact'][f'{seg_lbl}__mae_inter'])) if ('Seed-2_2026', coh) in seed_fact else np.nan
            p_mae_3.append(st_int['p'])
            cache_q1[f'{coh}__{seg_lbl}__mae_inter'] = f[f'{seg_lbl}__mae_inter'].astype(np.float32)
            rows_1b.append({
                '队列': coh, '范围': '全脑', '时距': seg_lbl, '有效人数': st_int['n'],
                '振荡开_关图偏置MAE代价': st_on['mean'], '振荡开_代价CI下': st_on['ci_lo'], '振荡开_代价CI上': st_on['ci_hi'],
                '振荡关_关图偏置MAE代价': st_off['mean'], '振荡关_代价CI下': st_off['ci_lo'], '振荡关_代价CI上': st_off['ci_hi'],
                '单独关振荡MAE代价': st_osc['mean'], '同时关闭MAE代价': st_both['mean'],
                'MAE交互Δ_inter': st_int['mean'], 'MAE交互CI下': st_int['ci_lo'], 'MAE交互CI上': st_int['ci_hi'],
                'MAE交互dz': st_int['cohens_dz'], 'MAE交互p': st_int['p'], '三时距BH_q': np.nan,
                '空间PCC交互': st_sp['mean'], '时间PCC交互': st_tp['mean'],
                'TR2s交互': st_tr2['mean'], '低头动交互': st_lm['mean'],
                'Seed1交互': s1_m, 'Seed2交互': s2_m,
            })
        q3 = _bh_fdr(np.asarray(p_mae_3))
        for j in range(3):
            rows_1b[seg_start_idx + j]['三时距BH_q'] = float(q3[j])

        # Per-network 3 horizons
        for net in RSN_ORDER:
            p_net = []
            ns_idx = len(rows_1b)
            for seg_lbl, _, _ in HORIZON_SEGMENTS:
                st_on = _paired_stats(f[f'{seg_lbl}__{net}__cost_sign_on'])
                st_osc = _paired_stats(f[f'{seg_lbl}__{net}__cost_osc_on'])
                st_int = _paired_stats(f[f'{seg_lbl}__{net}__inter'])
                p_net.append(st_int['p'])
                rows_1b.append({
                    '队列': coh, '范围': net, '时距': seg_lbl, '有效人数': st_int['n'],
                    '振荡开_关图偏置MAE代价': st_on['mean'], '振荡开_代价CI下': st_on['ci_lo'], '振荡开_代价CI上': st_on['ci_hi'],
                    '振荡关_关图偏置MAE代价': st_on['mean'] - st_int['mean'], '振荡关_代价CI下': np.nan, '振荡关_代价CI上': np.nan,
                    '单独关振荡MAE代价': st_osc['mean'], '同时关闭MAE代价': np.nan,
                    'MAE交互Δ_inter': st_int['mean'], 'MAE交互CI下': st_int['ci_lo'], 'MAE交互CI上': st_int['ci_hi'],
                    'MAE交互dz': st_int['cohens_dz'], 'MAE交互p': st_int['p'], '三时距BH_q': np.nan,
                    '空间PCC交互': np.nan, '时间PCC交互': np.nan,
                    'TR2s交互': np.nan, '低头动交互': np.nan, 'Seed1交互': np.nan, 'Seed2交互': np.nan,
                })
            qn = _bh_fdr(np.asarray(p_net))
            for j in range(3):
                rows_1b[ns_idx + j]['三时距BH_q'] = float(qn[j])
    df_1b = pd.DataFrame(rows_1b)
    df_1b.to_csv(tables / '补表1B_均值路径四条件交互_时距与网络.csv', index=False, encoding='utf-8-sig')

    # ── Table 1C: 频带移除 vs 等能量对照交互变化（全脑 + 七网络，BH-FDR）──
    rows_1c = []
    for res in (hc_res, md_res):
        coh = res['cohort']
        bd = res['band']
        for b_name in ('Slow-5', 'Slow-4'):
            e_rm_m = float(np.nanmean(bd[f'{b_name}__energy_rm']))
            e_ct_m = float(np.nanmean(bd[f'{b_name}__energy_ctrl']))
            p_net_cmp = []
            start_1c = len(rows_1c)
            for net in ('ALL',) + RSN_ORDER:
                d_rm = bd[f'{b_name}__band_rm__{net}__delta_inter']
                d_ct = bd[f'{b_name}__energy_ctrl__{net}__delta_inter']
                st_rm = _paired_stats(d_rm)
                st_ct = _paired_stats(d_ct)
                st_vs = _paired_stats(d_rm - d_ct)
                if net != 'ALL':
                    p_net_cmp.append(st_vs['p'])
                rows_1c.append({
                    '队列': coh, '目标频带': b_name, '网络': '全脑' if net == 'ALL' else net, '有效人数': st_vs['n'],
                    '移除目标频带能量占比': e_rm_m, '等能量对照移除占比': e_ct_m,
                    '目标移除_交互变化': st_rm['mean'], '目标移除_CI下': st_rm['ci_lo'], '目标移除_CI上': st_rm['ci_hi'],
                    '等能量对照_交互变化': st_ct['mean'], '等能量对照_CI下': st_ct['ci_lo'], '等能量对照_CI上': st_ct['ci_hi'],
                    '频带特异净差(目标减对照)': st_vs['mean'], '净差CI下': st_vs['ci_lo'], '净差CI上': st_vs['ci_hi'],
                    '净差dz': st_vs['cohens_dz'], '净差p': st_vs['p'], '七网络BH_q': np.nan,
                })
            q7 = _bh_fdr(np.asarray(p_net_cmp))
            for j in range(len(RSN_ORDER)):
                rows_1c[start_1c + 1 + j]['七网络BH_q'] = float(q7[j])
    df_1c = pd.DataFrame(rows_1c)
    df_1c.to_csv(tables / '补表1C_频带移除与等能量对照交互变化.csv', index=False, encoding='utf-8-sig')

    # ── Table 1D: 七臂保单帧边际时间核消融复核（留出 vs 拟合分列）──
    rows_1d = []
    arm_order = ['Arm0_完整校准', 'Arm1_未校准', 'Arm2_仅共享复振子', 'Arm3_仅局域复振子',
                 'Arm4_关闭局域旋转', 'Arm5_关闭共享旋转', 'Arm6_零时间耦合']
    for res in (hc_res, md_res):
        coh = res['cohort']
        kn = res['kern']
        inv_map = res['kern_invar']
        pls_ho_ref = kn['Arm0_完整校准__pls_heldout']
        for arm in arm_order:
            ho = _boot_ci_mean(kn[f'{arm}__pls_heldout'])
            ft = _boot_ci_mean(kn[f'{arm}__pls_fit'])
            d_ho = _paired_stats(kn[f'{arm}__pls_heldout'] - pls_ho_ref) if arm != 'Arm0_完整校准' else {'mean': 0.0, 'ci_lo': 0.0, 'ci_hi': 0.0, 'p': np.nan}
            acf_e = _boot_ci_mean(kn[f'{arm}__acf_err_1_8'])
            acf1_e = _boot_ci_mean(kn[f'{arm}__acf1_err'])
            psd_e = _boot_ci_mean(kn[f'{arm}__psd_err_h1_32'])
            psd_p = _boot_ci_mean(kn[f'{arm}__psd_pcc_h17_32'])
            rows_1d.append({
                '队列': coh, '时间核臂': arm, '有效人数': ho[3],
                '单帧协方差最大偏差': inv_map[arm]['cov'], '单帧NLL最大偏差': inv_map[arm]['nll'],
                '留出PLS_lag358均值': ho[0], '留出PLS_CI下': ho[1], '留出PLS_CI上': ho[2],
                '相对完整校准留出PLS增量': d_ho['mean'], '留出增量CI下': d_ho['ci_lo'], '留出增量CI上': d_ho['ci_hi'],
                '留出PLS_lag3': float(np.nanmean(kn[f'{arm}__pls_lag3'])),
                '留出PLS_lag5': float(np.nanmean(kn[f'{arm}__pls_lag5'])),
                '留出PLS_lag8': float(np.nanmean(kn[f'{arm}__pls_lag8'])),
                '拟合PLS_lag124均值': ft[0],
                '拟合PLS_lag1': float(np.nanmean(kn[f'{arm}__pls_lag1'])),
                '拟合PLS_lag2': float(np.nanmean(kn[f'{arm}__pls_lag2'])),
                '拟合PLS_lag4': float(np.nanmean(kn[f'{arm}__pls_lag4'])),
                '采样ACF1至8绝对误差': acf_e[0], '采样ACF1绝对误差': acf1_e[0],
                '采样PSD误差_H1_32': psd_e[0], '采样远期PSD相关_H17_32': psd_p[0],
            })
    df_1d = pd.DataFrame(rows_1d)
    df_1d.to_csv(tables / '补表1D_七臂保边际时间核消融复核.csv', index=False, encoding='utf-8-sig')

    # ── Core Main Table 1 (主表1_Q1时空交互与振荡协同核心结果.csv) ──
    main_q1_rows = []
    for coh in ('HC', 'MDD'):
        r1a_all = [r for r in rows_1a if r['队列'] == coh and r['网络'] == '全脑'][0]
        main_q1_rows.append({
            '队列': coh, '分析子项': '1.真实动力学参照(全脑)', '时间尺度或对比': '8-TR方差 & lag 1-8 ACF',
            '有效人数': r1a_all['有效人数'],
            '核心效应量': f"均值方差偏差={r1a_all['均值方差偏差']:+.3f} vs 采样={r1a_all['采样方差偏差']:+.3f}; ACF1-8误差均值={r1a_all['均值ACF1至8绝对误差']:.3f} vs 采样={r1a_all['采样ACF1至8绝对误差']:.3f}",
            '95%CI或统计量': f"采样方差偏差CI=[{r1a_all['采样方差偏差_CI下']:+.3f}, {r1a_all['采样方差偏差_CI上']:+.3f}]",
            '稳健性与说明': f"均值FC32={r1a_all['均值未来FC32']:.3f}, 采样FC32={r1a_all['采样未来FC32']:.3f}",
        })
        for seg in ('H1-8', 'H9-16', 'H17-32'):
            row_b = df_1b[(df_1b['队列'] == coh) & (df_1b['范围'] == '全脑') & (df_1b['时距'] == seg)].iloc[0]
            main_q1_rows.append({
                '队列': coh, '分析子项': f'2.四条件交互({seg})', '时间尺度或对比': '图偏置×均值振荡 MAE Δ_inter',
                '有效人数': int(row_b['有效人数']),
                '核心效应量': f"Δ_inter={row_b['MAE交互Δ_inter']:+.5f} (dz={row_b['MAE交互dz']:+.2f}); 图偏置代价={row_b['振荡开_关图偏置MAE代价']:+.5f}; 振荡代价={row_b['单独关振荡MAE代价']:+.5f}",
                '95%CI或统计量': f"95%CI=[{row_b['MAE交互CI下']:+.5f}, {row_b['MAE交互CI上']:+.5f}], BH_q={row_b['三时距BH_q']:.2e}",
                '稳健性与说明': f"TR2s={row_b['TR2s交互']:+.5f}, 低头动={row_b['低头动交互']:+.5f}, Seed1/2={row_b['Seed1交互']:+.5f}/{row_b['Seed2交互']:+.5f}",
            })
        for bn in ('Slow-5', 'Slow-4'):
            row_c = df_1c[(df_1c['队列'] == coh) & (df_1c['目标频带'] == bn) & (df_1c['网络'] == '全脑')].iloc[0]
            main_q1_rows.append({
                '队列': coh, '分析子项': f'3.频带输入对照({bn})', '时间尺度或对比': f'{bn}移除 vs 等能量对照 Δ(Δ_inter)',
                '有效人数': int(row_c['有效人数']),
                '核心效应量': f"净差={row_c['频带特异净差(目标减对照)']:+.5f} (目标={row_c['目标移除_交互变化']:+.5f}, 对照={row_c['等能量对照_交互变化']:+.5f})",
                '95%CI或统计量': f"95%CI=[{row_c['净差CI下']:+.5f}, {row_c['净差CI上']:+.5f}], p={row_c['净差p']:.2e}",
                '稳健性与说明': f"移除能量占比: 目标={row_c['移除目标频带能量占比']*100:.1f}% vs 对照={row_c['等能量对照移除占比']*100:.1f}%",
            })
        for arm in ('Arm1_未校准', 'Arm2_仅共享复振子', 'Arm4_关闭局域旋转', 'Arm6_零时间耦合'):
            row_d = df_1d[(df_1d['队列'] == coh) & (df_1d['时间核臂'] == arm)].iloc[0]
            main_q1_rows.append({
                '队列': coh, '分析子项': f'4.时间核消融({arm})', '时间尺度或对比': '留出 lag 3,5,8 PLS 增量(保单帧)',
                '有效人数': int(row_d['有效人数']),
                '核心效应量': f"ΔPLS_heldout={row_d['相对完整校准留出PLS增量']:+.4f}; 远期PSD={row_d['采样远期PSD相关_H17_32']:.3f}; ACF1-8误差={row_d['采样ACF1至8绝对误差']:.3f}",
                '95%CI或统计量': f"95%CI=[{row_d['留出增量CI下']:+.4f}, {row_d['留出增量CI上']:+.4f}], 单帧NLL偏差={row_d['单帧NLL最大偏差']:.1e}",
                '稳健性与说明': f"拟合lag1/2/4均值={row_d['拟合PLS_lag124均值']:.4f}, 留出lag3/5/8均值={row_d['留出PLS_lag358均值']:.4f}",
            })
    pd.DataFrame(main_q1_rows).to_csv(tables / '主表1_Q1时空交互与振荡协同核心结果.csv', index=False, encoding='utf-8-sig')

    np.savez_compressed(inter / 'Q1_缓存.npz', **cache_q1)
    summary = {
        'HC': {'sha256': hc_res['ckpt_sha256'], 'split_hash': hc_res['split_hash'],
               'n_subjects': int(len(hc_res['subjects'])), 'n_tr2s': int(hc_res['tr2_mask'].sum()),
               'n_low_motion': int(hc_res['lm_mask'].sum()), 'kern_invar': hc_res['kern_invar']},
        'MDD': {'sha256': md_res['ckpt_sha256'], 'split_hash': md_res['split_hash'],
                'n_subjects': int(len(md_res['subjects'])), 'n_tr2s': int(md_res['tr2_mask'].sum()),
                'n_low_motion': int(md_res['lm_mask'].sum()), 'kern_invar': md_res['kern_invar']},
    }
    (notes / 'Q1_实验摘要.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Q1 multiscale interaction audit complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
