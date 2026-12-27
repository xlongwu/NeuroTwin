# coding=utf-8
"""阶段 3A：NPI 全脑逐 ROI 标准化脉冲微扰反演有向有效连接（EC）与相位门控微扰响应。

严格保持模型权重、结构与条件统计量冻结；全部前向采用固定原始历史 RevIN 统计量与
'仅共享人口学'条件口径。逐被试矩阵与锚点级统计仅存入 ``中间产物/阶段3_NPI有效连接/``，
``表格/`` 仅输出脱敏统计检验汇总表（控 Age + Sex + Site + Mean_FD_Jenkinson）。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import torch

from analysis.aal_atlas import (
    atlas_anatomical_masks,
    load_analysis_atlas,
    resolve_atlas_path,
    roi_display_names,
)
from analysis.interpretability import check_metadata, dump, fixed_revin, load_npz, save_npz
from analysis.mechanistic_features import mapped_condition
from analysis.metadata_registry import align_subject_metadata, load_subject_metadata
from analysis.next_point_eval import bh_fdr
from analysis.official_downstream import point
from analysis.official_inference import COHORTS, OFFICIAL_NAME, ROLES, load_registered, registered_target_loader
from analysis.pathology_dynamics import anchor_cube, icc_absolute
from analysis.normative_subtyping import (
    RSN_NETWORKS,
    cohens_d_and_cliffs_delta,
    fd_controlled_group_inference,
)
from main import forecast_batch
from model import ROOT, default_data_root
from utils.common import set_seed
from utils.condition_schema import ConditionStats, file_sha256, schema_for
from utils.site_subset import parse_site

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'
IMPULSE_DELTA = 0.02
PHASE_NAMES: tuple[str, ...] = ('波峰', '下降沿', '波谷', '上升沿')
PHASE_TARGETS: tuple[float, ...] = (0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi)
CONTROLLED_PHASE_ROIS: tuple[str, ...] = (
    'Frontal_Mid_L',
    'Frontal_Mid_R',
    'Cingulum_Ant_L',
    'Cingulum_Ant_R',
    'Frontal_Med_Orb_L',
    'Rectus_L',
    'Hippocampus_L',
    'Hippocampus_R',
    'Amygdala_L',
    'Precuneus_L',
    'Insula_L',
    'Calcarine_L',
)

NPI_PROTOCOL = {
    '方案': OFFICIAL_NAME,
    '版本': 1,
    'seed': 2024,
    '脉冲幅度_SD': IMPULSE_DELTA,
    '脉冲时刻': 'K64 末帧 t0=63（历史最后一个时间步）',
    '微扰坐标系': 'pre-affine RevIN 标准化空间；固定无微扰历史的均值与标准差',
    '输出归一化': '(pred_pos - pred_neg) / (2 * delta * sigma_revin_tgt)',
    '条件口径': '仅共享人口学',
    '自然相位定义': 't0=63 处 Slow-5/Slow-4 (0.010–0.073 Hz) 小波复系数合相角，四象限等宽 π/2',
    '受控相位定义': '仅对目标源 ROI 施加全频带等功率 Hilbert 解析相位旋转（非 DC/Nyquist rFFT 常数相移），使 t0=63 模型小波相位精准对齐 0/π/2/π/-π/2，功率谱与其余 115 ROI 严格不变',
    '统计口径': '控 Age + Sex + Site + Mean_FD_Jenkinson 的 Freedman-Lane 10,000 次站点保持置换 + BH-FDR',
}


@torch.no_grad()
def _revin_channel_scale_np(model, revin_stats: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """获取每个样本、每个 ROI 在原始输入坐标下的 RevIN 标准差（与 model._revin_channel_scale 一致）。"""
    scale = revin_stats[1].detach().squeeze(-1).squeeze(-1).float()
    if model.rev_norm is not None and model.rev_norm.affine:
        w = model.rev_norm.affine_weight.detach().float().view(1, -1) + model.rev_norm.eps
        scale = scale / w
    return scale


def _norm_x_grid(model, x: torch.Tensor, revin_stats: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """将输入 x 变换至与 model.forward 内部一致的 x_grid [B, F, 64]。"""
    if model.rev_norm is None:
        return x[:, :, 0, :].float()
    with torch.no_grad():
        normed = model.rev_norm.normalize_with(x, revin_stats)
    return normed[:, :, 0, :].float()


def estimate_natural_phase_quadrants(
    model,
    x_norm_grid: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算历史末帧 t0=63 处 Slow-4/Slow-5 (0.010–0.073 Hz) 的瞬时相位 [B, F] 与 4 象限标签。

    象限编码：0=波峰 [-π/4, π/4), 1=下降沿 [π/4, 3π/4), 2=波谷 |φ|>=3π/4, 3=上升沿 [-3π/4, -π/4)。
    """
    with torch.no_grad():
        cr, ci = model.phase_forecast._window_coefficients_ri(x_norm_grid)  # [B, F, S, M]
        freqs = model.phase_forecast.physical_frequencies_hz()
        band = (freqs >= 0.010) & (freqs <= 0.073)
        if not band.any():
            band = torch.ones_like(freqs, dtype=torch.bool)
        z_r = cr[..., band].sum(dim=(-1, -2))
        z_i = ci[..., band].sum(dim=(-1, -2))
        phi = torch.atan2(z_i, z_r)
        amp = torch.hypot(z_r, z_i)

    phi_np = phi.cpu().numpy().astype(np.float32)
    amp_np = amp.cpu().numpy().astype(np.float32)
    quad = np.full_like(phi_np, 2, dtype=np.int8)  # 默认波谷
    quad[(phi_np >= -0.25 * math.pi) & (phi_np < 0.25 * math.pi)] = 0
    quad[(phi_np >= 0.25 * math.pi) & (phi_np < 0.75 * math.pi)] = 1
    quad[(phi_np >= -0.75 * math.pi) & (phi_np < -0.25 * math.pi)] = 3
    return phi_np, quad, amp_np


def rotate_roi_four_phases(
    x: torch.Tensor,
    revin_stats: tuple[torch.Tensor, torch.Tensor],
    model,
    roi_idx: int,
    target_phases: Sequence[float] = PHASE_TARGETS,
    n_grid: int = 256,
) -> list[torch.Tensor]:
    """对单个 ROI 仅执行一次 256 格点 Hilbert 解析相位搜索，同时返回各目标相位对齐后的等功率输入。"""
    mean, stdev = revin_stats
    x_norm = ((x - mean) / stdev).float()  # [B, F, 1, 64]
    sig = x_norm[:, roi_idx, 0, :]  # [B, 64]
    bsz, n_t = sig.shape

    with torch.no_grad():
        sig_fft = torch.fft.rfft(sig, dim=-1)
        angles = torch.linspace(-math.pi, math.pi, int(n_grid) + 1, device=x.device, dtype=torch.float32)[:-1]
        n_cand = len(angles)
        rot = torch.ones((1, n_cand, sig_fft.shape[-1]), device=x.device, dtype=sig_fft.dtype)
        n_mid = sig_fft.shape[-1] - 2
        if n_mid > 0:
            rot[:, :, 1:-1] = torch.polar(
                torch.ones((1, n_cand, n_mid), device=x.device, dtype=torch.float32),
                angles[None, :, None].expand(1, n_cand, n_mid),
            )
        cand_norm = torch.fft.irfft(sig_fft[:, None, :] * rot, n=n_t, dim=-1)  # [B, n_cand, 64]
        if model.rev_norm is not None and model.rev_norm.affine:
            w = model.rev_norm.affine_weight[roi_idx].detach().float() + model.rev_norm.eps
            b_aff = model.rev_norm.affine_bias[roi_idx].detach().float()
            cand_grid = cand_norm * w + b_aff
        else:
            cand_grid = cand_norm

        cr, ci = model.phase_forecast._window_coefficients_ri(cand_grid.reshape(bsz * n_cand, 1, n_t))
        freqs_m = model.phase_forecast.physical_frequencies_hz()
        band_m = (freqs_m >= 0.010) & (freqs_m <= 0.073)
        if not band_m.any():
            band_m = torch.ones_like(freqs_m, dtype=torch.bool)
        z_r = cr[..., band_m].sum(dim=(-1, -2)).view(bsz, n_cand)
        z_i = ci[..., band_m].sum(dim=(-1, -2)).view(bsz, n_cand)
        phi_cand = torch.atan2(z_i, z_r)

        batch_idx = torch.arange(bsz, device=x.device)
        out_list: list[torch.Tensor] = []
        s_roi = stdev[:, roi_idx, 0, :]
        m_roi = mean[:, roi_idx, 0, :]
        for t_phi in target_phases:
            err = torch.angle(torch.exp(1j * (phi_cand - float(t_phi)))).abs()
            best_idx = err.argmin(dim=1)
            sig_rot = cand_norm[batch_idx, best_idx]
            x_out = x.clone()
            x_out[:, roi_idx, 0, :] = sig_rot.to(x_out.dtype) * s_roi + m_roi
            out_list.append(x_out)
    return out_list


def rotate_roi_to_target_phase(
    x: torch.Tensor,
    revin_stats: tuple[torch.Tensor, torch.Tensor],
    model,
    roi_idx: int,
    target_phase: float,
    tr_seconds: float = 2.0,
    n_grid: int = 256,
) -> torch.Tensor:
    """对单个 ROI 施加严格等功率 Hilbert 解析相位平移，使 t0=63 模型小波相位最精确对齐 target_phase。"""
    del tr_seconds
    return rotate_roi_four_phases(
        x, revin_stats, model, roi_idx, target_phases=(float(target_phase),), n_grid=n_grid
    )[0]


def apply_impulse_at_last_frame(
    x: torch.Tensor,
    revin_stats: tuple[torch.Tensor, torch.Tensor],
    roi_idx: int,
    delta: float,
) -> torch.Tensor:
    """在 pre-affine RevIN 标准化空间的末帧 t0=63 对单个 ROI 施加 δ SD 瞬时脉冲。"""
    _, stdev = revin_stats
    x_pert = x.clone()
    step_scale = stdev[:, roi_idx, 0, 0].to(x_pert.dtype)
    x_pert[:, roi_idx, 0, -1] = x_pert[:, roi_idx, 0, -1] + float(delta) * step_scale
    return x_pert


def compute_half_life_steps(energy_curve: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """计算峰值后全脑非对角响应能量衰减至 0.5*E_max 所需的线性插值步数 (TR) 与 H16 残余比。

    Args:
        energy_curve: [..., H] 非负时间响应能量曲线
    Returns:
        half_life [...,], residual16 [...,]
    """
    e = np.asarray(energy_curve, dtype=np.float64)
    shape = e.shape[:-1]
    h = e.shape[-1]
    e_flat = e.reshape(-1, h)
    hl = np.full(len(e_flat), np.nan, dtype=np.float64)
    res16 = np.full(len(e_flat), np.nan, dtype=np.float64)
    for k, row in enumerate(e_flat):
        if not np.isfinite(row).all():
            continue
        p_idx = int(np.argmax(row))
        e_max = float(row[p_idx])
        if e_max <= 1e-12:
            continue
        if h > 15:
            res16[k] = float(row[15] / e_max)
        target = 0.5 * e_max
        tail = row[p_idx:]
        below = np.flatnonzero(tail <= target)
        if len(below) == 0:
            hl[k] = float(h - 1 - p_idx)
        else:
            b_idx = int(below[0])
            if b_idx == 0:
                hl[k] = 0.0
            else:
                v0 = float(tail[b_idx - 1])
                v1 = float(tail[b_idx])
                frac = (v0 - target) / max(v0 - v1, 1e-12)
                hl[k] = float((b_idx - 1) + np.clip(frac, 0.0, 1.0))
    return hl.reshape(shape).astype(np.float32), res16.reshape(shape).astype(np.float32)


def compute_node_topology(r_tau: np.ndarray) -> dict[str, np.ndarray]:
    """从单个被试/批次的有向脉冲响应 r_tau [B, 116_src, 116_tgt, 32] 计算全套 EC 矩阵与节点拓扑。"""
    b_dim, n_roi, _, _ = r_tau.shape
    ec_h1_8 = r_tau[..., :8].mean(axis=-1)
    ec_h1_4 = r_tau[..., :4].mean(axis=-1)
    ec_h5_16 = r_tau[..., 4:16].mean(axis=-1)
    off = (~np.eye(n_roi, dtype=bool))[None, :, :]  # [1, 116, 116]
    denom = float(n_roi - 1)

    abs_ec = np.abs(ec_h1_8) * off
    signed_ec = ec_h1_8 * off
    pos_ec = np.maximum(ec_h1_8, 0.0) * off
    neg_ec = np.maximum(-ec_h1_8, 0.0) * off

    out_abs = abs_ec.sum(axis=2) / denom
    out_signed = signed_ec.sum(axis=2) / denom
    out_pos = pos_ec.sum(axis=2) / denom
    out_neg = neg_ec.sum(axis=2) / denom
    in_abs = abs_ec.sum(axis=1) / denom
    in_signed = signed_ec.sum(axis=1) / denom
    node_asym = out_abs - in_abs

    energy_curve = (np.abs(r_tau) * off[..., None]).sum(axis=2) / denom  # [B, 116, 32]
    half_life, res16 = compute_half_life_steps(energy_curve)

    flip = (np.abs(ec_h1_4) > 1e-6) & ((ec_h1_4 * ec_h5_16) < 0.0) & off
    sign_flip_rate = flip.sum(axis=2) / denom
    nat_energy_h1_8 = energy_curve[..., :8].mean(axis=-1)

    return {
        'ec_h1_8': ec_h1_8.astype(np.float32),
        'out_abs': out_abs.astype(np.float32),
        'out_signed': out_signed.astype(np.float32),
        'out_pos': out_pos.astype(np.float32),
        'out_neg': out_neg.astype(np.float32),
        'in_abs': in_abs.astype(np.float32),
        'in_signed': in_signed.astype(np.float32),
        'node_asym': node_asym.astype(np.float32),
        'half_life': half_life.astype(np.float32),
        'residual16': res16.astype(np.float32),
        'sign_flip_rate': sign_flip_rate.astype(np.float32),
        'nat_energy_h1_8': nat_energy_h1_8.astype(np.float32),
        'energy_curve_mean': energy_curve.mean(axis=1).astype(np.float32),  # [B, 32]
    }


def forward_impulse_ec_pair(
    model,
    x: torch.Tensor,
    revin_stats: tuple[torch.Tensor, torch.Tensor],
    cond: Optional[dict[str, torch.Tensor]],
    base_pred: Optional[torch.Tensor],
    base_scale: torch.Tensor,
    roi_idx: int,
    delta: float = IMPULSE_DELTA,
    trait_kwargs: Optional[dict] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """合并 (+δ, -δ) 成 [2B, ...] 一次前向推理，返回规范化响应 [B, 116, 32] 与可选镜像线性度 corr [B]。"""
    bsz = len(x)
    x_pos = apply_impulse_at_last_frame(x, revin_stats, roi_idx, +delta)
    x_neg = apply_impulse_at_last_frame(x, revin_stats, roi_idx, -delta)
    x_cat = torch.cat([x_pos, x_neg], dim=0)
    stats_cat = (revin_stats[0].repeat(2, 1, 1, 1), revin_stats[1].repeat(2, 1, 1, 1))
    cond_cat = None if not cond else {k: v.repeat(2, 1) for k, v in cond.items()}

    with torch.no_grad(), fixed_revin(model, stats_cat):
        pred_cat, _ = model(x_cat, condition=cond_cat, **(trait_kwargs or {}))
    pred_p = point(pred_cat[:bsz]).float()
    pred_n = point(pred_cat[bsz:]).float()
    scale_f = base_scale[:, :, None].clamp_min(1e-6)
    r_i = ((pred_p - pred_n) / (2.0 * float(delta) * scale_f)).cpu().numpy().astype(np.float32)

    if base_pred is None:
        return r_i, None

    base_f = point(base_pred).float()
    dp = (pred_p - base_f) / scale_f
    dn = (pred_n - base_f) / scale_f
    mask_off = torch.ones(x.shape[1], dtype=torch.bool, device=x.device)
    mask_off[roi_idx] = False
    vp = dp[:, mask_off, :16].reshape(bsz, -1)
    vn = (-dn[:, mask_off, :16]).reshape(bsz, -1)
    vp_c = vp - vp.mean(dim=-1, keepdim=True)
    vn_c = vn - vn.mean(dim=-1, keepdim=True)
    denom = (vp_c.norm(dim=-1) * vn_c.norm(dim=-1)).clamp_min(1e-12)
    lin_corr = ((vp_c * vn_c).sum(dim=-1) / denom).cpu().numpy().astype(np.float32)
    return r_i, lin_corr


def run_npi_compute(
    out_dir: Path,
    data_root: Path,
    device: str,
    batch_size: int,
    *,
    source_cohorts: Sequence[str] = ROLES,
    target_cohorts: Sequence[str] = ROLES,
    limit_batches: Optional[int] = None,
) -> None:
    npi_root = out_dir / '中间产物/阶段3_NPI有效连接'
    npi_root.mkdir(parents=True, exist_ok=True)
    torch_dev = torch.device(device)
    atlas = load_analysis_atlas(resolve_atlas_path(out_dir, data_root))
    roi_names = atlas['micro命名'].astype(str).tolist()
    ctrl_indices = [roi_names.index(r) for r in CONTROLLED_PHASE_ROIS]

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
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
                unit_dir = npi_root / f'{OFFICIAL_NAME}_{source}权重_{target}'
                unit_dir.mkdir(parents=True, exist_ok=True)
                check_metadata(unit_dir / '身份.json', {
                    **NPI_PROTOCOL, '来源权重': identity, '目标队列': target,
                    '目标划分哈希': target_bundle['split_hash'], 'batch_size': batch_size,
                    '受控ROI': list(CONTROLLED_PHASE_ROIS), 'limit_batches': limit_batches,
                })
                if (unit_dir / '完成.json').exists() and not limit_batches:
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue

                started = time.monotonic()
                chunks: dict[str, list[np.ndarray]] = defaultdict(list)
                for num, batch in enumerate(loader):
                    bpath = unit_dir / f'批次_{num:05d}.npz'
                    if bpath.exists() and not limit_batches:
                        bd = load_npz(bpath)
                        if not np.array_equal(bd['subjects'], np.asarray(batch['subj_id'], str)):
                            raise ValueError(f'阶段 3 NPI 断点被试顺序不一致: {bpath}')
                    else:
                        x, _, mask, _, _ = forecast_batch(batch, torch_dev)
                        if not torch.all(mask > 0):
                            raise ValueError('NPI 微扰需要完整 K64/H32 窗口')
                        cond = mapped_condition(
                            batch['subj_id'], owner.base_dataset.condition_table, stats_obj, '仅共享人口学', device
                        )
                        revin_stats = tuple(v.detach() for v in model.rev_norm._get_statistics(x))
                        base_scale = _revin_channel_scale_np(model, revin_stats)
                        x_grid = _norm_x_grid(model, x, revin_stats)
                        _, nat_quad, _ = estimate_natural_phase_quadrants(model, x_grid)

                        # 采用等批大小 [2B] 前向获取基线，消除 TF32 GEMM 分块差以保证线性度精确度
                        bsz = len(x)
                        stats_2 = (revin_stats[0].repeat(2, 1, 1, 1), revin_stats[1].repeat(2, 1, 1, 1))
                        cond_2 = None if not cond else {k: v.repeat(2, 1) for k, v in cond.items()}
                        with torch.no_grad(), fixed_revin(model, stats_2):
                            trait_kwargs = {}
                            if getattr(model, 'trait', None) is not None:
                                from models.trait import trait_inputs
                                trait_kwargs = trait_inputs(model, batch, torch_dev, paired=True)
                            base_pred_2, _ = model(torch.cat([x, x], dim=0), condition=cond_2, **trait_kwargs)
                        base_pred = base_pred_2[:bsz]

                        r_tau = np.empty((bsz, 116, 116, 32), dtype=np.float32)
                        lin_corr = np.empty((bsz, 116), dtype=np.float32)
                        for roi_i in range(116):
                            r_i, corr_i = forward_impulse_ec_pair(
                                model, x, revin_stats, cond, base_pred, base_scale, roi_i, IMPULSE_DELTA, trait_kwargs
                            )
                            r_tau[:, roi_i] = r_i
                            lin_corr[:, roi_i] = corr_i

                        topo = compute_node_topology(r_tau)
                        del r_tau

                        # 3B: 12 个受控等功率四相位门控 ROI（1 次搜索 4 相位，并省去冗余 rot_base 前向）
                        ctrl_resp = np.empty((bsz, len(ctrl_indices), 4), dtype=np.float32)
                        for ci_pos, roi_i in enumerate(ctrl_indices):
                            off_roi = np.ones(116, dtype=bool)
                            off_roi[roi_i] = False
                            x_rots = rotate_roi_four_phases(x, revin_stats, model, roi_i, PHASE_TARGETS, n_grid=256)
                            for qi, x_rot in enumerate(x_rots):
                                r_q, _ = forward_impulse_ec_pair(
                                    model, x_rot, revin_stats, cond, None, base_scale, roi_i, IMPULSE_DELTA, trait_kwargs
                                )
                                ctrl_resp[:, ci_pos, qi] = np.abs(r_q[:, off_roi, :8]).mean(axis=(1, 2))

                        bd = {
                            'subjects': np.asarray(batch['subj_id'], str),
                            'lin_corr': lin_corr,
                            'nat_quadrant': nat_quad,
                            'ctrl_resp': ctrl_resp,
                            **topo,
                        }
                        save_npz(bpath, **bd)

                    for k, v in bd.items():
                        chunks[k].append(v)
                    if num % 4 == 0 or num == len(loader) - 1:
                        print(
                            f'[阶段3 NPI {source}→{target}] {num + 1}/{len(loader)} '
                            f'({time.monotonic() - started:.1f}s)',
                            flush=True,
                        )
                    if limit_batches and num + 1 >= limit_batches:
                        break

                # 按被试聚合 8 锚点与 ICC(2,1)
                raw_subjs = np.concatenate(chunks['subjects'])
                subjs, ec_cube = anchor_cube(raw_subjs, np.concatenate(chunks['ec_h1_8']))
                node_keys = (
                    'out_abs', 'out_signed', 'out_pos', 'out_neg', 'in_abs', 'in_signed',
                    'node_asym', 'half_life', 'residual16', 'sign_flip_rate', 'lin_corr',
                )
                agg: dict[str, np.ndarray] = {
                    'subjects': subjs,
                    'ec_mean': ec_cube.mean(axis=1).astype(np.float32),
                }
                for nk in node_keys:
                    _, n_cube = anchor_cube(raw_subjs, np.concatenate(chunks[nk]))
                    agg[f'{nk}_mean'] = n_cube.mean(axis=1).astype(np.float32)
                    agg[f'{nk}_icc'] = icc_absolute(n_cube).astype(np.float32)

                _, curve_cube = anchor_cube(raw_subjs, np.concatenate(chunks['energy_curve_mean']))
                agg['energy_curve_mean'] = curve_cube.mean(axis=1).astype(np.float32)

                # 自然相位 4 象限响应（每被试在各象限内的锚点×ROI平均能量）
                _, q_cube = anchor_cube(raw_subjs, np.concatenate(chunks['nat_quadrant']))
                _, e_cube = anchor_cube(raw_subjs, np.concatenate(chunks['nat_energy_h1_8']))
                nat_phase_mean = np.full((len(subjs), 4), np.nan, dtype=np.float32)
                for qi in range(4):
                    msk = q_cube == qi
                    cnt = msk.sum(axis=(1, 2))
                    s_val = np.where(msk, e_cube, 0.0).sum(axis=(1, 2))
                    nat_phase_mean[:, qi] = np.where(cnt > 0, s_val / np.maximum(cnt, 1), np.nan)
                agg['nat_phase_mean'] = nat_phase_mean

                _, ctrl_cube = anchor_cube(raw_subjs, np.concatenate(chunks['ctrl_resp']))  # [N, 8, 12, 4]
                agg['ctrl_resp_mean'] = ctrl_cube.mean(axis=1).astype(np.float32)
                agg['ctrl_resp_icc'] = icc_absolute(ctrl_cube).astype(np.float32)
                c_m = agg['ctrl_resp_mean']  # [N, 12, 4]
                pmi = (c_m.max(axis=-1) - c_m.min(axis=-1)) / np.maximum(c_m.mean(axis=-1), 1e-12)
                agg['ctrl_pmi'] = pmi.astype(np.float32)
                pmi_cube = (ctrl_cube.max(axis=-1) - ctrl_cube.min(axis=-1)) / np.maximum(ctrl_cube.mean(axis=-1), 1e-12)
                agg['ctrl_pmi_icc'] = icc_absolute(pmi_cube).astype(np.float32)

                save_npz(unit_dir / '汇总.npz', **agg)
                if not limit_batches or limit_batches >= len(loader):
                    dump(unit_dir / '完成.json', {
                        '被试数': int(len(subjs)), '批次数': int(len(loader)), '状态': '全量完成',
                        '镜像线性度中位数': float(np.nanmedian(agg['lin_corr_mean'])),
                    })
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            del loader, owner
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def run_npi_summarize(
    out_dir: Path,
    data_root: Path,
    *,
    permutations: int = 10000,
    seed: int = 2024,
) -> None:
    atlas = load_analysis_atlas(resolve_atlas_path(out_dir, data_root))
    rois = atlas['micro命名'].to_numpy(str)
    nets = atlas['对应网络'].to_numpy(str)
    names_cn = roi_display_names(atlas)
    meta_df = load_subject_metadata(data_root=data_root)
    npi_root = out_dir / '中间产物/阶段3_NPI有效连接'

    node_rows: list[dict] = []
    net_rows: list[dict] = []
    circuit_rows: list[dict] = []
    nat_phase_rows: list[dict] = []
    ctrl_phase_rows: list[dict] = []
    sens_rows: list[dict] = []

    def _align_covs(subjs: np.ndarray):
        meta = align_subject_metadata(subjs.tolist(), meta_df, strict=True)
        age = meta['Age'].to_numpy(np.float64)
        sex = meta['Sex'].to_numpy(np.float64)
        fd = meta['Mean_FD_Jenkinson'].to_numpy(np.float64)
        sites = np.asarray([parse_site(s) for s in subjs])
        valid = np.isfinite(age) & np.isfinite(sex) & np.isfinite(fd)
        return meta, age, sex, fd, sites, valid

    # 预定义临床环路索引
    dlpfc_idx = [i for i, r in enumerate(rois) if r in ('Frontal_Mid_L', 'Frontal_Mid_R')]
    limbic_idx = [i for i, r in enumerate(rois) if r in ('Amygdala_L', 'Amygdala_R', 'Hippocampus_L', 'Hippocampus_R', 'Cingulum_Ant_L', 'Cingulum_Ant_R')]
    sgacc_proxy_idx = [i for i, r in enumerate(rois) if r in ('Cingulum_Ant_L', 'Cingulum_Ant_R', 'Frontal_Med_Orb_L', 'Frontal_Med_Orb_R', 'Rectus_L', 'Rectus_R')]
    dmn_idx = [i for i, n in enumerate(nets) if n == 'DMN']
    sn_idx = [i for i, n in enumerate(nets) if n == 'SN']
    fn_idx = [i for i, n in enumerate(nets) if n == 'FN']

    for source in ROLES:
        hc_path = npi_root / f'{OFFICIAL_NAME}_{source}权重_HC' / '汇总.npz'
        mdd_path = npi_root / f'{OFFICIAL_NAME}_{source}权重_MDD' / '汇总.npz'
        if not (hc_path.exists() and mdd_path.exists()):
            raise FileNotFoundError(f'缺少 NPI EC 汇总文件: {hc_path} 或 {mdd_path}')
        hc = load_npz(hc_path)
        mdd = load_npz(mdd_path)
        hc_meta, hc_age, hc_sex, hc_fd, hc_sites, hc_ok = _align_covs(hc['subjects'])
        mdd_meta, mdd_age, mdd_sex, mdd_fd, mdd_sites, mdd_ok = _align_covs(mdd['subjects'])

        x_grp = np.r_[np.zeros(len(hc['subjects'])), np.ones(len(mdd['subjects']))]
        age_all = np.r_[hc_age, mdd_age]
        sex_all = np.r_[hc_sex, mdd_sex]
        fd_all = np.r_[hc_fd, mdd_fd]
        sites_all = np.r_[hc_sites, mdd_sites]
        valid_all = np.r_[hc_ok, mdd_ok]
        is_tr2 = np.r_[hc_meta['Is_TR_2s'].to_numpy(bool), mdd_meta['Is_TR_2s'].to_numpy(bool)]
        low_mot = np.r_[hc_meta['Uniform_LowMotion_Pass'].to_numpy(bool), mdd_meta['Uniform_LowMotion_Pass'].to_numpy(bool)]
        is_v1 = np.r_[hc_meta['Version'].to_numpy(str) == 'V1', mdd_meta['Version'].to_numpy(str) == 'V1']
        is_v2 = np.r_[hc_meta['Version'].to_numpy(str) == 'V2', mdd_meta['Version'].to_numpy(str) == 'V2']

        # 1. 节点级拓扑检验
        topo_specs = (
            ('Sender_绝对输出', 'out_abs'),
            ('Sender_有符号输出', 'out_signed'),
            ('Sender_正输出', 'out_pos'),
            ('Sender_负抑制输出', 'out_neg'),
            ('Receiver_绝对接收', 'in_abs'),
            ('Receiver_有符号接收', 'in_signed'),
            ('节点Net_Asymmetry', 'node_asym'),
            ('级联半衰期_TR', 'half_life'),
            ('H16残余能量比', 'residual16'),
            ('正负符号翻转率', 'sign_flip_rate'),
        )
        y_list_h, y_list_m, t_labels, gate_list, icc_h_l, icc_m_l = [], [], [], [], [], []
        for tname, key in topo_specs:
            vh = hc[f'{key}_mean']
            vm = mdd[f'{key}_mean']
            ih = hc[f'{key}_icc']
            im = mdd[f'{key}_icc']
            y_list_h.append(vh)
            y_list_m.append(vm)
            icc_h_l.append(ih)
            icc_m_l.append(im)
            t_labels.extend((tname, str(r)) for r in rois)
            gate_list.append((ih >= 0.5) & (im >= 0.5))
            # 加网络汇聚
            for net in RSN_NETWORKS:
                sel = nets == net
                if sel.any():
                    y_list_h.append(np.nanmean(vh[:, sel], axis=1, keepdims=True))
                    y_list_m.append(np.nanmean(vm[:, sel], axis=1, keepdims=True))
                    nh_icc = float(np.nanmean(ih[sel]))
                    nm_icc = float(np.nanmean(im[sel]))
                    icc_h_l.append(np.asarray([nh_icc]))
                    icc_m_l.append(np.asarray([nm_icc]))
                    t_labels.append((tname, net))
                    gate_list.append(np.asarray([nh_icc >= 0.5 and nm_icc >= 0.5]))

        y_node = np.r_[np.concatenate(y_list_h, axis=1), np.concatenate(y_list_m, axis=1)]
        icc_h = np.concatenate(icc_h_l)
        icc_m = np.concatenate(icc_m_l)
        gate_node = np.concatenate(gate_list)
        roi_meta = {rois[i]: (nets[i], names_cn[i]) for i in range(len(rois))}

        n_res = fd_controlled_group_inference(
            x_grp, y_node, valid_all, sites_all, age_all, sex_all, fd_all,
            t_labels, gate_node, f'阶段3_NPI节点拓扑_{source}权重',
            permutations=permutations, seed=seed,
        )
        for j, r in enumerate(n_res):
            nl, cnl = roi_meta.get(r['脑区或网络'], (r['脑区或网络'], r['脑区或网络']))
            r.update({
                '来源权重': source, '网络': nl, '中文名称': cnl,
                'HC_ICC': float(icc_h[j]), 'MDD_ICC': float(icc_m[j]),
                '线性度中位数_HC': float(np.nanmedian(hc['lin_corr_mean'])),
                '线性度中位数_MDD': float(np.nanmedian(mdd['lin_corr_mean'])),
            })
        node_rows.extend(n_res)

        # 节点敏感性复核（TR2s, 严格低头动, V1 vs V2）
        df_n_main = pd.DataFrame(n_res)
        df_n_pass = df_n_main[df_n_main['状态'] == '验证性']
        sens_map = {
            '仅TR2s': valid_all & is_tr2,
            '严格低头动': valid_all & low_mot,
            '仅V1': valid_all & is_v1,
            '仅V2': valid_all & is_v2,
        }
        sens_dfs = {}
        for sname, smask in sens_map.items():
            sr = fd_controlled_group_inference(
                x_grp, y_node, smask, sites_all, age_all, sex_all, fd_all,
                t_labels, gate_node, f'阶段3_NPI_{sname}_{source}权重',
                permutations=2000, seed=seed,
            )
            df_s = pd.DataFrame(sr)
            sens_dfs[sname] = df_s
            m_df = df_n_pass[['标记', '脑区或网络', '偏相关r', 'Cohens_d', 'q']].merge(
                df_s[['标记', '脑区或网络', '偏相关r', 'Cohens_d']], on=['标记', '脑区或网络'], suffixes=('_主', '_子')
            )
            ok_v = np.isfinite(m_df['偏相关r_主']) & np.isfinite(m_df['偏相关r_子'])
            sig_m = m_df['q'] < 0.05
            sens_rows.append({
                '来源权重': source, '敏感性口径': sname, '有效验证性指标数': int(ok_v.sum()),
                '偏相关r_Spearman_rho': float(stats.spearmanr(m_df.loc[ok_v, '偏相关r_主'], m_df.loc[ok_v, '偏相关r_子']).statistic) if ok_v.sum() >= 5 else float('nan'),
                'Cohens_d_Spearman_rho': float(stats.spearmanr(m_df.loc[ok_v, 'Cohens_d_主'], m_df.loc[ok_v, 'Cohens_d_子']).statistic) if ok_v.sum() >= 5 else float('nan'),
                '显著项同向率': float(np.mean(np.sign(m_df.loc[sig_m & ok_v, '偏相关r_主']) == np.sign(m_df.loc[sig_m & ok_v, '偏相关r_子']))) if (sig_m & ok_v).any() else float('nan'),
            })
        m_v12 = sens_dfs['仅V1'][sens_dfs['仅V1']['状态'] == '验证性'][['标记', '脑区或网络', '偏相关r']].merge(
            sens_dfs['仅V2'][['标记', '脑区或网络', '偏相关r']], on=['标记', '脑区或网络'], suffixes=('_V1', '_V2')
        )
        ok_12 = np.isfinite(m_v12['偏相关r_V1']) & np.isfinite(m_v12['偏相关r_V2'])
        sens_rows.append({
            '来源权重': source, '敏感性口径': 'V1vsV2一致度', '有效验证性指标数': int(ok_12.sum()),
            '偏相关r_Spearman_rho': float(stats.spearmanr(m_v12.loc[ok_12, '偏相关r_V1'], m_v12.loc[ok_12, '偏相关r_V2']).statistic) if ok_12.sum() >= 5 else float('nan'),
            'Cohens_d_Spearman_rho': float('nan'),
            '显著项同向率': float(np.mean(np.sign(m_v12.loc[ok_12, '偏相关r_V1']) == np.sign(m_v12.loc[ok_12, '偏相关r_V2']))) if ok_12.any() else float('nan'),
        })

        # 2. 7x7 网络间有向 EC 与净不对称性
        def _net_ec(ec_mat: np.ndarray) -> np.ndarray:
            # [N, 116, 116] -> [N, 7, 7]，排除同 ROI 对角
            out = np.zeros((len(ec_mat), len(RSN_NETWORKS), len(RSN_NETWORKS)), dtype=np.float64)
            eye = ~np.eye(116, dtype=bool)
            for i, ni in enumerate(RSN_NETWORKS):
                si = np.flatnonzero(nets == ni)
                for j, nj in enumerate(RSN_NETWORKS):
                    sj = np.flatnonzero(nets == nj)
                    sub = ec_mat[:, si][:, :, sj]
                    if i == j:
                        m_sub = eye[np.ix_(si, sj)]
                        out[:, i, j] = sub[:, m_sub].mean(axis=1)
                    else:
                        out[:, i, j] = sub.mean(axis=(1, 2))
            return out

        nec_hc = _net_ec(hc['ec_mean'])
        nec_mdd = _net_ec(mdd['ec_mean'])
        n_cols_h, n_cols_m, n_lbls = [], [], []
        for i, ni in enumerate(RSN_NETWORKS):
            for j, nj in enumerate(RSN_NETWORKS):
                n_cols_h.append(nec_hc[:, i, j])
                n_cols_m.append(nec_mdd[:, i, j])
                n_lbls.append(('网络有向EC', f'{ni}->{nj}'))
                n_cols_h.append(np.abs(nec_hc[:, i, j]))
                n_cols_m.append(np.abs(nec_mdd[:, i, j]))
                n_lbls.append(('网络EC绝对强度', f'{ni}->{nj}'))
                if i < j:
                    n_cols_h.append(np.abs(nec_hc[:, i, j]) - np.abs(nec_hc[:, j, i]))
                    n_cols_m.append(np.abs(nec_mdd[:, i, j]) - np.abs(nec_mdd[:, j, i]))
                    n_lbls.append(('网络净流不对称(绝对)', f'{ni}->{nj}_minus_{nj}->{ni}'))
                    n_cols_h.append(nec_hc[:, i, j] - nec_hc[:, j, i])
                    n_cols_m.append(nec_mdd[:, i, j] - nec_mdd[:, j, i])
                    n_lbls.append(('网络净流不对称(有符号)', f'{ni}->{nj}_minus_{nj}->{ni}'))

        y_net_ec = np.r_[np.column_stack(n_cols_h), np.column_stack(n_cols_m)]
        net_res = fd_controlled_group_inference(
            x_grp, y_net_ec, valid_all, sites_all, age_all, sex_all, fd_all,
            n_lbls, np.ones(len(n_lbls), dtype=bool), f'阶段3_NPI网络有向流_{source}权重',
            permutations=permutations, seed=seed,
        )
        for r in net_res:
            r['来源权重'] = source
        net_rows.extend(net_res)

        # 3. 预登记临床核心环路有向流 + 全脑半衰期检验
        def _submatrix_mean(ec_mat: np.ndarray, src_i: Sequence[int], tgt_i: Sequence[int], *, use_abs: bool = False) -> np.ndarray:
            sub = ec_mat[:, src_i][:, :, tgt_i]
            if use_abs:
                sub = np.abs(sub)
            return sub.mean(axis=(1, 2))

        circuit_specs = (
            ('DLPFC->Limbic_有符号', dlpfc_idx, limbic_idx, False),
            ('DLPFC->Limbic_绝对', dlpfc_idx, limbic_idx, True),
            ('Limbic->DLPFC_有符号', limbic_idx, dlpfc_idx, False),
            ('DLPFC->sgACC代理_有符号', dlpfc_idx, sgacc_proxy_idx, False),
            ('Limbic->DMN_有符号', limbic_idx, dmn_idx, False),
            ('Limbic->DMN_绝对', limbic_idx, dmn_idx, True),
            ('DMN->SN_有符号', dmn_idx, sn_idx, False),
            ('SN->DMN_有符号', sn_idx, dmn_idx, False),
            ('FN->Limbic_有符号', fn_idx, limbic_idx, False),
        )
        c_h, c_m, c_lbl = [], [], []
        for cname, si, ti, is_abs in circuit_specs:
            vh = _submatrix_mean(hc['ec_mean'], si, ti, use_abs=is_abs)
            vm = _submatrix_mean(mdd['ec_mean'], si, ti, use_abs=is_abs)
            c_h.append(vh)
            c_m.append(vm)
            c_lbl.append(('临床环路有向EC', cname))
        # 全脑边不对称度均值与级联半衰期均值
        asym_hc = np.abs(hc['ec_mean'] - hc['ec_mean'].swapaxes(1, 2)).mean(axis=(1, 2))
        asym_mdd = np.abs(mdd['ec_mean'] - mdd['ec_mean'].swapaxes(1, 2)).mean(axis=(1, 2))
        c_h.extend([asym_hc, np.nanmean(hc['half_life_mean'], axis=1), np.nanmean(hc['residual16_mean'], axis=1)])
        c_m.extend([asym_mdd, np.nanmean(mdd['half_life_mean'], axis=1), np.nanmean(mdd['residual16_mean'], axis=1)])
        c_lbl.extend([
            ('全脑指标', '全局EC不对称度均值'),
            ('全脑指标', '全脑级联衰减半衰期_TR'),
            ('全脑指标', '全脑H16残余能量比'),
        ])
        y_cir = np.r_[np.column_stack(c_h), np.column_stack(c_m)]
        cir_res = fd_controlled_group_inference(
            x_grp, y_cir, valid_all, sites_all, age_all, sex_all, fd_all,
            c_lbl, np.ones(len(c_lbl), dtype=bool), f'阶段3_临床环路与半衰期_{source}权重',
            permutations=permutations, seed=seed,
        )
        for r in cir_res:
            r['来源权重'] = source
        circuit_rows.extend(cir_res)

        # 4. 自然瞬时相位门控（组内相位象限检验 + 组间门控幅度对比）
        for tgt_name, obj in (('HC', hc), ('MDD', mdd)):
            np_m = obj['nat_phase_mean']  # [N, 4]
            ok_np = np.isfinite(np_m).all(axis=1)
            f_stat, p_fr = stats.friedmanchisquare(*[np_m[ok_np, q] for q in range(4)]) if ok_np.sum() >= 10 else (np.nan, np.nan)
            for qi, qname in enumerate(PHASE_NAMES):
                vals = np_m[:, qi]
                obs = vals[np.isfinite(vals)]
                nat_phase_rows.append({
                    '来源权重': source, '目标队列': tgt_name, '相位象限': qname,
                    'n': int(len(obs)), '响应均值': float(np.mean(obs)) if len(obs) else float('nan'),
                    '响应中位数': float(np.median(obs)) if len(obs) else float('nan'),
                    '响应标准差': float(np.std(obs, ddof=1)) if len(obs) > 1 else float('nan'),
                    '队列内Friedman_chi2': float(f_stat), '队列内Friedman_p': float(p_fr),
                })

        # 自然相位 PMI 组间差
        nat_pmi_hc = (np.nanmax(hc['nat_phase_mean'], axis=1) - np.nanmin(hc['nat_phase_mean'], axis=1)) / np.maximum(np.nanmean(hc['nat_phase_mean'], axis=1), 1e-12)
        nat_pmi_mdd = (np.nanmax(mdd['nat_phase_mean'], axis=1) - np.nanmin(mdd['nat_phase_mean'], axis=1)) / np.maximum(np.nanmean(mdd['nat_phase_mean'], axis=1), 1e-12)
        y_np = np.r_[np.column_stack([hc['nat_phase_mean'], nat_pmi_hc]), np.column_stack([mdd['nat_phase_mean'], nat_pmi_mdd])]
        np_lbls = [('自然相位响应', q) for q in PHASE_NAMES] + [('自然相位门控指数', '全脑自然PMI')]
        np_res = fd_controlled_group_inference(
            x_grp, y_np, valid_all, sites_all, age_all, sex_all, fd_all,
            np_lbls, np.ones(len(np_lbls), dtype=bool), f'阶段3_自然相位门控组差_{source}权重',
            permutations=permutations, seed=seed,
        )
        for r in np_res:
            nat_phase_rows.append({
                '来源权重': source, '目标队列': 'MDDvsHC控FD组差', '相位象限': r['脑区或网络'],
                'n': r['n'], '响应均值': r['MDD均值'] - r['HC均值'],
                '响应中位数': r['偏相关r'], '响应标准差': r['Cohens_d'],
                '队列内Friedman_chi2': r['p'], '队列内Friedman_p': r['q'],
            })

        # 5. 受控等功率 12 ROI 四相位门控检验
        c_cols_h, c_cols_m, c_lbls, c_gates, c_icch, c_iccm = [], [], [], [], [], []
        fr_map = {}
        for r_i, r_name in enumerate(CONTROLLED_PHASE_ROIS):
            # 队列内 Friedman 检定四相位差异是否显著
            for qtag, obj in (('HC', hc), ('MDD', mdd)):
                mat_q = obj['ctrl_resp_mean'][:, r_i, :]
                ok_q = np.isfinite(mat_q).all(axis=1)
                fs, pf = stats.friedmanchisquare(*[mat_q[ok_q, qi] for qi in range(4)]) if ok_q.sum() >= 10 else (np.nan, np.nan)
                fr_map[(qtag, r_name)] = (float(fs), float(pf))
            for qi, qname in enumerate(PHASE_NAMES):
                c_cols_h.append(hc['ctrl_resp_mean'][:, r_i, qi])
                c_cols_m.append(mdd['ctrl_resp_mean'][:, r_i, qi])
                c_lbls.append((f'受控相位_{qname}', r_name))
                ih = float(hc['ctrl_resp_icc'][r_i, qi])
                im = float(mdd['ctrl_resp_icc'][r_i, qi])
                c_icch.append(ih)
                c_iccm.append(im)
                c_gates.append(ih >= 0.5 and im >= 0.5)
            # 波峰 - 波谷差、下降 - 上升差、PMI
            c_cols_h.append(hc['ctrl_resp_mean'][:, r_i, 0] - hc['ctrl_resp_mean'][:, r_i, 2])
            c_cols_m.append(mdd['ctrl_resp_mean'][:, r_i, 0] - mdd['ctrl_resp_mean'][:, r_i, 2])
            c_lbls.append(('波峰减波谷', r_name))
            c_icch.append(float('nan')); c_iccm.append(float('nan')); c_gates.append(True)

            c_cols_h.append(hc['ctrl_resp_mean'][:, r_i, 1] - hc['ctrl_resp_mean'][:, r_i, 3])
            c_cols_m.append(mdd['ctrl_resp_mean'][:, r_i, 1] - mdd['ctrl_resp_mean'][:, r_i, 3])
            c_lbls.append(('下降沿减上升沿', r_name))
            c_icch.append(float('nan')); c_iccm.append(float('nan')); c_gates.append(True)

            c_cols_h.append(hc['ctrl_pmi'][:, r_i])
            c_cols_m.append(mdd['ctrl_pmi'][:, r_i])
            c_lbls.append(('相位调制指数PMI', r_name))
            ih_p = float(hc['ctrl_pmi_icc'][r_i])
            im_p = float(mdd['ctrl_pmi_icc'][r_i])
            c_icch.append(ih_p); c_iccm.append(im_p); c_gates.append(ih_p >= 0.5 and im_p >= 0.5)

        y_ctrl = np.r_[np.column_stack(c_cols_h), np.column_stack(c_cols_m)]
        ctrl_res = fd_controlled_group_inference(
            x_grp, y_ctrl, valid_all, sites_all, age_all, sex_all, fd_all,
            c_lbls, np.asarray(c_gates, dtype=bool), f'阶段3_受控12ROI相位门控_{source}权重',
            permutations=permutations, seed=seed,
        )
        for j, r in enumerate(ctrl_res):
            rname = r['脑区或网络']
            r.update({
                '来源权重': source,
                'HC_ICC': c_icch[j], 'MDD_ICC': c_iccm[j],
                'HC四相位Friedman_p': fr_map[('HC', rname)][1],
                'MDD四相位Friedman_p': fr_map[('MDD', rname)][1],
            })
        ctrl_phase_rows.extend(ctrl_res)

    (out_dir / '表格').mkdir(parents=True, exist_ok=True)
    (out_dir / '说明').mkdir(parents=True, exist_ok=True)
    df_node = pd.DataFrame(node_rows)
    df_node.to_csv(out_dir / '表格/阶段3_NPI有效连接_节点拓扑与组间检验.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(net_rows).to_csv(out_dir / '表格/阶段3_NPI有效连接_网络间有向流与不对称性.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(circuit_rows).to_csv(out_dir / '表格/阶段3_NPI有效连接_临床环路与半衰期检验.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(nat_phase_rows).to_csv(out_dir / '表格/阶段3_NPI有效连接_自然相位门控汇总.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(ctrl_phase_rows).to_csv(out_dir / '表格/阶段3_NPI有效连接_受控12ROI相位门控检验.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(sens_rows).to_csv(out_dir / '表格/阶段3_NPI有效连接_敏感性复核.csv', index=False, encoding='utf-8-sig')

    # 6. Moran 空间先验收敛检验（基于 SPM12 AAL 坐标倒距离谱随机化）
    from analysis.perturbation_report import aal_coordinates, moran_surrogates
    coordinates, _ = aal_coordinates(atlas)
    anat_masks = atlas_anatomical_masks(atlas)
    prior_masks = {
        'DMN': nets == 'DMN',
        '前扣带_sgACC代理': np.char.startswith(rois, 'Cingulum_Ant'),
        '边缘系统_LN': nets == 'LN',
    }
    spatial_rows: list[dict] = []
    for source in ROLES:
        for tname in ('Sender_绝对输出', 'Receiver_绝对接收', '节点Net_Asymmetry', '级联半衰期_TR'):
            sub_df = df_node[(df_node['来源权重'] == source) & (df_node['标记'] == tname)].set_index('脑区或网络')
            # 按 ROIs 顺序取 116 个微区偏相关（主口径使用完整有限值，同时单独标记验证性子集数）
            r_vec = np.asarray([float(sub_df.loc[r, '偏相关r']) if r in sub_df.index else np.nan for r in rois], dtype=np.float64)
            is_conf = np.asarray([sub_df.loc[r, '状态'] == '验证性' if r in sub_df.index else False for r in rois], dtype=bool)
            for scope_name, base_mask in (('AAL116全脑', np.ones(116, bool)), ('AAL78皮层', anat_masks['AAL78_cortical'])):
                valid = base_mask & np.isfinite(r_vec)
                if valid.sum() < 20:
                    continue
                vals = np.abs(r_vec[valid])
                if vals.std() <= 1e-12:
                    continue
                null, _ = moran_surrogates(vals, coordinates[valid], repeats=10000, seed=seed)
                null_c = null - null.mean(1, keepdims=True)
                null_norm = np.linalg.norm(null_c, axis=1)
                for p_name, p_mask in prior_masks.items():
                    tgt = p_mask[valid].astype(np.float64)
                    if tgt.std() <= 1e-12:
                        continue
                    center = tgt - tgt.mean()
                    obs = float(np.corrcoef(vals, tgt)[0, 1])
                    corrs = (null_c @ center) / np.maximum(null_norm * np.linalg.norm(center), 1e-12)
                    p_val = float((1 + np.sum(corrs >= obs - 1e-12)) / (len(corrs) + 1))
                    spatial_rows.append({
                        '来源权重': source, '节点指标': tname, '空间范围': scope_name, '先验环路': p_name,
                        '有效ROI数': int(valid.sum()), '通过ICC门槛ROI数': int((valid & is_conf).sum()),
                        '绝对偏r与先验相关r': obs, '空间置换p': p_val,
                        '零分布2.5%': float(np.percentile(corrs, 2.5)),
                        '零分布97.5%': float(np.percentile(corrs, 97.5)),
                    })
    df_sp = pd.DataFrame(spatial_rows)
    if not df_sp.empty:
        df_sp['空间BH_q'] = bh_fdr(df_sp['空间置换p'].to_numpy(np.float64))
    df_sp.to_csv(out_dir / '表格/阶段3_NPI有效连接_空间先验收敛.csv', index=False, encoding='utf-8-sig')
    dump(out_dir / '说明/阶段3_NPI有效连接协议.json', NPI_PROTOCOL)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=['compute', 'summarize', 'all'], default='all')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--source_cohorts', nargs='+', choices=list(ROLES), default=list(ROLES))
    ap.add_argument('--target_cohorts', nargs='+', choices=list(ROLES), default=list(ROLES))
    ap.add_argument('--data_root', type=Path, default=default_data_root())
    ap.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--limit_batches', type=int, default=None)
    ns = ap.parse_args(argv)

    if ns.batch_size < 8 or ns.batch_size % 8 != 0:
        raise ValueError('batch_size 必须是 8 的正整数倍')
    out_dir = ns.out_dir.resolve()
    for d in ('中间产物', '说明', '图片', '表格'):
        (out_dir / d).mkdir(parents=True, exist_ok=True)

    if ns.stage in ('compute', 'all'):
        run_npi_compute(
            out_dir, ns.data_root, ns.device, ns.batch_size,
            source_cohorts=ns.source_cohorts, target_cohorts=ns.target_cohorts,
            limit_batches=ns.limit_batches,
        )
    if ns.stage in ('summarize', 'all'):
        run_npi_summarize(out_dir, ns.data_root)


if __name__ == '__main__':
    main()
