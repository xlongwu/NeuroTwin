# coding=utf-8
import math

import numpy as np
import torch

from analysis.interpretability import fixed_revin
from analysis.normative_markers import fit_gaussian_reference, normative_z
from analysis.npi_perturbation import (
    IMPULSE_DELTA,
    PHASE_TARGETS,
    _norm_x_grid,
    _revin_channel_scale_np,
    apply_impulse_at_last_frame,
    compute_half_life_steps,
    compute_node_topology,
    estimate_natural_phase_quadrants,
    forward_impulse_ec_pair,
    rotate_roi_four_phases,
    rotate_roi_to_target_phase,
)
from analysis.official_downstream import point
from analysis.normative_subtyping import (
    FDNormativeReference,
    _bootstrap_cluster_ari,
    _canonical_subtype_order,
    cohens_d_and_cliffs_delta,
    fd_controlled_group_inference,
)
from analysis.virtual_perturbation import DELTAS, batched_kind_forward, perturb_history
from models.tfm import NeuroTwinTFM


def _tiny_model():
    torch.manual_seed(2024)
    return NeuroTwinTFM(
        features=6,
        context_max=64,
        patch_len=8,
        dim=16,
        num_layers=1,
        num_heads=2,
        ff_ratio=2,
        cpm_horizon=32,
        cpm_layers=1,
        cpm_loop_steps=2,
        cpm_loop_ff_ratio=2,
        dropout=0.0,
        multiscale_channels=8,
        phase_modes=4,
        cov_rank=2,
        condition_arm='none',
    ).eval()


def test_fd_normative_reference_and_group_inference():
    rng = np.random.default_rng(2024)
    n_tr, n_te = 60, 40
    age_tr = rng.uniform(20, 50, n_tr)
    sex_tr = rng.choice([1.0, 2.0], n_tr)
    fd_tr = rng.uniform(0.03, 0.15, n_tr)
    sites_tr = np.asarray([f'S{(i % 3) + 1}' for i in range(n_tr)])
    valid_tr = np.ones(n_tr, dtype=bool)

    y_tr = 0.05 * age_tr[:, None] + 0.4 * fd_tr[:, None] + rng.normal(0, 0.2, size=(n_tr, 2))
    ref = FDNormativeReference.fit(age_tr, sex_tr, fd_tr, sites_tr, valid_tr, use_fd=True)
    des_tr, ok_tr = ref.transform(age_tr, sex_tr, fd_tr, sites_tr, valid_tr)
    assert ok_tr.all()
    coef, scale, _ = fit_gaussian_reference(des_tr, y_tr)

    # 未知站点 S99 必须标记为缺失而不是外推
    age_te = rng.uniform(20, 50, n_te)
    sex_te = rng.choice([1.0, 2.0], n_te)
    fd_te = rng.uniform(0.03, 0.15, n_te)
    sites_te = np.asarray(['S99' if i == 0 else f'S{(i % 3) + 1}' for i in range(n_te)])
    des_te, ok_te = ref.transform(age_te, sex_te, fd_te, sites_te)
    assert not ok_te[0]
    assert ok_te[1:].all()

    x_grp = np.r_[np.zeros(20), np.ones(20)]
    y_te = 0.05 * age_te[:, None] + 0.4 * fd_te[:, None] + rng.normal(0, 0.2, size=(n_te, 2))
    y_te[20:, 0] += 0.8  # 第 0 列有真实病生差
    z_te = normative_z(y_te, des_te, coef, scale)
    d0, cliff0 = cohens_d_and_cliffs_delta(z_te[1:20, 0], z_te[20:, 0])
    assert d0 > 1.5 and cliff0 > 0.6

    rows = fd_controlled_group_inference(
        x_grp, z_te, ok_te, sites_te, age_te, sex_te, fd_te,
        [('m0', 'ROI0'), ('m1', 'ROI1')], np.array([True, True]), 'test_fd',
        permutations=200, seed=2024,
    )
    assert rows[0]['偏相关r'] > 0.5
    assert rows[0]['p'] < 0.05


def test_cluster_bootstrap_stability():
    rng = np.random.default_rng(7)
    x0 = rng.normal(-2.0, 0.4, size=(25, 4))
    x1 = rng.normal(+2.0, 0.4, size=(25, 4))
    x = np.vstack([x0, x1])
    lbl = _canonical_subtype_order(np.r_[np.zeros(25, int), np.ones(25, int)], x)
    ari_m, _ = _bootstrap_cluster_ari(x, lbl, 'KMeans', 2, repeats=20, seed=7)
    assert ari_m > 0.9


def test_npi_batched_equivalence_topology_and_phase_rotation():
    model = _tiny_model()
    torch.manual_seed(11)
    bsz, n_roi = 4, 6
    tr = 2.0
    t_sec = torch.arange(64, dtype=torch.float32) * tr
    # 构造 0.04 Hz 清晰正弦信号 + 微噪，验证相位对齐精度
    x = torch.zeros(bsz, n_roi, 1, 64, dtype=torch.float32)
    for b in range(bsz):
        for r in range(n_roi):
            ph = float((b * n_roi + r) * 0.7)
            x[b, r, 0] = torch.sin(2 * math.pi * 0.04 * t_sec + ph) + 0.02 * torch.randn(64)

    revin_stats = tuple(v.detach() for v in model.rev_norm._get_statistics(x))
    base_scale = _revin_channel_scale_np(model, revin_stats)
    with torch.no_grad(), fixed_revin(model, revin_stats):
        base_pred, _ = model(x, condition=None)

    # 1. 验证 (+δ, -δ) 在默认小幅 IMPULSE_DELTA=0.02 下合并前向与分别前向严格等价 (atol=1e-5)
    assert IMPULSE_DELTA == 0.02
    r_batched, corr_b = forward_impulse_ec_pair(model, x, revin_stats, None, base_pred, base_scale, roi_idx=2, delta=IMPULSE_DELTA)
    r_nobase, corr_none = forward_impulse_ec_pair(model, x, revin_stats, None, None, base_scale, roi_idx=2, delta=IMPULSE_DELTA)
    np.testing.assert_allclose(r_batched, r_nobase, atol=1e-6)
    assert corr_none is None
    x_p = apply_impulse_at_last_frame(x, revin_stats, 2, +IMPULSE_DELTA)
    x_n = apply_impulse_at_last_frame(x, revin_stats, 2, -IMPULSE_DELTA)
    with torch.no_grad(), fixed_revin(model, revin_stats):
        pp, _ = model(x_p, condition=None)
        pn, _ = model(x_n, condition=None)
    scale_f = base_scale[:, :, None].clamp_min(1e-6)
    r_sep = ((point(pp).float() - point(pn).float()) / (2.0 * IMPULSE_DELTA * scale_f)).cpu().numpy()
    np.testing.assert_allclose(r_batched, r_sep, atol=1e-4, rtol=1e-4)
    assert np.isfinite(corr_b).all()

    # 2. 验证半衰期精确性：指数衰减 2^(-t / 4) -> half_life == 4.0 TR
    taus = np.arange(32, dtype=np.float64)
    curve = 2.0 ** (-taus / 4.0)
    hl, res16 = compute_half_life_steps(curve[None, :])
    assert abs(float(hl[0]) - 4.0) < 1e-4
    assert abs(float(res16[0]) - (2.0 ** (-15.0 / 4.0))) < 1e-4

    # 3. 验证节点拓扑形状及非对角掩膜
    fake_rtau = np.zeros((2, 6, 6, 32), dtype=np.float32)
    fake_rtau[:, 0, 1, :8] = 2.0
    fake_rtau[:, 0, 2, :8] = -1.0
    topo = compute_node_topology(fake_rtau)
    assert np.isclose(topo['out_abs'][0, 0], (2.0 + 1.0) / 5.0)
    assert np.isclose(topo['out_signed'][0, 0], (2.0 - 1.0) / 5.0)
    assert np.isclose(topo['in_abs'][0, 1], 2.0 / 5.0)

    # 4. 验证等功率四相位一次性搜索 rotate_roi_four_phases 保持功率谱并对齐全部 4 象限
    x_grid_orig = _norm_x_grid(model, x, revin_stats)
    psd_orig = torch.abs(torch.fft.rfft(x_grid_orig[:, 1], dim=-1)) ** 2
    x_rots = rotate_roi_four_phases(x, revin_stats, model, roi_idx=1, target_phases=PHASE_TARGETS)
    for q_idx, (t_phi, x_rot) in enumerate(zip(PHASE_TARGETS, x_rots)):
        x_rot_single = rotate_roi_to_target_phase(x, revin_stats, model, roi_idx=1, target_phase=t_phi, tr_seconds=tr)
        torch.testing.assert_close(x_rot, x_rot_single)
        torch.testing.assert_close(x_rot[:, 0], x[:, 0])
        x_grid_rot = _norm_x_grid(model, x_rot, revin_stats)
        psd_rot = torch.abs(torch.fft.rfft(x_grid_rot[:, 1], dim=-1)) ** 2
        torch.testing.assert_close(psd_rot, psd_orig, atol=1e-4, rtol=1e-4)
        phi_after, quad_after, _ = estimate_natural_phase_quadrants(model, x_grid_rot)
        assert np.all(quad_after[:, 1] == q_idx)
        # 检查圆周相位差严格落在目标象限内 (< π/4 ≈ 0.785 rad)
        diff = np.angle(np.exp(1j * (phi_after[:, 1] - t_phi)))
        assert np.max(np.abs(diff)) < 0.65


def test_virtual_perturbation_batched_kind_equivalence():
    model = _tiny_model()
    torch.manual_seed(9)
    x = torch.randn(4, 6, 1, 64, dtype=torch.float32)
    stats_fixed = tuple(v.detach() for v in model.rev_norm._get_statistics(x))
    select = np.array([True, False, False, False, False, False])
    phase = torch.zeros(4, 1, 1, 33, dtype=torch.float32)

    batched_out = batched_kind_forward(model, x, stats_fixed, None, select, '平移', DELTAS, phase)
    with torch.no_grad(), fixed_revin(model, stats_fixed):
        for delta, (pred_b, aux_b) in zip(DELTAS, batched_out):
            changed = perturb_history(x, stats_fixed, select, '平移', delta, None)
            pred_s, aux_s = model(changed, condition=None)
            torch.testing.assert_close(pred_b, pred_s, atol=1e-5, rtol=1e-5)
            l_f = aux_s['L'].float()
            sig_f = aux_s['sigma'].float().clamp_min(1e-6)
            lr_v = l_f.square().sum(-1)
            marg_s = (lr_v + sig_f.square()).cpu().numpy()
            np.testing.assert_allclose(aux_b['marg_var'], marg_s, atol=1e-5, rtol=1e-5)
