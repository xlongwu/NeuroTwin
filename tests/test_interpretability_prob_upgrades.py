import json

import numpy as np
import pandas as pd
import pytest
import torch

from analysis.aal_atlas import atlas_anatomical_masks, rtms_proxy_indices
from analysis.mechanistic_features import woodbury_decomposition
from analysis.pathology_dynamics import fingerprint
from analysis.uncertainty_normative import _extreme_deviation_convergence
from train.prob_losses import low_rank_gaussian_nll_per_horizon


def _dummy_atlas():
    names = [f'ROI_{i}' for i in range(1, 117)]
    names[6] = 'Frontal_Mid_L'
    names[24] = 'Frontal_Med_Orb_L'
    names[25] = 'Frontal_Med_Orb_R'
    names[26] = 'Rectus_L'
    names[27] = 'Rectus_R'
    names[30] = 'Cingulum_Ant_L'
    names[31] = 'Cingulum_Ant_R'
    nets = np.array(['DMN', 'SMN', 'DAN', 'VN', 'LN', 'SN', 'FN'])
    return pd.DataFrame({
        'micro编号': np.arange(1, 117),
        'micro命名': names,
        '对应网络': [nets[i % 7] for i in range(116)],
    })


def test_atlas_anatomical_masks_and_rtms_indices():
    atlas = _dummy_atlas()
    masks = atlas_anatomical_masks(atlas)
    assert masks['AAL78_cortical'].sum() == 78
    assert masks['AAL12_subcortical'].sum() == 12
    assert masks['AAL26_cerebellar'].sum() == 26
    assert masks['AAL90_cerebrum'].sum() == 90
    assert not (masks['AAL78_cortical'] & masks['AAL12_subcortical']).any()
    assert not (masks['AAL90_cerebrum'] & masks['AAL26_cerebellar']).any()
    assert (masks['AAL78_cortical'] | masks['AAL12_subcortical'] | masks['AAL26_cerebellar']).all()

    idx = rtms_proxy_indices(atlas)
    assert idx['Frontal_Mid_L'] == [6]
    assert idx['vmPFC_vACC'] == [24, 25, 26, 27, 30, 31]


def test_woodbury_decomposition_matches_exact_mahalanobis_and_nll():
    torch.manual_seed(2024)
    b, f, h, r = 4, 20, 8, 5
    mu = torch.randn(b, f, h)
    target = torch.randn(b, f, h)
    L = torch.randn(b, h, f, r) * 0.3
    sigma = torch.rand(b, h, f) * 0.5 + 0.2

    wb = woodbury_decomposition(mu, target, L, sigma)
    nll_ref, mahal_ref = low_rank_gaussian_nll_per_horizon(mu, target, L, sigma, per_dim=True)
    torch.testing.assert_close(wb['nll_per_dim'], nll_ref, atol=1e-5, rtol=1e-5)
    assert (wb['dm2_net'] >= 0).all()
    assert (wb['dm2_orth'] >= 0).all()
    torch.testing.assert_close(wb['dm2_total'], wb['dm2_net'] + wb['dm2_orth'], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wb['dm2_total'], mahal_ref * f, atol=1e-4, rtol=1e-4)

    lr_var = L.square().sum(-1)
    diag_var = sigma.square()
    svr = lr_var / (lr_var + diag_var)
    assert (svr > 0).all() and (svr < 1).all()


def test_fingerprint_reports_idiff():
    rng = np.random.default_rng(2024)
    vec = rng.normal(size=(10, 1, 24))
    res = fingerprint(np.repeat(vec, 8, axis=1))
    assert np.isclose(res['I_diff'], res['自相似度'] - res['他人相似度'])
    assert res['I_diff'] > 0.5


def test_extreme_deviation_direction_separation_and_circuit_convergence():
    atlas = _dummy_atlas()
    rng = np.random.default_rng(2024)
    z_hc = rng.normal(0, 1, size=(40, 116))
    z_mdd = rng.normal(0, 1, size=(40, 116))
    dmn_idx = np.flatnonzero(atlas['对应网络'].to_numpy() == 'DMN')
    for i in range(40):
        z_mdd[i, dmn_idx[i % len(dmn_idx)]] = 3.2
    sites_hc = np.repeat(['S1', 'S2'], 20)
    sites_mdd = np.repeat(['S1', 'S2'], 20)
    rows = _extreme_deviation_convergence(
        z_hc, z_mdd, sites_hc, sites_mdd, atlas, 'test', repeats=200, seed=2024
    )
    dmn_pos = [r for r in rows if r['阈值'] == 2.6 and r['方向'] == '正偏离' and r['脑区或回路'] == 'DMN'][0]
    roi_max = [r for r in rows if r['阈值'] == 2.6 and r['方向'] == '正偏离' and r['脑区或回路'].startswith('最大ROI')][0]
    assert dmn_pos['MDD重合率或均值'] >= roi_max['MDD重合率或均值']
    assert dmn_pos['p'] < 0.05


def test_signed_attention_probabilities_and_permuted_attention_match_forward():
    from analysis.interpretability import attention_probabilities, permuted_attention
    from models.tfm_backbone import SCGuidedROIAttention

    torch.manual_seed(2024)
    module = SCGuidedROIAttention(8, 2, dropout=0).eval()
    with torch.no_grad():
        module.beta_sign.copy_(torch.tensor([0.35, -0.45]))
    x = torch.randn(2, 5, 3, 8)
    adj = torch.rand(2, 5, 5)
    log_adj = torch.log((adj + module.LOG_EPS).clamp_min(0.0))
    signed_adj = torch.randn(2, 5, 5).clamp(-1.0, 1.0)

    captured = []

    def capture(mod, args, kwargs, output):
        probs, _ = attention_probabilities(mod, *args, **kwargs)
        captured.append(probs)

    handle = module.register_forward_hook(capture, with_kwargs=True)
    try:
        native = module(x, adj, log_adj=log_adj, signed_adj=signed_adj)
    finally:
        handle.remove()

    assert len(captured) == 1
    attention, value = attention_probabilities(
        module, x, adj, log_adj=log_adj, signed_adj=signed_adj)
    torch.testing.assert_close(captured[0], attention)
    out = attention.flatten(0, 1) @ value
    out = module.out_proj(out.transpose(1, 2).reshape(6, 5, 8))
    out = out.reshape(2, 3, 5, 8).permute(0, 2, 1, 3)
    torch.testing.assert_close(out, native)

    gen = torch.Generator().manual_seed(2024)
    with permuted_attention(module, gen):
        perm_out = module(x, adj, log_adj=log_adj, signed_adj=signed_adj)
    assert not torch.allclose(perm_out, native)


def test_path_decomposition_metric_vector_six_conditions_and_ten_metrics():
    from analysis.path_decomposition import CONDITIONS, METRICS, metric_vector

    torch.manual_seed(2024)
    b, f, h, r = 2, 12, 32, 3
    pred = torch.randn(b, f, h)
    cpm_only = pred * 0.9
    osc_only = pred * 0.1
    L = torch.randn(b, h, f, r) * 0.3
    sigma = torch.rand(b, h, f) * 0.4 + 0.1
    rho_z = torch.full((b, r), 0.85)
    rho_u = torch.full((f,), 0.7)
    omega_z = torch.tensor([[0.12, 0.25, 0.40], [0.15, 0.30, 0.45]])
    history_tail = torch.randn(b, f, 32)
    target = torch.randn(b, f, 32)
    mask = torch.ones(b, 32)
    anchor = torch.randn(b, f)

    mv = metric_vector(
        pred, cpm_only, osc_only, L, sigma, rho_z, rho_u,
        history_tail, target, mask, anchor, omega_z=omega_z,
    )
    assert len(CONDITIONS) == 6
    assert len(METRICS) == 10
    assert mv.shape == (b, 6, 10)
    assert torch.isfinite(mv).all()
    idx_no_omega = CONDITIONS.index('关闭复振子_omega置零')
    idx_no_ar1 = CONDITIONS.index('关闭AR1_rho置零')
    assert not torch.allclose(mv[:, 0, 4:], mv[:, idx_no_omega, 4:])
    assert not torch.allclose(mv[:, 0, 4:], mv[:, idx_no_ar1, 4:])


def test_virtual_perturbation_band_scaling_and_prob_response():
    from analysis.virtual_perturbation import TYPES, perturb_history, response_markers

    assert 'Slow5缩放' in TYPES and 'Slow4缩放' in TYPES
    gen = torch.Generator().manual_seed(2024)
    x = torch.randn((2, 6, 1, 64), generator=gen)
    mean = x.mean((2, 3), keepdim=True)
    scale = x.std((2, 3), keepdim=True, unbiased=False).clamp_min(0.01)
    select = np.array([False, True, False, True, False, False])

    freqs = torch.fft.rfftfreq(64, d=2.0)
    s4_mask = (freqs >= 0.027) & (freqs <= 0.073)
    changed = perturb_history(x, (mean, scale), select, 'Slow4缩放', 0.5)
    assert torch.equal(changed[:, ~select], x[:, ~select])

    spec_before = torch.fft.rfft((x - mean) / scale, dim=-1).abs()
    spec_after = torch.fft.rfft((changed - mean) / scale, dim=-1).abs()
    torch.testing.assert_close(spec_after[:, select][..., ~s4_mask], spec_before[:, select][..., ~s4_mask], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(spec_after[:, select][..., s4_mask], spec_before[:, select][..., s4_mask] * 1.5, atol=1e-5, rtol=1e-5)

    base = torch.randn(2, 6, 32)
    pert = base + torch.randn(2, 6, 32) * 0.2
    regions = [('全脑', np.ones(6, dtype=bool))]
    base_aux = {'L': torch.randn(2, 32, 6, 3) * 0.3, 'sigma': torch.rand(2, 32, 6) * 0.3 + 0.1}
    pert_aux = {'L': base_aux['L'] * 1.2, 'sigma': base_aux['sigma'] * 0.9}
    _, marker, labels = response_markers(base, pert, regions, base_aux=base_aux, changed_aux=pert_aux)
    label_names = [m for m, _ in labels]
    assert '长程区间宽度变化' in label_names
    assert '长程总方差变化' in label_names
    assert '长程SVR变化' in label_names
    assert np.isfinite(marker).all()


def test_graph_mechanism_parser_and_site_matched_fallback():
    from analysis.pathology_dynamics import resolve_site_matched_membership
    from analysis.uncertainty_normative import parse_graph_mechanism_state_dict

    sd = {
        'blocks.0.attn_roi.beta': torch.ones(4),
        'blocks.0.attn_roi.beta_sign': torch.tensor([0.1, -0.2, 0.0, 0.3]),
        'cpm_head.loop_core.beta_steps': torch.ones(3, 4),
        'cpm_head.loop_core.beta_sign_steps': torch.zeros(3, 4),
        'cpm_head.loop_core.graph_horizon_logits': torch.zeros(3, 32),
    }
    rows = parse_graph_mechanism_state_dict(sd, 'HC')
    gates = [r['数值'] for r in rows if r['参数类型'] == 'graph_horizon_gate']
    assert len(gates) == 96
    np.testing.assert_allclose(gates, 1.0)
    assert len([r for r in rows if r['参数类型'] == 'beta_sign_steps_有符号图']) == 12

    subjects = np.array([f'S1-1-HC{i:02d}' for i in range(6)] + [f'S1-2-MDD{i:02d}' for i in range(6)])
    is_mdd = np.array([0] * 6 + [1] * 6)
    demo = np.column_stack([np.tile([25.0, 26.0, 27.0, 28.0, 29.0, 30.0], 2), np.tile([1.0, 2.0], 6)])
    valid = np.ones(12, dtype=bool)
    sites = np.array(['S1'] * 12)
    m_a = resolve_site_matched_membership(subjects, is_mdd, demo, valid, sites, split_file=None, min_per_group=4)
    m_b = resolve_site_matched_membership(subjects, is_mdd, demo, valid, sites, split_file=None, min_per_group=4)
    assert m_a == m_b
    assert len(m_a) == 12


def test_unified_analysis_default_out_and_clinical_features():
    from analysis import (
        brain_states, clinical_probes, ensemble_dynamics, interpretability,
        interpretability_report, mechanistic_features, normative_markers,
        path_decomposition, perturbation_report, uncertainty_normative,
        virtual_perturbation,
    )
    from model import ROOT

    expected = ROOT / 'results/正式可解释与病理分析'
    for mod in (
        brain_states, clinical_probes, ensemble_dynamics, interpretability,
        interpretability_report, mechanistic_features, normative_markers,
        path_decomposition, perturbation_report, uncertainty_normative,
        virtual_perturbation,
    ):
        assert mod.DEFAULT_OUT == expected
    assert '标记_长程区间宽度' not in clinical_probes.CLINICAL_FEATURES
    assert '标记_SVR' in clinical_probes.CLINICAL_FEATURES
    assert '标记_NLL' in clinical_probes.CLINICAL_FEATURES


def test_only_formal_probabilistic_scheme_is_registered():
    from analysis.official_inference import CONFIGS, OFFICIAL_NAME

    assert list(CONFIGS) == [OFFICIAL_NAME]
    assert OFFICIAL_NAME == '正式概率方案'


def test_cached_inference_rejects_identity_mismatch(tmp_path):
    from analysis.official_inference import OFFICIAL_NAME, cached_inference

    identity = {'模型': OFFICIAL_NAME, '队列': 'HC'}
    stem = f'{identity["模型"]}_{identity["队列"]}_test'
    np.savez(tmp_path / f'{stem}.npz', pred=np.zeros(1, dtype=np.float32))
    (tmp_path / f'{stem}.json').write_text(
        json.dumps({'缓存协议': 'retired'}, ensure_ascii=False), encoding='utf-8')
    with pytest.raises(ValueError, match='缓存身份不一致'):
        cached_inference(None, None, None, identity, 'test', 'cpu', tmp_path)
