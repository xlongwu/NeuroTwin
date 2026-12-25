"""Unit tests for fixed training-reference shared damping calibration and unbiased CRPS."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from models.temporal_calibration import (
    SharedDampingCalibrator,
    SharedDampingForecast,
    cross_lag_covariance,
    load_shared_damping_reference,
    validate_shared_damping_binding,
)
from models.tfm import NeuroTwinTFM
from train.paired_horizon import paired_horizon_log_scores
from train.prob_losses import crps_per_horizon, low_rank_gaussian_nll_per_horizon


def _tiny_local_osc_model(seed: int = 123) -> NeuroTwinTFM:
    torch.manual_seed(seed)
    return NeuroTwinTFM(
        features=6, context_max=64, patch_len=8, dim=8, num_layers=1,
        num_heads=2, cpm_horizon=32, cov_rank=3, multiscale_channels=8,
        dropout=0.0, use_lcr=False, use_local_osc=True, local_freq_init_hz=0.045,
    ).eval()


def _make_ref(model: NeuroTwinTFM, mu_neg: list[float], *, sha: str = 'abc123', split_hash: str = 'sp1') -> dict:
    return {
        '版本名': 'A-E3-Cal',
        '权重身份': {
            'HC': {'path': 'hc.pt', 'sha256': sha, 'split_hash': split_hash},
        },
        '参考向量': {
            'HC-train': {
                'label': 'HC-train',
                'max_rho': float(model.cov_head.max_rho),
                'base_rho_z_logits': [float(v) for v in model.cov_head.rho_z_logits.detach().cpu().tolist()],
                'mu_neg': mu_neg,
            }
        },
    }


def test_shared_damping_formula_invariance_and_disable():
    model = _tiny_local_osc_model(42)
    mu_neg = [-1.2, -0.5, 0.0]
    cal = SharedDampingCalibrator(
        mu_neg=torch.tensor(mu_neg),
        base_rho_z_logits=model.cov_head.rho_z_logits.detach(),
        max_rho=float(model.cov_head.max_rho),
        alpha=0.0,
        enabled=True,
    )
    wrapped = SharedDampingForecast(model, cal, verify_binding=True)

    torch.manual_seed(99)
    x = torch.randn(4, 6, 1, 64)
    target = torch.randn(4, 6, 32)
    mask = torch.ones(4, 32)

    with torch.no_grad():
        mu_raw, aux_raw = model(x, num_samples=8, sample_seed=20261010, return_temporal_logits=True)
        cal.enabled = False
        mu_off, aux_off = wrapped(x, num_samples=8, sample_seed=20261010, return_temporal_logits=True)
        cal.enabled = True
        mu_cal, aux_cal = wrapped(x, num_samples=8, sample_seed=20261010, return_temporal_logits=True)

    # Disabled wrapper matches uncalibrated model bit-for-bit.
    torch.testing.assert_close(mu_off, mu_raw, atol=0.0, rtol=0.0)
    for k in ('L', 'sigma', 'rho_z', 'rho_u', 'omega_z', 'omega_u', 'samples'):
        torch.testing.assert_close(aux_off[k], aux_raw[k], atol=0.0, rtol=0.0)

    # Enabled calibration preserves single-frame mean, L, sigma, covariance, NLL, omega_z, rho_u, omega_u.
    torch.testing.assert_close(mu_cal, mu_raw, atol=0.0, rtol=0.0)
    for k in ('L', 'sigma', 'rho_u', 'omega_z', 'freq_z_hz', 'omega_u', 'freq_u_hz'):
        torch.testing.assert_close(aux_cal[k], aux_raw[k], atol=0.0, rtol=0.0)
    cov_raw = NeuroTwinTFM.covariance_matrices(aux_raw['L'], aux_raw['sigma'])
    cov_cal = NeuroTwinTFM.covariance_matrices(aux_cal['L'], aux_cal['sigma'])
    torch.testing.assert_close(cov_cal, cov_raw, atol=0.0, rtol=0.0)
    nll_raw, m_raw = low_rank_gaussian_nll_per_horizon(mu_raw, target, aux_raw['L'], aux_raw['sigma'], per_dim=True)
    nll_cal, m_cal = low_rank_gaussian_nll_per_horizon(mu_cal, target, aux_cal['L'], aux_cal['sigma'], per_dim=True)
    torch.testing.assert_close(nll_cal, nll_raw, atol=0.0, rtol=0.0)
    torch.testing.assert_close(m_cal, m_raw, atol=0.0, rtol=0.0)

    # Verify exact logit shift formula: delta_cal = delta_orig - m_z.
    a_z = model.cov_head.rho_z_logits.detach()
    d_raw = aux_raw['rho_z_logits'] - a_z
    d_cal = aux_cal['rho_z_logits'] - a_z
    torch.testing.assert_close(d_cal, d_raw - torch.tensor(mu_neg), atol=1e-6, rtol=1e-6)
    expected_rz = model.cov_head.max_rho * torch.sigmoid(a_z + d_cal)
    torch.testing.assert_close(aux_cal['rho_z'], expected_rz, atol=1e-6, rtol=1e-6)

    # Mode with mu_neg == 0 stays exact; negative mu_neg strictly increases rho_z.
    torch.testing.assert_close(aux_cal['rho_z'][:, 2], aux_raw['rho_z'][:, 2], atol=1e-6, rtol=1e-6)
    assert (aux_cal['rho_z'][:, 0] > aux_raw['rho_z'][:, 0]).all()

    # Cross-lag covariance & PLS strictly change when mu_neg != 0.
    C_raw = cross_lag_covariance(
        aux_raw['L'], aux_raw['sigma'], aux_raw['rho_z'], aux_raw['rho_u'],
        aux_raw['omega_z'], lag=1, omega_u=aux_raw['omega_u'],
    )
    C_cal = cross_lag_covariance(
        aux_cal['L'], aux_cal['sigma'], aux_cal['rho_z'], aux_cal['rho_u'],
        aux_cal['omega_z'], lag=1, omega_u=aux_cal['omega_u'],
    )
    assert (C_cal - C_raw).abs().max().item() > 1e-4
    s_raw, _ = paired_horizon_log_scores(mu_raw, target, aux_raw, mask)
    s_cal, _ = paired_horizon_log_scores(mu_cal, target, aux_cal, mask)
    assert (s_cal - s_raw).abs().max().item() > 1e-5


def test_preserves_between_subject_shift_differences():
    a_z = torch.tensor([1.7, 1.8, 1.6])
    mu_neg = torch.tensor([-1.1, -1.3, -0.7])
    cal = SharedDampingCalibrator(mu_neg, a_z, max_rho=0.98, alpha=0.0)
    torch.manual_seed(7)
    delta = torch.randn(32, 3) * 0.2 - 1.0
    rho_orig = 0.98 * torch.sigmoid(a_z + delta)
    _, logits_cal = cal.calibrate_rho_z(rho_orig, a_z + delta)
    delta_cal = logits_cal - a_z
    # Centered shifts are identical -> variance ratio 1 and correlation 1.
    torch.testing.assert_close(delta_cal - delta_cal.mean(0), delta - delta.mean(0), atol=1e-6, rtol=1e-6)


def test_binding_rejects_mismatched_weight_or_reference(tmp_path: Path):
    m1 = _tiny_local_osc_model(1)
    m2 = _tiny_local_osc_model(2)
    with torch.no_grad():
        m2.cov_head.rho_z_logits.add_(0.25)
    ref_path = tmp_path / 'ref.json'
    ref_path.write_text(json.dumps(_make_ref(m1, [-1.0, -0.8, -0.6])), encoding='utf-8')

    # Valid load passes
    cal = load_shared_damping_reference(
        ref_path, ref_key='HC-train', model=m1, expected_sha256='abc123', expected_split_hash='sp1'
    )
    assert cal.ref_key == 'HC-train'

    # Wrong SHA256 rejected
    with pytest.raises(ValueError, match='SHA256'):
        load_shared_damping_reference(ref_path, ref_key='HC-train', model=m1, expected_sha256='deadbeef')

    # Wrong split_hash rejected
    with pytest.raises(ValueError, match='split_hash'):
        load_shared_damping_reference(ref_path, ref_key='HC-train', model=m1, expected_split_hash='wrong_sp')

    # Cross-seed / different base_rho_z_logits rejected
    with pytest.raises(ValueError, match='base_rho_z_logits'):
        validate_shared_damping_binding(cal, m2)

    # Missing reference key rejected
    with pytest.raises(ValueError, match='MDD-train'):
        load_shared_damping_reference(ref_path, ref_key='MDD-train', model=m1)


def test_crps_matches_bruteforce_unbiased_formula():
    torch.manual_seed(2026)
    samples = torch.randn(3, 12, 5, 4)
    target = torch.randn(3, 5, 4)
    fast = crps_per_horizon(samples, target)

    s_num = samples.shape[1]
    term1 = (samples - target.unsqueeze(1)).abs().mean(dim=1)
    pair_sum = torch.zeros_like(term1)
    for i in range(s_num):
        for j in range(s_num):
            if i != j:
                pair_sum = pair_sum + (samples[:, i] - samples[:, j]).abs()
    slow = (term1 - pair_sum / (2.0 * s_num * (s_num - 1))).mean(dim=1)
    torch.testing.assert_close(fast, slow, atol=1e-6, rtol=1e-6)
