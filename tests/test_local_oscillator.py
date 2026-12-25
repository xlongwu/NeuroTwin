"""Local complex oscillator (PLS + ROI-level local damped oscillator): math correctness, gradients, and compatibility."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

import main as training
from model import load_model_config, verify_checkpoint_contract
from models.probabilistic import HorizonLowRankCovHead, reparameterized_complex_ar1_sample
from models.temporal_calibration import FIT_LAGS, HELD_OUT_LAGS, lag_kernel
from models.tfm import NeuroTwinTFM
from tests.test_probabilistic_forecast import _make_synthetic_dataset
from train.optim import get_param_groups, read_checkpoint, set_trainability
from train.paired_horizon import mean_lag_score, paired_horizon_log_scores, subject_lag_scores
from train.prob_losses import ProbabilisticForecastLoss

LOCAL_OSC_CALIBRATED_CONFIG = (
    Path(__file__).resolve().parents[1] / 'configs/experiments/local_osc_calibrated.json'
)


def independent_paired_log_scores(mu, target, aux, mask=None, *, lags=FIT_LAGS + HELD_OUT_LAGS):
    indep_aux = {
        **aux,
        'rho_z': torch.zeros_like(aux['rho_z']),
        'rho_u': torch.zeros_like(aux['rho_u']),
    }
    if aux.get('omega_u') is not None:
        indep_aux['omega_u'] = torch.zeros_like(aux['omega_u'])
    return paired_horizon_log_scores(mu, target, indep_aux, mask, lags=lags)


def _tiny_model(*, use_local_osc: bool, local_freq_init_hz: float = 0.045) -> NeuroTwinTFM:
    return NeuroTwinTFM(
        features=4, context_max=64, patch_len=8, dim=8, num_layers=1,
        num_heads=2, cpm_horizon=32, cov_rank=3, multiscale_channels=8,
        dropout=0.0, use_lcr=False,
        use_local_osc=use_local_osc, local_freq_init_hz=local_freq_init_hz,
    ).eval()


def test_zero_frequency_degenerates_to_pls_only_exact():
    torch.manual_seed(2024)
    b, h, f, r = 2, 10, 5, 3
    mu = torch.randn(b, f, h)
    L = torch.randn(b, h, f, r) * 0.4
    sigma = torch.rand(b, h, f) + 0.3
    rho_z = torch.full((b, r), 0.7)
    rho_u = torch.linspace(0.4, 0.85, f)
    omega_z = torch.tensor([0.2, 0.5, 0.9]).expand(b, r)
    target = torch.randn_like(mu)
    mask = torch.ones(b, h)

    # Sampling: omega_u=0 and omega_u=None produce bit-for-bit identical trajectories.
    s_none = reparameterized_complex_ar1_sample(
        mu, L, sigma, rho_z, rho_u, omega_z, num_samples=16, omega_u=None, seed=123
    )
    s_zero = reparameterized_complex_ar1_sample(
        mu, L, sigma, rho_z, rho_u, omega_z, num_samples=16, omega_u=torch.zeros_like(rho_u), seed=123
    )
    torch.testing.assert_close(s_zero, s_none, atol=0.0, rtol=0.0)

    # PLS: omega_u=0 and omega_u=None match bit-for-bit.
    aux_none = dict(L=L, sigma=sigma, rho_z=rho_z, omega_z=omega_z, rho_u=rho_u)
    aux_zero = {**aux_none, 'omega_u': torch.zeros_like(rho_u)}
    sums_n, cnts_n = paired_horizon_log_scores(mu, target, aux_none, mask, lags=FIT_LAGS + HELD_OUT_LAGS)
    sums_z, cnts_z = paired_horizon_log_scores(mu, target, aux_zero, mask, lags=FIT_LAGS + HELD_OUT_LAGS)
    torch.testing.assert_close(sums_z, sums_n, atol=0.0, rtol=0.0)
    torch.testing.assert_close(cnts_z, cnts_n)


def test_single_frame_marginal_invariance_with_local_osc():
    torch.manual_seed(7)
    base = _tiny_model(use_local_osc=False)
    torch.manual_seed(7)
    local_osc = _tiny_model(use_local_osc=True, local_freq_init_hz=0.06)
    x = torch.randn(3, 4, 1, 64)
    with torch.no_grad():
        mu0, aux0 = base(x)
        mu1, aux1 = local_osc(x)
    torch.testing.assert_close(mu1, mu0, atol=0.0, rtol=0.0)
    torch.testing.assert_close(aux1['L'], aux0['L'], atol=0.0, rtol=0.0)
    torch.testing.assert_close(aux1['sigma'], aux0['sigma'], atol=0.0, rtol=0.0)
    cov0 = NeuroTwinTFM.covariance_matrices(aux0['L'], aux0['sigma'])
    cov1 = NeuroTwinTFM.covariance_matrices(aux1['L'], aux1['sigma'])
    torch.testing.assert_close(cov1, cov0, atol=0.0, rtol=0.0)
    assert 'omega_u' not in aux0 and 'omega_u' in aux1 and aux1['omega_u'].shape == (4,)


def test_pls_with_local_osc_matches_dense_gaussian_and_masks():
    torch.manual_seed(2025)
    b, h, f, r = 3, 7, 4, 2
    L = torch.randn(b, h, f, r, dtype=torch.float64) * 0.5
    sigma = torch.rand(b, h, f, dtype=torch.float64) + 0.25
    rz = torch.rand(b, r, dtype=torch.float64) * 0.4 + 0.45
    oz = torch.rand(b, r, dtype=torch.float64) * 1.2
    ru = torch.linspace(0.45, 0.88, f, dtype=torch.float64)
    ou = torch.linspace(0.3, 1.3, f, dtype=torch.float64)
    mu = torch.randn(b, f, h, dtype=torch.float64)
    target = torch.randn_like(mu)
    mask = torch.tensor([
        [1, 1, 0, 1, 1, 1, 1],
        [1, 0, 1, 1, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ])
    target = target.masked_fill(~mask[:, None].bool(), float('nan'))
    aux = dict(L=L, sigma=sigma, rho_z=rz, omega_z=oz, rho_u=ru, omega_u=ou)
    lags = FIT_LAGS + HELD_OUT_LAGS
    sums, counts = paired_horizon_log_scores(mu, target, aux, mask, lags=lags, chunk_size=2)
    cov = L @ L.mT + torch.diag_embed(sigma.square())
    expected_sum, expected_cnt = torch.zeros_like(sums), torch.zeros_like(counts)
    for bi in range(b):
        for j, d in enumerate(lags):
            k = lag_kernel(rz[bi], oz[bi], d)
            b_u = lag_kernel(ru, ou, d)
            for t0 in range(h - d):
                t1 = t0 + d
                if not (mask[bi, t0] and mask[bi, t1]):
                    continue
                cross = (L[bi, t0] * k) @ L[bi, t1].mT + torch.diag(sigma[bi, t0] * sigma[bi, t1] * b_u)
                C = torch.cat((torch.cat((cov[bi, t0], cross), dim=1),
                               torch.cat((cross.mT, cov[bi, t1]), dim=1)), dim=0)
                e = torch.cat((target[bi, :, t0] - mu[bi, :, t0], target[bi, :, t1] - mu[bi, :, t1]))
                dist = torch.distributions.MultivariateNormal(torch.zeros_like(e), C)
                expected_sum[bi, j] -= dist.log_prob(e) / e.numel()
                expected_cnt[bi, j] += 1
    torch.testing.assert_close(sums, expected_sum, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(counts, expected_cnt)


def test_cross_lag_covariance_matches_monte_carlo_and_oscillates():
    torch.manual_seed(99)
    b, f, h, r = 1, 2, 12, 1
    mu = torch.zeros(b, f, h)
    L = torch.zeros(b, h, f, r)
    sigma = torch.ones(b, h, f)
    rho_z = torch.zeros(b, r)
    omega_z = torch.zeros(b, r)
    rho_u = torch.tensor([0.85, 0.90])
    freq_u_hz = torch.tensor([0.045, 0.065])
    omega_u = 2.0 * math.pi * 2.0 * freq_u_hz
    samples = reparameterized_complex_ar1_sample(
        mu, L, sigma, rho_z, rho_u, omega_z, num_samples=16000, omega_u=omega_u, seed=2026
    )[0]  # [S, F, H]
    # Marginal variance ~ 1 at every horizon.
    marg_var = samples.var(dim=0, unbiased=True)
    torch.testing.assert_close(marg_var, torch.ones_like(marg_var), atol=0.04, rtol=0.04)

    # Cross-lag empirical covariance matches K_u(d) = rho_u^d cos(d * omega_u).
    max_lag = 8
    emp_acf = []
    theo_acf = []
    for d in range(1, max_lag + 1):
        emp = (samples[:, :, :-d] * samples[:, :, d:]).mean(dim=(0, 2))
        theo = lag_kernel(rho_u, omega_u, d)
        emp_acf.append(emp)
        theo_acf.append(theo)
    emp_t = torch.stack(emp_acf, dim=0)
    theo_t = torch.stack(theo_acf, dim=0)
    torch.testing.assert_close(emp_t, theo_t, atol=0.03, rtol=0.0)
    # Must exhibit zero-crossing and a negative correlation lobe for both synthetic frequencies.
    assert (emp_t[:, 0] < -0.15).any()
    assert (emp_t[:, 1] < -0.25).any()


@pytest.mark.parametrize('rho,freq_hz', [(0.55, 0.02), (0.80, 0.045), (0.95, 0.08), (0.98, 0.14)])
def test_multi_horizon_toeplitz_kernel_is_strictly_pd(rho, freq_hz):
    h = 32
    idx = torch.arange(h, dtype=torch.float64)
    d = (idx[:, None] - idx[None, :]).abs()
    omega = 2.0 * math.pi * 2.0 * freq_hz
    T = (rho ** d) * torch.cos(d * omega)
    eigvals = torch.linalg.eigvalsh(T)
    assert eigvals.min().item() > 0.0
    # Ensure exact symmetry and unit diagonal.
    torch.testing.assert_close(T, T.T, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(T.diag(), torch.ones(h, dtype=torch.float64), atol=1e-12, rtol=1e-12)


def test_local_freq_gradients_nonzero_and_match_finite_difference():
    torch.manual_seed(11)
    head = HorizonLowRankCovHead(12, 4, horizon=10, cov_rank=2, use_local_osc=True, local_freq_init_hz=0.045)
    feats = torch.randn(2, 4, 10, 12)
    mu = torch.randn(2, 4, 10)
    target = torch.randn(2, 4, 10)
    mask = torch.ones(2, 10)

    def _loss_fn():
        aux = head(feats)
        sums, counts = paired_horizon_log_scores(mu, target, aux, mask, lags=FIT_LAGS)
        return mean_lag_score(subject_lag_scores(sums, counts, torch.arange(2)))

    loss = _loss_fn()
    loss.backward()
    g_freq = head.freq_u_logits.grad.detach().clone()
    g_rho = head.rho_u_logits.grad.detach().clone()
    assert g_freq.isfinite().all() and g_freq.abs().sum() > 0
    assert g_rho.isfinite().all() and g_rho.abs().sum() > 0

    # Compare analytic gradient on ROI 0 against central finite difference.
    eps = 1e-4
    with torch.no_grad():
        head.freq_u_logits[0] += eps
        l_plus = _loss_fn().item()
        head.freq_u_logits[0] -= 2.0 * eps
        l_minus = _loss_fn().item()
        head.freq_u_logits[0] += eps
    fd = (l_plus - l_minus) / (2.0 * eps)
    assert math.isclose(g_freq[0].item(), fd, rel_tol=2e-2, abs_tol=1e-4)

    # Confirm omega_u = 0 has vanishing cosine frequency gradient.
    omega_zero = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    ru = torch.full((4,), 0.65, dtype=torch.float64)
    aux_z = dict(
        L=torch.randn(2, 10, 4, 2, dtype=torch.float64) * 0.2,
        sigma=torch.ones(2, 10, 4, dtype=torch.float64),
        rho_z=torch.full((2, 2), 0.5, dtype=torch.float64),
        omega_z=torch.full((2, 2), 0.3, dtype=torch.float64),
        rho_u=ru,
        omega_u=omega_zero,
    )
    s_z, c_z = paired_horizon_log_scores(mu.double(), target.double(), aux_z, mask, lags=FIT_LAGS)
    mean_lag_score(subject_lag_scores(s_z, c_z, torch.arange(2))).backward()
    assert omega_zero.grad.abs().max().item() < 1e-12


def test_local_osc_config_contract_param_group_and_indep_scores():
    base = load_model_config()
    local_osc_cfg = load_model_config(LOCAL_OSC_CALIBRATED_CONFIG)
    assert 'use_local_osc' not in base['probabilistic']
    assert local_osc_cfg['probabilistic']['use_local_osc'] is True
    assert local_osc_cfg['probabilistic']['use_lcr'] is False
    assert local_osc_cfg['probabilistic']['lambda_pls'] == 0.5
    args = training.parse_args(['--config', str(LOCAL_OSC_CALIBRATED_CONFIG), '--mode', 'finetune'])
    verify_checkpoint_contract(args, local_osc_cfg)
    with pytest.raises(ValueError, match='use_local_osc'):
        verify_checkpoint_contract(args, base)

    model = _tiny_model(use_local_osc=True)
    set_trainability(model, 'finetune', False, 1)
    assert model.cov_head.freq_u_logits.requires_grad
    groups = get_param_groups(model, args)
    matched = [g for g in groups if any(p is model.cov_head.freq_u_logits for p in g['params'])]
    assert len(matched) == 1 and matched[0]['name'].startswith('probabilistic') and matched[0]['weight_decay'] == 0.0

    # independent_paired_log_scores remains valid when omega_u is present.
    x = torch.randn(2, 4, 1, 64)
    target = torch.randn(2, 4, 32)
    mask = torch.ones(2, 32)
    with torch.no_grad():
        mu, aux = model(x, num_samples=4, sample_seed=21)
    sums_i, cnts_i = independent_paired_log_scores(mu, target, aux, mask)
    aux_no_ou = {k: v for k, v in aux.items() if k != 'omega_u'}
    sums_i2, cnts_i2 = independent_paired_log_scores(mu, target, aux_no_ou, mask)
    torch.testing.assert_close(sums_i, sums_i2, atol=0.0, rtol=0.0)
    torch.testing.assert_close(cnts_i, cnts_i2)


def test_local_osc_synthetic_two_stage_migration_and_checkpoint_validation(tmp_path):
    _make_synthetic_dataset(tmp_path, num_rois=6, t_len=110, n_hc=(3, 2, 2), n_mdd=(3, 2, 2))
    common = [
        '--config', str(LOCAL_OSC_CALIBRATED_CONFIG), '--data_root', str(tmp_path), '--device', 'cpu',
        '--num_rois', '6', '--tfm_dim', '16', '--tfm_layers', '1', '--tfm_heads', '2',
        '--multiscale_channels', '8', '--cov_rank', '3', '--cond_dim', '8', '--cond_d_demo', '4',
        '--cond_d_new', '4', '--cond_h_delta', '12', '--batch_size', '2', '--eval_batch_size', '2',
        '--num_samples', '4', '--sample_fidelity_count', '2', '--train_samples_per_subject', '1',
        '--eval_anchors_per_subject', '1', '--num_workers', '0', '--num_threads', '1',
        '--pin_memory', 'false', '--amp', 'false', '--checkpoint_dir', str(tmp_path / 'ckpts'),
    ]
    hc_dir = training.main(training.parse_args(common + ['--mode', 'pretrain', '--train_epochs', '1']))
    hc_path = hc_dir / 'pretrain_best.pt'
    hc = read_checkpoint(hc_path)
    key = 'cov_head.freq_u_logits'
    assert key in hc['state_dict'] and hc['state_dict'][key].shape == (6,)
    assert np.isfinite(hc['config']['val_metrics']['cov_freq_u_mean_hz'])

    mdd_dir = training.main(training.parse_args(
        common + ['--mode', 'finetune', '--pretrained_weight', str(hc_path),
                  '--freeze_backbone_epochs', '1', '--unfreeze_last_layers', '1', '--train_epochs', '1']
    ))
    mdd = read_checkpoint(mdd_dir / 'finetune_best.pt')
    assert key in mdd['config']['initialization']['copied']
    assert key not in mdd['config']['initialization']['new_initialized']
    assert (mdd['state_dict'][key] - hc['state_dict'][key]).abs().sum() > 0

    # Corrupting flag triggers explicit checkpoint validation error.
    bad_path = tmp_path / 'bad.pt'
    hc['config']['args']['use_local_osc'] = False
    torch.save(hc, bad_path)
    with pytest.raises(ValueError, match='use_local_osc'):
        read_checkpoint(bad_path)
