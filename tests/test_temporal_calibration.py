"""Temporal coupling calibration: dense-reference PLS, LCR geometry, masks, and frozen calibration paths."""
import math

import pytest
import torch

from models.probabilistic import HorizonLowRankCovHead
from models.temporal_calibration import (FIT_LAGS, TemporalCalibrator,
    lag_kernel, loading_directions, rotate_loadings, sample_distribution, shuffle_sample_time)
from train.paired_horizon import paired_horizon_log_scores, subject_lag_scores, mean_lag_score
from train.prob_losses import temporal_variogram_pairs


def synthetic():
    torch.manual_seed(2024)
    b, h, f, r = 3, 6, 4, 3
    L = torch.randn(b, h, f, r, dtype=torch.float64) * 0.6
    sigma = torch.rand(b, h, f, dtype=L.dtype) + 0.2
    rho = torch.rand(b, r, dtype=L.dtype)*0.5 + 0.4
    omega = torch.rand(b, r, dtype=L.dtype)*1.5
    ru = torch.linspace(0.3, 0.9, f, dtype=L.dtype)
    mu = torch.randn(b, f, h, dtype=L.dtype)
    target = torch.randn_like(mu)
    return mu, target, dict(L=L, sigma=sigma, rho_z=rho, omega_z=omega, rho_u=ru)


def test_pls_matches_dense_pair_scores_and_masks():
    mu, target, aux = synthetic()
    mask = torch.tensor([[1, 1, 0, 1, 1, 1], [1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
    target = target.masked_fill(~mask[:, None].bool(), float('nan'))
    L, sigma = aux['L'], aux['sigma']
    cov = L @ L.mT + torch.diag_embed(sigma.square())
    sums, counts = paired_horizon_log_scores(mu, target, aux, mask, chunk_size=2)
    expected_sum, expected_count = torch.zeros_like(sums), torch.zeros_like(counts)
    for b in range(mu.shape[0]):
        for j, d in enumerate(FIT_LAGS):
            k = lag_kernel(aux['rho_z'][b], aux['omega_z'][b], d)
            for h in range(mu.shape[-1] - d):
                t = h + d
                if not (mask[b, h] and mask[b, t]):
                    continue
                cross = (L[b, h] * k) @ L[b, t].mT + torch.diag(
                    sigma[b, h] * sigma[b, t] * aux['rho_u'].pow(d))
                C = torch.cat((torch.cat((cov[b, h], cross), dim=1),
                               torch.cat((cross.mT, cov[b, t]), dim=1)), dim=0)
                e = torch.cat((target[b, :, h] - mu[b, :, h], target[b, :, t] - mu[b, :, t]))
                dist = torch.distributions.MultivariateNormal(torch.zeros_like(e), C)
                expected_sum[b, j] -= dist.log_prob(e) / e.numel()
                expected_count[b, j] += 1
    torch.testing.assert_close(sums, expected_sum, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(counts, expected_count)
    scores = subject_lag_scores(sums, counts, torch.tensor([0, 0, 1]))
    torch.testing.assert_close(scores[0], (sums[:2].sum(0) / counts[:2].sum(0)))
    assert scores[1].isnan().all()


def test_lcr_preserves_covariance_and_matches_tangent_derivative():
    _, _, aux = synthetic()
    L, sigma, rz, omega = (aux[k] for k in ('L', 'sigma', 'rho_z', 'omega_z'))
    S = loading_directions(L, sigma, rz, omega)
    weights = torch.zeros(3, dtype=L.dtype, requires_grad=True)
    rotated = rotate_loadings(L, S, weights)
    torch.testing.assert_close(rotated, L, rtol=0, atol=0)
    changed = rotate_loadings(L, S, torch.tensor([1., -2., 3.], dtype=L.dtype))
    torch.testing.assert_close(changed @ changed.mT, L @ L.mT, rtol=1e-12, atol=1e-12)
    std = (L.square().sum(-1) + sigma.square()).sqrt()
    for j, d in enumerate(FIT_LAGS):
        M = rotated / std.unsqueeze(-1)
        k = lag_kernel(rz, omega, d)
        J = (M[:, d:] * M[:, :-d] * k[:, None, None]).sum() / L.shape[2]
        grad, = torch.autograd.grad(J, weights, retain_graph=True)
        torch.testing.assert_close(grad[j], S[:, :, j].square().sum(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('kind,score', [('scalar','VS'), ('scalar','PLS'), ('lcr','VS'),
                                        ('lcr','PLS'), ('kernel_free','PLS')])
def test_three_parameter_calibration_gradients(kind, score):
    torch.manual_seed(2024)
    head = HorizonLowRankCovHead(12, 4, horizon=6, cov_rank=3).eval().requires_grad_(False)
    aux = head(torch.randn(3, 4, 6, 12))
    mu, target = torch.randn(3, 4, 6), torch.randn(3, 4, 6)
    cal = TemporalCalibrator(kind, max_rho=head.max_rho, freq_max_hz=head.freq_max_hz,
                             tr_seconds=head.tr_seconds)
    original = sample_distribution(mu, aux, 24, seed=20261010)
    adjusted = cal(aux)
    torch.testing.assert_close(sample_distribution(mu, adjusted, 24, seed=20261010), original)
    optimizer = torch.optim.Adam(cal.parameters(), lr=0.01)
    if score == 'VS':
        draws = sample_distribution(mu, adjusted, 24, seed=20261010)
        errors, valid = temporal_variogram_pairs(draws, target)
        loss = errors[valid].mean()
    else:
        sums, counts = paired_horizon_log_scores(mu, target, adjusted, chunk_size=2)
        loss = mean_lag_score(subject_lag_scores(sums, counts, torch.tensor([0, 0, 1])))
    loss.backward()
    assert cal.coefficients.grad.isfinite().all() and cal.coefficients.grad.abs().sum() > 0
    optimizer.step()
    assert (cal.coefficients != 0).any()
    assert all(p.grad is None for p in head.parameters())
    changed = cal(aux)
    torch.testing.assert_close(changed['L'] @ changed['L'].mT, aux['L'] @ aux['L'].mT)
    torch.testing.assert_close(changed['sigma'], aux['sigma'])
    if kind == 'scalar':
        assert (changed['rho_z'] < head.max_rho).all()
        assert (changed['rho_u'] < head.max_rho).all()
        torch.testing.assert_close(changed['omega_z'], (2*math.pi*head.tr_seconds)*changed['freq_z_hz'])


def test_shuffle_preserves_each_full_roi_vector_and_breaks_sample_identity():
    samples = torch.arange(2 * 24 * 4 * 6).view(2, 24, 4, 6).float()
    shuffled = shuffle_sample_time(samples, generator=torch.Generator().manual_seed(2024))
    order = shuffled[:, :, 0, :].argsort(1).unsqueeze(2).expand_as(samples)
    assert torch.equal(shuffled.gather(1, order), samples)
    assert not torch.equal(shuffled, samples)


def test_pls_accepts_formal_correlation_bound_with_finite_gradients():
    mu, target, aux = synthetic()
    aux['rho_z'] = torch.full_like(aux['rho_z'], 0.98, requires_grad=True)
    aux['rho_u'] = torch.full_like(aux['rho_u'], 0.98, requires_grad=True)
    sums, counts = paired_horizon_log_scores(mu, target, aux)
    loss = mean_lag_score(subject_lag_scores(sums, counts, torch.arange(len(mu))))
    loss.backward()
    assert loss.isfinite()
    assert aux['rho_z'].grad.isfinite().all() and aux['rho_u'].grad.isfinite().all()


@pytest.mark.parametrize('key,value,match', [
    ('rho_z', 1.0, 'rho_z/rho_u'), ('rho_u', -1.0, 'rho_z/rho_u'),
    ('rho_z', float('nan'), 'rho_z/rho_u'), ('sigma', 0.0, 'sigma'),
    ('sigma', -0.01, 'sigma'), ('omega_z', float('inf'), 'omega_z'),
])
def test_pls_rejects_invalid_distribution_inputs(key, value, match):
    mu, target, aux = synthetic()
    aux[key] = torch.full_like(aux[key], value)
    with pytest.raises(ValueError, match=match):
        paired_horizon_log_scores(mu, target, aux)
