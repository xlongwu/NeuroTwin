# coding=utf-8
"""Unit checks for temporal coupling & perturbation analysis helpers (no checkpoint or data needed)."""
from __future__ import annotations

import math

import numpy as np
import torch

from analysis.temporal_coupling_utils import delta_pls_from_scores, lcr_arm_loadings
from analysis.normative_perturbation_suite import perturb_history_fixed


def _synthetic_cov(b=2, h=4, f=5, r=2):
    torch.manual_seed(0)
    L = torch.randn(b, h, f, r)
    sigma = torch.rand(b, h, f) + 0.2
    rho_z = torch.full((b, r), 0.6)
    rho_u = torch.full((b, f), 0.5)
    omega = torch.full((b, r), 0.3)
    return {'L': L, 'sigma': sigma, 'rho_z': rho_z, 'rho_u': rho_u,
            'omega_z': omega, 'freq_z_hz': torch.full((b, r), 0.04)}


def test_lcr_arms_preserve_marginal_covariance_and_random_norm():
    cov = _synthetic_cov()
    coeff = torch.tensor([0.5, 0.3, 0.1])
    base_gram = cov['L'] @ cov['L'].transpose(-1, -2)
    for arm in ('full', 'zero', 'kernel_free', 'random'):
        gen = torch.Generator().manual_seed(7)
        out = lcr_arm_loadings(cov, coeff, arm, gen)
        gram = out['L'] @ out['L'].transpose(-1, -2)
        assert torch.allclose(gram, base_gram, atol=1e-4, rtol=1e-4), arm
        assert torch.isfinite(out['L']).all()
    # random arm matches per-horizon Frobenius norm of learned generator
    learned = lcr_arm_loadings(cov, coeff, 'full', torch.Generator().manual_seed(0))
    rnd = lcr_arm_loadings(cov, coeff, 'random', torch.Generator().manual_seed(1))
    assert torch.allclose(learned['lcr_A_fro'], rnd['lcr_A_fro'], atol=1e-5)


def test_delta_pls_zero_for_independent_marginals():
    b, f, h, r = 2, 3, 5, 2
    torch.manual_seed(2)
    mu = torch.randn(b, f, h)
    target = torch.randn(b, f, h)
    cov = _synthetic_cov(b=b, h=h, f=f, r=r)
    cov['rho_z'].zero_()
    cov['rho_u'].zero_()
    mask = torch.ones(b, h)
    _, score, delta = delta_pls_from_scores(mu, target, cov, mask, lags=(1, 2, 4))
    # independent two-frame NLL equals average single-frame marginal NLL
    assert np.allclose(delta[1].numpy(), 0.0, atol=1e-4)
    assert np.allclose(delta[2].numpy(), 0.0, atol=1e-4)


def test_perturb_history_fixed_shift_and_scale():
    b, f, t = 2, 4, 8
    x = torch.randn(b, f, 1, t)
    mean = x.mean(-1, keepdim=True)
    stdev = x.std(-1, keepdim=True).clamp_min(1e-3)
    stats = (mean, stdev)
    sel = torch.tensor([True, False, False, False])
    shifted = perturb_history_fixed(x, stats, sel, '平移', 0.5)
    standardized = ((shifted - mean) / stdev)
    base_std = (x - mean) / stdev
    assert torch.allclose(standardized[:, 0, 0] - base_std[:, 0, 0], torch.full_like(base_std[:, 0, 0], 0.5), atol=1e-4)
    assert torch.allclose(standardized[:, 1, 0], base_std[:, 1, 0], atol=1e-5)
    scaled = perturb_history_fixed(x, stats, sel, '缩放', 0.5)
    scaled_std = (scaled - mean) / stdev
    assert torch.allclose(scaled_std[:, 0, 0], 1.5 * base_std[:, 0, 0], atol=1e-4)
