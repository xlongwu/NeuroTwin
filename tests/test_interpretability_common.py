# coding=utf-8
"""Unit tests for shared helper functions of frozen-model interpretability analyses."""
import numpy as np
import torch

from analysis.interpretability_common import rms_band_component
from analysis.trait_state_fingerprint import _subspace_retrieval, _variance_decomposition


def test_rms_band_component_shapes_and_unit_rms():
    t = torch.arange(64, dtype=torch.float32)[None, None, :]
    x = torch.sin(2 * np.pi * 0.02 * t) + 0.1 * torch.randn(1, 3, 64)
    comp = rms_band_component(x, 'Slow5')
    assert comp.shape == x.shape
    assert torch.isfinite(comp).all()
    rms = comp.square().mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_variance_decomposition_between_subject_dominance():
    rng = np.random.default_rng(2024)
    subj = rng.normal(size=20) * 5.0
    cube = subj[:, None] + rng.normal(scale=0.1, size=(20, 8))
    stat = _variance_decomposition(cube)
    assert stat['trait_share'] > 0.9
    assert stat['ICC'] > 0.9


def test_subspace_retrieval_identity():
    rng = np.random.default_rng(2024)
    p = rng.normal(size=(12, 4, 4))
    stats = _subspace_retrieval(p, p + 0.01 * rng.normal(size=p.shape))
    assert stats['识别率'] == 1.0
    assert stats['I_diff'] > 0.0
