import numpy as np
import torch

from analysis.interpretability import distribution_changes, integrated_gradients, marker_arrays
from analysis.pathology_dynamics import (
    anchor_cube, autocorrelation_markers, fingerprint, icc_absolute,
    nuisance_design, site_permutation,
)
from models.common import BrainRevIN


def test_absolute_icc_penalizes_anchor_bias():
    identity = np.arange(30.)[:, None, None]
    stable = np.repeat(identity, 8, axis=1)
    shifted = stable + 40 * np.arange(8)[None, :, None]
    np.testing.assert_allclose(icc_absolute(stable), 1.)
    assert icc_absolute(shifted)[0] < .1
    assert np.isnan(icc_absolute(np.ones((10, 8, 1))))


def test_acw_sine_and_constant_boundary():
    time = np.arange(64)
    signals = np.stack([np.sin(2*np.pi*time/16), np.ones(64)])
    result = autocorrelation_markers(signals)
    assert 3 < result['ACW0'][0] < 5
    assert 2 < result['ACW50'][0] < 3
    assert np.isnan(result['lag1'][1])
    # 非法缺失不能通过填零制造一个可靠性结论。
    values = np.ones((10, 8, 2))
    values[:, 1, 0] = np.nan
    assert np.isnan(icc_absolute(values)).all()


def test_fingerprint_ties_and_identifiable_vectors():
    rng = np.random.default_rng(2024)
    unique = rng.normal(size=(12, 1, 30))
    assert fingerprint(np.repeat(unique, 8, 1))['识别率'] == 1
    result = fingerprint(np.ones((12, 8, 30)))
    np.testing.assert_allclose(result['识别率'], 1/12)


def test_reject_partial_anchor_view():
    import pytest
    with pytest.raises(ValueError, match='8锚点'):
        anchor_cube(np.array(['a']*7), np.ones((7, 2)))


def test_site_only_group_cannot_be_estimated():
    site = np.repeat(['a', 'b'], 12)
    x = np.repeat([0., 1.], 12)
    design = nuisance_design(np.arange(24.), np.tile([1, 2], 12), site)
    output = site_permutation(x, np.arange(24.)[:, None], design, site, permutations=32)
    assert np.isnan(output['p']).all()


def test_fixed_revin_ig_completeness_and_restore():
    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rev_norm = BrainRevIN(2, affine=False)
        def forward(self, x, condition=None):
            z, state = self.rev_norm(x, 'norm')
            y = self.rev_norm(z, 'denorm', stats=state)
            return y[:, :, 0], {}
    model = Linear()
    x = torch.arange(32.).reshape(2, 2, 1, 8)/32 + .2
    baseline = torch.zeros_like(x)
    target = torch.full((2, 2, 8), -1.)
    state = model.rev_norm._get_statistics(x)
    ig, error, delta = integrated_gradients(model, x, target, None, baseline, state)
    torch.testing.assert_close(error, torch.zeros(2), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ig.sum((1, 2, 3)), delta)
    assert not model.rev_norm._forward_hooks


def test_distribution_and_markers_keep_roi_shapes():
    rng = torch.Generator().manual_seed(2024)
    history = torch.randn((3, 5, 1, 64), generator=rng)
    target = torch.randn((3, 5, 32), generator=rng)
    quantiles = torch.stack([target-1, target, target+1], -1)
    result = marker_arrays(history, quantiles, target)
    assert result['历史_ACW0'].shape == (3, 5)
    assert result['有效时距'].shape == (3, 1)
    np.testing.assert_allclose(result['区间宽度增长率'], 0, atol=1e-8)
    delta = distribution_changes(quantiles, quantiles, target)
    for value in delta.values():
        torch.testing.assert_close(value, torch.zeros(3))


def test_recomputed_attention_matches_native_forward_for_each_patch():
    from analysis.interpretability import attention_probabilities
    from models.tfm_backbone import SCGuidedROIAttention
    torch.manual_seed(2024)
    module = SCGuidedROIAttention(8, 2, dropout=0).eval()
    x = torch.randn(2, 5, 3, 8)
    adj = torch.rand(2, 5, 5)
    attention, value = attention_probabilities(module, x, adj)
    out = attention.flatten(0, 1) @ value
    out = module.out_proj(out.transpose(1, 2).reshape(6, 5, 8))
    out = out.reshape(2, 3, 5, 8).permute(0, 2, 1, 3)
    torch.testing.assert_close(out, module(x, adj))
