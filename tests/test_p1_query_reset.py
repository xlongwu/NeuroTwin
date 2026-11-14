# coding=utf-8
"""P1-A query_scales 加载后重置：helper、默认等价与续训兼容。"""
import math
from types import SimpleNamespace

import pytest
import torch

from main import _resume_argument_mismatches, parse_args
from models.tfm import NeuroTwinTFM
from train.optim import reset_query_scales


def small_model():
    return NeuroTwinTFM(features=4, context_max=64, patch_len=8, dim=16,
                        num_layers=1, num_heads=2, cpm_horizon=32)


def test_reset_sets_query_scales_and_preserves_other_params():
    torch.manual_seed(0)
    model = small_model()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    reset_query_scales(model, 1.0)
    qs = model.cpm_head.dynamic_adapter.query_scales
    assert torch.equal(qs, torch.ones(2))
    for k, v in model.state_dict().items():
        if k == 'cpm_head.dynamic_adapter.query_scales':
            continue
        assert torch.equal(v, before[k]), k
    assert qs.requires_grad


@pytest.mark.parametrize('bad', [0.0, -1.0, float('nan'), float('inf')])
def test_reset_rejects_invalid_values(bad):
    model = small_model()
    with pytest.raises(ValueError, match='正且有限'):
        reset_query_scales(model, bad)


def test_reset_accepts_other_positive_values():
    model = small_model()
    reset_query_scales(model, 0.5)
    assert torch.equal(model.cpm_head.dynamic_adapter.query_scales,
                       torch.full((2,), 0.5))


def test_cli_default_none_and_parse():
    assert parse_args([]).query_scales_reset is None
    assert parse_args(['--query_scales_reset', '1.0']).query_scales_reset == 1.0


def test_no_flag_preserves_loaded_query_scales():
    """不传旗标时加载后 query_scales 保持权重原值（默认逐位等价）。"""
    torch.manual_seed(0)
    model = small_model()
    model.cpm_head.dynamic_adapter.query_scales.data.copy_(torch.tensor([0.09, 0.30]))
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    restored = small_model()
    restored.load_state_dict(saved, strict=True)
    args = parse_args([])
    if args.query_scales_reset is not None:
        reset_query_scales(restored, args.query_scales_reset)
    assert torch.equal(restored.cpm_head.dynamic_adapter.query_scales,
                       torch.tensor([0.09, 0.30]))


def test_resume_compatible_with_legacy_state():
    """旧训练状态无 query_scales_reset 键，当前默认 None 不应报不匹配。"""
    saved = {'seed': 2024, 'batch_size': 64, 'train_epochs': 150}
    current = {'seed': 2024, 'batch_size': 64, 'train_epochs': 150, 'query_scales_reset': None}
    assert _resume_argument_mismatches(saved, current) == {}
    current['query_scales_reset'] = 1.0
    assert 'query_scales_reset' in _resume_argument_mismatches(saved, current)