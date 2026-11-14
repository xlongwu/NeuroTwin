# coding=utf-8
"""P1-B 半自回归分段解码：默认等价、受限反馈不变量、teacher forcing 与续训兼容。"""
from types import SimpleNamespace

import pytest
import torch

from main import _resume_argument_mismatches, parse_args
from models.tfm import CPMHorizonHead, NeuroTwinTFM
from train.optim import prediction_adapter_param_names, set_trainability


def small_model(flag=False, dropout=0.0):
    return NeuroTwinTFM(features=4, context_max=64, patch_len=8, dim=16,
                        num_layers=1, num_heads=2, cpm_horizon=32,
                        dropout=dropout, semi_autoregressive=flag)


def _shared_on_model():
    """构造 flag-on 模型并把共享权重逐位复制自同 seed 的 flag-off 模型。"""
    torch.manual_seed(0)
    off = small_model(False)
    torch.manual_seed(0)
    on = small_model(True)
    on.load_state_dict({**on.state_dict(), **off.state_dict()}, strict=True)
    return off, on


def test_flag_off_has_no_feedback_keys():
    off = small_model(False)
    assert not any('chunk_feedback' in k for k in off.state_dict())
    assert not hasattr(off.cpm_head, 'chunk_feedback')


def test_flag_on_key_set_is_superset():
    off, on = _shared_on_model()
    new = set(on.state_dict()) - set(off.state_dict())
    assert new == {'cpm_head.chunk_feedback.chunk_proj.weight',
                   'cpm_head.chunk_feedback.chunk_proj.bias',
                   'cpm_head.chunk_feedback.feedback_logit'}
    assert not (set(off.state_dict()) - set(on.state_dict()))


def test_flag_off_ignores_teacher_and_consumes_no_rng():
    off = small_model(False).eval()
    x = torch.randn(2, 4, 1, 64)
    tt = torch.randn(2, 4, 32)
    state = torch.get_rng_state()
    with torch.no_grad():
        a, _ = off(x)
        b, _ = off(x, teacher_target=tt)
    assert torch.equal(a, b)
    assert torch.equal(torch.get_rng_state(), state)


def test_limited_feedback_h1_8_identical_h9_24_changed():
    off, on = _shared_on_model()
    off.eval(); on.eval()
    x = torch.randn(2, 4, 1, 64)
    with torch.no_grad():
        p_off, _ = off(x)
        p_on, _ = on(x)
    # H1–8 无反馈且因果卷积只回望 → 逐位一致；H9–24 读取反馈 → 改变。
    assert torch.equal(p_off[:, :, :8], p_on[:, :, :8])
    assert not torch.equal(p_off[:, :, 8:24], p_on[:, :, 8:24])


def test_eval_is_free_running():
    _, on = _shared_on_model()
    on.eval()
    x = torch.randn(2, 4, 1, 64)
    with torch.no_grad():
        a, _ = on(x)
        b, _ = on(x, teacher_target=torch.randn(2, 4, 32))
    assert torch.equal(a, b)


def test_teacher_forcing_prob_one_uses_target():
    _, on = _shared_on_model()
    on.train()
    on.cpm_head.teacher_forcing_prob = 1.0
    x = torch.randn(2, 4, 1, 64)
    with torch.no_grad():
        a, _ = on(x, teacher_target=torch.zeros(2, 4, 32))
        b, _ = on(x, teacher_target=torch.ones(2, 4, 32))
    assert not torch.equal(a, b)


def test_teacher_forcing_prob_zero_is_free_running():
    _, on = _shared_on_model()
    on.train()
    on.cpm_head.teacher_forcing_prob = 0.0
    x = torch.randn(2, 4, 1, 64)
    with torch.no_grad():
        a, _ = on(x, teacher_target=torch.zeros(2, 4, 32))
        b, _ = on(x, teacher_target=torch.ones(2, 4, 32))
    assert torch.equal(a, b)


def test_chunk_feedback_trainable_under_finetune_freeze():
    _, on = _shared_on_model()
    set_trainability(on, 'finetune', False, 1)
    named = dict(on.named_parameters())
    fb = [n for n in named if 'chunk_feedback' in n]
    assert fb and all(named[n].requires_grad for n in fb)
    adapters = prediction_adapter_param_names(on)
    assert all(n in adapters for n in fb)


def test_checkpoint_strict_roundtrip():
    _, on = _shared_on_model()
    restored = small_model(True)
    restored.load_state_dict(on.state_dict(), strict=True)
    on.eval(); restored.eval()
    x = torch.randn(2, 4, 1, 64)
    with torch.no_grad():
        a, _ = on(x)
        b, _ = restored(x)
    assert torch.equal(a, b)


def test_horizon_not_divisible_raises():
    with pytest.raises(ValueError, match='整除'):
        CPMHorizonHead(dim=16, horizon=12, num_heads=2, semi_autoregressive=True)


def test_cli_defaults_and_parse():
    args = parse_args([])
    assert args.semi_autoregressive is None
    assert args.teacher_forcing_prob is None
    on = parse_args(['--semi_autoregressive', 'True', '--teacher_forcing_prob', '0.3'])
    assert on.semi_autoregressive is True
    assert on.teacher_forcing_prob == 0.3


def test_resume_compatible_with_legacy_state():
    saved = {'seed': 2024, 'batch_size': 64, 'train_epochs': 150}
    current = {'seed': 2024, 'batch_size': 64, 'train_epochs': 150,
               'semi_autoregressive': None, 'teacher_forcing_prob': None}
    assert _resume_argument_mismatches(saved, current) == {}
    current['semi_autoregressive'] = True
    assert 'semi_autoregressive' in _resume_argument_mismatches(saved, current)