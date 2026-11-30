# coding=utf-8
"""学习率调度契约：每个参数组按自身峰值比例衰减，不能反向升高。"""
import math
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from train.optim import build_scheduler


def _optimizer():
    backbone = torch.nn.Parameter(torch.zeros(1))
    condition = torch.nn.Parameter(torch.zeros(1))
    return torch.optim.AdamW([
        {'params': [backbone], 'lr': 2e-5, 'name': 'backbone'},
        {'params': [condition], 'lr': 1e-4, 'name': 'condition'},
    ])


def _args(**overrides):
    values = dict(train_epochs=20, warmup_epochs=5, lr_init=5e-5,
                  lr_peak=1e-4, lr_final=5e-5)
    values.update(overrides)
    return SimpleNamespace(**values)


def _lrs(optimizer):
    return [group['lr'] for group in optimizer.param_groups]


def _step(optimizer, scheduler):
    optimizer.step()
    scheduler.step()


def test_scheduler_decays_each_group_to_relative_floor():
    opt = _optimizer()
    sched = build_scheduler(opt, _args())

    # Warmup 起点：两个参数组都按 lr_init / lr_peak 同比例收缩。
    assert _lrs(opt) == pytest.approx([1e-5, 5e-5])

    # Warmup 结束回到各自峰值。
    for _ in range(5):
        _step(opt, sched)
    assert _lrs(opt) == pytest.approx([2e-5, 1e-4])

    # 余弦阶段两组都必须单调不增，且保持 5 倍相对关系。
    previous = _lrs(opt)
    for _ in range(15):
        _step(opt, sched)
        current = _lrs(opt)
        assert current[0] <= previous[0] + 1e-15
        assert current[1] <= previous[1] + 1e-15
        assert current[1] / current[0] == pytest.approx(5.0)
        previous = current

    # 每组衰减到自身峰值的 lr_final / lr_peak，而不是统一的绝对 eta_min。
    assert _lrs(opt) == pytest.approx([1e-5, 5e-5])


def test_scheduler_without_warmup_starts_at_group_peak():
    opt = _optimizer()
    sched = build_scheduler(opt, _args(warmup_epochs=0))

    assert _lrs(opt) == pytest.approx([2e-5, 1e-4])
    for _ in range(20):
        _step(opt, sched)
    assert _lrs(opt) == pytest.approx([1e-5, 5e-5])


def test_scheduler_rejects_invalid_lr_bounds():
    with pytest.raises(ValueError, match='lr_peak'):
        build_scheduler(_optimizer(), _args(lr_peak=0.0))
    with pytest.raises(ValueError, match='lr_final'):
        build_scheduler(_optimizer(), _args(lr_final=2e-4))
    with pytest.raises(ValueError, match='lr_final'):
        build_scheduler(_optimizer(), _args(lr_final=-1e-5))


def test_scheduler_covers_groups_added_after_construction():
    """解冻后追加的 backbone 组必须按当前进度衰减，而不是保持恒定。"""
    opt = _optimizer()
    sched = build_scheduler(opt, _args())
    for _ in range(10):
        _step(opt, sched)

    backbone = torch.nn.Parameter(torch.zeros(1))
    opt.add_param_group({'params': [backbone], 'lr': 2e-5, 'name': 'backbone_late'})
    sched.sync_param_groups()

    progress = (10 - 5) / (20 - 5)
    factor = 0.5 + 0.5 * 0.5 * (1.0 + math.cos(math.pi * progress))
    assert opt.param_groups[-1]['lr'] == pytest.approx(2e-5 * factor)

    for _ in range(10):
        _step(opt, sched)
    assert opt.param_groups[-1]['lr'] == pytest.approx(1e-5)


def test_resume_allows_only_epoch_budget_increase(monkeypatch):
    from main import _resume_argument_mismatches, parse_args
    monkeypatch.setattr('sys.argv', ['main.py', '--mode', 'pretrain'])
    saved = vars(parse_args()).copy()
    saved['train_epochs'] = 30
    current = {**saved, 'train_epochs': 150}
    assert _resume_argument_mismatches(saved, current) == {}
    assert _resume_argument_mismatches(saved, {**current, 'train_epochs': 29}) == {
        'train_epochs': (30, 29)}
    assert 'lr_peak' in _resume_argument_mismatches(
        saved, {**current, 'lr_peak': saved['lr_peak'] * 2})


def test_extended_budget_restores_optimizer_and_schedule_position():
    opt = _optimizer()
    sched = build_scheduler(opt, _args(train_epochs=30))
    for _ in range(6):
        for group in opt.param_groups:
            for param in group['params']:
                param.grad = torch.ones_like(param)
        _step(opt, sched)
    saved_opt, saved_sched = deepcopy(opt.state_dict()), deepcopy(sched.state_dict())
    restored_opt = _optimizer()
    restored = build_scheduler(restored_opt, _args(train_epochs=150))
    restored_opt.load_state_dict(saved_opt)
    restored.load_state_dict(saved_sched)
    assert restored.last_epoch == 6
    assert _lrs(restored_opt) == pytest.approx(_lrs(opt))
    assert all(state['step'] == 6 for state in restored_opt.state.values())
    _step(restored_opt, restored)
    factor = .5 + .5 * .5 * (1 + math.cos(math.pi * (7 - 5) / (150 - 5)))
    assert _lrs(restored_opt) == pytest.approx([2e-5 * factor, 1e-4 * factor])


def test_step_level_scheduler_warmup_and_cosine_decay():
    opt = _optimizer()
    sched = build_scheduler(
        opt, _args(train_epochs=10, warmup_epochs=2, lr_init=5e-6, lr_peak=1e-4, lr_final=5e-6),
        steps_per_epoch=4,
    )
    assert _lrs(opt) == pytest.approx([1e-6, 5e-6])
    for _ in range(8):
        _step(opt, sched)
    assert _lrs(opt) == pytest.approx([2e-5, 1e-4])
    prev = _lrs(opt)
    for _ in range(32):
        _step(opt, sched)
        cur = _lrs(opt)
        assert cur[0] <= prev[0] + 1e-15 and cur[1] <= prev[1] + 1e-15
        prev = cur
    assert _lrs(opt) == pytest.approx([1e-6, 5e-6])


def test_unfreeze_local_warmup_and_state_dict_resume():
    opt = _optimizer()
    sched = build_scheduler(
        opt, _args(train_epochs=10, warmup_epochs=2, lr_init=5e-6, lr_peak=1e-4, lr_final=5e-6),
        steps_per_epoch=2, unfreeze_warmup_steps=4,
    )
    for _ in range(4):
        _step(opt, sched)
    backbone = torch.nn.Parameter(torch.zeros(1))
    opt.add_param_group({'params': [backbone], 'lr': 2e-5, 'name': 'backbone_late'})
    sched.sync_param_groups()
    # 解冻瞬间处于局部 warmup 第 1/4 档，不直接满峰值冲击预训练权重。
    assert opt.param_groups[-1]['lr'] == pytest.approx(2e-5 * 0.25)
    _step(opt, sched)
    mid_lr = opt.param_groups[-1]['lr']

    saved_sched = deepcopy(sched.state_dict())
    opt2 = _optimizer()
    opt2.add_param_group({'params': [torch.nn.Parameter(torch.zeros(1))], 'lr': 2e-5, 'name': 'backbone_late'})
    sched2 = build_scheduler(
        opt2, _args(train_epochs=10, warmup_epochs=2, lr_init=5e-6, lr_peak=1e-4, lr_final=5e-6),
        steps_per_epoch=2, unfreeze_warmup_steps=4,
    )
    sched2.load_state_dict(saved_sched)
    assert opt2.param_groups[-1]['lr'] == pytest.approx(mid_lr)
    for _ in range(3):
        _step(opt, sched)
        _step(opt2, sched2)
    assert opt2.param_groups[-1]['lr'] == pytest.approx(opt.param_groups[-1]['lr'])


def test_model_ema_warmup_tracks_fast_initially_and_caps_at_decay():
    from train.optim import ModelEMA

    model = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.zeros_(model.weight)
    ema = ModelEMA(model, decay=0.99)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema.update(model)
    # step 1: decay = 2/11 -> ema weight = 1 - 2/11 = 9/11，不再被 0.99 拖死在 0.01。
    assert ema.num_updates == 1
    assert ema.ema.weight.mean().item() == pytest.approx(9.0 / 11.0)


def test_build_optimizer_exempts_1d_and_norm_from_weight_decay():
    from train.optim import build_optimizer

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    args = SimpleNamespace(lr_peak=1e-4, backbone_lr_scale=0.2, cpm_lr_scale=0.3, weight_decay=0.01)
    opt = build_optimizer(model, None, args)
    by_name = {g['name']: g for g in opt.param_groups}
    assert by_name['encoder']['weight_decay'] == pytest.approx(0.01)
    assert by_name['encoder_no_decay']['weight_decay'] == pytest.approx(0.0)
    decay_ids = {id(p) for p in by_name['encoder']['params']}
    no_decay_ids = {id(p) for p in by_name['encoder_no_decay']['params']}
    assert id(model[0].weight) in decay_ids
    assert id(model[0].bias) in no_decay_ids
    assert id(model[1].weight) in no_decay_ids and id(model[1].bias) in no_decay_ids


def test_parse_args_mode_specific_optimized_defaults_and_override():
    from main import parse_args

    pre = parse_args(['--mode', 'pretrain'])
    assert pre.name == 'HC' and pre.batch_size == 64
    assert pre.train_epochs == 60 and pre.warmup_epochs == 2 and pre.patience == 8
    assert pre.lr_init == pytest.approx(1e-5) and pre.lr_peak == pytest.approx(4e-4)
    assert pre.lr_final == pytest.approx(1e-5) and pre.ema_decay == pytest.approx(0.99)
    assert pre.freeze_backbone_epochs == 0 and pre.unfreeze_last_layers == 4
    assert pre.backbone_lr_scale == pytest.approx(1.0) and pre.cpm_lr_scale == pytest.approx(1.0)

    ft = parse_args(['--mode', 'finetune'])
    assert ft.name == 'MDD' and ft.batch_size == 64 and ft.train_epochs == 40 and ft.patience == 40
    assert ft.freeze_backbone_epochs == 3 and ft.warmup_epochs == 1
    assert ft.lr_init == pytest.approx(1e-5) and ft.lr_peak == pytest.approx(1.6e-4)
    assert ft.lr_final == pytest.approx(6e-6) and ft.unfreeze_warmup_epochs == 1
    assert ft.unfreeze_last_layers == 2
    assert ft.backbone_lr_scale == pytest.approx(0.15) and ft.cpm_lr_scale == pytest.approx(0.2)

    overridden = parse_args(['--mode', 'pretrain', '--lr_peak', '5e-4', '--train_epochs', '80'])
    assert overridden.lr_peak == pytest.approx(5e-4) and overridden.train_epochs == 80
