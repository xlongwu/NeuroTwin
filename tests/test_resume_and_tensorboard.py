# coding=utf-8
"""主训练入口默认保存训练状态、--resume（状态文件与权重文件）续训与 TensorBoard 记录测试。"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import main as training
from utils.condition_schema import HC_FIELDS, fit_condition_stats


def _make_fake_loader(stats, meta):
    torch.manual_seed(2024)
    x = torch.randn(2, 3, 1, 64)
    batch = dict(x=x, future=torch.randn(2, 3, 32), future_mask=torch.ones(2, 32),
                 x_last=x[:, :, 0, -1], subj_id=['s0', 's1'])

    class Batches(list):
        batch_sampler = SimpleNamespace(set_epoch=lambda epoch: None)

    batches = Batches([batch])
    return SimpleNamespace(
        get_train=lambda: batches,
        get_val=lambda: batches,
        get_condition_stats=lambda: stats,
        get_condition_meta=lambda: meta,
        train_subjects=['train'],
        val_subjects=['val'],
        test_subjects=['test'],
        loader_generator=torch.Generator().manual_seed(2024),
    )


def test_save_training_state_defaults_on_and_can_be_disabled():
    assert training.parse_args(['--mode', 'pretrain']).save_training_state is True
    assert training.parse_args(['--mode', 'pretrain', '--no_save_training_state']).save_training_state is False


def test_resume_from_state_and_weight_checkpoint_with_tensorboard(tmp_path, monkeypatch):
    values = np.array([[1, 20, 12], [2, 30, 16], [1, 40, 14]], dtype=float)
    stats = fit_condition_stats(HC_FIELDS, values, np.ones_like(values), np.arange(3))
    loader = _make_fake_loader(stats, {'layout_hash': None})
    monkeypatch.setattr(training, 'build_data_loader', lambda *a, **k: loader)

    common = ['--mode', 'pretrain', '--device', 'cpu',
              '--num_rois', '3', '--tfm_dim', '16', '--multiscale_channels', '8',
              '--tfm_heads', '2', '--cpm_layers', '1', '--num_threads', '1',
              '--checkpoint_dir', str(tmp_path / 'runs'), '--name', 'HC']

    # 1. 首次运行 2 轮：落盘 pretrain_best.pt、pretrain_last.pt 与 pretrain_state.pt
    run_dir = training.main(training.parse_args(common + ['--train_epochs', '2']))
    assert run_dir == tmp_path / 'runs' / 'HC'
    assert (run_dir / 'pretrain_state.pt').is_file()
    assert (run_dir / 'pretrain_best.pt').is_file()
    assert (run_dir / 'pretrain_last.pt').is_file()
    records = [json.loads(line) for line in (run_dir / '验证训练记录.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['epoch'] for r in records] == [1, 2]

    # 2. 指定 pretrain_state.pt 完整续训至第 3 轮，在原目录继续不新建 HC2
    resumed_dir = training.main(training.parse_args(
        common + ['--train_epochs', '3', '--resume', str(run_dir / 'pretrain_state.pt')]))
    assert resumed_dir == run_dir
    assert not (tmp_path / 'runs' / 'HC2').exists()
    records = [json.loads(line) for line in (run_dir / '验证训练记录.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['epoch'] for r in records] == [1, 2, 3]

    # 3. 直接指定权重文件 pretrain_last.pt 续训至第 4 轮
    resumed_ckpt_dir = training.main(training.parse_args(
        common + ['--train_epochs', '4', '--resume', str(run_dir / 'pretrain_last.pt')]))
    assert resumed_ckpt_dir == run_dir
    records = [json.loads(line) for line in (run_dir / '验证训练记录.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['epoch'] for r in records] == [1, 2, 3, 4]

    # 4. 核验 TensorBoard 事件与核心标量落盘
    tb_mod = pytest.importorskip('tensorboard.backend.event_processing.event_accumulator')
    acc = tb_mod.EventAccumulator(str(run_dir / 'tensorboard')).Reload()
    tags = set(acc.Tags().get('scalars', []))
    for expected in ('Train/loss_total', 'Train/loss_nll', 'Train/loss_es', 'Train/loss_vs',
                     'Val/metric_selection_h32', 'Val/metric_selection_prob', 'Val/metric_nll',
                     'ValRaw/metric_selection_prob', 'Training/best_score',
                     'Training/patience_counter', 'Training/epoch_seconds',
                     'LossWeight/rec'):
        assert expected in tags, f'TensorBoard 缺少标量 {expected}: {sorted(tags)}'
    assert [e.step for e in acc.Scalars('Train/loss_total')] == [0, 1, 2, 3]
