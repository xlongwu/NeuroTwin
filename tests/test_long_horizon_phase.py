"""正式概率方案的频率原点、未来因果性、梯度和局部解冻契约。"""
import math
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from main import parse_args
from model import load_model_config
from models.phase_forecast import LocalGlobalPhaseForecast
from models.tfm import NeuroTwinTFM, SpatiotemporalLoopCore
from train.optim import (build_optimizer, build_scheduler, prediction_adapter_param_names,
                         set_trainability, set_training_mode, unfreeze_while_preserving_state,
                         save_checkpoint, load_initial_weights)


def small_model(**kwargs):
    return NeuroTwinTFM(features=3, dim=16, num_layers=4, num_heads=2, cpm_layers=1,
                        dropout=0., multiscale_channels=8, **kwargs)


def test_window_coefficients_share_last_frame_phase_and_physical_tr_scales():
    torch.manual_seed(2024)
    phase = LocalGlobalPhaseForecast(dim=16, modes=13, tr_seconds=2.0)
    freqs = phase.physical_frequencies_hz()
    scales = phase.physical_scales_sec()
    assert torch.all(freqs >= 0.010) and torch.all(freqs <= 0.150)
    assert torch.all(scales >= 8.0) and torch.all(scales <= 128.0)

    # 末帧零相位原点：纯余弦 cos(2π f_m t_sec) 在 t_sec<=0 上投影，实部为正且虚部近 0。
    t_sec = (torch.arange(64, dtype=torch.float32) - 63.0) * 2.0
    x = torch.cos(2.0 * math.pi * freqs[4].detach() * t_sec).view(1, 1, 64)
    coeff = phase.window_coefficients(x)[0, 0, -1, 4]
    assert coeff.real.item() > 0.2 and abs(coeff.imag.item()) < 0.05

    # 不同 TR 物理步长产生可区分的未来振荡演化。
    phase_tr3 = LocalGlobalPhaseForecast(dim=16, modes=13, tr_seconds=3.0)
    x_rand = torch.randn(2, 3, 64)
    state = torch.randn(2, 3, 16)
    with torch.no_grad():
        phase_tr3.load_state_dict(phase.state_dict(), strict=True)
        _, osc2 = phase(x_rand, state)
        _, osc3 = phase_tr3(x_rand, state)
    assert (osc2 - osc3).abs().max() > 1e-3


def test_spatiotemporal_loop_core_exchanges_only_previous_horizon_states():
    torch.manual_seed(2024)
    core = SpatiotemporalLoopCore(16, num_heads=2, num_loops=3, dropout=0.0).eval()
    x = torch.randn(2, 3, 32, 16)
    adj = torch.rand(2, 3, 3) + 0.1
    changed = x.clone(); changed[:, :, 17:] += 10
    torch.testing.assert_close(core(x, adj)[:, :, :17], core(changed, adj)[:, :, :17], atol=1e-5, rtol=1e-5)
    changed = x.clone(); changed[:, :, 0] += 1
    assert not torch.allclose(core(x, adj)[:, :, 1], core(changed, adj)[:, :, 1])


def test_formal_forward_backward_zero_input_and_bounded_oscillation():
    torch.manual_seed(2024)
    m = small_model()
    x = torch.randn(2, 3, 1, 64)
    y, aux = m(x, return_tokens=True)
    assert y.shape == (2, 3, 32) and torch.isfinite(y).all()
    y.square().mean().backward()
    names = set(prediction_adapter_param_names(m))
    for name, p in m.named_parameters():
        if name in names:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert p.grad.abs().sum() > 0, name
    phase = m.phase_forecast
    normalized = torch.randn(2, 3, 64)
    _, osc = phase(normalized, torch.randn(2, 3, 16))
    bound = 3*phase.window_coefficients(normalized).abs().amax(-2).sum(-1)
    assert (osc.abs() <= bound[..., None]+1e-5).all()
    z = torch.zeros(2, 3, 64, requires_grad=True)
    features, osc = phase(z, torch.zeros(2, 3, 16))
    (features.square().mean()+osc.square().mean()).backward()
    assert torch.isfinite(features).all() and torch.isfinite(z.grad).all()


@pytest.mark.parametrize('mode', ['pretrain', 'finetune'])
def test_partial_unfreeze_retains_optimizer_state_and_frozen_dropout(mode):
    args = parse_args(['--mode', mode])
    m = small_model()
    set_trainability(m, mode, False, 2)
    opt = build_optimizer(m, None, args)
    scheduler = build_scheduler(opt, args)
    y, _ = m(torch.randn(1, 3, 1, 64))
    y.square().mean().backward(); opt.step(); scheduler.step()
    dynamic = m.cpm_head.dynamic_adapter.query_scales
    old_state = opt.state[dynamic]
    set_trainability(m, mode, True, 2)
    unfreeze_while_preserving_state(m, opt, args); scheduler.sync_param_groups()
    set_training_mode(m, True, 2)
    assert opt.state[dynamic] is old_state
    assert not m.patch_embed.training and not m.blocks[0].training and not m.blocks[1].training
    assert m.blocks[2].training and m.blocks[3].training and m.cpm_head.training
    for name, p in m.named_parameters():
        if name.startswith(('blocks.0.', 'blocks.1.', 'patch_embed.', 'sc_prior.')):
            assert not p.requires_grad, name
    params = [id(p) for group in opt.param_groups for p in group['params']]
    assert len(params) == len(set(params)) == sum(p.requires_grad for p in m.parameters())
    lrs = {group['name']: group['lr'] for group in opt.param_groups}
    assert lrs['encoder'] == pytest.approx(args.backbone_lr_scale * lrs['prediction'])
    assert lrs['cpm'] == pytest.approx(args.cpm_lr_scale * lrs['prediction'])
    with pytest.raises(ValueError, match='unfreeze_last_layers'):
        set_trainability(m, mode, True, 5)


def test_default_recipe_disables_test_and_rejects_retired_switches():
    args = parse_args([])
    assert args.ema_decay == .99 and not args.eval_after_train
    for flag in ('--model_config', '--multiscale_phase', '--local_global_phase', '--future_temporal',
                 '--augmentation', '--probabilistic', '--probabilistic_fidelity', '--lora_rank',
                 '--query_scales_reset', '--long_phase_primary', '--loss_segmented', '--selection_protocol',
                 '--use_learnable_freq_basis',
                 '--stage', '--temporal_ar1', '--init_checkpoint',
                 '--from_scratch', '--init_weight', '--auto_resume', '--resume_training_state',
                 '--temporal_kernel', '--temporal_cond_residual', '--decouple_fidelity_loss',
                 '--detach_cov_in_fidelity', '--detach_mean_in_fidelity', '--selection_long_source',
                 '--oscillation_fusion', '--wavelet_cond_oscillator', '--signed_graph_bias',
                 '--loop_horizon_graph_gate'):
        with pytest.raises(SystemExit):
            parse_args([flag, 'False'])


def test_temporary_training_logs_raw_and_ema_and_strictly_rebuilds_formal(tmp_path, monkeypatch):
    import main as training
    from model import load_model_checkpoint
    from utils.condition_schema import HC_FIELDS, fit_condition_stats

    torch.manual_seed(2024)
    args = parse_args(['--mode', 'pretrain', '--device', 'cpu', '--num_rois', '3', '--tfm_dim', '16',
                       '--multiscale_channels', '8', '--tfm_heads', '2', '--cpm_layers', '1',
                       '--train_epochs', '3', '--num_threads', '1',
                       '--checkpoint_dir', str(tmp_path/'runs'), '--save_training_state'])
    values = np.array([[1, 20, 12], [2, 30, 16], [1, 40, 14]], dtype=float)
    stats = fit_condition_stats(HC_FIELDS, values, np.ones_like(values), np.arange(3))

    x = torch.randn(2, 3, 1, 64)
    batch = dict(x=x, future=torch.randn(2, 3, 32), future_mask=torch.ones(2, 32),
                 x_last=x[:, :, 0, -1], subj_id=['s0', 's1'])
    class Batches(list):
        batch_sampler = SimpleNamespace(set_epoch=lambda epoch: None)
    batches = Batches([batch])
    loader = SimpleNamespace(get_train=lambda: batches, get_val=lambda: batches,
                             get_condition_stats=lambda: stats, get_condition_meta=lambda: {'layout_hash': None},
                             train_subjects=['train'], val_subjects=['val'], test_subjects=['test'],
                             loader_generator=torch.Generator().manual_seed(2024))
    monkeypatch.setattr(training, 'build_data_loader', lambda *a, **k: loader)
    run_dir = training.main(args)
    assert run_dir == tmp_path / 'runs' / 'HC'
    records = [json.loads(line) for line in (run_dir/'验证训练记录.jsonl').read_text().splitlines()]
    assert len(records) == 3
    assert all(r['val'] == r['val_ema'] and 'metric_selection_h32' in r['val_raw'] and 'metric_selection_prob' in r['val_raw'] for r in records)
    assert (run_dir/'pretrain_state.pt').exists()
    rebuilt, _, _ = load_model_checkpoint(run_dir/'pretrain_best.pt')
    assert isinstance(rebuilt.phase_forecast, LocalGlobalPhaseForecast)
    assert rebuilt.cpm_head.loop_core is not None
    with torch.no_grad():
        assert torch.isfinite(rebuilt(x)[0]).all()
    args.train_epochs = 4
    args.resume = str(run_dir/'pretrain_state.pt')
    assert training.main(args) == run_dir
    records = [json.loads(line) for line in (run_dir/'验证训练记录.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in records] == [1, 2, 3, 4]
