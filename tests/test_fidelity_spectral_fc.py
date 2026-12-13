# coding=utf-8
"""正式概率方案：频域/静动态 FC 保真损失、可学习生理频段基底、选模与回归闭环测试。"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import main as training
from analysis.next_point_eval import evaluate_split
from model import (config_for_mode, config_value, contract_fields,
                   load_model_checkpoint, load_model_config,
                   verify_checkpoint_contract)
from models.conditioning import ConditioningConfig
from models.phase_forecast import LocalGlobalPhaseForecast
from models.tfm import NeuroTwinTFM
from train import optim
from train.forecast_metrics import network_spectral_metrics
from train.losses import (ForecastFidelityLoss, band_relative_power_l1,
                          complex_fft_l1, concat_static_fc_loss,
                          sliding_window_dfc_loss, smooth_delta_weights,
                          smooth_rec_weights, smooth_stat_weights,
                          smooth_weighted_psd_l1)
from train.prob_losses import ProbabilisticForecastLoss
from utils.condition_schema import DEMO_GROUP, HC_FIELDS, MDD_FIELDS, fit_condition_stats, load_inherited_stats


def _hc_stats():
    values = np.array([[1, 20, 12], [2, 30, 16], [1, 40, 14]], dtype=float)
    return fit_condition_stats(HC_FIELDS, values, np.ones_like(values), np.arange(3))


def _mdd_stats(hc_stats):
    values = np.array([
        [1, 20, 12, 1, 12.0, 0, 20.0, 10.0],
        [2, 30, 16, 2, 24.0, 1, 24.0, 14.0],
        [1, 40, 14, 0, 36.0, 2, 18.0, 12.0],
    ], dtype=float)
    base = load_inherited_stats(hc_stats.to_dict(), MDD_FIELDS, list(DEMO_GROUP))
    base.fit(values, np.ones_like(values), np.arange(3),
             only_fields=[s.name for s in MDD_FIELDS if s.name not in DEMO_GROUP])
    return base


def _small_model(*, group='hc3', arm='demo', stats=None):
    stats = stats or _hc_stats()
    cfg = ConditioningConfig(group=group, arm=arm, d_demo=4, d_new=4, cond_dim=8, h_delta=12)
    return NeuroTwinTFM(
        features=6, context_max=64, patch_len=8, dim=16, num_layers=2,
        num_heads=2, cpm_horizon=32, cpm_layers=1, dropout=0.0,
        multiscale_channels=8,
        condition_arm=arm, condition_config=cfg.to_dict(),
        condition_stats_payload=stats.to_dict(),
    )


def test_retired_trait_state_and_formal_defaults():
    m = NeuroTwinTFM(features=4, dim=16, num_layers=1, num_heads=2, cpm_layers=1)
    assert not hasattr(m, 'trait_encoder') and not hasattr(m, 'use_trait_state')
    assert hasattr(m.phase_forecast, 'freq_logits') and hasattr(m.phase_forecast, 'log_scale_sec')
    assert hasattr(m, 'cov_head')

    h = torch.arange(1, 33).float() / 32
    alpha = 1 - 0.8 * torch.sigmoid((h - 0.4) * 10)
    assert abs(float(alpha[0]) - 0.9805) < 1e-3
    assert abs(float(alpha[7]) - 0.8541) < 1e-3
    assert abs(float(alpha[31]) - 0.2020) < 1e-3

    pre_args = training.parse_args([])
    assert not hasattr(pre_args, 'use_trait_state')
    assert not hasattr(pre_args, 'use_learnable_freq_basis')
    assert not hasattr(pre_args, 'stage')
    assert not hasattr(pre_args, 'temporal_ar1')
    assert not hasattr(pre_args, 'init_checkpoint')
    assert pre_args.cov_rank == 8 and pre_args.num_samples == 24
    assert pre_args.lambda_fc == pytest.approx(0.10)
    assert pre_args.lambda_freq == pytest.approx(0.05)
    assert pre_args.lambda_dfc == pytest.approx(0.08)
    assert pre_args.dfc_window == 8 and pre_args.dfc_stride == 4

    fin_args = training.parse_args(['--mode', 'finetune'])
    assert fin_args.train_epochs == 40
    assert fin_args.lambda_fc == pytest.approx(0.10)
    assert fin_args.lambda_freq == pytest.approx(0.05)

    cfg = load_model_config()
    mode_cfg = config_for_mode(cfg, 'finetune')
    base = {name: config_value(mode_cfg, path) for path, name in contract_fields(mode_cfg)}
    args = SimpleNamespace(**base, mode='finetune', condition_group='mdd8', condition_arm='cat')
    verify_checkpoint_contract(args, cfg)


def test_fidelity_loss_properties_phase_band_fc64_dfc_and_smooth_weights():
    rec_w = smooth_rec_weights(32)
    delta_w = smooth_delta_weights(32)
    stat_w = smooth_stat_weights(32)
    assert torch.all(rec_w[:-1] > rec_w[1:])
    assert torch.all(delta_w[:-1] > delta_w[1:])
    assert torch.allclose(rec_w + stat_w, torch.ones_like(rec_w))
    assert float(rec_w[0]) > 0.98 and float(rec_w[-1]) < 0.01

    # 1. complex_fft_l1 保留相位（反相信号误差 = 2/9 ≈ 0.2222），smooth_weighted_psd_l1 相位不变。
    t = torch.arange(16, dtype=torch.float32)
    sig = torch.sin(2.0 * math.pi * 2.0 * t / 16.0).view(1, 1, 16).repeat(2, 4, 1)
    assert float(complex_fft_l1(sig, -sig)) == pytest.approx(2.0 / 9.0, abs=1e-5)
    assert float(complex_fft_l1(sig, sig)) < 1e-6

    t32 = torch.arange(32, dtype=torch.float32)
    s32 = torch.sin(2.0 * math.pi * 4.0 * t32 / 32.0).view(1, 1, 32).repeat(2, 4, 1)
    shifted = torch.roll(s32, shifts=4, dims=-1)
    assert float(smooth_weighted_psd_l1(s32, shifted, torch.ones(32))) < 1e-5

    # 2. band_relative_power_l1 对 slow-4 -> slow-5 错配敏感。
    slow4 = torch.sin(2.0 * math.pi * 0.046875 * (t32 * 2.0)).view(1, 1, 32).repeat(2, 4, 1)
    slow5 = torch.sin(2.0 * math.pi * 0.015625 * (t32 * 2.0)).view(1, 1, 32).repeat(2, 4, 1)
    assert float(band_relative_power_l1(slow4, slow4, tr_seconds=2.0)) < 1e-6
    assert float(band_relative_power_l1(slow5, slow4, tr_seconds=2.0)) > 0.4

    # 3. 64 TR 静态 FC 与滑窗 dFC 完美预测为 0、有误差时提供有限梯度。
    torch.manual_seed(2024)
    hist = torch.randn(2, 5, 32)
    tgt = torch.randn(2, 5, 32)
    assert float(concat_static_fc_loss(tgt, tgt, hist)) < 1e-5
    assert float(sliding_window_dfc_loss(tgt, tgt, history_tail=hist, window=8, stride=4)) < 1e-5

    pred = (tgt + 0.3 * torch.randn_like(tgt)).detach().requires_grad_(True)
    loss_cfg = load_model_config()['loss']
    crit = ForecastFidelityLoss(**loss_cfg)
    assert set(crit.log_variances.keys()) == {'rec', 'fc', 'dfc', 'freq', 'delta', 'corr', 'local_corr'}

    with pytest.raises(ValueError, match='history_tail'):
        crit(pred, tgt, torch.ones(2, 32), hist[:, :, -1])

    loss, stats = crit(pred, tgt, torch.ones(2, 32), hist[:, :, -1], history_tail=hist)
    assert torch.isfinite(loss) and stats['loss_dfc'] > 0
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0

    # 空掩码安全
    empty_loss, _ = crit(pred.detach(), tgt, torch.zeros(2, 32), hist[:, :, -1], history_tail=hist)
    assert torch.isfinite(empty_loss)


def test_learnable_wavelet_basis_physics_grads_and_transfer(tmp_path):
    torch.manual_seed(2024)
    p2 = LocalGlobalPhaseForecast(dim=16, modes=13, tr_seconds=2.0)
    p3 = LocalGlobalPhaseForecast(dim=16, modes=13, tr_seconds=3.0)
    freqs2 = p2.physical_frequencies_hz()
    assert torch.all(freqs2 >= 0.010) and torch.all(freqs2 <= 0.150)

    # 末帧零相位原点校验（纯余弦在末帧 t=0 的投影实部正、虚部近 0）
    k = torch.arange(64, dtype=torch.float32)
    t_sec = (k - 63.0) * 2.0
    f0 = freqs2[4].detach()
    cos_wave = torch.cos(2.0 * math.pi * f0 * t_sec).view(1, 1, 64)
    coeff = p2.window_coefficients(cos_wave)[0, 0, -1, 4]
    assert coeff.real.item() > 0.2 and abs(coeff.imag.item()) < 0.05

    # 不同 TR 确实改变物理时间演化输出
    x = torch.randn(2, 3, 64)
    st = torch.randn(2, 3, 16)
    with torch.no_grad():
        p3.load_state_dict(p2.state_dict(), strict=True)
        _, osc2 = p2(x, st)
        _, osc3 = p3(x, st)
    assert (osc2 - osc3).abs().max() > 1e-3

    # 频率和尺度参数均获有限非零梯度，零输入梯度有限
    x_req = torch.randn(2, 3, 64, requires_grad=True)
    feat, osc = p2(x_req, st)
    (feat.square().mean() + osc.square().mean()).backward()
    assert p2.freq_logits.grad is not None and torch.isfinite(p2.freq_logits.grad).all()
    assert p2.freq_logits.grad.abs().sum() > 0
    assert p2.log_scale_sec.grad is not None and torch.isfinite(p2.log_scale_sec.grad).all()
    assert p2.log_scale_sec.grad.abs().sum() > 0

    p2.zero_grad(set_to_none=True)
    z = torch.zeros(2, 3, 64, requires_grad=True)
    zf, zo = p2(z, torch.zeros(2, 3, 16))
    (zf.square().mean() + zo.square().mean()).backward()
    assert torch.isfinite(z.grad).all()

    # freq_logits 与 log_scale_sec 落入 prediction_no_decay（weight_decay=0）
    formal_model = _small_model()
    args_opt = SimpleNamespace(lr_peak=1e-4, backbone_lr_scale=0.15, cpm_lr_scale=0.2, weight_decay=0.01)
    opt = optim.build_optimizer(formal_model, None, args_opt)
    nd_ids = {id(p) for g in opt.param_groups if g['name'] == 'prediction_no_decay' for p in g['params']}
    assert id(formal_model.phase_forecast.freq_logits) in nd_ids
    assert id(formal_model.phase_forecast.log_scale_sec) in nd_ids

    # HC -> MDD 严格同结构迁移，完整复制基底与协方差参数，拒绝缺失基底的旧权重。
    hc_stats = _hc_stats()
    mdd_stats = _mdd_stats(hc_stats)
    base_args = dict(
        mode='pretrain', num_rois=6, context_max=64, tfm_dim=16, tfm_layers=2,
        tfm_heads=2, tfm_ff_ratio=4, tfm_patch_len=8, cpm_horizon=32,
        cpm_layers=1, cpm_loop_steps=3, cpm_loop_ff_ratio=4,
        norm=True, dropout=0.0, sc_prior_mode='soft_prior',
        sc_lambda_mode='global', sc_lambda_init=0.7, sc_prior_rank=12,
        sc_delta_a=True, sc_delta_rank=None, sc_sinkhorn_iters=64,
        multiscale_channels=8, phase_modes=13, tr_seconds=2.0,
        cov_rank=8, temporal_freq_max_hz=0.15,
    )

    with torch.no_grad():
        formal_model.phase_forecast.freq_logits.fill_(0.42)
    formal_hc_pt = tmp_path / 'probabilistic_hc.pt'
    optim.save_checkpoint(formal_hc_pt, formal_model, dict(
        args=base_args,
        condition=dict(config=formal_model.condition_cfg_dict, stats=hc_stats.to_dict(),
                       meta={'layout_hash': formal_model.conditioner.layout()['layout_hash']}),
    ))

    legacy_hc_pt = tmp_path / 'legacy_a0_hc.pt'
    raw_hc = optim.read_checkpoint(formal_hc_pt)
    legacy_sd = {k: v for k, v in raw_hc['state_dict'].items()
                 if k not in ('phase_forecast.freq_logits', 'phase_forecast.log_scale_sec')}
    torch.save({**raw_hc, 'state_dict': legacy_sd}, legacy_hc_pt)

    mdd_args = SimpleNamespace(**{**base_args, 'mode': 'finetune'})
    formal_mdd_from_legacy = _small_model(group='mdd8', arm='cat', stats=mdd_stats)
    with pytest.raises(ValueError, match='正式概率结构权重'):
        optim.load_initial_weights(formal_mdd_from_legacy, legacy_hc_pt, mdd_args)

    formal_mdd = _small_model(group='mdd8', arm='cat', stats=mdd_stats)
    rep = optim.load_initial_weights(formal_mdd, formal_hc_pt, mdd_args)
    assert 'phase_forecast.freq_logits' in rep['copied']
    assert all(k.startswith('conditioner.') for k in rep['new_initialized'])
    torch.testing.assert_close(formal_mdd.phase_forecast.freq_logits, formal_model.phase_forecast.freq_logits)


def test_selection_formula_train_resume_reload_and_eval(tmp_path, monkeypatch):
    args = training.parse_args(['--mode', 'finetune'])
    assert args.lambda_fc == pytest.approx(0.10) and args.lambda_freq == pytest.approx(0.05)
    overridden = training.parse_args(['--mode', 'finetune', '--lambda_fc', '0.25'])
    assert overridden.lambda_fc == pytest.approx(0.25) and overridden.lambda_freq == pytest.approx(0.05)

    stats = _hc_stats()
    torch.manual_seed(2024)
    x = torch.randn(2, 6, 1, 64)
    batch = dict(
        x=x,
        future=torch.randn(2, 6, 32),
        future_mask=torch.ones(2, 32),
        x_last=x[:, :, 0, -1],
        cond_z=torch.zeros(2, 3),
        cond_code=torch.ones(2, 3, dtype=torch.long),
        cond_mask=torch.ones(2, 3),
        subject_index=torch.tensor([0, 1], dtype=torch.long),
        subj_id=['s0', 's1'],
        cutoff=torch.tensor([63, 70], dtype=torch.long),
    )

    class Batches(list):
        batch_sampler = SimpleNamespace(set_epoch=lambda epoch: None)

    batches = Batches([batch])
    fake_loader = SimpleNamespace(
        get_train=lambda: batches,
        get_val=lambda: batches,
        get_condition_stats=lambda: stats,
        get_condition_meta=lambda: {'layout_hash': None},
        train_subjects=['s0'],
        val_subjects=['s1'],
        test_subjects=['s1'],
        loader_generator=torch.Generator().manual_seed(2024),
    )
    monkeypatch.setattr(training, 'build_data_loader', lambda *a, **k: fake_loader)

    common = [
        '--mode', 'pretrain', '--device', 'cpu',
        '--num_rois', '6', '--tfm_dim', '16', '--multiscale_channels', '8',
        '--tfm_heads', '2', '--cpm_layers', '1', '--num_threads', '1',
        '--checkpoint_dir', str(tmp_path / 'runs'), '--name', 'HC_pretrain',
    ]
    run_dir = training.main(training.parse_args(common + ['--train_epochs', '2']))
    resumed = training.main(training.parse_args(common + ['--train_epochs', '3', '--resume', str(run_dir / 'pretrain_state.pt')]))
    assert resumed == run_dir

    reloaded, loaded_args, _ = load_model_checkpoint(run_dir / 'pretrain_best.pt', 'cpu')
    assert hasattr(reloaded.phase_forecast, 'freq_logits')

    crit = ProbabilisticForecastLoss(load_model_config()['loss'])
    val_metrics = training.evaluate_tfm(reloaded, batches, crit, torch.device('cpu'), loaded_args)
    expected_sel = (
        0.40 * val_metrics['metric_mae_h1_8']
        + 0.20 * val_metrics['metric_mae_h9_16']
        + 0.15 * (1.0 - val_metrics['metric_sample_psd_shape_pcc_h17_32'])
        + 0.10 * (1.0 - val_metrics['metric_temporal_pcc_h1_8'])
        + 0.15 * (1.0 - val_metrics['metric_sample_fc64_pcc'])
        + 0.10 * (1.0 - val_metrics['metric_sample_dfc_pattern_pcc'])
        + 0.05 * abs(1.0 - val_metrics['metric_sample_dfc_variability_ratio'])
    )
    assert val_metrics['metric_selection_h32'] == pytest.approx(expected_sel, abs=1e-12)
    assert 'metric_selection_h32_mean' in val_metrics
    expected_prob = (
        0.50 * expected_sel
        + 0.25 * val_metrics['metric_energy_score']
        + 0.25 * val_metrics['metric_variogram_score']
        + 0.10 * val_metrics['metric_nll']
    )
    assert val_metrics['metric_selection_prob'] == pytest.approx(expected_prob, abs=1e-12)

    report = evaluate_split(reloaded, batches, loaded_args, torch.device('cpu'), tmp_path / 'eval', 'test')
    assert report['protocol']['dfc_window'] == 8 and report['protocol']['dfc_stride'] == 4
    for k in ('fc64_pcc', 'dfc_pattern_pcc', 'dfc_variability_ratio', 'band_slow4_error', 'band_slow5_error'):
        assert math.isfinite(report['network_spectral_metrics'][k]['mean'])
    # 与 network_spectral_metrics 单样本对齐校验
    with torch.no_grad():
        pred, _ = reloaded(x, condition={'cond_z': batch['cond_z'], 'cond_code': batch['cond_code'], 'cond_mask': batch['cond_mask']})
    direct = network_spectral_metrics(pred, batch['future'], batch['future_mask'], x[:, :, 0, -32:])
    assert report['network_spectral_metrics']['fc64_pcc']['mean'] == pytest.approx(float(direct['fc64_pcc'].mean()), abs=1e-6)
