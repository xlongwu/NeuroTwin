# coding=utf-8
"""正式概率方案核心机制专项测试：复 AR(1) 阻尼振子、双解耦梯度隔离、有符号时变图与配对评估。"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import main as training
from analysis.prob_eval import _write_paired_comparison, evaluate_two_stage_probabilistic
from model import load_model_checkpoint, load_model_config
from models.conditioning import ConditioningConfig
from models.probabilistic import (
    HorizonLowRankCovHead,
    reparameterized_ar1_sample,
    reparameterized_complex_ar1_sample,
)
from models.tfm import NeuroTwinTFM, SpatiotemporalLoopCore
from tests.test_probabilistic_forecast import _make_synthetic_dataset
from train.optim import get_param_groups, load_initial_weights
from train.prob_losses import ProbabilisticForecastLoss
from utils.condition_schema import (
    DEMO_GROUP,
    HC_FIELDS,
    MDD_FIELDS,
    fit_condition_stats,
    load_inherited_stats,
)


def _small_formal_model(num_rois: int = 6, cov_rank: int = 4) -> NeuroTwinTFM:
    values = np.array([[1, 20, 12], [2, 30, 16], [1, 40, 14]], dtype=float)
    stats = fit_condition_stats(HC_FIELDS, values, np.ones_like(values), np.arange(3))
    cfg = ConditioningConfig(group='hc3', arm='demo', d_demo=4, d_new=4, cond_dim=8, h_delta=12)
    return NeuroTwinTFM(
        features=num_rois,
        context_max=64,
        patch_len=8,
        dim=16,
        num_layers=2,
        num_heads=2,
        cpm_horizon=32,
        cpm_layers=1,
        dropout=0.0,
        multiscale_channels=8,
        condition_arm='demo',
        condition_config=cfg.to_dict(),
        condition_stats_payload=stats.to_dict(),
        cov_rank=cov_rank,
    )


def test_complex_ar1_marginal_covariance_and_zero_omega_equivalence():
    torch.manual_seed(2024)
    b, f, h, r = 2, 5, 10, 3
    head = HorizonLowRankCovHead(
        dim=16, num_rois=f, horizon=h, cov_rank=r,
        tr_seconds=2.0, freq_max_hz=0.15, cond_dim=8, spectral_cond_dim=12,
    )
    feat = torch.randn(b, f, h, 16)
    ch_scale = torch.linspace(0.7, 1.4, f).view(1, f).expand(b, f)
    cond = torch.randn(b, 8)
    spec = torch.randn(b, 12)
    out = head(feat, channel_scale=ch_scale, cond=cond, spectral_summary=spec)

    assert 'omega_z' in out and 'freq_z_hz' in out
    assert torch.all((out['freq_z_hz'] > 0.0) & (out['freq_z_hz'] < 0.15))
    # 零初始化条件下，不同个体条件仍从相同基参数平稳起步
    torch.testing.assert_close(out['rho_z'][0], out['rho_z'][1])
    torch.testing.assert_close(out['omega_z'][0], out['omega_z'][1])

    mu = torch.randn(1, f, h)
    L = out['L'][:1]
    sig = out['sigma'][:1]
    rz = out['rho_z'][:1]
    ru = out['rho_u']
    wz = out['omega_z'][:1]

    samples_c = reparameterized_complex_ar1_sample(
        mu, L, sig, rz, ru, wz, num_samples=6000, seed=12345
    )
    sigma_exact = NeuroTwinTFM.covariance_matrices(L, sig)[0]
    for hi in (0, 4, h - 1):
        res_h = samples_c[0, :, :, hi] - mu[0, :, hi].unsqueeze(0)
        emp_cov_h = (res_h.T @ res_h) / (res_h.shape[0] - 1)
        assert float((emp_cov_h - sigma_exact[hi]).abs().max()) < 0.08

    # omega_z == 0 与 omega_z == None（reparameterized_ar1_sample）在相同 seed 下逐位一致
    s_real = reparameterized_ar1_sample(mu, L, sig, rz, ru, num_samples=16, seed=9876)
    s_complex_zero = reparameterized_complex_ar1_sample(
        mu, L, sig, rz, ru, torch.zeros_like(wz), num_samples=16, seed=9876
    )
    torch.testing.assert_close(s_complex_zero, s_real, atol=0.0, rtol=0.0)


def test_complex_ar1_slow4_spectral_peak_and_acf1():
    torch.manual_seed(2024)
    f, h, r = 4, 32, 2
    mu = torch.zeros(1, f, h)
    L = torch.zeros(1, h, f, r)
    L[:, :, :, 0] = 1.0
    sig = torch.full((1, h, f), 0.05)

    r_val = 0.90
    f_hz = 0.05  # Slow-4: 0.027 - 0.073 Hz
    tr = 2.0
    omega_val = 2.0 * math.pi * f_hz * tr
    rho_z = torch.full((r,), r_val)
    rho_u = torch.full((f,), 0.5)
    omega_z = torch.full((r,), omega_val)

    samples = reparameterized_complex_ar1_sample(
        mu, L, sig, rho_z, rho_u, omega_z, num_samples=2000, seed=777
    )[0]
    freqs = torch.fft.rfftfreq(h, d=tr)
    psd = torch.fft.rfft(samples - samples.mean(dim=-1, keepdim=True), dim=-1, norm='ortho').abs().square()
    mean_psd = psd.mean(dim=(0, 1))
    peak_freq = float(freqs[int(torch.argmax(mean_psd[1:]).item()) + 1])
    assert 0.027 <= peak_freq <= 0.073, f'期望主频在 Slow-4，实际 {peak_freq}'

    centered = samples - samples.mean(dim=-1, keepdim=True)
    acf1 = float((centered[..., 1:] * centered[..., :-1]).mean() / centered.var())
    expected_acf1 = r_val * math.cos(omega_val)
    assert abs(acf1 - expected_acf1) < 0.08


def test_fidelity_detached_samples_isolates_mu_and_cov_gradients():
    torch.manual_seed(2024)
    model = _small_formal_model(num_rois=6, cov_rank=3)
    x = torch.randn(2, 6, 1, 64)
    cond = dict(cond_z=torch.randn(2, 3), cond_code=torch.ones(2, 3, dtype=torch.long), cond_mask=torch.ones(2, 3))

    mu, aux = model(
        x, condition=cond, num_samples=12, sample_seed=77, fidelity_detached_samples=6
    )
    assert torch.isfinite(mu).all()
    samp_fid = aux['samples_fidelity']
    assert samp_fid.shape == (2, 6, 6, 32)
    torch.testing.assert_close(samp_fid, aux['samples'][:, :6], atol=0.0, rtol=0.0)

    diff_loss = (samp_fid[..., 1:] - samp_fid[..., :-1]).square().mean()
    spec_loss = torch.fft.rfft(samp_fid - samp_fid.mean(dim=-1, keepdim=True), dim=-1, norm='ortho').abs().square().mean()
    (diff_loss + spec_loss).backward()

    # 均值投影与空间协方差投影头均被隔离，仅时序核与条件网络收到梯度
    for p in list(model.cpm_head.out_proj.parameters()) + [
        model.cov_head.factor_proj.weight,
        model.cov_head.factor_proj.bias,
        model.cov_head.diag_proj.weight,
        model.cov_head.diag_proj.bias,
    ]:
        assert p.grad is None or torch.all(p.grad == 0.0)
    for p in (
        model.cov_head.rho_z_logits,
        model.cov_head.freq_z_logits,
        model.cov_head.rho_u_logits,
        model.cov_head.temporal_cond_net[2].weight,
    ):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

    # 首步更新后 temporal_cond_net[2].weight 非零时，采样轨损失可经 spectral_summary 驱动小波频率
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.cov_head.temporal_cond_net[2].weight.fill_(0.05)
    _, aux2 = model(x, condition=cond, num_samples=12, sample_seed=77, fidelity_detached_samples=6)
    samp_fid2 = aux2['samples_fidelity']
    torch.fft.rfft(samp_fid2 - samp_fid2.mean(dim=-1, keepdim=True), dim=-1, norm='ortho').abs().square().mean().backward()
    for p in list(model.cpm_head.out_proj.parameters()) + [
        model.cov_head.factor_proj.weight,
        model.cov_head.diag_proj.weight,
    ]:
        assert p.grad is None or torch.all(p.grad == 0.0)
    assert model.phase_forecast.freq_logits.grad is not None
    assert torch.isfinite(model.phase_forecast.freq_logits.grad).all()
    assert model.phase_forecast.freq_logits.grad.abs().sum() > 0


def test_signed_graph_bias_horizon_gate_causality_and_no_decay():
    torch.manual_seed(2024)
    core = SpatiotemporalLoopCore(dim=16, num_heads=2, num_loops=3, ff_ratio=4, dropout=0.0).eval()
    assert torch.all(core.beta_sign_steps == 0.0)
    assert torch.all(core.graph_horizon_logits == 0.0)

    with torch.no_grad():
        core.beta_sign_steps.normal_(std=0.5)
        core.graph_horizon_logits.normal_(std=0.8)
    z0 = torch.randn(2, 5, 32, 16)
    adj = torch.rand(2, 5, 5) + 0.1
    signed_adj = torch.randn(2, 5, 5).clamp(-1.0, 1.0)
    signed_adj.diagonal(dim1=-2, dim2=-1).zero_()

    out_base = core(z0, adj, signed_adj=signed_adj)
    z0_future = z0.clone()
    z0_future[:, :, 17:, :] += 8.0
    out_future = core(z0_future, adj, signed_adj=signed_adj)
    torch.testing.assert_close(out_base[:, :, :17], out_future[:, :, :17], atol=1e-5, rtol=1e-5)

    model = _small_formal_model(num_rois=6, cov_rank=3)
    x = torch.randn(2, 6, 1, 64)
    tgt = torch.randn(2, 6, 32)
    mask = torch.ones(2, 32)
    cond = dict(cond_z=torch.randn(2, 3), cond_code=torch.ones(2, 3, dtype=torch.long), cond_mask=torch.ones(2, 3))
    mu, aux = model(x, condition=cond, num_samples=12, sample_seed=77, fidelity_detached_samples=6)
    crit = ProbabilisticForecastLoss(load_model_config()['loss'], lambda_loop_ds=0.25)
    loss, stats = crit(
        mu, aux['L'], aux['sigma'], tgt, mask, x[:, :, 0, -1], x[:, :, 0, -32:],
        samples=aux['samples'], samples_fidelity=aux['samples_fidelity'],
        loop_preds=aux['loop_preds'],
    )
    assert torch.isfinite(loss)
    for key in ('loss_freq_short', 'loss_psd_long', 'loss_band_power', 'loss_loop_ds'):
        assert key in stats and torch.isfinite(stats[key])
    loss.backward()

    for block in model.blocks:
        g = block.attn_roi.beta_sign.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    for p in (
        model.cpm_head.loop_core.beta_sign_steps,
        model.cpm_head.loop_core.graph_horizon_logits,
        model.phase_forecast.freq_logits,
        model.cov_head.temporal_cond_net[2].weight,
        model.cov_head.rho_z_logits,
        model.cov_head.freq_z_logits,
    ):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

    args = SimpleNamespace(lr_peak=4e-4, backbone_lr_scale=1.0, cpm_lr_scale=1.0, weight_decay=0.01)
    groups = get_param_groups(model, args)
    no_decay_ids = {id(p) for g in groups if g['weight_decay'] == 0.0 for p in g['params']}
    for block in model.blocks:
        assert id(block.attn_roi.beta_sign) in no_decay_ids
    assert id(model.cpm_head.loop_core.beta_sign_steps) in no_decay_ids
    assert id(model.cpm_head.loop_core.graph_horizon_logits) in no_decay_ids


def test_prob_eval_paired_columns_disambiguated_when_names_match(tmp_path):
    rng = np.random.default_rng(2024)
    n = 6

    def _mock_res(shift: float) -> dict:
        return {
            'subjects': np.array([f'S{i}' for i in range(n)]),
            'subj_inv': np.arange(n),
            'stage_arrays': {'mae': rng.uniform(0.3, 0.8, size=(n, 7)) + shift},
            'net_arrays': {
                'fc64_pcc': rng.uniform(0.7, 0.9, size=n) + shift,
                'dfc_pattern_pcc': rng.uniform(0.2, 0.4, size=n),
                'dfc_variability_ratio': rng.uniform(0.7, 0.9, size=n),
            },
            'prob_h_arrays': {
                k: rng.uniform(0.2, 0.9, size=(n, 32)) + shift
                for k in ('nll', 'energy_score', 'pinball', 'interval_score_90', 'coverage_90', 'width_90')
            },
            'prob_s_arrays': {'variogram_score': rng.uniform(0.1, 0.2, size=n)},
        }

    df = _write_paired_comparison(tmp_path, 'HC', _mock_res(0.05), _mock_res(0.0), 'HC', 'HC')
    assert 'HC_主模型均值' in df.columns and 'HC_对照均值' in df.columns
    assert not np.allclose(df['HC_主模型均值'].to_numpy(), df['HC_对照均值'].to_numpy())


def test_formal_two_stage_resume_and_prob_eval_end_to_end(tmp_path):
    _make_synthetic_dataset(tmp_path, num_rois=6, t_len=110, n_hc=(3, 2, 2), n_mdd=(3, 2, 2))
    common = [
        '--data_root', str(tmp_path),
        '--device', 'cpu',
        '--num_rois', '6',
        '--tfm_dim', '16',
        '--multiscale_channels', '8',
        '--tfm_layers', '2',
        '--tfm_heads', '2',
        '--cpm_layers', '1',
        '--cond_dim', '8',
        '--cond_d_demo', '4',
        '--cond_d_new', '4',
        '--cond_h_delta', '12',
        '--cov_rank', '4',
        '--batch_size', '4',
        '--eval_batch_size', '4',
        '--train_samples_per_subject', '2',
        '--eval_anchors_per_subject', '2',
        '--num_threads', '1',
        '--num_workers', '0',
        '--pin_memory', 'false',
        '--amp', 'false',
        '--checkpoint_dir', str(tmp_path / 'ckpts'),
    ]

    hc_dir = training.main(training.parse_args(common + [
        '--mode', 'pretrain', '--train_epochs', '1', '--name', 'Formal_HC',
    ]))
    cmp_hc_dir = training.main(training.parse_args(common + [
        '--mode', 'pretrain', '--train_epochs', '1', '--name', 'Cmp_HC',
    ]))
    mdd_dir = training.main(training.parse_args(common + [
        '--mode', 'finetune',
        '--pretrained_weight', str(hc_dir / 'pretrain_best.pt'),
        '--freeze_backbone_epochs', '1', '--unfreeze_last_layers', '1',
        '--train_epochs', '2', '--name', 'Formal_MDD',
    ]))
    cmp_mdd_dir = training.main(training.parse_args(common + [
        '--mode', 'finetune',
        '--pretrained_weight', str(cmp_hc_dir / 'pretrain_best.pt'),
        '--freeze_backbone_epochs', '1', '--unfreeze_last_layers', '1',
        '--train_epochs', '1', '--name', 'Cmp_MDD',
    ]))
    training.main(training.parse_args(common + [
        '--mode', 'finetune',
        '--pretrained_weight', str(hc_dir / 'pretrain_best.pt'),
        '--freeze_backbone_epochs', '1', '--unfreeze_last_layers', '1',
        '--train_epochs', '3', '--name', 'Formal_MDD',
        '--resume', str(mdd_dir / 'finetune_state.pt'),
    ]))

    rebuilt, _, _ = load_model_checkpoint(mdd_dir / 'finetune_best.pt', 'cpu')
    assert rebuilt.temporal_kernel == 'complex_ar1'

    tb_mod = pytest.importorskip('tensorboard.backend.event_processing.event_accumulator')
    acc = tb_mod.EventAccumulator(str(mdd_dir / 'tensorboard')).Reload()
    tags = set(acc.Tags().get('scalars', []))
    for expected in (
        'Val/metric_sample_fc64_pcc',
        'Val/cov_freq_z_mean_hz',
        'Val/metric_selection_h32_mean',
        'Val/loop_graph_gate_h1_8',
        'Val/loop_graph_gate_h17_32',
        'Val/graph_beta_sign_abs_mean',
    ):
        assert expected in tags, f'TensorBoard 缺少正式标量 {expected}'

    # 验证拒绝非正式结构参数的 HC→MDD 跨结构迁移
    hc_bundle = torch.load(hc_dir / 'pretrain_best.pt', map_location='cpu', weights_only=False)['config']
    mdd_vals = np.array([
        [1, 20, 12, 1, 12.0, 0, 20.0, 10.0],
        [2, 30, 16, 2, 24.0, 1, 24.0, 14.0],
        [1, 40, 14, 0, 36.0, 2, 18.0, 12.0],
    ], dtype=float)
    mdd_stats = load_inherited_stats(hc_bundle['condition']['stats'], MDD_FIELDS, list(DEMO_GROUP))
    mdd_stats.fit(mdd_vals, np.ones_like(mdd_vals), np.arange(3),
                  only_fields=[s.name for s in MDD_FIELDS if s.name not in DEMO_GROUP])
    mdd_cond_cfg = ConditioningConfig(group='mdd8', arm='cat', d_demo=4, d_new=4, cond_dim=8, h_delta=12)
    mdd_diff = NeuroTwinTFM(
        features=6, context_max=64, patch_len=8, dim=16, num_layers=2, num_heads=2,
        cpm_horizon=32, cpm_layers=1, multiscale_channels=8, cov_rank=4,
        condition_arm='cat', condition_config=mdd_cond_cfg.to_dict(),
        condition_stats_payload=mdd_stats.to_dict(),
        temporal_freq_max_hz=0.10,
    )
    bad_args = SimpleNamespace(**{
        **hc_bundle['args'],
        'mode': 'finetune', 'condition_group': 'mdd8', 'condition_arm': 'cat',
        'temporal_freq_max_hz': 0.10,
    })
    with pytest.raises(ValueError, match='初始化结构不匹配'):
        load_initial_weights(mdd_diff, hc_dir / 'pretrain_best.pt', bad_args)

    eval_out = tmp_path / 'eval_formal'
    summary = evaluate_two_stage_probabilistic(
        hc_ckpt=hc_dir / 'pretrain_best.pt',
        mdd_ckpt=mdd_dir / 'finetune_best.pt',
        compare_hc_ckpt=cmp_hc_dir / 'pretrain_best.pt',
        compare_mdd_ckpt=cmp_mdd_dir / 'finetune_best.pt',
        out_dir=eval_out,
        splits=('test',),
        num_samples=24,
        sample_seed=20261010,
        device='cpu',
        save_arrays=False,
    )
    assert summary['results']['test']['MDD']['temporal_kernel'] == 'complex_ar1'
    assert summary['results']['test']['MDD']['freq_z_mean_hz'] is not None
    cmp_csv = (eval_out / '表格' / '模型对比配对检验_MDD.csv').read_text(encoding='utf-8-sig')
    for col in ('sample_fc64_pcc', 'sample_band_slow4_error', 'sample_psd_shape_pcc_h17_32', 'residual_acf1_error'):
        assert col in cmp_csv
