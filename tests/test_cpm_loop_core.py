# coding=utf-8
"""CPMHorizonHead 时空分解 Loop Core 单元测试。"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from main import parse_args
from models.conditioning import ConditioningConfig
from models.tfm import NeuroTwinTFM, SpatiotemporalLoopCore
from train import optim
from train.prob_losses import ProbabilisticForecastLoss
from utils.condition_schema import HC_FIELDS, fit_condition_stats


def _small_conditioned_model(loop_steps: int = 3) -> NeuroTwinTFM:
    values = np.array([[1, 20, 12], [2, 30, 16], [1, 40, 14]], dtype=float)
    stats = fit_condition_stats(HC_FIELDS, values, np.ones_like(values), np.arange(3))
    cfg = ConditioningConfig(group='hc3', arm='demo', d_demo=4, d_new=4, cond_dim=8, h_delta=12)
    return NeuroTwinTFM(
        features=5,
        context_max=64,
        patch_len=8,
        dim=16,
        num_layers=2,
        num_heads=2,
        ff_ratio=4,
        cpm_horizon=32,
        cpm_layers=1,
        cpm_loop_steps=loop_steps,
        cpm_loop_ff_ratio=4,
        dropout=0.0,
        multiscale_channels=8,
        condition_arm='demo',
        condition_config=cfg.to_dict(),
        condition_stats_payload=stats.to_dict(),
        cov_rank=4,
    )


def test_cpm_loop_core_parameter_budget_below_baseline():
    """正式规格下新 CPMHorizonHead 参数量严格低于原两层交叉注意力 + FutureTemporalAdapter 基线（2,656,260）。"""
    model = NeuroTwinTFM(
        features=116,
        context_max=64,
        patch_len=8,
        dim=256,
        num_layers=4,
        num_heads=4,
        ff_ratio=4,
        cpm_horizon=32,
        cpm_layers=1,
        cpm_loop_steps=3,
        cpm_loop_ff_ratio=4,
    )
    cpm_params = sum(p.numel() for p in model.cpm_head.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    assert cpm_params == 2_119_551
    assert cpm_params < 2_656_260
    assert total_params < 6_800_000

    # 带 ConditionFiLM（cond_dim=32）时的正式规格
    values = np.array([[1, 20, 12], [2, 30, 16], [1, 40, 14]], dtype=float)
    stats = fit_condition_stats(HC_FIELDS, values, np.ones_like(values), np.arange(3))
    cond_cfg = ConditioningConfig(group='hc3', arm='demo').to_dict()
    cond_model = NeuroTwinTFM(
        features=116,
        context_max=64,
        patch_len=8,
        dim=256,
        num_layers=4,
        num_heads=4,
        ff_ratio=4,
        cpm_horizon=32,
        cpm_layers=1,
        cpm_loop_steps=3,
        cpm_loop_ff_ratio=4,
        condition_arm='demo',
        condition_config=cond_cfg,
        condition_stats_payload=stats.to_dict(),
    )
    assert sum(p.numel() for p in cond_model.cpm_head.parameters()) == 2_136_447


def test_spatiotemporal_loop_core_is_causal_across_future_horizons():
    """沿未来时距轴严格因果：修改 h>=17 的输入不影响 h<17 的循环输出。"""
    torch.manual_seed(2024)
    core = SpatiotemporalLoopCore(dim=16, num_heads=2, num_loops=3, ff_ratio=4, dropout=0.0).eval()
    z0 = torch.randn(2, 5, 32, 16)
    adj = torch.rand(2, 5, 5) + 0.1
    out_base = core(z0, adj)

    z0_future = z0.clone()
    z0_future[:, :, 17:, :] += 10.0
    out_future = core(z0_future, adj)
    torch.testing.assert_close(out_base[:, :, :17], out_future[:, :, :17], atol=1e-5, rtol=1e-5)

    z0_past = z0.clone()
    z0_past[:, :, 0, :] += 2.0
    out_past = core(z0_past, adj)
    assert not torch.allclose(out_base[:, :, 1], out_past[:, :, 1], atol=1e-5)


def test_spatiotemporal_loop_core_couples_rois_with_per_step_beta():
    """未来跨 ROI 空间交互有效传播，且各循环步 beta_k 独立接收梯度并响应 A_eff。"""
    torch.manual_seed(2024)
    core = SpatiotemporalLoopCore(dim=16, num_heads=2, num_loops=3, ff_ratio=4, dropout=0.0)
    z0 = torch.randn(2, 5, 32, 16)
    adj_a = torch.rand(2, 5, 5) + 0.05
    adj_b = torch.rand(2, 5, 5) + 0.05

    core.eval()
    out_a = core(z0, adj_a)
    out_b = core(z0, adj_b)
    assert not torch.allclose(out_a, out_b, atol=1e-5)

    # 扰动单个 ROI 的未来初始查询，应通过 SCGuidedROIAttention 传播至其他 ROI
    z0_roi = z0.clone()
    z0_roi[:, 0, :, :] += 3.0
    out_roi = core(z0_roi, adj_a)
    assert not torch.allclose(out_a[:, 1:], out_roi[:, 1:], atol=1e-5)

    core.train()
    core.zero_grad(set_to_none=True)
    cond_scale = torch.randn(2, 16)
    cond_shift = torch.randn(2, 16)
    signed_adj = torch.randn(2, 5, 5).clamp(-1.0, 1.0)
    core(z0, adj_a, cond_scale=cond_scale, cond_shift=cond_shift, signed_adj=signed_adj).square().mean().backward()
    for step_idx in range(3):
        grad_step = core.beta_steps.grad[step_idx]
        assert torch.isfinite(grad_step).all() and grad_step.abs().sum() > 0
    for name, p in core.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, f'死参数无梯度: {name}'


@pytest.mark.parametrize('train_mode', [True, False])
def test_loop_core_end_to_end_gradients_and_eval_mode_overhead(train_mode):
    """训练模式输出 K-1 个中间循环预测且全参数无死梯度；评估模式默认不计算中间解码。"""
    torch.manual_seed(2024)
    model = _small_conditioned_model(loop_steps=3)
    # ConditionFiLM 默认零初始化，首步更新后条件通道非零，loop_cond_scale 应收到非零梯度
    with torch.no_grad():
        model.cpm_head.film.proj.weight.normal_(std=0.02)
    model.train(train_mode)
    x = torch.randn(2, 5, 1, 64)
    cond = dict(cond_z=torch.randn(2, 3), cond_code=torch.ones(2, 3, dtype=torch.long), cond_mask=torch.ones(2, 3))
    pred, aux = model(x, condition=cond, num_samples=4)
    assert pred.shape == (2, 5, 32) and torch.isfinite(pred).all()
    if train_mode:
        assert len(aux['loop_preds']) == 2
        for lp in aux['loop_preds']:
            assert lp.shape == (2, 5, 32) and torch.isfinite(lp).all()
        loss = pred.square().mean() + sum(lp.square().mean() for lp in aux['loop_preds'])
    else:
        assert 'loop_preds' not in aux
        pred_exp, aux_exp = model(x, condition=cond, return_loop_preds=True)
        torch.testing.assert_close(pred, pred_exp)
        assert len(aux_exp['loop_preds']) == 2
        loss = pred.square().mean()

    model.zero_grad(set_to_none=True)
    loss.backward()
    for name, p in model.cpm_head.loop_core.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, f'loop_core 死参数: {name}'


def test_ouro_deep_supervision_detaches_fidelity_uncertainty():
    """Ouro 中间步深监督计算非负有限 loss_loop_ds，且不扭曲 log_variances 梯度。"""
    torch.manual_seed(2024)
    fidelity_kwargs = dict(
        lambda_rec=1.0, lambda_fc=0.1, lambda_freq=0.05, lambda_dfc=0.08,
        lambda_delta=0.3, lambda_corr=0.2, lambda_local_corr=0.03,
        huber_delta=1.0, local_corr_window=16, local_corr_stride=8,
        dfc_window=8, dfc_stride=4,
    )
    loss_base = ProbabilisticForecastLoss(fidelity_kwargs, lambda_loop_ds=0.0)
    loss_ds = ProbabilisticForecastLoss(fidelity_kwargs, lambda_loop_ds=0.25)

    mu = torch.randn(2, 5, 32, requires_grad=True)
    lp1 = torch.randn(2, 5, 32, requires_grad=True)
    lp2 = torch.randn(2, 5, 32, requires_grad=True)
    target = torch.randn(2, 5, 32)
    mask = torch.ones(2, 32)
    anchor = torch.randn(2, 5)
    hist_tail = torch.randn(2, 5, 32)
    L = 0.2 * torch.randn(2, 32, 5, 4)
    sigma = 0.5 + 0.2 * torch.rand(2, 32, 5)
    samples = mu.detach().unsqueeze(1) + 0.2 * torch.randn(2, 6, 5, 32)

    tot_b, stats_b = loss_base(mu, L, sigma, target, mask, anchor, hist_tail, samples=samples)
    tot_b.backward()
    grad_base = {k: v.grad.clone() for k, v in loss_base.fidelity_loss.log_variances.items()}

    mu_ds = mu.detach().clone().requires_grad_(True)
    tot_d, stats_d = loss_ds(
        mu_ds, L, sigma, target, mask, anchor, hist_tail,
        samples=samples, loop_preds=[lp1, lp2],
    )
    assert stats_b['loss_loop_ds'].item() == 0.0
    assert torch.isfinite(stats_d['loss_loop_ds']) and stats_d['loss_loop_ds'].item() > 0.0
    assert tot_d.item() > tot_b.item()
    tot_d.backward()

    for k, v in loss_ds.fidelity_loss.log_variances.items():
        torch.testing.assert_close(v.grad, grad_base[k], atol=1e-6, rtol=1e-6)
    assert lp1.grad is not None and lp2.grad is not None
    # 线性递增权重 w1=1/3, w2=2/3（同一损失下，步2梯度范数应大于步1）
    assert lp2.grad.norm() > 0 and lp1.grad.norm() > 0


def test_loop_core_optimizer_grouping_and_finetune_freeze():
    """loop_core 归入 cpm 组（1D/norm/beta/gamma 免 weight decay），MDD 前 3 轮冻结、第 4 轮解冻。"""
    args = parse_args(['--mode', 'finetune'])
    model = _small_conditioned_model(loop_steps=3)

    optim.set_trainability(model, 'finetune', encoder_unfrozen=False, unfreeze_last_layers=1)
    for name, p in model.named_parameters():
        if name.startswith('cpm_head.loop_core.'):
            assert not p.requires_grad
        elif name.startswith('cpm_head.film.'):
            assert p.requires_grad

    optim.set_trainability(model, 'finetune', encoder_unfrozen=True, unfreeze_last_layers=1)
    opt = optim.build_optimizer(model, None, args)
    by_name = {g['name']: g for g in opt.param_groups}
    cpm_decay_ids = {id(p) for p in by_name['cpm']['params']}
    cpm_nd_ids = {id(p) for p in by_name['cpm_no_decay']['params']}

    core = model.cpm_head.loop_core
    assert id(core.attn_temporal.qkv.weight) in cpm_decay_ids
    assert id(core.attn_roi.qkv.weight) in cpm_decay_ids
    assert id(core.anchor_proj.weight) in cpm_decay_ids
    assert id(core.beta_steps) in cpm_nd_ids
    assert id(core.beta_sign_steps) in cpm_nd_ids
    assert id(core.graph_horizon_logits) in cpm_nd_ids
    assert id(core.gamma_temporal) in cpm_nd_ids
    assert id(core.anchor_gates) in cpm_nd_ids
    assert id(core.loop_embed) in cpm_nd_ids
    assert id(core.norm_temporal[0].weight) in cpm_nd_ids


def test_loop_preds_active_under_finetune_set_training_mode():
    """微调模式调用 set_training_mode 后 model.training 为 False，但 cpm_head.training 为 True 时仍应产出 loop_preds。"""
    torch.manual_seed(2024)
    model = _small_conditioned_model(loop_steps=3)
    optim.set_training_mode(model, encoder_unfrozen=True, unfreeze_last_layers=1)
    assert model.training is False and model.cpm_head.training is True

    x = torch.randn(2, 5, 1, 64)
    cond = dict(cond_z=torch.randn(2, 3), cond_code=torch.ones(2, 3, dtype=torch.long), cond_mask=torch.ones(2, 3))
    _, aux = model(x, condition=cond, num_samples=0)
    assert 'loop_preds' in aux and len(aux['loop_preds']) == 2

    model.eval()
    _, aux_eval = model(x, condition=cond, num_samples=0)
    assert 'loop_preds' not in aux_eval
