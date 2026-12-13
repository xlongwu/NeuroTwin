# coding=utf-8
"""两阶段概率预测测试：Woodbury NLL、AR(1) 协方差、ES/VS 性质、防泄漏迁移与端到端评估。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import main as training
from analysis.prob_eval import evaluate_two_stage_probabilistic
from model import load_model_checkpoint, load_model_config
from models.conditioning import ConditioningConfig
from models.probabilistic import HorizonLowRankCovHead, reparameterized_ar1_sample
from models.tfm import NeuroTwinTFM
from train.optim import read_checkpoint, save_checkpoint
from train.prob_losses import (
    ProbabilisticForecastLoss,
    energy_score_loss,
    low_rank_gaussian_nll,
    low_rank_gaussian_nll_per_horizon,
    variogram_score_components,
    variogram_score_loss,
)
from utils.condition_schema import HC_FIELDS, fit_condition_stats


def _make_synthetic_dataset(
    root: Path,
    *,
    num_rois: int = 6,
    t_len: int = 110,
    n_hc: tuple[int, int, int] = (4, 2, 2),
    n_mdd: tuple[int, int, int] = (4, 2, 2),
    val_test_outlier_age: float | None = None,
) -> dict:
    rng = np.random.default_rng(2024)
    hc_dir = root / 'AAL116_data' / 'Data' / 'HC'
    mdd_dir = root / 'AAL116_data' / 'Data' / 'MDD'
    hc_dir.mkdir(parents=True, exist_ok=True)
    mdd_dir.mkdir(parents=True, exist_ok=True)

    def _build_cohort(prefix: str, counts: tuple[int, int, int], folder: Path):
        n_tr, n_va, n_te = counts
        total = n_tr + n_va + n_te
        ids = [f'{prefix}_{i:03d}' for i in range(total)]
        tr_ids = ids[:n_tr]
        va_ids = ids[n_tr:n_tr + n_va]
        te_ids = ids[n_tr + n_va:]
        rows = []
        for idx, sid in enumerate(ids):
            bold = rng.normal(0.0, 1.0, size=(t_len, num_rois)).astype(np.float32)
            t_ax = np.arange(t_len, dtype=np.float32)[:, None]
            bold += 0.5 * np.sin(2.0 * np.pi * 0.05 * t_ax * 2.0)
            np.savez(folder / f'ROISignals_{sid}.npz', bold=bold)
            is_holdout = sid in va_ids or sid in te_ids
            age = (
                float(val_test_outlier_age)
                if (is_holdout and val_test_outlier_age is not None)
                else float(22 + (idx % 5) * 4)
            )
            edu = (
                -5000.0
                if (is_holdout and val_test_outlier_age is not None)
                else float(12 + (idx % 4))
            )
            row = {'ID': sid, 'Sex': 1 if idx % 2 == 0 else 2, 'Age': age, 'education': edu}
            if prefix == 'MDD':
                row.update({'episode': 1, 'illness': 12.0, 'medication': 1, 'HAMD': 18.0 + idx, 'HAMA': 12.0})
            rows.append(row)
        return {'train': tr_ids, 'val': va_ids, 'test': te_ids}, pd.DataFrame(rows)

    hc_split, hc_df = _build_cohort('HC', n_hc, hc_dir)
    mdd_split, mdd_df = _build_cohort('MDD', n_mdd, mdd_dir)

    hc_df.to_excel(root / 'Rest-meta-MDD-V1V2-Merged-HC.xlsx', index=False)
    mdd_df.to_excel(root / 'Rest-meta-MDD-V1V2-Merged-MDD.xlsx', index=False)

    (root / 'subject_split_pretrain.json').write_text(json.dumps({
        'mode': 'pretrain', 'seed': 2024, 'val_ratio': 0.2, 'test_ratio': 0.2,
        'stratify_bins': 5, 'n_subjects': sum(n_hc), **hc_split,
    }), encoding='utf-8')
    (root / 'subject_split_finetune.json').write_text(json.dumps({
        'mode': 'finetune', 'seed': 2024, 'val_ratio': 0.2, 'test_ratio': 0.2,
        'stratify_bins': 5, 'n_subjects': sum(n_mdd), **mdd_split,
    }), encoding='utf-8')
    return {'hc_split': hc_split, 'mdd_split': mdd_split}


def _small_prob_model(num_rois: int = 6, cov_rank: int = 4) -> NeuroTwinTFM:
    values = np.array([[1, 20, 12], [2, 30, 16], [1, 40, 14]], dtype=float)
    stats = fit_condition_stats(HC_FIELDS, values, np.ones_like(values), np.arange(3))
    cfg = ConditioningConfig(group='hc3', arm='demo', d_demo=4, d_new=4, cond_dim=8, h_delta=12)
    return NeuroTwinTFM(
        features=num_rois, context_max=64, patch_len=8, dim=16, num_layers=1,
        num_heads=2, cpm_horizon=32, cpm_layers=1, dropout=0.0,
        multiscale_channels=8, condition_arm='demo',
        condition_config=cfg.to_dict(), condition_stats_payload=stats.to_dict(),
        cov_rank=cov_rank,
    )


def test_woodbury_nll_matches_multivariate_normal_and_mask_safe():
    torch.manual_seed(2024)
    b, f, h, r = 3, 12, 8, 4
    mu = torch.randn(b, f, h, requires_grad=True)
    target = mu.detach() + 0.8 * torch.randn(b, f, h)
    L = (0.3 * torch.randn(b, h, f, r)).detach().requires_grad_(True)
    sigma = (0.6 + 0.4 * torch.rand(b, h, f)).detach().requires_grad_(True)

    nll_bh, mahal_bh = low_rank_gaussian_nll_per_horizon(mu, target, L, sigma, per_dim=False)
    cov64 = torch.matmul(L.double(), L.double().transpose(-1, -2)) + torch.diag_embed(sigma.double().square())
    mvn64 = torch.distributions.MultivariateNormal(loc=mu.double().transpose(1, 2), covariance_matrix=cov64)
    ref_nll = -mvn64.log_prob(target.double().transpose(1, 2))

    max_diff = float((nll_bh.double() - ref_nll).abs().max())
    assert max_diff < 1e-5, f'Woodbury NLL 与 MultivariateNormal.log_prob 偏差 {max_diff}'
    assert mahal_bh.shape == (b, h)

    mask = torch.ones(b, h)
    mask[0, 3:] = 0.0
    nll_mean = low_rank_gaussian_nll(mu, target, L, sigma, mask=mask, per_dim=False)
    nll_per_dim = low_rank_gaussian_nll(mu, target, L, sigma, mask=mask, per_dim=True)
    torch.testing.assert_close(nll_mean, nll_per_dim * f, atol=1e-5, rtol=1e-5)
    nll_mean.backward()
    for tensor in (mu, L, sigma):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0

    empty = low_rank_gaussian_nll(mu.detach(), target, L.detach(), sigma.detach(), mask=torch.zeros(b, h))
    assert float(empty) == 0.0


def test_ar1_marginal_covariance_and_temporal_degenerate():
    torch.manual_seed(2024)
    b, f, h, r = 2, 5, 10, 3
    head_ar1 = HorizonLowRankCovHead(dim=16, num_rois=f, horizon=h, cov_rank=r)
    with torch.no_grad():
        head_ar1.rho_z_logits.fill_(1.2)
        head_ar1.rho_u_logits.fill_(1.2)

    feat = torch.randn(b, f, h, 16)
    ch_scale = torch.linspace(0.7, 1.5, f).view(1, f).expand(b, f)
    out_ar1 = head_ar1(feat, channel_scale=ch_scale)

    out_unscaled = head_ar1(feat, channel_scale=None)
    torch.testing.assert_close(out_ar1['L'], out_unscaled['L'] * ch_scale[:, None, :, None])
    torch.testing.assert_close(out_ar1['sigma'], out_unscaled['sigma'] * ch_scale[:, None, :])
    assert torch.all((out_ar1['rho_z'] > 0.0) & (out_ar1['rho_z'] < 0.98))

    mu = torch.randn(1, f, h)
    L = out_ar1['L'][:1]
    sig = out_ar1['sigma'][:1]
    samples_ar1 = reparameterized_ar1_sample(
        mu, L, sig, out_ar1['rho_z'][:1], out_ar1['rho_u'], num_samples=6000, seed=12345
    )
    samples_ind = reparameterized_ar1_sample(
        mu, L, sig,
        torch.zeros_like(out_ar1['rho_z'][:1]), torch.zeros_like(out_ar1['rho_u']),
        num_samples=6000, seed=12345,
    )
    sigma_exact = NeuroTwinTFM.covariance_matrices(L, sig)[0]
    for hi in (0, 4, h - 1):
        res_h = samples_ar1[0, :, :, hi] - mu[0, :, hi].unsqueeze(0)
        emp_cov_h = (res_h.T @ res_h) / (res_h.shape[0] - 1)
        assert float((emp_cov_h - sigma_exact[hi]).abs().max()) < 0.08

    e_ar1 = samples_ar1[0] - mu[0].unsqueeze(0)
    e_ind = samples_ind[0] - mu[0].unsqueeze(0)
    lag1_ar1 = float((e_ar1[:, :, :-1] * e_ar1[:, :, 1:]).mean() / e_ar1.var())
    lag1_ind = float((e_ind[:, :, :-1] * e_ind[:, :, 1:]).mean() / e_ind.var())
    assert lag1_ar1 > 0.50 and abs(lag1_ind) < 0.05

    model = _small_prob_model(num_rois=f, cov_rank=r).eval()
    x = torch.randn(2, f, 1, 64)
    s1 = model.sample(x, num_samples=24, seed=20261010)
    s2 = model.sample(x, num_samples=24, seed=20261010)
    s3 = model.sample(x, num_samples=24, seed=999999)
    assert s1.shape == (2, 24, f, 32)
    torch.testing.assert_close(s1, s2)
    assert float((s1 - s3).abs().max()) > 1e-2


def test_es_vs_proper_scoring_properties_and_gradients():
    torch.manual_seed(2024)
    b, s_num, f, h = 128, 24, 6, 4
    mu_true = torch.zeros(b, f, h)
    A = 0.5 * torch.randn(f, f)
    cov_true = A @ A.T + 0.3 * torch.eye(f)
    chol = torch.linalg.cholesky(cov_true)

    def _draw(mean, scale_chol, n_draws):
        z = torch.randn(b, n_draws, h, f)
        return mean.unsqueeze(1) + torch.matmul(z, scale_chol.T).permute(0, 1, 3, 2)

    target = _draw(mu_true, chol, 1).squeeze(1)
    samp_true = _draw(mu_true, chol, s_num)
    samp_shifted = _draw(mu_true + 0.8, chol, s_num)
    samp_narrow = _draw(mu_true, 0.2 * chol, s_num)
    samp_wide = _draw(mu_true, 2.5 * chol, s_num)

    es_true = float(energy_score_loss(samp_true, target))
    assert es_true < float(energy_score_loss(samp_shifted, target))
    assert es_true < float(energy_score_loss(samp_narrow, target))
    assert es_true < float(energy_score_loss(samp_wide, target))

    z_time = torch.zeros(32, 1, h)
    z_time[:, :, 0] = torch.randn(32, 1)
    for t_idx in range(1, h):
        z_time[:, :, t_idx] = 0.9 * z_time[:, :, t_idx - 1] + math.sqrt(1 - 0.81) * torch.randn(32, 1)
    target_corr = z_time.expand(32, f, h) + 0.05 * torch.randn(32, f, h)
    samp_corr = target_corr.unsqueeze(1) + 0.1 * torch.randn(32, s_num, f, h)
    samp_iid = torch.randn(32, s_num, f, h)
    vs_sp_c, vs_tp_c, _, _ = variogram_score_components(samp_corr, target_corr, p=0.5)
    vs_sp_i, vs_tp_i, _, _ = variogram_score_components(samp_iid, target_corr, p=0.5)
    assert float(vs_sp_c) < float(vs_sp_i)
    assert float(vs_tp_c) < float(vs_tp_i)

    identical = target_corr.unsqueeze(1).repeat(1, 4, 1, 1).detach().requires_grad_(True)
    loss_id = energy_score_loss(identical, target_corr) + variogram_score_loss(identical, target_corr)
    loss_id.backward()
    assert torch.isfinite(identical.grad).all()

    model = _small_prob_model(num_rois=f, cov_rank=3)
    x = torch.randn(2, f, 1, 64)
    tgt = torch.randn(2, f, 32)
    mask = torch.ones(2, 32)
    mu, aux = model(x, num_samples=24)
    crit = ProbabilisticForecastLoss(load_model_config()['loss'])
    loss, stats = crit(
        mu, aux['L'], aux['sigma'], tgt, mask, x[:, :, 0, -1], x[:, :, 0, -32:],
        samples=aux['samples'],
    )
    assert torch.isfinite(loss) and stats['loss_es'] > 0 and stats['loss_vs'] > 0
    loss.backward()
    assert model.cov_head.factor_proj.weight.grad.abs().sum() > 0
    assert model.cov_head.diag_proj.weight.grad.abs().sum() > 0
    assert model.cov_head.rho_z_logits.grad.abs().sum() > 0
    assert model.cov_head.rho_u_logits.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_two_stage_zero_leakage_inheritance_and_resume(tmp_path):
    _make_synthetic_dataset(
        tmp_path, num_rois=6, t_len=110, n_hc=(4, 2, 2), n_mdd=(4, 2, 2),
        val_test_outlier_age=9999.0,
    )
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
        '--mode', 'pretrain', '--train_epochs', '1', '--name', 'HC_pretrain',
    ]))
    hc_ckpt = read_checkpoint(hc_dir / 'pretrain_best.pt')
    hc_fields = {f['name']: f for f in hc_ckpt['config']['condition']['stats']['fields']}
    assert 20.0 <= hc_fields['Age']['mu'] <= 45.0
    assert 10.0 <= hc_fields['education']['mu'] <= 20.0
    assert hc_fields['Age']['n_valid'] == 4

    mdd_dir = training.main(training.parse_args(common + [
        '--mode', 'finetune',
        '--pretrained_weight', str(hc_dir / 'pretrain_best.pt'),
        '--freeze_backbone_epochs', '1', '--unfreeze_last_layers', '1',
        '--train_epochs', '2', '--name', 'MDD_finetune',
    ]))
    mdd_ckpt = read_checkpoint(mdd_dir / 'finetune_best.pt')
    mdd_fields = {f['name']: f for f in mdd_ckpt['config']['condition']['stats']['fields']}
    for shared in ('Sex', 'Age', 'education'):
        assert mdd_fields[shared] == hc_fields[shared]
    assert 20.0 <= mdd_fields['Age']['mu'] <= 45.0
    assert mdd_fields['HAMD']['n_valid'] == 4

    resumed = training.main(training.parse_args(common + [
        '--mode', 'finetune',
        '--pretrained_weight', str(hc_dir / 'pretrain_best.pt'),
        '--freeze_backbone_epochs', '1', '--unfreeze_last_layers', '1',
        '--train_epochs', '3', '--name', 'MDD_finetune',
        '--resume', str(mdd_dir / 'finetune_state.pt'),
    ]))
    assert resumed == mdd_dir
    records = [json.loads(line) for line in (mdd_dir / '验证训练记录.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['epoch'] for r in records] == [1, 2, 3]


def test_two_stage_probabilistic_and_prob_eval(tmp_path):
    _make_synthetic_dataset(tmp_path, num_rois=6, t_len=110, n_hc=(3, 2, 2), n_mdd=(3, 2, 2))
    common = [
        '--data_root', str(tmp_path),
        '--device', 'cpu',
        '--num_rois', '6',
        '--tfm_dim', '16',
        '--multiscale_channels', '8',
        '--tfm_layers', '1',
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

    base_hc_dir = training.main(training.parse_args(common + [
        '--mode', 'pretrain', '--train_epochs', '2', '--name', 'Base_HC',
        '--lambda_es', '0.0', '--lambda_vs', '0.0',
    ]))
    base_mdd_dir = training.main(training.parse_args(common + [
        '--mode', 'finetune',
        '--pretrained_weight', str(base_hc_dir / 'pretrain_best.pt'),
        '--freeze_backbone_epochs', '1', '--unfreeze_last_layers', '1',
        '--train_epochs', '2', '--name', 'Base_MDD',
        '--lambda_es', '0.0', '--lambda_vs', '0.0',
    ]))

    hc_dir = training.main(training.parse_args(common + [
        '--mode', 'pretrain', '--train_epochs', '2', '--name', 'HC_pretrain', '--num_samples', '24',
    ]))
    mdd_dir = training.main(training.parse_args(common + [
        '--mode', 'finetune',
        '--pretrained_weight', str(hc_dir / 'pretrain_best.pt'),
        '--freeze_backbone_epochs', '1', '--unfreeze_last_layers', '1',
        '--train_epochs', '2', '--name', 'MDD_finetune', '--num_samples', '24',
    ]))

    # 严格加载重建 + TensorBoard 标量检查
    rebuilt, _, _ = load_model_checkpoint(mdd_dir / 'finetune_best.pt', 'cpu')
    assert rebuilt.cov_rank == 4 and hasattr(rebuilt, 'cov_head')
    tb_mod = pytest.importorskip('tensorboard.backend.event_processing.event_accumulator')
    acc = tb_mod.EventAccumulator(str(mdd_dir / 'tensorboard')).Reload()
    tags = set(acc.Tags().get('scalars', []))
    for expected in ('Train/loss_total', 'Train/loss_nll', 'Train/loss_es', 'Train/loss_vs',
                     'Train/loss_loop_ds',
                     'Val/metric_selection_prob', 'Val/metric_energy_score',
                     'Val/metric_variogram_score'):
        assert expected in tags, f'TensorBoard 缺少标量 {expected}'

    eval_out = tmp_path / 'eval_two_stage'
    summary = evaluate_two_stage_probabilistic(
        hc_ckpt=hc_dir / 'pretrain_best.pt',
        mdd_ckpt=mdd_dir / 'finetune_best.pt',
        compare_hc_ckpt=base_hc_dir / 'pretrain_best.pt',
        compare_mdd_ckpt=base_mdd_dir / 'finetune_best.pt',
        out_dir=eval_out,
        splits=('test',),
        num_samples=24,
        sample_seed=20261010,
        device='cpu',
        save_arrays=False,
    )
    assert summary['protocol']['training_paradigm'] == 'two_stage'
    assert not (eval_out / '中间产物').exists()
    assert (eval_out / '说明' / '概率评估说明.md').is_file()
    pics = list((eval_out / '图片').iterdir())
    assert len(pics) >= 3 and all(p.suffix == '.pdf' for p in pics)
    for q in ('HC', 'MDD'):
        assert (eval_out / '表格' / f'模型对比配对检验_{q}.csv').is_file()
        q_res = summary['results']['test'][q]
        assert math.isfinite(q_res['prob_summary']['coverage_90']['H1_32']['mean'])
        assert math.isfinite(q_res['prob_summary']['energy_score']['H1_32']['mean'])
        assert math.isfinite(q_res['prob_summary']['variogram_score']['H1_32']['mean'])
        assert math.isfinite(q_res['cov_summary_stage']['H1_32']['cov_offdiag_pcc'])
