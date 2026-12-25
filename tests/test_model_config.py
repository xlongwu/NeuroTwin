"""唯一正式配置（无数据增强两阶段概率预测方案）、权重契约校验及HC→MDD迁移。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model import (MODEL_CONFIG, build_model, build_model_from_args, config_for_mode,
                   config_value, contract_fields, load_model_config, verify_checkpoint_contract)
from models.conditioning import ConditioningConfig
from models.phase_forecast import LocalGlobalPhaseForecast
from models.tfm import NeuroTwinTFM
from train import optim
from utils.condition_schema import DEMO_GROUP, HC_FIELDS, MDD_FIELDS, fit_condition_stats, load_inherited_stats


def test_official_config_is_single_noaug_two_stage_recipe():
    cfg = load_model_config()
    assert MODEL_CONFIG.name == 'neurotwin.json'
    assert sorted(p.name for p in MODEL_CONFIG.parent.glob('*.json')) == ['neurotwin.json']
    assert 'augmentation' not in cfg
    for key in ('probabilistic', 'long_phase_primary', 'use_learnable_freq_basis',
                'multiscale_phase', 'active_dynamic_init', 'local_global_phase', 'future_temporal'):
        assert key not in cfg['architecture']
    for key in ('loss_segmented', 'selection_protocol'):
        assert key not in cfg['training']
        assert key not in cfg['loss']
    assert 'stage' not in cfg['probabilistic'] and 'temporal_ar1' not in cfg['probabilistic']
    assert cfg['_meta']['display_name'] == '无数据增强两阶段概率预测方案'
    assert cfg['architecture']['context_min'] == cfg['architecture']['context_max'] == 64
    assert cfg['architecture']['cpm_horizon'] == 32
    assert cfg['architecture']['cpm_layers'] == 1
    assert cfg['architecture']['cpm_loop_steps'] == 3
    assert cfg['architecture']['cpm_loop_ff_ratio'] == 4
    assert cfg['probabilistic'] == dict(
        cov_rank=8, max_rho=0.98, min_sigma=0.001,
        num_samples=24, sample_seed=20261010, lambda_fidelity=1.0, lambda_nll=0.5,
        lambda_es=1.0, lambda_vs=1.0, vs_order=0.5, lambda_loop_ds=0.25,
        temporal_freq_max_hz=0.15, sample_fidelity_count=6,
    )
    assert cfg['training']['batch_size'] == 64
    assert cfg['training']['ema_decay'] == .99
    assert sorted(cfg['training_by_mode']) == ['finetune', 'pretrain']
    assert cfg['training_by_mode']['pretrain']['backbone_lr_scale'] == 1.0
    assert cfg['training_by_mode']['pretrain']['cpm_lr_scale'] == 1.0
    assert cfg['training_by_mode']['pretrain']['freeze_backbone_epochs'] == 0
    assert cfg['training_by_mode']['finetune']['train_epochs'] == 40
    assert cfg['training_by_mode']['finetune']['backbone_lr_scale'] == .15
    assert cfg['training_by_mode']['finetune']['cpm_lr_scale'] == .2
    assert cfg['training_by_mode']['finetune']['unfreeze_last_layers'] == 2
    assert cfg['training_by_mode']['finetune']['patience'] == 40
    assert sorted(cfg['weights']) == ['finetune', 'pretrain']
    assert cfg['loss'] == dict(lambda_rec=1., lambda_fc=.1, lambda_freq=.05, lambda_dfc=.08,
                               lambda_delta=.3, lambda_corr=.2, lambda_local_corr=.03,
                               huber_delta=1., local_corr_window=16, local_corr_stride=8,
                               dfc_window=8, dfc_stride=4, delta_far_floor=0.05)


def test_registered_weight_metadata():
    cfg = load_model_config()
    expected = {
        'pretrain': ('checkpoints/正式概率方案/HC/pretrain_best.pt',
                     '32d1abcf148219fdb7bafe27246417dee8cd35cd93d8f0ab3bcda2ab3ecb844a', 60),
        'finetune': ('checkpoints/正式概率方案/MDD/finetune_best.pt',
                     '6405dcb4e0323863603919bf5eea52e55e1352cfe7c76267c85772070bca0072', 40),
    }
    for mode, (path, sha256, epoch) in expected.items():
        weight = cfg['weights'][mode]
        assert weight['path'] == path
        assert weight['sha256'] == sha256
        assert int(sha256, 16) >= 0
        assert weight['epoch'] == epoch
        assert weight['epoch_indexing'] == '1-based'


def test_contract_rejects_loss_and_probabilistic_drift():
    cfg = load_model_config()
    mode_cfg = config_for_mode(cfg, 'finetune')
    base = {name: config_value(mode_cfg, path) for path, name in contract_fields(mode_cfg)}
    args = SimpleNamespace(**base, mode='finetune', condition_group='mdd8', condition_arm='cat')
    verify_checkpoint_contract(args, cfg)

    drifted = SimpleNamespace(**vars(args))
    drifted.lambda_delta = .25
    with pytest.raises(ValueError, match='lambda_delta'):
        verify_checkpoint_contract(drifted, cfg)

    drifted_dfc = SimpleNamespace(**vars(args))
    drifted_dfc.lambda_dfc = .02
    with pytest.raises(ValueError, match='lambda_dfc'):
        verify_checkpoint_contract(drifted_dfc, cfg)

    drifted_rank = SimpleNamespace(**vars(args))
    drifted_rank.cov_rank = 4
    with pytest.raises(ValueError, match='cov_rank'):
        verify_checkpoint_contract(drifted_rank, cfg)

    drifted_nll = SimpleNamespace(**vars(args))
    drifted_nll.lambda_nll = 0.1
    with pytest.raises(ValueError, match='lambda_nll'):
        verify_checkpoint_contract(drifted_nll, cfg)

    drifted_samples = SimpleNamespace(**vars(args))
    drifted_samples.num_samples = 8
    with pytest.raises(ValueError, match='num_samples'):
        verify_checkpoint_contract(drifted_samples, cfg)

    drifted_loops = SimpleNamespace(**vars(args))
    drifted_loops.cpm_loop_steps = 2
    with pytest.raises(ValueError, match='cpm_loop_steps'):
        verify_checkpoint_contract(drifted_loops, cfg)

    drifted_ds = SimpleNamespace(**vars(args))
    drifted_ds.lambda_loop_ds = 0.0
    with pytest.raises(ValueError, match='lambda_loop_ds'):
        verify_checkpoint_contract(drifted_ds, cfg)

    drifted_floor = SimpleNamespace(**vars(args))
    drifted_floor.delta_far_floor = 0.25
    with pytest.raises(ValueError, match='delta_far_floor'):
        verify_checkpoint_contract(drifted_floor, cfg)

    drifted_freq = SimpleNamespace(**vars(args))
    drifted_freq.temporal_freq_max_hz = 0.10
    with pytest.raises(ValueError, match='temporal_freq_max_hz'):
        verify_checkpoint_contract(drifted_freq, cfg)

    drifted_fcount = SimpleNamespace(**vars(args))
    drifted_fcount.sample_fidelity_count = 4
    with pytest.raises(ValueError, match='sample_fidelity_count'):
        verify_checkpoint_contract(drifted_fcount, cfg)

    wrong_arm = SimpleNamespace(**vars(args))
    wrong_arm.condition_arm = 'demo'
    with pytest.raises(ValueError, match='condition_arm'):
        verify_checkpoint_contract(wrong_arm, cfg)


def test_checkpoint_strict_load_and_legacy_weight_field(tmp_path):
    torch.set_num_threads(1)
    cfg = load_model_config()
    mode_cfg = config_for_mode(cfg, 'pretrain')
    base = {name: config_value(mode_cfg, path) for path, name in contract_fields(mode_cfg)}
    args = SimpleNamespace(**base, mode='pretrain', condition_group='hc3', condition_arm='demo')
    values = np.array([[1, 20, 12], [2, 30, 16], [1, 40, 14]], dtype=float)
    stats = fit_condition_stats(HC_FIELDS, values, np.ones_like(values), np.arange(3))
    cond_cfg = ConditioningConfig(group='hc3', arm='demo').to_dict()
    bundle = dict(config=cond_cfg, stats=stats.to_dict(), meta={'layout_hash': None})
    model = build_model_from_args(args, torch.device('cpu'), bundle)
    bundle['meta']['layout_hash'] = model.conditioner.layout()['layout_hash']

    ckpt_path = tmp_path / 'probabilistic_hc.pt'
    saved_args = dict(vars(args))
    saved_args['lambda_a3'] = saved_args.pop('lambda_fidelity')
    optim.save_checkpoint(ckpt_path, model, dict(args=saved_args, condition=bundle))

    with pytest.raises(ValueError, match='SHA256'):
        build_model(mode='pretrain', checkpoint_path=ckpt_path, verify_hash=True)

    loaded, loaded_cfg = build_model(mode='pretrain', checkpoint_path=ckpt_path, verify_hash=False)
    cond = dict(cond_z=torch.zeros(1, 3), cond_code=torch.ones(1, 3, dtype=torch.long), cond_mask=torch.ones(1, 3))
    with torch.no_grad():
        prediction, info = loaded(torch.randn(1, 116, 1, 64), condition=cond, return_tokens=True, num_samples=24)
    assert prediction.shape == (1, 116, 32) and torch.isfinite(prediction).all()
    assert info['L'].shape == (1, 32, 116, 8) and info['sigma'].shape == (1, 32, 116)
    assert info['samples'].shape == (1, 24, 116, 32)
    assert isinstance(loaded.phase_forecast, LocalGlobalPhaseForecast)
    assert hasattr(loaded, 'cov_head')
    assert loaded_cfg['_meta']['display_name'] == '无数据增强两阶段概率预测方案'


def test_hc_mdd_transfer_strict_probabilistic_only_and_rejects_missing_params(tmp_path, monkeypatch):
    cfg = load_model_config()
    pre_cfg = config_for_mode(cfg, 'pretrain')
    pre_base = {name: config_value(pre_cfg, path) for path, name in contract_fields(pre_cfg)}
    pre_base.update(num_rois=6, tfm_dim=16, tfm_layers=1, tfm_heads=2, cpm_layers=1,
                    multiscale_channels=8, cov_rank=4, mode='pretrain',
                    condition_group='hc3', condition_arm='demo')
    hc_args = SimpleNamespace(**pre_base)

    hc_vals = np.array([[1, 20, 12], [2, 30, 16], [1, 40, 14]], dtype=float)
    hc_stats = fit_condition_stats(HC_FIELDS, hc_vals, np.ones_like(hc_vals), np.arange(3))
    hc_cond_cfg = ConditioningConfig(group='hc3', arm='demo', d_demo=4, d_new=4, cond_dim=8, h_delta=12)
    hc_bundle = dict(config=hc_cond_cfg.to_dict(), stats=hc_stats.to_dict(), meta={'layout_hash': None})
    hc_model = build_model_from_args(hc_args, 'cpu', hc_bundle)
    hc_bundle['meta']['layout_hash'] = hc_model.conditioner.layout()['layout_hash']
    hc_path = tmp_path / 'probabilistic_hc.pt'
    optim.save_checkpoint(hc_path, hc_model, dict(args=vars(hc_args), condition=hc_bundle))

    mdd_vals = np.array([
        [1, 20, 12, 1, 12.0, 0, 20.0, 10.0],
        [2, 30, 16, 2, 24.0, 1, 24.0, 14.0],
        [1, 40, 14, 0, 36.0, 2, 18.0, 12.0],
    ], dtype=float)
    mdd_stats = load_inherited_stats(hc_stats.to_dict(), MDD_FIELDS, list(DEMO_GROUP))
    mdd_stats.fit(mdd_vals, np.ones_like(mdd_vals), np.arange(3),
                  only_fields=[s.name for s in MDD_FIELDS if s.name not in DEMO_GROUP])
    mdd_cond_cfg = ConditioningConfig(group='mdd8', arm='cat', d_demo=4, d_new=4, cond_dim=8, h_delta=12)
    mdd_bundle = dict(config=mdd_cond_cfg.to_dict(), stats=mdd_stats.to_dict(), meta={'layout_hash': None})
    mdd_args = SimpleNamespace(**{**pre_base, 'mode': 'finetune', 'condition_group': 'mdd8', 'condition_arm': 'cat'})
    mdd_model = build_model_from_args(mdd_args, 'cpu', mdd_bundle)

    report = optim.load_initial_weights(mdd_model, hc_path, mdd_args)
    assert report['new_initialized']
    assert all(k.startswith('conditioner.') for k in report['new_initialized'])

    source = optim.read_checkpoint(hc_path)
    for bad_prefix in ('conditioner.demo.', 'cov_head.'):
        corrupted = {**source, 'state_dict': dict(source['state_dict'])}
        victim = next(k for k in corrupted['state_dict'] if k.startswith(bad_prefix))
        del corrupted['state_dict'][victim]
        monkeypatch.setattr(optim, 'read_checkpoint', lambda _: corrupted)
        if bad_prefix == 'cov_head.':
            with pytest.raises(ValueError):
                optim.load_initial_weights(mdd_model, hc_path, mdd_args)
        else:
            with pytest.raises(ValueError, match='未登记参数'):
                optim.load_initial_weights(mdd_model, hc_path, mdd_args)


def test_incomplete_or_old_structure_checkpoint_is_rejected(tmp_path):
    old_path = tmp_path / 'old_v7.pt'
    torch.save(dict(arch_version=7, state_dict={}, config={}), old_path)
    with pytest.raises(ValueError, match='仅支持当前架构版本权重格式'):
        optim.read_checkpoint(old_path)

    incomplete_path = tmp_path / 'incomplete_v8.pt'
    torch.save(dict(arch_version=8, state_dict={}, config={}), incomplete_path)
    with pytest.raises(ValueError, match='完整正式概率结构'):
        optim.read_checkpoint(incomplete_path)
