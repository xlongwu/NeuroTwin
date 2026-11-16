# coding=utf-8
"""概率不确定性正式配置：权重身份、按角色训练配方、契约与分位数前向。"""
import hashlib
from types import SimpleNamespace

import pytest
import torch

from model import (MODEL_CONFIG, build_model, config_for_mode, config_value,
                   contract_fields, load_model_config, verify_checkpoint_contract)

PROB_CONFIG = MODEL_CONFIG.parent / 'neurotwin_probabilistic.json'
REGISTERED_SHA256 = {
    'pretrain': '23635d61dc57ad0cb5ebeccab33808b47b9c28b983fdc0ad0a3943648e9dbf33',
    'finetune': 'ed2e24b38c5b94cc67da7c0106421fd59cd0803a0abdf319a48bd95f21b6cca4',
}


def test_probabilistic_config_is_official_and_coexists_with_p0():
    cfg = load_model_config(PROB_CONFIG)
    p0 = load_model_config()
    assert cfg['_meta']['status'] == 'official'
    assert cfg['_meta']['companion_config'] == 'configs/neurotwin.json'
    assert cfg['architecture']['probabilistic'] is True
    assert cfg['architecture']['long_phase_primary'] is False
    assert cfg['architecture']['probabilistic_fidelity'] is True
    # 概率转正不改动 P0 点预测默认身份；损失/增强配方两模型一致。
    assert 'probabilistic' not in p0['architecture']
    assert p0['architecture']['long_phase_primary'] is True
    assert cfg['loss'] == p0['loss'] and cfg['augmentation'] == p0['augmentation']
    assert cfg['training']['checkpoint_dir'] == 'checkpoints/概率分段保真正式模型_20261116'


ARCHIVED_CONFIG = (MODEL_CONFIG.parent.parent / '废弃方案与文件/configs/archive' /
                   'neurotwin_probabilistic_superseded_20261115.json')


@pytest.mark.skipif(not ARCHIVED_CONFIG.is_file(),
                    reason='纯概率存档配置在本地归档目录（不入库），新克隆环境跳过')
def test_superseded_pure_probabilistic_config_is_archived():
    archived = load_model_config(ARCHIVED_CONFIG)
    assert archived['_meta']['status'] == 'superseded'
    assert archived['_meta']['superseded_by'] == 'configs/neurotwin_probabilistic.json'
    assert archived['weights']['pretrain']['sha256'] == (
        '7e962cedc6656ef39e5411c9ba0e10e61ce5762a7524e6c671f0041c45fc1ecd')


def test_registered_weight_sha256_is_pinned():
    cfg = load_model_config(PROB_CONFIG)
    root = MODEL_CONFIG.parent.parent
    for role, expected in REGISTERED_SHA256.items():
        weight = cfg['weights'][role]
        assert weight['sha256'] == expected and weight['epoch'] == 150
        assert weight['epoch_indexing'] == '1-based'
        path = root / weight['path']
        assert path.is_file(), f'缺少登记权重: {path}'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    assert cfg['weights']['initializer']['path'] == cfg['weights']['pretrain']['path']


def test_training_by_mode_records_from_scratch_hc_recipe():
    cfg = load_model_config(PROB_CONFIG)
    hc = config_for_mode(cfg, 'pretrain')['training']
    mdd = config_for_mode(cfg, 'finetune')['training']
    assert (hc['freeze_backbone_epochs'], hc['unfreeze_last_layers']) == (0, 4)
    assert hc['unfreeze_last_layers'] == cfg['architecture']['tfm_layers']
    assert (mdd['freeze_backbone_epochs'], mdd['unfreeze_last_layers']) == (10, 2)
    p0 = load_model_config()
    assert config_for_mode(p0, 'pretrain') is p0 and config_for_mode(p0, 'finetune') is p0


def _contract_args(cfg, mode, group, arm):
    effective = config_for_mode(cfg, mode)
    return SimpleNamespace(**{name: config_value(effective, path)
                              for path, name in contract_fields(effective)},
                           mode=mode, condition_group=group, condition_arm=arm,
                           augmentation=cfg['augmentation'])


def test_contract_requires_mode_specific_training_recipe():
    cfg = load_model_config(PROB_CONFIG)
    drifted = _contract_args(cfg, 'finetune', 'mdd8', 'cat')
    drifted.mode = 'pretrain'
    drifted.condition_group, drifted.condition_arm = 'hc3', 'demo'
    with pytest.raises(ValueError, match='freeze_backbone_epochs'):
        verify_checkpoint_contract(drifted, cfg)
    verify_checkpoint_contract(_contract_args(cfg, 'pretrain', 'hc3', 'demo'), cfg)


def test_contract_rejects_probabilistic_identity_drift():
    cfg = load_model_config(PROB_CONFIG)
    args = _contract_args(cfg, 'finetune', 'mdd8', 'cat')
    verify_checkpoint_contract(args, cfg)
    args.probabilistic = False
    with pytest.raises(ValueError, match='probabilistic'):
        verify_checkpoint_contract(args, cfg)
    args.probabilistic = True
    args.long_phase_primary = True
    with pytest.raises(ValueError, match='long_phase_primary'):
        verify_checkpoint_contract(args, cfg)
    args.long_phase_primary = False
    args.probabilistic_fidelity = False
    with pytest.raises(ValueError, match='probabilistic_fidelity'):
        verify_checkpoint_contract(args, cfg)


@pytest.mark.parametrize('role', ['pretrain', 'finetune'])
def test_registered_probabilistic_best_strict_load_and_forward(role):
    torch.set_num_threads(1)
    model, cfg = build_model(mode=role, config_path=PROB_CONFIG)
    assert model.probabilistic is True and model.long_phase_primary is False
    assert model.cpm_head.out_proj.weight.shape[0] == 3
    with torch.no_grad():
        prediction, info = model(torch.randn(1, 116, 1, 64), return_tokens=True)
    assert prediction.shape == (1, 116, 32, 3) and torch.isfinite(prediction).all()
    assert (prediction[..., 0] <= prediction[..., 1]).all()
    assert (prediction[..., 1] <= prediction[..., 2]).all()
    assert (prediction[..., 2] > prediction[..., 0]).all()
    assert info['oscillation_pred'].shape == (1, 116, 32)
    assert cfg['weights'][role]['path'].startswith('checkpoints/概率分段保真正式模型_20261116/')