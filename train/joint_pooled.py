"""Train one joint trajectory model from scratch on the fixed HC and MDD splits."""
import argparse
from itertools import chain
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import ConcatDataset

from main import build_data_loader, parse_args as base_args, split_hash
from model import ROOT, build_model_from_args, load_joint_checkpoint
from models.conditioning import ConditioningConfig
from models.joint_forecast import NeuroTwinJoint
from train.joint_forecast import COHORT, MODES, data_identity, encode_split, sha
from train.joint_scratch import JointLoss, train_model
from utils.common import set_seed
from utils.condition_schema import audit_unseen_codes, fit_condition_stats, schema_for
from utils.dataloader import CONDITION_FILE_BY_MODE, load_condition_table


# 关闭全部训练期增强；None 会被 BrainSignalAugmentation 当成空配置并使用默认增强。
AUGMENTATION_OFF = dict(noise_std=0.0, scale_std=0.0, channel_drop_prob=0.0,
                        time_mask_prob=0.0, max_mask_ratio=0.0)


def pooled_condition_stats(root, splits):
    group = 'hc3'
    specs = schema_for(group)
    tables = [load_condition_table(root, CONDITION_FILE_BY_MODE[mode], group) for mode in MODES]
    train_values, train_masks = zip(*(table.align(splits[mode]['train'])
                                     for mode, table in zip(MODES, tables, strict=True)))
    values, masks = np.concatenate(train_values), np.concatenate(train_masks)
    stats = fit_condition_stats(specs, values, masks, np.arange(len(values)))
    for mode, table in zip(MODES, tables, strict=True):
        values, masks = table.align(splits[mode]['val'] + splits[mode]['test'])
        unseen = audit_unseen_codes(specs, stats, values, masks, np.empty(0, dtype=int))
        if unseen:
            raise ValueError(f'{COHORT[mode]} 留出集含联合训练未登记的类别码：{unseen}')
    return stats


def build_components(args, splits):
    stats = pooled_condition_stats(args.data_root, splits)
    saved_args = {}
    owners = []
    for mode in MODES:
        saved = base_args(['--mode', mode, '--data_root', str(args.data_root),
                           '--condition_group', 'hc3', '--condition_arm', 'demo',
                           '--train_epochs', str(args.epochs), '--batch_size', str(args.batch_size),
                           '--eval_batch_size', str(args.cache_batch), '--num_workers', '0',
                           '--cache_in_memory', 'True'])
        saved.init_weight = saved.pretrained_weight = ''
        saved.from_scratch = True
        saved.freeze_backbone_epochs = 0
        saved.unfreeze_last_layers = saved.tfm_layers
        saved.seed = args.seed
        if args.no_augmentation:
            saved.augmentation = dict(AUGMENTATION_OFF)
        saved_args[mode] = saved
        owner = build_data_loader(saved, stats, inherit_all=True)
        for part in ('train', 'val', 'test'):
            actual = getattr(owner, f'get_{part}_subjects')()
            if set(actual) != set(splits[mode][part]):
                raise ValueError(f'{COHORT[mode]} {part} 有效被试与固定划分不一致')
        owners.append(owner)

    saved = saved_args[MODES[0]]
    config = ConditioningConfig(group=saved.condition_group, arm=saved.condition_arm,
                                d_demo=saved.cond_d_demo, d_new=saved.cond_d_new,
                                cond_dim=saved.cond_dim, h_delta=saved.cond_h_delta,
                                delta_style=saved.cond_delta_style, dropout_p=saved.cond_dropout_p,
                                dropout_seed=saved.cond_dropout_seed)
    bundle = dict(config=config.to_dict(), stats=stats.to_dict(), meta=owners[0].get_condition_meta(),
                  cohort_meta={COHORT[mode]: owner.get_condition_meta()
                               for mode, owner in zip(MODES, owners, strict=True)},
                  split_hash={COHORT[mode]: split_hash(owner, saved_args[mode])
                              for mode, owner in zip(MODES, owners, strict=True)})
    backbone = build_model_from_args(saved, 'cpu', bundle)
    if not 0 < args.sketch_width <= backbone.dim or not 0 < args.rank <= backbone.features:
        raise ValueError('读出维度或随机因子秩超出模型维度')
    generator = torch.Generator().manual_seed(args.seed)
    sketch = torch.linalg.qr(torch.randn(backbone.dim, args.sketch_width, generator=generator)).Q
    basis = torch.linalg.qr(torch.randn(backbone.features, args.rank, generator=generator)).Q
    model = NeuroTwinJoint(backbone, sketch, basis, train_backbone=True)
    return model.to(args.device), saved, bundle, owners


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--patience', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=96)
    parser.add_argument('--cache-batch', type=int, default=32)
    parser.add_argument('--sketch-width', type=int, default=16)
    parser.add_argument('--rank', type=int, default=6)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--samples', type=int, default=24)
    parser.add_argument('--no_augmentation', action='store_true',
                        help='关闭 noise/scale/channel_drop/time_mask 全部训练期数据增强')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.cache_batch, args.samples) < 1:
        parser.error('训练预算、batch、patience 与采样数必须为正')
    args.data_root, args.out = args.data_root.resolve(), args.out.resolve()
    torch.set_num_threads(4)
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('当前环境无法连接 CUDA')
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('当前 CUDA 设备不支持训练使用的 bfloat16')
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dataset = {mode: data_identity(args.data_root, mode) for mode in MODES}
    splits = {mode: json.loads((args.data_root / f'subject_split_{mode}.json').read_text(encoding='utf-8'))
              for mode in MODES}
    hc, mdd = ({subject for part in ('train', 'val', 'test') for subject in splits[mode][part]}
               for mode in MODES)
    if hc & mdd:
        raise ValueError('HC 和 MDD 的固定划分含重复被试 ID')
    protocol = dict(training_order=['HC_and_MDD_pooled_random'], initialization='random',
                    validation='pooled_window_mean', conditioning=['Sex', 'Age', 'education'],
                    dataset=dataset, settings={key: val for key, val in vars(args).items()
                                               if key not in ('data_root', 'out')},
                    code={name: sha(ROOT / name) for name in (
                        'train/joint_pooled.py', 'train/joint_scratch.py', 'train/joint_forecast.py',
                        'models/joint_forecast.py', 'models/tfm.py', 'model.py', 'main.py',
                        'configs/neurotwin.json', 'utils/condition_schema.py', 'utils/dataloader.py',
                        'analysis/joint_forecast.py')})
    args.out.mkdir(parents=True, exist_ok=True)
    identity = args.out / '运行协议.json'
    if identity.exists():
        if json.loads(identity.read_text(encoding='utf-8')) != protocol:
            raise ValueError('运行协议变化，请选择新的输出目录')
    else:
        identity.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')

    model, saved, bundle, owners = build_components(args, splits)
    combined = SimpleNamespace(
        train_dataset=ConcatDataset([owner.train_dataset for owner in owners]),
        get_val=lambda: chain.from_iterable(owner.get_val() for owner in owners))
    total = sum(p.numel() for p in model.parameters())
    live = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if live != total:
        raise RuntimeError(f'全模型训练发现被冻结的参数：{total - live}')
    print(f'[初始化] HC+MDD random | trainable={live}/{total} | device={device}', flush=True)
    checkpoint = train_model(model, JointLoss().to(device), saved, bundle, combined, args, protocol)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    if not (args.out / '评价/联合训练评估汇总.json').exists():
        from analysis.joint_forecast import evaluate_training_run

        model, _, _ = load_joint_checkpoint(checkpoint, device)
        cache = args.out / '中间产物'
        cache.mkdir(exist_ok=True)
        epochs = torch.load(checkpoint, map_location='cpu', weights_only=True)['epochs']
        evaluate_training_run(model, owners, args, cache, encode_split, epochs,
                              point_path_label='端到端主干点路径')


if __name__ == '__main__':
    main()
