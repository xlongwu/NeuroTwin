"""去数据增强基准权重的只读登记、身份核验与加载适配层。

仅登记 2026-11-21 的去增强 HC/MDD 权重；不修改 configs/、models/ 或权重文件。
加载时读取 checkpoint 内嵌 config，严格加载 state_dict，并核对 SHA256 与划分哈希。
"""
from pathlib import Path
from types import SimpleNamespace

import torch

from analysis.interpretability import checked_source
from analysis.official_inference import checked_loader
from model import ROOT, build_model_from_args, resolve_checkpoint_data_paths, verify_checkpoint_hash

MODELS = {
    '去增强': {
        'HC': {
            'path': 'checkpoints/去数据增强基准_20261121/HC/pretrain_best.pt',
            'sha256': 'df0469edd591c2fb6da9e45fe4085830a13c75d1c1211504f5f36a5901b27a12',
            'split_hash': '6bd4dba9229bcfb5',
            'epoch': 148,
        },
        'MDD': {
            'path': 'checkpoints/去数据增强基准_20261121/MDD/finetune_best.pt',
            'sha256': '4a73f8295aa25c3597dfd97c80a2a87d4bf26a757ecae4794676902a55cd2ed2',
            'split_hash': '39f1f4f7aa8c501f',
            'epoch': 151,
        },
    },
}
ROLES = ('HC', 'MDD')


def registry_entry(name, role):
    try:
        return MODELS[name][role]
    except KeyError as error:
        raise ValueError(f'未登记的权重：{name}/{role}') from error


def _checkpoint(name, role):
    entry = registry_entry(name, role)
    path = ROOT / entry['path']
    verify_checkpoint_hash(path, entry['sha256'])
    payload = torch.load(path, map_location='cpu', weights_only=True)
    bundle = payload['config']['condition']
    if bundle['split_hash'] != entry['split_hash']:
        raise ValueError(f'{name}/{role} 划分哈希与登记不一致')
    return path, entry, payload, bundle


def _evaluation_args(saved, batch_size, data_root=None):
    args = SimpleNamespace(**saved['args'])
    resolve_checkpoint_data_paths(args, data_root=data_root)
    args.num_workers, args.persistent_workers = 0, False
    args.eval_batch_size = batch_size
    return args


def load_registered(name, role, device, batch_size=32):
    """返回 model, args, condition_bundle, identity。"""
    path, entry, payload, bundle = _checkpoint(name, role)
    args = _evaluation_args(payload['config'], batch_size)
    torch.set_num_threads(args.num_threads)
    model = build_model_from_args(args, torch.device(device), bundle)
    model.load_state_dict(payload['state_dict'], strict=True)
    identity = {
        '模型': name, '队列': role, '权重': entry['path'],
        '权重SHA256': entry['sha256'], 'arch_version': payload.get('arch_version'),
        'best轮次': entry['epoch'], '划分哈希': entry['split_hash'],
        '条件布局哈希': bundle['meta'].get('layout_hash'),
        '条件表SHA256': bundle['meta'].get('merged_sha256'),
        '训练seed': args.seed, '采样seed': args.sampling_seed,
        '历史TR': args.eval_context_length, '预测TR': args.cpm_horizon,
        '每被试锚点数': args.eval_anchors_per_subject,
    }
    return model.eval(), args, bundle, identity


def registered_target_loader(name, role, split, batch_size=32):
    """按目标队列自身登记划分构建评价集；来源权重身份不参与目标划分。"""
    _, _, payload, bundle = _checkpoint(name, role)
    args = _evaluation_args(payload['config'], batch_size)
    loader, subjects, owner = checked_loader(args, bundle, split)
    checked_source(args, owner, role)
    return loader, subjects, owner, args, bundle
