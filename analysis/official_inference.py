"""正式概率方案权重的只读分析入口，沿用 checkpoint 的数据与条件统计量。"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from analysis import next_point_eval as npe
from main import split_hash
from model import (ROOT, build_model, load_model_config, normalize_checkpoint_args,
                   resolve_checkpoint_data_paths, verify_checkpoint_hash)
from utils.condition_schema import file_sha256

OFFICIAL_NAME = '正式概率方案'
CONFIGS = {OFFICIAL_NAME: ROOT / 'configs/neurotwin.json'}
COHORTS = {'HC': 'pretrain', 'MDD': 'finetune'}
ROLES = ('HC', 'MDD')


def _registry() -> dict:
    config = load_model_config(CONFIGS[OFFICIAL_NAME])
    return {OFFICIAL_NAME: {role: config['weights'][mode] for role, mode in COHORTS.items()}}


MODELS = _registry()


def registry_entry(name, role):
    try:
        return MODELS[name][role]
    except KeyError as error:
        raise ValueError(f'未登记的权重：{name}/{role}') from error


def _source_fingerprint() -> str:
    paths = [ROOT / name for name in (
        'configs/neurotwin.json', 'model.py', 'main.py', 'inference_twin.py',
        'analysis/official_inference.py', 'analysis/next_point_eval.py')]
    paths.extend(sorted((ROOT / 'models').glob('*.py')))
    paths.extend(sorted((ROOT / 'train').glob('*.py')))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode('utf-8'))
        digest.update(file_sha256(path).encode('ascii'))
    return digest.hexdigest()


def _evaluation_args(saved: dict, batch_size: int, data_root=None) -> SimpleNamespace:
    args = normalize_checkpoint_args(saved)
    resolve_checkpoint_data_paths(args, data_root=data_root)
    args.num_workers = 0
    args.persistent_workers = False
    args.eval_batch_size = batch_size
    return args


def _checkpoint(name: str, cohort: str):
    if name not in CONFIGS:
        raise ValueError(f'未登记的模型：{name}')
    if cohort not in COHORTS:
        raise ValueError(f'未登记的队列：{cohort}')
    mode = COHORTS[cohort]
    registered = load_model_config(CONFIGS[name])['weights'][mode]
    raw_path = registered.get('path')
    expected_sha256 = registered.get('sha256')
    if not raw_path or not expected_sha256:
        raise FileNotFoundError(f'{name}/{cohort} 正式权重尚未登记')
    path = ROOT / raw_path
    verify_checkpoint_hash(path, expected_sha256)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    return path, registered, payload


def load_official(name: str, cohort: str, device: str, batch_size: int = 16, data_root=None):
    if name not in CONFIGS:
        raise ValueError(f'未登记的模型：{name}')
    if cohort not in COHORTS:
        raise ValueError(f'未登记的队列：{cohort}')
    mode = COHORTS[cohort]
    model, config = build_model(device=device, mode=mode, config_path=CONFIGS[name])
    _, registered, payload = _checkpoint(name, cohort)
    saved = payload['config']
    bundle = saved['condition']
    args = _evaluation_args(saved, batch_size, data_root=data_root)
    torch.set_num_threads(args.num_threads)
    identity = {
        '模型': name, '队列': cohort,
        '正式配置': CONFIGS[name].relative_to(ROOT).as_posix(),
        '配置SHA256': file_sha256(CONFIGS[name]),
        '源码指纹': _source_fingerprint(),
        '权重': registered['path'], '权重SHA256': registered['sha256'],
        'arch_version': payload.get('arch_version'), 'best轮次': registered['epoch'],
        '划分哈希': bundle['split_hash'],
        '条件布局哈希': bundle['meta'].get('layout_hash'),
        '条件表SHA256': bundle['meta'].get('merged_sha256'),
        '训练seed': args.seed, '采样seed': args.sampling_seed,
        '历史TR': args.eval_context_length, '预测TR': args.cpm_horizon,
        '每被试锚点数': args.eval_anchors_per_subject,
        '选模协议': config['evaluation_protocol']['primary'],
    }
    return model.eval(), args, bundle, identity


def load_registered(name, role, device, batch_size=32, data_root=None):
    return load_official(name, role, device, batch_size=batch_size, data_root=data_root)


def checked_loader(args, bundle: dict, split: str):
    loader, subjects, owner = npe.build_next_point_loader(args, split, condition_bundle=bundle)
    if split_hash(owner, args) != bundle['split_hash']:
        raise ValueError('分析划分与正式权重条件统计量不一致')
    return loader, subjects, owner


def registered_target_loader(name, role, split, batch_size=32, data_root=None):
    from analysis.interpretability import checked_source

    _, _, payload = _checkpoint(name, role)
    bundle = payload['config']['condition']
    args = _evaluation_args(payload['config'], batch_size, data_root=data_root)
    loader, subjects, owner = checked_loader(args, bundle, split)
    checked_source(args, owner, role)
    return loader, subjects, owner, args, bundle


def cached_inference(model, args, bundle: dict, identity: dict, split: str,
                     device: str, cache_dir: Path) -> dict:
    """缓存只存入调用方的中间产物目录；逐项核对身份后才能复用。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{identity["模型"]}_{identity["队列"]}_{split}'
    array_path, meta_path = cache_dir / f'{stem}.npz', cache_dir / f'{stem}.json'
    protocol = {**identity, 'split': split, '设备': device, 'dtype': 'float32',
                '缓存协议': 'official-probabilistic-v1'}
    if array_path.exists():
        if json.loads(meta_path.read_text(encoding='utf-8')) != protocol:
            raise ValueError(f'缓存身份不一致，请使用新目录：{array_path}')
        with np.load(array_path) as saved:
            return {key: saved[key].copy() for key in saved.files}
    loader, _, _ = checked_loader(args, bundle, split)
    data = npe.run_inference(model, loader, torch.device(device))
    temporary = array_path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **data)
    temporary.replace(array_path)
    meta_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return data
