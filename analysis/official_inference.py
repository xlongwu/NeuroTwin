"""当前正式权重的只读分析入口，沿用 checkpoint 的数据与条件统计量。"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from analysis import next_point_eval as npe
from main import split_hash
from model import ROOT, build_model

CONFIGS = {'P0': ROOT / 'configs/neurotwin.json',
           '概率分段保真': ROOT / 'configs/neurotwin_probabilistic.json'}
COHORTS = {'HC': 'pretrain', 'MDD': 'finetune'}


def load_official(name: str, cohort: str, device: str, batch_size: int = 16):
    mode = COHORTS[cohort]
    model, config = build_model(device=device, mode=mode, config_path=CONFIGS[name])
    registered = config['weights'][mode]
    saved = torch.load(ROOT / registered['path'], map_location='cpu', weights_only=True)['config']
    args = SimpleNamespace(**saved['args'])
    args.data_root = str(ROOT / args.data_root)
    args.split_file = str(ROOT / args.split_file)
    args.num_workers = 0
    args.persistent_workers = False
    args.eval_batch_size = batch_size
    torch.set_num_threads(args.num_threads)
    identity = {'模型': name, '队列': cohort, '正式配置': CONFIGS[name].relative_to(ROOT).as_posix(),
                '权重': registered['path'], '权重SHA256': registered['sha256'],
                'best轮次': registered['epoch'], '划分哈希': saved['condition']['split_hash'],
                '训练seed': args.seed, '采样seed': args.sampling_seed,
                '历史TR': args.eval_context_length, '预测TR': args.cpm_horizon,
                '每被试锚点数': args.eval_anchors_per_subject, '运行设备': device}
    return model.eval(), args, saved['condition'], identity


def checked_loader(args, bundle: dict, split: str):
    loader, subjects, owner = npe.build_next_point_loader(args, split, condition_bundle=bundle)
    if split_hash(owner, args) != bundle['split_hash']:
        raise ValueError('分析划分与正式权重条件统计量不一致')
    return loader, subjects, owner


def cached_inference(model, args, bundle: dict, identity: dict, split: str,
                     device: str, cache_dir: Path, *, include_unsorted: bool = False) -> dict:
    """缓存只存入调用方的中间产物目录；逐项核对身份后才能复用。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{identity["模型"]}_{identity["队列"]}_{split}'
    if include_unsorted:
        stem += '_含原始通道'
    array_path, meta_path = cache_dir / f'{stem}.npz', cache_dir / f'{stem}.json'
    protocol = {**identity, 'split': split, '设备': device, 'dtype': 'float32'}
    if include_unsorted:
        protocol['包含排序前通道'] = True
    if array_path.exists():
        if json.loads(meta_path.read_text(encoding='utf-8')) != protocol:
            raise ValueError(f'缓存身份不一致，请使用新目录：{array_path}')
        with np.load(array_path) as saved:
            return {key: saved[key].copy() for key in saved.files}
    loader, _, _ = checked_loader(args, bundle, split)
    chunks = []
    def capture(module, inputs, output):
        chunks.append(output[1]['quantiles_unsorted'].detach().float().cpu().numpy())
    handle = model.register_forward_hook(capture) if include_unsorted else None
    try:
        data = npe.run_inference(model, loader, torch.device(device))
    finally:
        if handle is not None:
            handle.remove()
    if include_unsorted:
        data['unsorted'] = np.concatenate(chunks)
    temporary = array_path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **data)
    temporary.replace(array_path)
    meta_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return data
