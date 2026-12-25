# coding=utf-8
"""无数据增强两阶段概率预测方案正式配置的权重身份核对与严格模型加载。"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from models.tfm import NeuroTwinTFM
from train.optim import read_checkpoint

ROOT = Path(__file__).resolve().parent
MODEL_CONFIG = ROOT / 'configs/neurotwin.json'
# 兼容历史配置路径：保留对旧实验配置名的映射，确保历史命令和脚本可复现。
LEGACY_CONFIG_ALIASES = {
    'configs/experiments/neurotwin_v9.json': ROOT / 'configs/experiments/local_osc_calibrated.json',
}
MODEL_ALIASES = dict(features='num_rois',patch_len='tfm_patch_len',dim='tfm_dim',
                     num_layers='tfm_layers',num_heads='tfm_heads',ff_ratio='tfm_ff_ratio',
                     use_revin='norm')


def _resolve_config_path(path=None) -> Path:
    if path is None:
        return MODEL_CONFIG
    p = Path(path)
    if p.exists():
        return p
    norm = p.as_posix().lstrip('./')
    for legacy, target in LEGACY_CONFIG_ALIASES.items():
        if norm == legacy or norm.endswith('/' + legacy):
            return target
    return p


def load_model_config(path=None) -> dict:
    path = _resolve_config_path(path)
    with path.open(encoding='utf-8') as f:
        config = json.load(f)
    base = config.pop('extends', None)
    if base is None:
        return config
    resolved = load_model_config(path.parent / base)
    for section, overrides in config.items():
        resolved[section] = {**resolved.get(section, {}), **overrides}
    return resolved


def default_data_root(config_path=None) -> Path:
    raw=load_model_config(config_path)['data_and_split']['data_root']
    path=Path(raw)
    return path if path.is_absolute() else ROOT/path


def _resolve_existing_path(raw) -> Path:
    path=Path(raw)
    if path.exists():return path
    joined=ROOT/path
    return joined if joined.exists() else joined


def _is_posix_absolute(raw) -> bool:
    return isinstance(raw,(str,Path)) and str(raw).startswith('/')


def resolve_checkpoint_data_paths(args,data_root=None,split_file=None,config_path=None):
    """解析权重元数据中的 data_root/split_file，支持显式覆盖与默认数据目录回退。"""
    if data_root:
        root=Path(data_root)
        if not root.is_absolute() and not root.exists():root=ROOT/root
        args.data_root=str(root)
        if split_file:
            sf=Path(split_file)
            args.split_file=str(sf if sf.is_absolute() or sf.exists() else ROOT/sf)
        elif hasattr(args,'split_file'):
            mode=getattr(args,'mode','')
            name=f'subject_split_{mode}.json' if mode else Path(str(args.split_file)).name
            args.split_file=str(root/name)
        return args

    saved_root=getattr(args,'data_root','')
    resolved_root=_resolve_existing_path(saved_root) if saved_root else default_data_root(config_path)
    migrated=False
    if saved_root and not resolved_root.exists() and _is_posix_absolute(saved_root):
        candidate=default_data_root(config_path)
        if candidate.exists():
            resolved_root=candidate
            migrated=True
    args.data_root=str(resolved_root)

    if split_file:
        sf=Path(split_file)
        args.split_file=str(sf if sf.is_absolute() or sf.exists() else ROOT/sf)
    elif hasattr(args,'split_file') and args.split_file:
        saved_split=str(args.split_file)
        resolved_split=_resolve_existing_path(saved_split)
        if not resolved_split.exists() and (migrated or _is_posix_absolute(saved_split)):
            name=Path(saved_split).name or (
                f'subject_split_{args.mode}.json' if getattr(args,'mode','') else '')
            resolved_split=resolved_root/name if name else resolved_split
        args.split_file=str(resolved_split)
    return args


def config_for_mode(cfg: dict, mode: str) -> dict:
    """展开 training_by_mode，返回对应训练阶段的有效配置。"""
    overrides=cfg.get('training_by_mode',{}).get(mode)
    if not overrides:return cfg
    return {**cfg,'training':{**cfg['training'],**overrides}}


def config_value(cfg: dict, path):
    value=cfg
    for key in path:value=value[key]
    return value


# 核对模型结构、损失与评估协议不变量；批大小、轮数与并发设置不限制跨硬件/数据规模加载。
TRAINING_CONTRACT = ('seed','sampling_seed','cond_dropout_seed',
                    'train_samples_per_subject','random_context','random_cutoff',
                    'eval_context_length','eval_anchors_per_subject')


def contract_fields(cfg):
    return ([(('architecture',k),k) for k in cfg['architecture']]
            + [(('loss',k),k) for k in cfg['loss']]
            + [(('probabilistic',k),k) for k in cfg.get('probabilistic',{})]
            + [(('training',k),k) for k in TRAINING_CONTRACT])


def verify_checkpoint_contract(args,cfg) -> None:
    cfg=config_for_mode(cfg,args.mode)
    mismatches=[]
    for path,key in contract_fields(cfg):
        expected=config_value(cfg,path)
        actual=getattr(args,key,'<missing>')
        if actual!=expected:mismatches.append(f'{key}: checkpoint={actual!r}, config={expected!r}')
    # 跨时距依赖与局域复振子扩展字段在早期基础概率权重中缺省，未配置时按默认值核验。
    for key, default in (('use_lcr', False), ('lambda_pls', 0.0), ('use_local_osc', False)):
        if key not in cfg['probabilistic'] and getattr(args, key, default) != default:
            mismatches.append(f'{key}: checkpoint={getattr(args, key)!r}, config={default!r}')
    expected=cfg['data_and_split']['conditioning'][args.mode]
    for key,val in expected.items():
        if getattr(args,key,None)!=val:mismatches.append(f'{key}: 角色条件不匹配')
    if mismatches:raise ValueError('正式配置与权重不一致:\n'+'\n'.join(mismatches))


def verify_checkpoint_hash(path,expected_sha256):
    actual=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual!=expected_sha256:
        raise ValueError(f'权重 SHA256 不匹配: {path}; expected={expected_sha256}, actual={actual}')


def build_model_from_args(args,device,condition_bundle):
    kwargs={}
    for name,param in inspect.signature(NeuroTwinTFM.__init__).parameters.items():
        if name in ('self','condition_config','condition_stats_payload'):continue
        key=MODEL_ALIASES.get(name,name)
        if hasattr(args,key):kwargs[name]=getattr(args,key)
        elif param.default is inspect.Parameter.empty:raise ValueError(f'缺少模型参数: {key}')
    if condition_bundle:
        kwargs['condition_config']=condition_bundle['config']
        kwargs['condition_stats_payload']=condition_bundle['stats']
    model=NeuroTwinTFM(**kwargs).to(device)
    if condition_bundle:
        expected=condition_bundle['meta'].get('layout_hash')
        if expected and model.conditioner.layout()['layout_hash']!=expected:
            raise ValueError('权重的条件布局与重建模型不一致')
    return model


def normalize_checkpoint_args(saved: dict) -> SimpleNamespace:
    args=SimpleNamespace(**saved['args'])
    # 已登记权重仍序列化旧保真权重字段，仅在加载边界映射到现行语义字段。
    if hasattr(args, 'lambda_a3') and not hasattr(args, 'lambda_fidelity'):
        args.lambda_fidelity = args.lambda_a3
    return args


def load_model_checkpoint(path,device='cpu'):
    payload=read_checkpoint(path)
    args=normalize_checkpoint_args(payload['config'])
    bundle=payload['config']['condition']
    model=build_model_from_args(args,torch.device(device),bundle)
    model.load_state_dict(payload['state_dict'],strict=True)
    return model.eval(),args,bundle


def registered_weight_path(cfg: dict, mode: str) -> Path:
    """获取 configs/neurotwin.json 中登记的完整数据正式权重路径，未登记时明确报错。"""
    weight = cfg['weights'][mode]
    raw = weight.get('path')
    if not raw:
        raise FileNotFoundError(
            f'configs/neurotwin.json 尚未登记 {mode} 完整数据正式权重，请通过 --ckpt 指定权重路径或先完成完整数据训练')
    return ROOT / raw


def build_model(device='cpu',verify_hash=True,mode='finetune',checkpoint_path=None,config_path=None):
    cfg=load_model_config(config_path)
    weight=cfg['weights'][mode]
    path=Path(checkpoint_path) if checkpoint_path is not None else registered_weight_path(cfg,mode)
    if verify_hash:
        expected_sha256=weight.get('sha256')
        if not expected_sha256:
            raise ValueError(
                f'configs/neurotwin.json 尚未登记 {mode} 正式权重 SHA256；校验未登记权重契约请显式传 verify_hash=False 或 --no_verify_hash')
        verify_checkpoint_hash(path,expected_sha256)
    model,args,_=load_model_checkpoint(path,device)
    verify_checkpoint_contract(args,cfg)
    return model,cfg


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['pretrain','finetune'],default='finetune')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--ckpt',default='',help='显式指定权重路径，按正式配置核对结构和（未关闭时）SHA256')
    parser.add_argument('--config',default='',help='配置json（默认 configs/neurotwin.json）')
    parser.add_argument('--no_verify_hash',dest='verify_hash',action='store_false',
                        help='跳过正式配置 SHA256 校验，用于验证尚未登记完整数据正式哈希的本地权重契约')
    parser.set_defaults(verify_hash=True)
    args=parser.parse_args()
    model,cfg=build_model(args.device,verify_hash=args.verify_hash,mode=args.mode,
                          checkpoint_path=args.ckpt or None,config_path=args.config or None)
    label=cfg['_meta']['display_name']
    print(f'[{label}] {args.mode}: {args.ckpt or cfg["weights"][args.mode]["path"]}')
    status='strict load + SHA256 通过' if args.verify_hash else 'strict load + 配置契约通过（未校验正式 SHA256）'
    print(f'[{label}] {status}；参数量={sum(p.numel() for p in model.parameters())}；H={model.cpm_horizon}')


if __name__=='__main__':main()
