"""基础概率模型双频段删除实验、配对采样及 96 TR Exact DMD。"""
import argparse
from multiprocessing import get_context
from pathlib import Path
import json
import numpy as np
import torch
from analysis.mechanistic_features import (target_loader, load_official, OFFICIAL_NAME,
    ConditionStats, schema_for, mapped_condition, low_rank_gaussian_nll_per_horizon)
from analysis.interpretability import DEFAULT_OUT
from train.forecast_metrics import _pcc


def remove_band(phase, mask):
    """同时删除投影输入、振荡预测与协方差谱摘要对应模态。"""
    captured = []
    def project(module, args):
        modes = args[0].unflatten(-1, (phase.modes, 4)).clone()
        modes[..., mask, :] = 0
        captured.append(modes[..., 0].sum(-1))
        return (modes.flatten(-2),)

    def replace(module, args, outputs):
        features, _, summary = outputs
        p = summary[:, :3*phase.modes].reshape(-1, 3, phase.modes).clone()
        p[..., mask] = 0
        p /= p.sum(-1, keepdim=True).clamp_min(1e-8)
        freq = phase.physical_frequencies_hz() / phase._f_max
        center = (p*freq).sum(-1)
        width = ((p*(freq-center[..., None]).square()).sum(-1)+1e-8).sqrt()
        return features, captured.pop(), torch.cat([p.flatten(1), center, width], -1)
    return phase.feature_proj.register_forward_pre_hook(project), phase.register_forward_hook(replace)


def exact_dmd(series):
    """最大模正频率特征对，去均值后按数值秩截断。"""
    z = series.astype(float)
    z -= z.mean(-1, keepdims=True)
    u, s, vt = np.linalg.svd(z[:, :-1], full_matrices=False)
    k = int((s > s[0]*1e-6).sum())
    eig = np.linalg.eigvals((u[:, :k].T @ z[:, 1:] @ vt[:k].T)/s[:k])
    eig = eig[eig.imag > 1e-8]
    if not eig.size:
        return [np.nan, np.nan]
    mu = eig[np.argmax(abs(eig))]
    return [np.angle(mu)/(4*np.pi), abs(mu)]


def score(pred, aux, target):
    nll, _ = low_rank_gaussian_nll_per_horizon(pred,target,aux['L'],aux['sigma'],per_dim=True)
    def power(x):
        y = x[..., 16:]
        return torch.fft.rfft(y-y.mean(-1,keepdim=True),norm='ortho').abs().square()[...,1:]
    pcc = _pcc(power(aux['samples']),power(target)[:,None])
    pcc = pcc.masked_fill(target[...,16:].std(-1,correction=0)[:,None]<=1e-8,torch.nan)
    return torch.stack([nll.mean(-1),pcc.nanmean(-1).nanmean(-1)],1).cpu().numpy()


@torch.inference_mode()
def run(ns, pool):
    model, args, bundle, identity = load_official(OFFICIAL_NAME, ns.source, ns.device, 32, ns.data_root)
    if ns.device == 'cpu':
        torch.set_num_threads(4)
    table = ConditionStats.from_dict(schema_for(args.condition_group), bundle['stats'])
    phase = model.phase_forecast
    f = phase.physical_frequencies_hz()
    masks = [(f>=.010)&(f<.027),(f>=.027)&(f<=.073)]
    dest = ns.out_dir/'中间产物/小波与几何'/f'{ns.source}权重_{ns.target}'
    dest.mkdir(parents=True, exist_ok=True)
    loader, owner, _, target = target_loader(OFFICIAL_NAME, ns.target, 'test', 32, ns.data_root)
    meta = dict(identity, 目标划分=target['split_hash'], 频率Hz=f.tolist(),
                尺度秒=phase.physical_scales_sec().tolist(), 样本数=24, 条件='仅共享人口学')
    identity_path = dest/'身份.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != meta:
        raise ValueError('权重或协议改变，请另选输出目录')
    identity_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    for i, batch in enumerate(loader):
        path = dest/f'批次_{i:04}.npz'
        if path.exists():
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved['subjects'],batch['subj_id'])
                np.testing.assert_array_equal(saved['cutoff'],batch['cutoff'])
            continue
        x, y = batch['x'].to(ns.device), batch['future'].to(ns.device)
        if not batch['future_mask'].all():
            raise ValueError('锚点不完整')
        cond = mapped_condition(batch['subj_id'],owner.base_dataset.condition_table,table,'仅共享人口学',ns.device)
        def predict():
            return model(x, condition=cond, num_samples=24, sample_seed=20261010)
        pred, aux = predict()
        base = score(pred,aux,y)
        results = {}
        for name, mask in zip(('Slow5','Slow4'),masks):
            handles = remove_band(phase,mask)
            try:
                results[name] = score(*predict(),y)-base
            finally:
                for h in handles:
                    h.remove()
        future = torch.cat([y[:,None],aux['samples']],1).cpu().numpy()
        hist = x[:,:,0].cpu().numpy()
        windows = (np.concatenate((a,b),1) for a,futures in zip(hist,future) for b in futures)
        dmd = np.asarray(pool.map(exact_dmd,windows,chunksize=10)).reshape(len(x),25,2)
        np.savez(path,subjects=np.asarray(batch['subj_id'],str),cutoff=batch['cutoff'].numpy(),
                 base=base,dmd=dmd,osc=torch.stack([aux['freq_z_hz'],aux['rho_z']],-1).mean(1).cpu().numpy(),**results)
        print(i+1,len(loader),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_root',type=Path,required=True)
    p.add_argument('--out_dir',type=Path,default=DEFAULT_OUT)
    p.add_argument('--source',choices=['HC','MDD'],default='HC')
    p.add_argument('--target',choices=['HC','MDD'],default='HC')
    p.add_argument('--device',default='cpu')
    ns = p.parse_args()
    with get_context('fork').Pool(10) as pool:
        run(ns,pool)
