"""条件使用量：CPM 头 FiLM 幅度、DeltaE 增量比与完整 H1–32 概率输出改变量。"""
import argparse
import csv
import json
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from model import ROOT, default_data_root
from utils.common import set_seed
from utils.condition_schema import ConditionStats, file_sha256, schema_for

log = logging.getLogger(__name__)
DEFAULT_OUT_JSON = Path('results/条件使用量/条件使用量.json')
DEFAULT_OUT_CSV = Path('results/条件使用量/条件使用量.csv')


def zero_condition(batch_cond: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """c=0：全缺失编码（z=0、code=Unknown(0)、mask=0）。"""
    return {'cond_z': torch.zeros_like(batch_cond['cond_z']),
            'cond_code': torch.zeros_like(batch_cond['cond_code']),
            'cond_mask': torch.zeros_like(batch_cond['cond_mask'])}


def film_norms(model, cond_emb: torch.Tensor) -> Dict[str, float]:
    """条件嵌入 [B, C] → CPM 头 FiLM 的 ‖γ‖/‖β‖（批内均值）。"""
    head = getattr(model, 'cpm_head', None)
    film = getattr(head, 'film', None) if head is not None else None
    if film is None or cond_emb is None:
        return {'cpm_film_gamma': float('nan'), 'cpm_film_beta': float('nan')}
    with torch.no_grad():
        scale, shift = film(cond_emb)
    return {'cpm_film_gamma': float(scale.norm(dim=-1).mean()),
            'cpm_film_beta': float(shift.norm(dim=-1).mean())}


@torch.no_grad()
def run_condition_usage(model, loader, subjects, view, device, batch_size: int, num_workers: int) -> List[dict]:
    """兼容旧版单步口径的逐被试条件使用量计算。"""
    from torch.utils.data import DataLoader
    model.eval()
    acc: Dict[str, Dict[str, list]] = {}
    dl = DataLoader(view, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers))

    def _forward(batch, cond_override=None):
        x = batch['x'].to(device, non_blocking=True)
        cond = None
        if 'cond_z' in batch:
            cond = {'cond_z': batch['cond_z'].to(device, non_blocking=True),
                    'cond_code': batch['cond_code'].to(device, non_blocking=True),
                    'cond_mask': batch['cond_mask'].to(device, non_blocking=True)} if cond_override is None else {
                k: v.to(device, non_blocking=True) for k, v in cond_override.items()}
        aux_prediction, _ = model(x, condition=cond)
        return aux_prediction[:, :, 0].float().cpu().numpy()

    for batch in dl:
        if 'cond_z' not in batch:
            raise ValueError('checkpoint 未启用条件注入（无 cond_z），条件使用量无对象。')
        pred_c = _forward(batch)
        pred_0 = _forward(batch, cond_override=zero_condition(batch))
        true = batch['y'][:, :, 0].float().numpy()
        x_last = batch['x_last'].float().numpy()
        cond_emb = model._prepare_condition(
            {'cond_z': batch['cond_z'].to(device),
             'cond_code': batch['cond_code'].to(device),
             'cond_mask': batch['cond_mask'].to(device)}, None)
        for i, sid in enumerate(batch['subj_id']):
            sid = str(sid)
            if sid not in acc:
                acc[sid] = {'dp': [], 'sig': [], 'mae_c': [], 'mae_0': [],
                            'film': film_norms(model, cond_emb[i:i + 1])}
            e = acc[sid]
            e['dp'].append(float(np.abs(pred_c[i] - pred_0[i]).mean()))
            e['sig'].append(float(np.abs(true[i] - x_last[i]).mean()))
            e['mae_c'].append(float(np.abs(pred_c[i] - true[i]).mean()))
            e['mae_0'].append(float(np.abs(pred_0[i] - true[i]).mean()))
    rows = []
    for sid in [str(s) for s in subjects]:
        if sid not in acc:
            raise ValueError(f'视图中没有被试 {sid} 的锚点。')
        e = acc[sid]
        dp, sig = (float(np.mean(e['dp'])), float(np.mean(e['sig'])))
        rows.append({'subject': sid,
                     'cpm_film_gamma': e['film']['cpm_film_gamma'],
                     'cpm_film_beta': e['film']['cpm_film_beta'],
                     'delta_pred_abs': dp,
                     'delta_pred_relative': dp / sig if sig > 1e-12 else float('nan'),
                     'mae_cond': float(np.mean(e['mae_c'])),
                     'mae_zero_cond': float(np.mean(e['mae_0']))})
    return rows


@contextmanager
def _capture_condition_parts(model):
    """通过临时 forward hook 提取 c_demo 与 DeltaE 增量向量范数。"""
    captured = {'c_demo': None, 'delta_e': None}
    handles = []
    cond_enc = getattr(model, 'conditioner', None)
    if cond_enc is not None:
        if getattr(cond_enc, 'demo', None) is not None:
            def _hook_demo(_m, _in, out):
                captured['c_demo'] = out.detach()
            handles.append(cond_enc.demo.register_forward_hook(_hook_demo))
        if getattr(cond_enc, 'delta', None) is not None:
            def _hook_delta(_m, _in, out):
                captured['delta_e'] = out.detach()
            handles.append(cond_enc.delta.register_forward_hook(_hook_delta))
    try:
        yield captured
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def evaluate_prob_condition_usage(name: str, role: str, split: str, device: str,
                                  batch_size: int, data_root: Path, out_dir: Path,
                                  limit_batches: Optional[int] = None) -> dict:
    """8 锚点完整 H1–32 概率口径 FiLM 与 DeltaE 使用量核查。"""
    from analysis.interpretability import check_metadata
    from analysis.mechanistic_features import mapped_condition
    from analysis.official_inference import load_registered, registered_target_loader
    from main import forecast_batch

    model, args, bundle, identity = load_registered(name, role, device, batch_size, data_root=data_root)
    loader, _, owner, target_args, target_bundle = registered_target_loader(
        name, role, split, batch_size, data_root=data_root)
    stats = ConditionStats.from_dict(schema_for(args.condition_group), bundle['stats'])
    table = owner.base_dataset.condition_table
    torch_device = torch.device(device)
    model.eval()

    folder = out_dir / '中间产物/条件使用量' / f'{name}_{role}_{split}'
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {
        '版本': 3, '模型': name, '队列': role, 'split': split,
        '权重SHA256': identity['权重SHA256'], '划分哈希': target_bundle['split_hash'],
        '条件表SHA256': table.merged_sha256, '代码SHA256': file_sha256(Path(__file__)),
    }
    check_metadata(folder / '身份.json', protocol)

    subj_buf: Dict[str, Dict[str, list]] = {}
    for number, batch in enumerate(loader):
        x, target, mask, _, _ = forecast_batch(batch, torch_device)
        if not torch.all(mask > 0):
            raise ValueError('条件使用量评估需要完整 K64/H32 窗口')
        cond_full = mapped_condition(batch['subj_id'], table, stats, '完整条件_描述性', device)
        cond_demo = mapped_condition(batch['subj_id'], table, stats, '仅共享人口学', device)
        cond_zero = zero_condition(cond_full)

        with _capture_condition_parts(model) as parts:
            mu_full, aux_full = model(x, condition=cond_full)
            c_demo = parts['c_demo']
            delta_e = parts['delta_e']
        mu_demo, aux_demo = model(x, condition=cond_demo)
        mu_zero, aux_zero = model(x, condition=cond_zero)

        cond_emb_full = model._prepare_condition(cond_full, None)
        gamma, beta = model.cpm_head.film(cond_emb_full)
        gamma_n = gamma.norm(dim=-1).float().cpu().numpy()
        beta_n = beta.norm(dim=-1).float().cpu().numpy()
        c_demo_n = c_demo.norm(dim=-1).float().cpu().numpy() if c_demo is not None else np.full(len(x), np.nan)
        delta_e_n = delta_e.norm(dim=-1).float().cpu().numpy() if delta_e is not None else np.zeros(len(x))
        delta_e_ratio = np.where(c_demo_n > 1e-12, delta_e_n / c_demo_n, np.nan)

        sig_scale = (target - x[:, :, 0, -1:]).abs().mean((1, 2)).clamp_min(1e-8)
        L_full, L_demo, L_zero = aux_full['L'], aux_demo['L'], aux_zero['L']
        s_full, s_demo, s_zero = aux_full['sigma'], aux_demo['sigma'], aux_zero['sigma']

        dmu_full_zero_abs = (mu_full - mu_zero).abs().mean((1, 2))
        dmu_full_zero_rel = dmu_full_zero_abs / sig_scale
        dmu_full_demo_abs = (mu_full - mu_demo).abs().mean((1, 2))
        dmu_full_demo_rel = dmu_full_demo_abs / sig_scale
        dL_full_zero_rel = ((L_full - L_zero).flatten(1).norm(dim=-1)
                            / L_full.flatten(1).norm(dim=-1).clamp_min(1e-8))
        ds_full_zero_rel = ((s_full - s_zero).flatten(1).norm(dim=-1)
                            / s_full.flatten(1).norm(dim=-1).clamp_min(1e-8))
        dL_full_demo_rel = ((L_full - L_demo).flatten(1).norm(dim=-1)
                            / L_full.flatten(1).norm(dim=-1).clamp_min(1e-8))
        ds_full_demo_rel = ((s_full - s_demo).flatten(1).norm(dim=-1)
                            / s_full.flatten(1).norm(dim=-1).clamp_min(1e-8))
        rz_full = aux_full['rho_z'].float()
        rz_demo = aux_demo['rho_z'].float()
        rz_zero = aux_zero['rho_z'].float()
        fz_full = aux_full['freq_z_hz'].float()
        fz_demo = aux_demo['freq_z_hz'].float()
        fz_zero = aux_zero['freq_z_hz'].float()
        drz_full_zero = (rz_full - rz_zero).abs().mean(dim=-1)
        dfz_full_zero = (fz_full - fz_zero).abs().mean(dim=-1)
        drz_full_demo = (rz_full - rz_demo).abs().mean(dim=-1)
        dfz_full_demo = (fz_full - fz_demo).abs().mean(dim=-1)

        for i, sid in enumerate(map(str, batch['subj_id'])):
            bucket = subj_buf.setdefault(sid, {
                'gamma': [], 'beta': [], 'c_demo_norm': [], 'delta_e_norm': [], 'delta_e_ratio': [],
                'dmu_full_zero_abs': [], 'dmu_full_zero_rel': [],
                'dmu_full_demo_abs': [], 'dmu_full_demo_rel': [],
                'dL_full_zero_rel': [], 'ds_full_zero_rel': [],
                'dL_full_demo_rel': [], 'ds_full_demo_rel': [],
                'd_rho_z_full_zero_abs': [], 'd_freq_z_full_zero_hz': [],
                'd_rho_z_full_demo_abs': [], 'd_freq_z_full_demo_hz': [],
                'mae_full': [], 'mae_demo': [], 'mae_zero': [],
            })
            bucket['gamma'].append(float(gamma_n[i]))
            bucket['beta'].append(float(beta_n[i]))
            bucket['c_demo_norm'].append(float(c_demo_n[i]))
            bucket['delta_e_norm'].append(float(delta_e_n[i]))
            bucket['delta_e_ratio'].append(float(delta_e_ratio[i]))
            bucket['dmu_full_zero_abs'].append(float(dmu_full_zero_abs[i]))
            bucket['dmu_full_zero_rel'].append(float(dmu_full_zero_rel[i]))
            bucket['dmu_full_demo_abs'].append(float(dmu_full_demo_abs[i]))
            bucket['dmu_full_demo_rel'].append(float(dmu_full_demo_rel[i]))
            bucket['dL_full_zero_rel'].append(float(dL_full_zero_rel[i]))
            bucket['ds_full_zero_rel'].append(float(ds_full_zero_rel[i]))
            bucket['dL_full_demo_rel'].append(float(dL_full_demo_rel[i]))
            bucket['ds_full_demo_rel'].append(float(ds_full_demo_rel[i]))
            bucket['d_rho_z_full_zero_abs'].append(float(drz_full_zero[i]) if drz_full_zero.ndim > 0 else float(drz_full_zero))
            bucket['d_freq_z_full_zero_hz'].append(float(dfz_full_zero[i]) if dfz_full_zero.ndim > 0 else float(dfz_full_zero))
            bucket['d_rho_z_full_demo_abs'].append(float(drz_full_demo[i]) if drz_full_demo.ndim > 0 else float(drz_full_demo))
            bucket['d_freq_z_full_demo_hz'].append(float(dfz_full_demo[i]) if dfz_full_demo.ndim > 0 else float(dfz_full_demo))
            bucket['mae_full'].append(float((mu_full[i] - target[i]).abs().mean()))
            bucket['mae_demo'].append(float((mu_demo[i] - target[i]).abs().mean()))
            bucket['mae_zero'].append(float((mu_zero[i] - target[i]).abs().mean()))

        if limit_batches and number + 1 >= limit_batches:
            break

    subj_rows = []
    for sid, bucket in subj_buf.items():
        subj_rows.append({'subject': sid, **{k: float(np.nanmean(v)) for k, v in bucket.items()}})
    pd.DataFrame(subj_rows).to_csv(folder / '逐被试条件使用量.csv', index=False, encoding='utf-8-sig')

    summary = {}
    for key in ('gamma', 'beta', 'c_demo_norm', 'delta_e_norm', 'delta_e_ratio',
                'dmu_full_zero_abs', 'dmu_full_zero_rel', 'dmu_full_demo_abs', 'dmu_full_demo_rel',
                'dL_full_zero_rel', 'ds_full_zero_rel', 'dL_full_demo_rel', 'ds_full_demo_rel',
                'd_rho_z_full_zero_abs', 'd_freq_z_full_zero_hz',
                'd_rho_z_full_demo_abs', 'd_freq_z_full_demo_hz',
                'mae_full', 'mae_demo', 'mae_zero'):
        vals = np.asarray([r[key] for r in subj_rows], dtype=np.float64)
        ok = np.isfinite(vals)
        summary[key] = {
            'mean': float(vals[ok].mean()) if ok.any() else None,
            'median': float(np.median(vals[ok])) if ok.any() else None,
            'max': float(vals[ok].max()) if ok.any() else None,
            'n_valid': int(ok.sum()),
        }

    del model, loader, owner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rel_med = summary['dmu_full_zero_rel']['median']
    delta_rel_med = summary['dmu_full_demo_rel']['median']
    return {
        '模型': name, '队列': role, 'split': split, '被试数': len(subj_rows),
        '是否冒烟': bool(limit_batches),
        '近零判定_完整对全缺失(<1%)': bool(rel_med is not None and rel_med < 0.01),
        '近零判定_DeltaE对人口学(<1%)': bool(delta_rel_med is not None and delta_rel_med < 0.01),
        'summary': summary,
    }


def main(argv: Optional[List[str]] = None) -> None:
    from analysis.interpretability import dump
    from analysis.official_inference import OFFICIAL_NAME

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--group', default='both', choices=['hc', 'mdd', 'both'])
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--device', default='')
    ap.add_argument('--data_root', type=Path, default=default_data_root())
    ap.add_argument('--out_dir', type=Path, default=ROOT / 'results/正式可解释与病理分析')
    ap.add_argument('--limit_batches', type=int, default=None)
    ns = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    device = ns.device if ns.device else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    out_dir = ns.out_dir.resolve()
    for d in ('表格', '说明', '中间产物'):
        (out_dir / d).mkdir(parents=True, exist_ok=True)
    roles = ['HC', 'MDD'] if ns.group == 'both' else [ns.group.upper()]

    results = []
    table_rows = []
    set_seed(2024)
    for role in roles:
        res = evaluate_prob_condition_usage(
            OFFICIAL_NAME, role, ns.split, device, ns.batch_size,
            ns.data_root, out_dir, limit_batches=ns.limit_batches)
        results.append(res)
        for metric_name, stat in res['summary'].items():
            table_rows.append({
                '模型': OFFICIAL_NAME, '队列': role, 'split': ns.split,
                '被试数': res['被试数'], '指标': metric_name,
                '均值': stat['mean'], '中位数': stat['median'], '最大值': stat['max'],
                '近零_完整对全缺失': res['近零判定_完整对全缺失(<1%)'],
                '近零_DeltaE对人口学': res['近零判定_DeltaE对人口学(<1%)'],
            })
        log.info('[条件使用量] %s/%s | dmu_full_zero_rel=%.5f | dmu_full_demo_rel=%.5f',
                 role, ns.split,
                 res['summary']['dmu_full_zero_rel']['median'] or 0.0,
                 res['summary']['dmu_full_demo_rel']['median'] or 0.0)

    pd.DataFrame(table_rows).to_csv(out_dir / '表格/M1_FiLM条件使用量汇总.csv', index=False, encoding='utf-8-sig')
    dump(out_dir / '说明/M1_FiLM条件使用量核查.json', results)


if __name__ == '__main__':
    main()
