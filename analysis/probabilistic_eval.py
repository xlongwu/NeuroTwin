# coding=utf-8
"""概率预测变体（分位数回归）的逐时距区间评价（只读推理）。

复用 next_point_eval 的 loader/run_inference/aggregate_columns（被试等权），
对分位数输出 [N,F,H,Q] 计算逐时距：
  coverage（[q0.1,q0.9] 区间覆盖率，名义 0.8）、width（区间宽度）、
  pinball、median_mae、median_spatial_pcc，以及 width 相对 H1 的比值。
写 表格/概率逐时距指标_{split}.csv 与 指标_{split}.json（protocol.model='V2-quantile'，
避开 evaluation_report 的 =='V2' 断言）。核心判定：coverage≈名义且 width 随时距增。

用法（仓库根目录）：
    python -m analysis.probabilistic_eval --ckpt <概率权重.pt> --out_dir <dir> --splits test --device cuda:1
    python -m analysis.probabilistic_eval --config configs/neurotwin_probabilistic.json \
        --mode finetune --out_dir <dir> --splits test --device cuda:1
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import ROOT, load_model_config, load_model_checkpoint
from utils.common import set_seed, split_label

LEVELS = (0.1, 0.5, 0.9)
NOMINAL_COVERAGE = 0.8


def interval_metrics(pred_q, target, mask, levels=LEVELS):
    """pred_q [N,F,H,Q]、target [N,F,H]、mask [N,H] → {metric: [N,H]}。"""
    pred_q = np.asarray(pred_q, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    lo, med, hi = pred_q[..., 0], pred_q[..., 1], pred_q[..., 2]
    covered = ((lo <= target) & (target <= hi)).mean(axis=1)
    width = (hi - lo).mean(axis=1)
    e = target[..., None] - pred_q
    lv = np.asarray(levels, dtype=np.float64).reshape(1, 1, 1, -1)
    pinball = np.maximum(lv * e, (lv - 1.0) * e).mean(axis=(1, 3))
    median_mae = np.abs(med - target).mean(axis=1)
    mc = med - med.mean(axis=1, keepdims=True)
    tc = target - target.mean(axis=1, keepdims=True)
    den = np.sqrt((mc * mc).sum(axis=1) * (tc * tc).sum(axis=1)) + 1e-8
    median_spatial_pcc = (mc * tc).sum(axis=1) / den
    arrays = dict(coverage=covered, width=width, pinball=pinball,
                  median_mae=median_mae, median_spatial_pcc=median_spatial_pcc)
    for arr in arrays.values():
        arr[~mask] = np.nan
    return arrays


def permutation_counts(unsorted):
    """排序前分位通道 [N,F,H,Q] → 各置换的元素计数（长度 Q**Q，可跨批累加）。"""
    a = np.asarray(unsorted)
    if a.ndim != 4 or a.shape[-1] < 2:
        raise ValueError(f'permutation_counts 期望 [N,F,H,Q>=2]，收到 {a.shape}')
    q = a.shape[-1]
    order = np.argsort(a, axis=-1, kind='stable')
    codes = np.zeros(order.shape[:-1], dtype=np.int64)
    for i in range(q):
        codes = codes * q + order[..., i]
    return np.bincount(codes.ravel(), minlength=q ** q)


def decode_permutation(code, q):
    """置换编码 → argsort 置换列表（perm[rank]=head 通道索引）。"""
    perm = []
    for _ in range(q):
        perm.append(int(code % q))
        code //= q
    return perm[::-1]


def quantile_permutation(unsorted):
    """排序前分位通道 [N,F,H,Q] → 众数置换、逸出占比与真中位数通道。

    forward 末尾的 sort 让 head 各索引的分位角色可被训练置换（实测纯概率臂
    排序中位数 100% 来自 head 索引2），故逸出度量不能用固定索引：以
    ``argsort(unsorted,-1)`` 的众数置换定位真中位数通道，escape=1−众数占比。
    """
    a = np.asarray(unsorted)
    if a.ndim != 4 or a.shape[-1] < 2:
        raise ValueError(f'quantile_permutation 期望 [N,F,H,Q>=2]，收到 {a.shape}')
    return summarize_permutation_counts(permutation_counts(a), a.shape[-1])


def summarize_permutation_counts(counts, q):
    """由（可跨批累加的）置换计数给出众数置换、逸出占比与真中位数通道。"""
    counts = np.asarray(counts)
    code = int(counts.argmax())
    perm = decode_permutation(code, q)
    total = int(counts.sum())
    return dict(modal_permutation=perm, escape=1.0 - float(counts.max()) / total,
                median_channel=int(perm[q // 2]), n_elements=total)


def evaluate_probabilistic(ckpt_path, out_dir, splits=('test',), seed=2024, device=None):
    from analysis import next_point_eval as npe
    from main import split_hash
    set_seed(seed)
    device = torch.device(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    model, args, bundle = load_model_checkpoint(ckpt_path, device)
    if not getattr(model, 'probabilistic', False):
        raise ValueError('checkpoint 不是概率变体（probabilistic=False），请用概率训练权重')
    torch.set_num_threads(args.num_threads)
    args.data_root = str(ROOT / args.data_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / '表格').mkdir(exist_ok=True)
    labels = [f'H{i}' for i in range(1, args.cpm_horizon + 1)]
    metrics = ['coverage', 'width', 'pinball', 'median_mae', 'median_spatial_pcc']
    result = {}
    for split in splits:
        loader, _, owner = npe.build_next_point_loader(args, split, condition_bundle=bundle)
        actual = split_hash(owner, args)
        if bundle.get('split_hash') and bundle['split_hash'] != actual:
            raise ValueError('评价被试划分与checkpoint不一致')
        data = npe.run_inference(model, loader, device)
        arrays = interval_metrics(data['pred'], data['target'], data['mask'])
        agg = npe.aggregate_columns(arrays, data['subjects'], labels)
        width_mean = {lab: agg['width'][lab]['mean'] for lab in labels if lab in agg.get('width', {})}
        w1 = width_mean.get('H1')
        csv_path = out_dir / '表格' / f'概率逐时距指标_{split_label(split)}.csv'
        with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['预测范围'] + metrics + ['width_ratio_h1'])
            for lab in labels:
                row = [lab] + [agg.get(m, {}).get(lab, {}).get('mean') for m in metrics]
                row.append(width_mean[lab] / w1 if (w1 and lab in width_mean) else None)
                w.writerow(row)
        payload = dict(protocol=dict(model='V2-quantile', horizon=args.cpm_horizon,
                                     quantiles=list(LEVELS), nominal_coverage=NOMINAL_COVERAGE),
                       checkpoint=dict(path=str(ckpt_path),
                                       sha256=hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest()),
                       split_hash=actual, interval_metrics=agg)
        (out_dir / f'指标_{split_label(split)}.json').write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        result[split] = agg
        cov = agg.get('coverage', {})
        print(f'[{split}] ' + ' '.join(
            f'{lab} cov={cov[lab]["mean"]:.3f}' for lab in ('H1', 'H8', 'H16', 'H32') if lab in cov))
        print(f'[{split}] 表格={csv_path}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', default='')
    parser.add_argument('--config', default='',
                        help='正式配置json（默认 configs/neurotwin.json；概率正式模型用 '
                             'configs/neurotwin_probabilistic.json）')
    parser.add_argument('--mode', choices=['pretrain', 'finetune'], default='finetune')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--splits', default='test')
    parser.add_argument('--device', default='')
    parser.add_argument('--seed', type=int, default=2024)
    ns = parser.parse_args()
    checkpoint = ns.ckpt or str(ROOT / load_model_config(ns.config or None)['weights'][ns.mode]['path'])
    result = evaluate_probabilistic(checkpoint, ns.out_dir, tuple(ns.splits.split(',')),
                                    ns.seed, ns.device)
    print(json.dumps({s: {m: b.get('H32', {}) for m, b in r.items()} for s, r in result.items()},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()