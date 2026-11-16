# coding=utf-8
"""概率组合宽度校准：median=P0点预测 + 半宽=概率臂(q90-q10)/2，验证集拟合标量宽度系数。

只读分析：不训练、不改模型/损失/权重。两个**全量正式权重**经 build_model 校验 SHA256 与契约
（P0=configs/neurotwin.json，概率=configs/neurotwin_probabilistic.json）。
两模型各自用自己的训练条件统计量建 loader，组合前逐锚点校验 subjects/target/anchor/mask 一致。

校准口径：在**验证集**上对标量 s 单调二分，使 H17–32 被试等权覆盖率=名义 0.8；
测试集只使用 val 拟合的 s 评价（不偷看测试集）。s 为单标量 → 宽度随时距增宽的形状保持不变。

产物：评价/组合_{队列}.json、表格/组合宽度校准汇总.csv、图片/概率组合宽度校准.pdf、说明/实验总结.md。

用法（仓库根目录）：
    python results/模型优化/概率组合宽度校准_20261115/复现代码/组合宽度校准.py --device cuda:1
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parents[1]

PROB_CONFIG = ROOT / '废弃方案与文件/configs/archive/neurotwin_probabilistic_superseded_20261115.json'
NOMINAL = 0.8
COHORTS = [('HC', 'pretrain'), ('MDD', 'finetune')]
LABELS = [f'H{i}' for i in range(1, 33)]
LONG = list(range(17, 33))
STAGE_KEYS = ['mae', 'temporal_pcc', 'std_ratio', 'psd_shape_pcc', 'fc_pcc']


def _font():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['AR PL UMing CN', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def load_meta(path):
    """只读权重元数据（args/条件统计量）；weights_only=True 不执行对象反序列化钩子。
    权重身份已由 build_model 的 SHA256+契约核对保证。"""
    from types import SimpleNamespace
    payload = torch.load(path, map_location='cpu', weights_only=True)
    return SimpleNamespace(**payload['config']['args']), payload['config']['condition']


def infer(model, args, bundle, split, device):
    from analysis import next_point_eval as npe
    from main import split_hash
    loader, _, owner = npe.build_next_point_loader(args, split, condition_bundle=bundle)
    actual = split_hash(owner, args)
    if bundle.get('split_hash') and bundle['split_hash'] != actual:
        raise ValueError(f'评价被试划分与checkpoint不一致: {split}')
    return npe.run_inference(model, loader, torch.device(device))


def assert_aligned(ref, other):
    if not np.array_equal(ref['subjects'], other['subjects']):
        raise ValueError('两模型被试顺序不一致，无法逐锚点组合')
    for key in ('target', 'anchor'):
        if not np.allclose(ref[key], other[key], atol=1e-6):
            raise ValueError(f'两模型 {key} 不一致，无法逐锚点组合')
    if not np.array_equal(ref['mask'], other['mask']):
        raise ValueError('两模型 mask 不一致，无法逐锚点组合')


def combined(pred_p0, pred_q, scale):
    half = (pred_q[..., 2] - pred_q[..., 0]) / 2.0
    med = pred_p0
    return np.stack([med - scale * half, med, med + scale * half], axis=-1)


def long_coverage(pred_q, target, mask, subjects):
    """H17–32 被试等权平均覆盖率（标量）。"""
    from analysis import next_point_eval as npe
    from analysis.probabilistic_eval import interval_metrics
    cov = interval_metrics(pred_q, target, mask)['coverage']
    agg = npe.aggregate_columns({'coverage': cov}, subjects, LABELS)
    return float(np.mean([agg['coverage'][f'H{h}']['mean'] for h in LONG]))


def fit_scale(pred_p0, pred_q, target, mask, subjects):
    """验证集上单调二分标量 s，使长程被试等权覆盖率=名义。"""
    lo, hi = 0.2, 5.0
    if long_coverage(combined(pred_p0, pred_q, hi), target, mask, subjects) < NOMINAL:
        raise ValueError('s=5.0 仍达不到名义覆盖，请检查区间来源')
    for _ in range(40):
        mid = (lo + hi) / 2
        if long_coverage(combined(pred_p0, pred_q, mid), target, mask, subjects) < NOMINAL:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def interval_block(pred_q, target, mask, subjects):
    from analysis import next_point_eval as npe
    from analysis.probabilistic_eval import interval_metrics
    return npe.aggregate_columns(interval_metrics(pred_q, target, mask), subjects, LABELS)


def stage_block(point, target, mask, anchor, subjects):
    from analysis import next_point_eval as npe
    from train.forecast_metrics import H32_STAGE_LABELS, h32_stage_metrics
    st = {k: v.numpy() for k, v in h32_stage_metrics(
        torch.as_tensor(point), torch.as_tensor(target), torch.as_tensor(mask),
        torch.as_tensor(anchor), include_local=True).items()}
    return npe.aggregate_columns(st, subjects, H32_STAGE_LABELS)


def mean(block, metric, label):
    return block.get(metric, {}).get(label, {}).get('mean', float('nan'))


def stage_mean(block, metric, lo, hi):
    vals = [mean(block, metric, f'H{h}') for h in range(lo, hi + 1)]
    vals = [v for v in vals if v == v]
    return sum(vals) / len(vals) if vals else float('nan')


def main():
    from model import build_model
    from utils.common import set_seed
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--splits', default='val,test')
    parser.add_argument('--skip_eval', action='store_true',
                        help='复用 评价/组合_*.json，仅重生成图片与说明')
    ns = parser.parse_args()
    for sub in ('表格', '图片', '说明', '评价'):
        (EXP / sub).mkdir(parents=True, exist_ok=True)
    if ns.skip_eval:
        payloads = {c: json.loads((EXP / '评价' / f'组合_{c}.json').read_text(encoding='utf-8'))
                    for c, _ in COHORTS}
        write_figure(payloads)
        write_summary(payloads)
        return
    set_seed(2024)
    rows, payloads = [], {}
    for cohort, mode in COHORTS:
        p0_model, p0_cfg = build_model(device=ns.device, mode=mode)
        q_path = ROOT / '废弃方案与文件' / json.loads(PROB_CONFIG.read_text())['weights'][mode]['path']
        q_model, q_cfg = build_model(device=ns.device, mode=mode, config_path=PROB_CONFIG,
                                     checkpoint_path=q_path)
        p0_args, p0_bundle = load_meta(ROOT / p0_cfg['weights'][mode]['path'])
        q_args, q_bundle = load_meta(q_path)
        torch.set_num_threads(q_args.num_threads)
        p0_args.data_root = str(ROOT / p0_args.data_root)
        q_args.data_root = str(ROOT / q_args.data_root)
        data = {}
        for split in ns.splits.split(','):
            a = infer(p0_model, p0_args, p0_bundle, split, ns.device)
            b = infer(q_model, q_args, q_bundle, split, ns.device)
            assert_aligned(a, b)
            data[split] = (a, b)
        val_a, val_b = data['val']
        scale = fit_scale(val_a['pred'], val_b['pred'], val_b['target'], val_b['mask'],
                          val_b['subjects'])
        val_cov = long_coverage(combined(val_a['pred'], val_b['pred'], scale),
                                val_b['target'], val_b['mask'], val_b['subjects'])
        a, b = data['test']
        comb = combined(a['pred'], b['pred'], scale)
        comb_raw = combined(a['pred'], b['pred'], 1.0)
        blocks = dict(
            组合校准=interval_block(comb, b['target'], b['mask'], b['subjects']),
            组合未校准=interval_block(comb_raw, b['target'], b['mask'], b['subjects']),
            纯概率自身=interval_block(b['pred'], b['target'], b['mask'], b['subjects']))
        stages = dict(
            组合_median即P0=stage_block(a['pred'], b['target'], b['mask'], b['anchor'], b['subjects']),
            纯概率_median=stage_block(b['pred'][..., 1], b['target'], b['mask'], b['anchor'],
                                     b['subjects']))
        payload = dict(
            protocol=dict(kind='read_only_combination_with_val_width_calibration',
                          splits=ns.splits.split(','), nominal_coverage=NOMINAL,
                          median_source=p0_cfg['weights'][mode]['path'],
                          width_source=q_cfg['weights'][mode]['path'],
                          median_sha256=p0_cfg['weights'][mode]['sha256'],
                          width_sha256=q_cfg['weights'][mode]['sha256'],
                          calibration='验证集二分标量s使H17–32被试等权覆盖=名义；测试集仅评价',
                          aggregation='per anchor → within subject mean → equal subject mean'),
            scale=scale, val_long_coverage=val_cov,
            interval_metrics=blocks, trajectory_metrics=stages)
        (EXP / '评价' / f'组合_{cohort}.json').write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        payloads[cohort] = payload
        for name, block in blocks.items():
            w1, w32 = mean(block, 'width', 'H1'), mean(block, 'width', 'H32')
            rows.append(dict(队列=cohort, 口径=name, 宽度系数=scale if name == '组合校准' else 1.0,
                             cov_H1=mean(block, 'coverage', 'H1'),
                             cov_H8=mean(block, 'coverage', 'H8'),
                             cov_H16=mean(block, 'coverage', 'H16'),
                             cov_H32=mean(block, 'coverage', 'H32'),
                             cov_H17_32=stage_mean(block, 'coverage', 17, 32),
                             width_H1=w1, width_H32=w32,
                             增宽倍数=w32 / w1 if w1 else float('nan'),
                             medianMAE_H1_8=stage_mean(block, 'median_mae', 1, 8),
                             medianMAE_H17_32=stage_mean(block, 'median_mae', 17, 32)))
        print(f'[{cohort}] s_val={scale:.4f}（val 长程覆盖 {val_cov:.4f}）| '
              f'test 长程覆盖 校准={stage_mean(blocks["组合校准"],"coverage",17,32):.4f} '
              f'未校准={stage_mean(blocks["组合未校准"],"coverage",17,32):.4f} '
              f'纯概率={stage_mean(blocks["纯概率自身"],"coverage",17,32):.4f}', flush=True)
    path = EXP / '表格' / '组合宽度校准汇总.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f'[表格] {path}')
    write_figure(payloads)
    write_summary(payloads)


def write_figure(payloads):
    plt = _font()
    hs = list(range(1, 33))
    fig, axes = plt.subplots(3, 2, figsize=(13, 13))
    for col, (cohort, _) in enumerate(COHORTS):
        p = payloads[cohort]
        ax = axes[0][col]
        for name, color in (('组合校准', 'tab:red'), ('组合未校准', 'tab:orange'),
                            ('纯概率自身', 'tab:blue')):
            block = p['interval_metrics'][name]
            ax.plot(hs, [mean(block, 'coverage', f'H{h}') for h in hs], 'o-', ms=3,
                    color=color, label=name)
        ax.axhline(NOMINAL, color='k', ls=':', lw=1, label=f'名义 {NOMINAL}')
        ax.set_xlabel('预测时距 h (TR)'); ax.set_ylabel('区间覆盖率')
        ax.set_title(f'{cohort} 测试集覆盖率（s={p["scale"]:.3f} 由验证集拟合）')
        ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax = axes[1][col]
        for name, color in (('组合校准', 'tab:red'), ('纯概率自身', 'tab:blue')):
            block = p['interval_metrics'][name]
            ax.plot(hs, [mean(block, 'width', f'H{h}') for h in hs], 'o-', ms=3,
                    color=color, label=name)
        ax.set_xlabel('预测时距 h (TR)'); ax.set_ylabel('平均区间宽度')
        ax.set_title(f'{cohort} 区间宽度随时距变化'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax = axes[2][col]
        metrics = ['std_ratio', 'psd_shape_pcc', 'fc_pcc']
        width = 0.35
        for i, (name, color) in enumerate((('组合_median即P0', 'tab:gray'),
                                           ('纯概率_median', 'tab:blue'))):
            block = p['trajectory_metrics'][name]
            ax.bar(np.arange(len(metrics)) + (i - 0.5) * width,
                   [mean(block, m, 'H17_32') for m in metrics], width, color=color, label=name)
        ax.axhline(1.0, color='k', ls=':', lw=1)
        ax.set_xticks(np.arange(len(metrics)))
        ax.set_xticklabels(['幅值比 std_ratio', 'PSD形状 PCC', 'FC模式 PCC'])
        ax.set_ylabel('H17–32 指标值'); ax.set_title(f'{cohort} 长程统计保真（组合median=P0）')
        ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=8)
    fig.suptitle('概率组合宽度校准：median=P0点预测 + 概率半宽（全量正式权重，测试集）')
    fig.tight_layout()
    path = EXP / '图片' / '概率组合宽度校准.pdf'
    fig.savefig(path)
    plt.close(fig)
    print(f'[图片] {path}')


def write_summary(payloads):
    lines = ['# 概率组合宽度校准：全量正式权重只读验证', '',
             '## 设计', '',
             '- 组合式：`median = P0点预测`，`lo/hi = median ∓ s·(q90−q10)/2`（半宽来自概率正式模型）。',
             '- 统计保真按构造等于 P0（median 就是 P0 输出）；区间宽度形状来自概率模型，标量 s 只整体缩放、不改变增宽趋势。',
             '- 校准：在**验证集**上二分 s 使 H17–32 被试等权覆盖率=名义 0.8；**测试集只评价、不参与拟合**。',
             '- 两权重均经 `build_model` 校验 SHA256 与契约；两模型各用自身训练条件统计量建 loader，'
             '组合前逐锚点校验 subjects/target/anchor/mask 一致。',
             '- 不训练、不改模型/损失/权重/正式配置。', '',
             '## 校准与测试集覆盖（被试等权）', '']
    header = ['队列', 's(验证集拟合)', 'val长程覆盖', 'test长程覆盖 校准', 'test长程覆盖 未校准',
              'test长程覆盖 纯概率', 'test cov H1 校准', 'test cov H32 校准', '增宽倍数 校准']
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))
    for cohort, _ in COHORTS:
        p = payloads[cohort]
        c, u, q = (p['interval_metrics'][k] for k in ('组合校准', '组合未校准', '纯概率自身'))
        lines.append('| ' + ' | '.join([
            cohort, f'{p["scale"]:.4f}', f'{p["val_long_coverage"]:.4f}',
            f'{stage_mean(c,"coverage",17,32):.4f}', f'{stage_mean(u,"coverage",17,32):.4f}',
            f'{stage_mean(q,"coverage",17,32):.4f}', f'{mean(c,"coverage","H1"):.4f}',
            f'{mean(c,"coverage","H32"):.4f}',
            f'{mean(c,"width","H32")/mean(c,"width","H1"):.2f}']) + ' |')
    lines += ['', '## 长程统计保真与点精度（H17–32）', '']
    header = ['队列', '口径', 'MAE', 'TemporalPCC', 'std_ratio', 'PSD形状PCC', 'FC模式PCC']
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))
    for cohort, _ in COHORTS:
        for name, block in payloads[cohort]['trajectory_metrics'].items():
            lines.append('| ' + ' | '.join([cohort, name] + [
                f'{mean(block,m,"H17_32"):.3f}' for m in STAGE_KEYS]) + ' |')
    lines += ['', '## 结论（事实与推断分离）', '']
    for cohort, _ in COHORTS:
        p = payloads[cohort]
        c = p['interval_metrics']['组合校准']
        t = p['trajectory_metrics']['组合_median即P0']
        lines.append(
            f'- {cohort} 事实：s={p["scale"]:.3f} 使验证集长程覆盖={p["val_long_coverage"]:.3f}；'
            f'测试集长程覆盖={stage_mean(c,"coverage",17,32):.3f}（名义 {NOMINAL}），'
            f'增宽 {mean(c,"width","H32")/mean(c,"width","H1"):.2f}×；'
            f'长程 std_ratio={mean(t,"std_ratio","H17_32"):.3f}、'
            f'PSD形状PCC={mean(t,"psd_shape_pcc","H17_32"):.3f}（=P0 水平）。')
    lines += [
        '- 推断：组合 + 验证集标量宽度校准可在**零训练**下同时给出 P0 级长程统计保真与校准的增宽区间，'
        '弥补纯概率臂统计保真不足与融合臂损失口径缺陷两条路线的缺口。',
        '- caveat：median 取 P0 意味着长程逐点 MAE 采用 P0 的口径（振荡以统计保真换逐点精度，高于概率 median）；'
        '标量 s 按队列在验证集拟合，跨队列/跨数据分布需重新拟合；短程 H1 覆盖可能偏离名义（见上表），'
        '如需逐时距校准应另行设计（逐时距系数有过拟合风险）；两模型独立训练，组合未做联合校准。',
        '- 用户决定（2026-11-15）：**不登记**为官方长程不确定性输出协议，保留为已验证的分析配方；'
        '官方概率模型仍输出自身分位数，P0 仍为默认点预测/统计保真模型。'
        '本脚本不自动改动任何正式配置、权重或损失。', '']
    path = EXP / '说明' / '实验总结.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    print(f'[说明] {path}')


if __name__ == '__main__':
    main()