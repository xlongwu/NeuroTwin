# coding=utf-8
"""汇总概率区间融合振荡统计保真小规模试点：三臂同划分对照（校准 + 长程统计保真）。

三臂均为 10% 子集、P1-B 划分、batch32、150轮、seed2024、staged 选模 best@150：
  P0对照   = 长程P1半自回归_20261114/对照_{HC,MDD}   点预测，long_phase_primary=True
  纯概率   = 长程概率预测_20261114/概率_{HC,MDD}     probabilistic=True，关闭主路径混合
  概率振荡 = 本目录/概率振荡_{HC,MDD}                纯概率 + probabilistic_oscillation=True

概率臂算逐时距 coverage/width/pinball/median_mae，并把 **排序后的 median** 当作点轨迹
算分阶段统计保真（std_ratio/psd_shape_pcc/fc_pcc/temporal_pcc/mae）；P0对照直接算点轨迹。
产出 评价/*/指标_测试集.json、表格/*.csv、图片/概率振荡融合对照.pdf、说明/实验总结.md。

用法（仓库根目录，训练完成后）：
    python results/模型优化/概率振荡融合_20261115/复现代码/汇总概率振荡融合.py --device cuda:1
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

# 以文件方式运行时仓库根不在 sys.path，显式加入以便 import 项目模块。
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

EXP = Path(__file__).resolve().parents[1]
NOMINAL = 0.8
ARMS = [('P0对照', ROOT / 'results/模型优化/长程P1半自回归_20261114', '对照'),
        ('纯概率', ROOT / 'results/模型优化/长程概率预测_20261114', '概率'),
        ('概率振荡', EXP, '概率振荡')]
COHORTS = [('HC', 'base_best.pt'), ('MDD', 'finetuned_best.pt')]
INTERVAL_KEYS = ['coverage', 'width', 'pinball', 'median_mae', 'median_spatial_pcc']
STAGE_KEYS = ['mae', 'temporal_pcc', 'std_ratio', 'psd_shape_pcc', 'fc_pcc', 'fc_mse', 'freq_l1']
STAGES = ['H1_8', 'H9_16', 'H17_32', 'H1_32']


def _font():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['AR PL UMing CN', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def evaluate_arm(ckpt, out_dir, device, seed=2024):
    """单臂测试集推理：区间校准（概率臂）+ 点轨迹分阶段统计保真（全部臂）。"""
    from analysis import next_point_eval as npe
    from analysis.probabilistic_eval import interval_metrics
    from main import split_hash
    from model import load_model_checkpoint
    from train.forecast_metrics import H32_STAGE_LABELS, h32_stage_metrics
    from utils.common import set_seed, split_label

    set_seed(seed)
    device = torch.device(device)
    model, args, bundle = load_model_checkpoint(str(ckpt), device)
    torch.set_num_threads(args.num_threads)
    args.data_root = str(ROOT / args.data_root)
    loader, _, owner = npe.build_next_point_loader(args, 'test', condition_bundle=bundle)
    actual = split_hash(owner, args)
    if bundle.get('split_hash') and bundle['split_hash'] != actual:
        raise ValueError(f'评价被试划分与checkpoint不一致: {ckpt}')
    data = npe.run_inference(model, loader, device)
    pred = data['pred']
    probabilistic = pred.ndim == 4
    # forward 已对分位数排序，索引1即 q0.5；head 原始索引顺序可被训练置换，不可直接用。
    point = pred[..., 1] if probabilistic else pred
    target, mask, anchor = data['target'], data['mask'], data['anchor']
    labels = [f'H{i}' for i in range(1, args.cpm_horizon + 1)]
    stages = {k: v.numpy() for k, v in h32_stage_metrics(
        torch.as_tensor(point), torch.as_tensor(target), torch.as_tensor(mask),
        torch.as_tensor(anchor), include_local=True).items()}
    steps = npe.per_task_head_metrics(point, target, mask, anchor)
    payload = dict(
        protocol=dict(model='V2-quantile' if probabilistic else 'V2', horizon=args.cpm_horizon,
                      split='test', mode=args.mode, tr_seconds=getattr(args, 'tr_seconds', 2.),
                      point_source='median(q0.5)' if probabilistic else 'point',
                      probabilistic_oscillation=bool(getattr(args, 'probabilistic_oscillation', False)),
                      long_phase_primary=bool(getattr(args, 'long_phase_primary', False)),
                      aggregation='per anchor → within subject mean → equal subject mean'),
        checkpoint=dict(path=str(ckpt),
                        sha256=hashlib.sha256(Path(ckpt).read_bytes()).hexdigest(),
                        epoch_1based=None),
        split_hash=actual, n_subjects=int(len(np.unique(data['subjects']))),
        trajectory_metrics=npe.aggregate_columns(stages, data['subjects'], H32_STAGE_LABELS),
        horizon_metrics=npe.aggregate_columns(steps, data['subjects'], labels))
    if probabilistic:
        payload['interval_metrics'] = npe.aggregate_columns(
            interval_metrics(pred, target, mask), data['subjects'], labels)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'指标_{split_label("test")}.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return payload


def _mean(block, metric, label):
    return block.get(metric, {}).get(label, {}).get('mean', float('nan'))


def _stage_mean(block, metric, lo, hi):
    vals = [_mean(block, metric, f'H{h}') for h in range(lo, hi + 1)]
    vals = [v for v in vals if v == v]
    return sum(vals) / len(vals) if vals else float('nan')


def write_tables(root, data):
    labels = [f'H{i}' for i in range(1, 33)]
    path = root / '表格' / '逐时距校准汇总.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['臂', '队列', '预测范围'] + INTERVAL_KEYS + ['width_ratio_h1'])
        for arm, _, _ in ARMS:
            for cohort, _ in COHORTS:
                block = data[arm][cohort].get('interval_metrics')
                if not block:
                    continue
                w1 = _mean(block, 'width', 'H1')
                for lab in labels:
                    row = [arm, cohort, lab] + [_mean(block, m, lab) for m in INTERVAL_KEYS]
                    row.append(_mean(block, 'width', lab) / w1 if w1 else float('nan'))
                    w.writerow(row)
    print(f'[表格] {path}')
    path = root / '表格' / '分阶段统计保真汇总.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['臂', '队列', '点口径', '预测范围'] + STAGE_KEYS)
        for arm, _, _ in ARMS:
            for cohort, _ in COHORTS:
                payload = data[arm][cohort]
                block = payload['trajectory_metrics']
                for lab in STAGES:
                    w.writerow([arm, cohort, payload['protocol']['point_source'], lab]
                               + [_mean(block, m, lab) for m in STAGE_KEYS])
    print(f'[表格] {path}')


def write_figure(root, data, scale):
    plt = _font()
    hs = list(range(1, 33))
    labels = [f'H{h}' for h in hs]
    colors = {'P0对照': 'tab:gray', '纯概率': 'tab:blue', '概率振荡': 'tab:red'}
    fig, axes = plt.subplots(3, 2, figsize=(13, 13))
    for col, (cohort, _) in enumerate(COHORTS):
        ax = axes[0][col]
        for arm, _, _ in ARMS:
            block = data[arm][cohort].get('interval_metrics')
            if block:
                ax.plot(hs, [_mean(block, 'coverage', l) for l in labels], 'o-', ms=3,
                        color=colors[arm], label=arm)
        ax.axhline(NOMINAL, color='k', ls=':', lw=1, label=f'名义 {NOMINAL}')
        ax.set_xlabel('预测时距 h (TR)'); ax.set_ylabel('区间覆盖率')
        ax.set_title(f'{cohort} [q0.1,q0.9] 覆盖率'); ax.set_ylim(0, 1)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax = axes[1][col]
        for arm, _, _ in ARMS:
            block = data[arm][cohort].get('interval_metrics')
            if block:
                ax.plot(hs, [_mean(block, 'width', l) for l in labels], 'o-', ms=3,
                        color=colors[arm], label=arm)
        ax.set_xlabel('预测时距 h (TR)'); ax.set_ylabel('平均区间宽度')
        ax.set_title(f'{cohort} 区间宽度随时距变化'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax = axes[2][col]
        metrics = ['std_ratio', 'psd_shape_pcc', 'fc_pcc']
        width = 0.25
        for i, (arm, _, _) in enumerate(ARMS):
            block = data[arm][cohort]['trajectory_metrics']
            vals = [_mean(block, m, 'H17_32') for m in metrics]
            ax.bar(np.arange(len(metrics)) + (i - 1) * width, vals, width,
                   color=colors[arm], label=arm)
        ax.axhline(1.0, color='k', ls=':', lw=1)
        ax.set_xticks(np.arange(len(metrics)))
        ax.set_xticklabels(['幅值比 std_ratio', 'PSD形状 PCC', 'FC模式 PCC'])
        ax.set_ylabel('H17–32 指标值'); ax.set_title(f'{cohort} 长程统计保真（点口径=median）')
        ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=8)
    fig.suptitle(f'概率区间融合振荡统计保真：{scale}（测试集，被试等权）')
    fig.tight_layout()
    path = root / '图片' / '概率振荡融合对照.pdf'
    fig.savefig(path)
    plt.close(fig)
    print(f'[图片] {path}')


def write_summary(root, data, scale):
    lines = [f'# 概率区间融合振荡统计保真：{scale}总结', '',
             '## 设计', '',
             '- 融合旗标：`--probabilistic True --long_phase_primary False --probabilistic_oscillation True`。',
             '- 机制：振荡作为**共同平移**加到所有分位数，平移量按 P0 的无参 alpha(h) 由 median 计算：'
             '`pred_q + (1-alpha(h))*(osc - median) + gate*osc`。',
             '  故 median 与 P0 的 alpha 混合逐点一致（获得 FFT 振荡锚定），而 q10/q90 同步平移 → '
             '**区间宽度不被 alpha 压缩**（长程覆盖假阴性的根因）。median 参考取 detach，避免两侧分位数梯度耦合。',
             '- 锚定参考必须取**排序后的中位数**：forward 的 sort 使 head 各索引的分位角色可被训练置换'
             '（实测正式概率权重 100% 元素的排序中位数来自 head 索引2），直接用索引1会锚错分位。',
             '- 三臂同数据/划分/batch/轮数/seed（10% 子集、P1-B 划分、batch32、150轮、seed2024、staged best@150），'
             '融合臂与纯概率臂唯一差异就是融合旗标，构成干净消融；P0对照与纯概率臂复用既有同划分权重，未重训。',
             '- 评价双口径：区间校准（coverage/width，名义0.8）+ 长程统计保真（把 median 当点轨迹算 '
             'std_ratio/psd_shape_pcc/fc_pcc）。', '',
             '## 区间校准（测试集，被试等权）', '']
    header = ['臂', '队列', 'cov H1', 'cov H8', 'cov H32', 'cov H17–32',
              'width H1', 'width H32', 'width增宽倍数', 'medianMAE H1–8', 'medianMAE H17–32']
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))
    for arm, _, _ in ARMS:
        for cohort, _ in COHORTS:
            block = data[arm][cohort].get('interval_metrics')
            if not block:
                continue
            w1, w32 = _mean(block, 'width', 'H1'), _mean(block, 'width', 'H32')
            row = [arm, cohort, f'{_mean(block,"coverage","H1"):.3f}',
                   f'{_mean(block,"coverage","H8"):.3f}', f'{_mean(block,"coverage","H32"):.3f}',
                   f'{_stage_mean(block,"coverage",17,32):.3f}',
                   f'{w1:.3f}', f'{w32:.3f}', f'{w32/w1:.2f}' if w1 else 'nan',
                   f'{_stage_mean(block,"median_mae",1,8):.3f}',
                   f'{_stage_mean(block,"median_mae",17,32):.3f}']
            lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', '## 长程统计保真（H17–32，点口径：概率臂=median，P0对照=点预测）', '']
    header = ['臂', '队列', 'std_ratio', 'PSD形状PCC', 'FC模式PCC', 'FC_MSE', 'TemporalPCC', 'MAE']
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))
    for arm, _, _ in ARMS:
        for cohort, _ in COHORTS:
            block = data[arm][cohort]['trajectory_metrics']
            row = [arm, cohort] + [f'{_mean(block,m,"H17_32"):.3f}' for m in
                                   ['std_ratio', 'psd_shape_pcc', 'fc_pcc', 'fc_mse', 'temporal_pcc', 'mae']]
            lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', '## 短程守护（H1–8）', '']
    header = ['臂', '队列', 'MAE', 'TemporalPCC', 'std_ratio', 'PSD形状PCC']
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))
    for arm, _, _ in ARMS:
        for cohort, _ in COHORTS:
            block = data[arm][cohort]['trajectory_metrics']
            row = [arm, cohort] + [f'{_mean(block,m,"H1_8"):.3f}' for m in
                                   ['mae', 'temporal_pcc', 'std_ratio', 'psd_shape_pcc']]
            lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', '## 判定（事实，按上表计算）', '']
    for cohort, _ in COHORTS:
        fus = data['概率振荡'][cohort]
        pure = data['纯概率'][cohort]
        p0 = data['P0对照'][cohort]
        fb, pb = fus.get('interval_metrics', {}), pure.get('interval_metrics', {})
        cov = _stage_mean(fb, 'coverage', 17, 32)
        wf = _mean(fb, 'width', 'H32') / _mean(fb, 'width', 'H1')
        wp = _mean(pb, 'width', 'H32') / _mean(pb, 'width', 'H1')
        ft, pt, p0t = (x['trajectory_metrics'] for x in (fus, pure, p0))
        lines.append(
            f'- {cohort}：长程覆盖 {cov:.3f}（距名义 {abs(cov-NOMINAL):.3f}）；宽度增宽 {wf:.2f}× '
            f'vs 纯概率 {wp:.2f}×（比值 {wf/wp:.3f}，≥1 表示未压缩）；'
            f'H17–32 std_ratio { _mean(ft,"std_ratio","H17_32"):.3f}'
            f'（纯概率 {_mean(pt,"std_ratio","H17_32"):.3f} / P0 {_mean(p0t,"std_ratio","H17_32"):.3f}）；'
            f'PSD形状PCC {_mean(ft,"psd_shape_pcc","H17_32"):.3f}'
            f'（纯概率 {_mean(pt,"psd_shape_pcc","H17_32"):.3f} / P0 {_mean(p0t,"psd_shape_pcc","H17_32"):.3f}）；'
            f'FC模式PCC {_mean(ft,"fc_pcc","H17_32"):.3f}'
            f'（纯概率 {_mean(pt,"fc_pcc","H17_32"):.3f} / P0 {_mean(p0t,"fc_pcc","H17_32"):.3f}）。')
    lines += ['', '## 结论与 caveat', '',
              '- 事实：见上表与 图片/概率振荡融合对照.pdf。核心是"宽度不压缩 + 长程统计保真向 P0 靠拢"能否同时成立。',
              '- 推断：若融合臂长程覆盖仍≈名义且宽度增宽倍数不低于纯概率臂，同时 std_ratio/PSD/FC 明显改善，'
              '则概率模型可同时承担校准区间与统计保真，具备全量验证价值。',
              '- caveat：10% 子集弱模型、单 seed（2024）、150 轮可能未完全收敛；三臂均 best@150 但选模指标为 '
              'staged 点口径（概率臂以 median 参与选模），并非按区间校准选模；'
              'P0对照为点预测，其 MAE 与概率臂 median MAE 口径不同（振荡以统计保真换逐点精度），不可直接判优劣。',
              '- 待决：是否全量验证由用户决定，本脚本不自动采纳任何变体、不改动正式配置与权重。', '']
    path = root / '说明' / '实验总结.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    print(f'[说明] {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp_root', default=str(EXP))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--skip_eval', action='store_true', help='复用已有评价 JSON，不重跑推理')
    parser.add_argument('--scale', default='10% 子集从头试点')
    args = parser.parse_args()
    root = Path(args.exp_root)
    for sub in ('表格', '图片', '说明', '评价'):
        (root / sub).mkdir(parents=True, exist_ok=True)
    data = {}
    for arm, arm_root, prefix in ARMS:
        data[arm] = {}
        for cohort, best in COHORTS:
            ckpt = arm_root / f'{prefix}_{cohort}' / best
            out_dir = root / '评价' / f'{arm}_{cohort}'
            json_path = out_dir / '指标_测试集.json'
            if args.skip_eval and json_path.is_file():
                data[arm][cohort] = json.loads(json_path.read_text(encoding='utf-8'))
                print(f'[skip] {arm}_{cohort} 复用 {json_path}')
                continue
            if not ckpt.is_file():
                raise SystemExit(f'缺少权重 {ckpt}（请先完成训练）')
            print(f'=== 评价 {arm}_{cohort}: {ckpt}')
            data[arm][cohort] = evaluate_arm(ckpt, out_dir, args.device)
    write_tables(root, data)
    write_figure(root, data, args.scale)
    write_summary(root, data, args.scale)


if __name__ == '__main__':
    main()