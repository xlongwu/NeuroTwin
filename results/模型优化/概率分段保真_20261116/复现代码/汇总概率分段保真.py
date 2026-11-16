# coding=utf-8
"""汇总概率分段保真损失试点/全量验证：三臂同划分对照 + 双口径 + 逸出占比 + 四门槛判定。

`--profile subset`（默认）三臂均为 10% 子集、P1-B 划分、batch32、150轮、seed2024：
  P0对照   = 长程P1半自回归_20261114/对照_{HC,MDD}   点预测，long_phase_primary=True
  纯概率   = 长程概率预测_20261114/概率_{HC,MDD}     probabilistic=True，原 pinball 口径
  概率保真 = 本目录/概率保真_{HC,MDD}                纯概率 + --probabilistic_fidelity True

`--profile full` 为全量验证，对照取登记正式权重（纯概率与全量臂 sha 一致）：
  P0对照   = checkpoints/长程P0正式模型_20261114/neurotwin_{pretrain,finetune}
  纯概率   = 废弃方案与文件/checkpoints/概率预测正式模型_20261115/neurotwin_{pretrain,finetune}
  概率保真 = 概率分段保真_全量_20261116/概率保真_{HC,MDD}（官方全量划分、batch64、150轮）

治本口径：长程 H17–32 去掉拉平中位数的 q50 pinball，改在中位数上加 P0-A 长程剖面的
谱/FC/差分/相关保真项（固定系数、无学习权重）；H1–16 三分位与端点全 H32 pinball 保持。

双口径：`sorted`（排序后 median，与历史臂可比）与 `真中位数通道`（排序前 head 中
众数置换定位的 q50 角色通道，未被逸出元素污染）。forward 的 sort 使 head 分位角色可被
训练置换，故逸出占比 = 1 − argsort(unsorted) 众数置换占比，不能用固定索引判定。

产出 评价/*/指标_测试集.json、表格/*.csv、图片/概率分段保真对照.pdf、说明/实验总结.md。

用法（仓库根目录，训练完成后）：
    python results/模型优化/概率分段保真_20261116/复现代码/汇总概率分段保真.py --device cuda:1
    python results/模型优化/概率分段保真_20261116/复现代码/汇总概率分段保真.py \
        --profile full --device cuda:1
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

# 以文件方式运行时仓库根不在 sys.path，显式加入以便 import 项目模块。
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

EXP = Path(__file__).resolve().parents[1]
FULL_EXP = ROOT / 'results/模型优化/概率分段保真_全量_20261116'
NOMINAL = 0.8
NEW_ARM = '概率保真'
ARMS = ['P0对照', '纯概率', NEW_ARM]
COHORTS = [('HC', 'base_best.pt'), ('MDD', 'finetuned_best.pt')]
PROFILE = 'subset'


def arm_checkpoints(profile, exp_root):
    """{臂: {队列: 权重路径}}。subset=三臂子集对照；full=官方全量权重对照。

    全量对照直接取登记权重（与全量臂 sha 一致）：P0=长程P0正式模型_20261114、
    纯概率=概率预测正式模型_20261115，故与既有全量结论同口径可比。
    """
    if profile == 'full':
        refs = {'P0对照': ROOT / 'checkpoints/长程P0正式模型_20261114',
                '纯概率': ROOT / '废弃方案与文件/checkpoints/概率预测正式模型_20261115'}
        ck = {name: {'HC': root / 'neurotwin_pretrain/base_best.pt',
                     'MDD': root / 'neurotwin_finetune/finetuned_best.pt'}
              for name, root in refs.items()}
    else:
        refs = [('P0对照', ROOT / '废弃方案与文件/results/模型优化/长程P1半自回归_20261114', '对照'),
                ('纯概率', ROOT / '废弃方案与文件/results/模型优化/长程概率预测_20261114', '概率')]
        ck = {name: {c: root / f'{prefix}_{c}' / best for c, best in COHORTS}
              for name, root, prefix in refs}
    ck[NEW_ARM] = {c: exp_root / f'{NEW_ARM}_{c}' / best for c, best in COHORTS}
    return ck
INTERVAL_KEYS = ['coverage', 'width', 'pinball', 'median_mae', 'median_spatial_pcc']
STAGE_KEYS = ['mae', 'temporal_pcc', 'std_ratio', 'psd_shape_pcc', 'fc_pcc', 'fc_mse', 'freq_l1']
STAGES = ['H1_8', 'H9_16', 'H17_32', 'H1_32']
FID_KEYS = ['freq', 'fc', 'delta', 'corr', 'local_corr']
SORTED, TRUE_MEDIAN = 'sorted', '真中位数通道'
GATE_THRESHOLDS = dict(G1=0.05, G2=0.9, G3=0.6, G4=0.10)


def _font():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['AR PL UMing CN', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


@torch.no_grad()
def infer_with_aux(model, loader, device):
    """自写推理环：npe.run_inference 丢弃 aux，这里额外捕获排序前分位通道。"""
    from main import forecast_batch
    from tqdm import tqdm
    model.eval()
    chunks = defaultdict(list)
    for batch in tqdm(loader, desc='B H32 inference(+aux)', leave=False):
        x, target, mask, anchor, cond = forecast_batch(batch, device)
        pred, aux = model(x, condition=cond)
        named = dict(pred=pred, target=target, mask=mask, anchor=anchor,
                     previous=x[:, :, 0, -2], history_mean=x[:, :, 0].mean(-1))
        if 'quantiles_unsorted' in aux:
            named['unsorted'] = aux['quantiles_unsorted']
        for name, tensor in named.items():
            chunks[name].append(tensor.float().cpu().numpy())
        chunks['subjects'].extend(map(str, batch['subj_id']))
        chunks['cutoff'].append(batch['cutoff'].numpy())
    if not chunks['subjects']:
        raise ValueError('评估集合为空')
    return {k: np.asarray(v, dtype=str) if k == 'subjects' else np.concatenate(v)
            for k, v in chunks.items()}


def evaluate_arm(ckpt, out_dir, device, seed=2024):
    """单臂测试集推理：区间校准 + 点轨迹分阶段统计保真（概率臂双口径 + 逸出）。"""
    from analysis import next_point_eval as npe
    from analysis.probabilistic_eval import interval_metrics, quantile_permutation
    from main import split_hash
    from model import load_model_checkpoint
    from train.forecast_metrics import H32_STAGE_LABELS, h32_stage_metrics
    from train.optim import read_checkpoint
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
    data = infer_with_aux(model, loader, device)
    pred = data['pred']
    probabilistic = pred.ndim == 4
    target, mask, anchor = data['target'], data['mask'], data['anchor']
    labels = [f'H{i}' for i in range(1, args.cpm_horizon + 1)]

    def trajectory(point):
        stages = {k: v.numpy() for k, v in h32_stage_metrics(
            torch.as_tensor(point), torch.as_tensor(target), torch.as_tensor(mask),
            torch.as_tensor(anchor), include_local=True).items()}
        return npe.aggregate_columns(stages, data['subjects'], H32_STAGE_LABELS)

    point = pred[..., 1] if probabilistic else pred
    payload = dict(
        protocol=dict(model='V2-quantile' if probabilistic else 'V2', horizon=args.cpm_horizon,
                      split='test', mode=args.mode, tr_seconds=getattr(args, 'tr_seconds', 2.),
                      point_source='median(q0.5)' if probabilistic else 'point',
                      probabilistic_fidelity=bool(getattr(args, 'probabilistic_fidelity', False)),
                      probabilistic_oscillation=bool(getattr(args, 'probabilistic_oscillation', False)),
                      long_phase_primary=bool(getattr(args, 'long_phase_primary', False)),
                      aggregation='per anchor → within subject mean → equal subject mean'),
        checkpoint=dict(path=str(ckpt),
                        sha256=hashlib.sha256(Path(ckpt).read_bytes()).hexdigest(),
                        epoch_1based=read_checkpoint(str(ckpt))['config'].get('epoch_1based')),
        split_hash=actual, n_subjects=int(len(np.unique(data['subjects']))),
        trajectory_metrics=trajectory(point),
        horizon_metrics=npe.aggregate_columns(
            npe.per_task_head_metrics(point, target, mask, anchor), data['subjects'], labels))
    if probabilistic:
        if 'unsorted' not in data:
            raise ValueError(f'概率权重未输出 aux quantiles_unsorted（需当前 models/tfm.py）: {ckpt}')
        unsorted = data['unsorted']
        perm = quantile_permutation(unsorted)
        true_median = unsorted[..., perm['median_channel']]
        payload['quantile_permutation'] = perm
        payload['interval_metrics'] = npe.aggregate_columns(
            interval_metrics(pred, target, mask), data['subjects'], labels)
        payload['trajectory_metrics_true_median'] = trajectory(true_median)
        pred_true = np.stack([pred[..., 0], true_median, pred[..., 2]], axis=-1)
        payload['interval_metrics_true_median'] = npe.aggregate_columns(
            interval_metrics(pred_true, target, mask), data['subjects'], labels)
        payload['horizon_metrics_true_median'] = npe.aggregate_columns(
            npe.per_task_head_metrics(true_median, target, mask, anchor), data['subjects'], labels)
        print(f'  置换={perm["modal_permutation"]} 真中位数通道={perm["median_channel"]} '
              f'逸出={perm["escape"]:.4f}', flush=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'指标_{split_label("test")}.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return payload


def _mean(block, metric, label):
    return (block or {}).get(metric, {}).get(label, {}).get('mean', float('nan'))


def _stage_mean(block, metric, lo, hi):
    vals = [_mean(block, metric, f'H{h}') for h in range(lo, hi + 1)]
    vals = [v for v in vals if v == v]
    return sum(vals) / len(vals) if vals else float('nan')


def _block(payload, view):
    return payload['trajectory_metrics' + ('_true_median' if view == TRUE_MEDIAN else '')]


def gate_row(data, cohort):
    """四门槛（分队列）：G1 校准 / G2 宽度保持 / G3 保真补回 / G4 逸出。"""
    new, pure, p0 = (data[a][cohort] for a in (NEW_ARM, '纯概率', 'P0对照'))
    nb, pb = new['interval_metrics'], pure['interval_metrics']
    cov = _stage_mean(nb, 'coverage', 17, 32)
    w_new, w_pure = _stage_mean(nb, 'width', 17, 32), _stage_mean(pb, 'width', 17, 32)
    widen_new = _mean(nb, 'width', 'H32') / _mean(nb, 'width', 'H1')
    widen_pure = _mean(pb, 'width', 'H32') / _mean(pb, 'width', 'H1')

    def recovery(view, metric='std_ratio'):
        n = _mean(_block(new, view), metric, 'H17_32')
        p = _mean(pure['trajectory_metrics'], metric, 'H17_32')
        z = _mean(p0['trajectory_metrics'], metric, 'H17_32')
        return (n - p) / (z - p) if z != p else float('nan')

    escape = new['quantile_permutation']['escape']
    rec_sorted, rec_true = recovery(SORTED), recovery(TRUE_MEDIAN)
    return dict(
        队列=cohort, cov_H17_32=cov, G1_偏差=abs(cov - NOMINAL),
        G1_通过=abs(cov - NOMINAL) <= GATE_THRESHOLDS['G1'],
        段宽_H17_32=w_new, 纯概率段宽=w_pure, G2_宽度比=w_new / w_pure if w_pure else float('nan'),
        G2_通过=bool(w_new >= GATE_THRESHOLDS['G2'] * w_pure),
        增宽倍数=widen_new, 纯概率增宽倍数=widen_pure,
        G3_补回_sorted=rec_sorted, G3_补回_真通道=rec_true,
        G3_通过=rec_sorted >= GATE_THRESHOLDS['G3'],
        逸出占比=escape, G4_通过=escape <= GATE_THRESHOLDS['G4'],
        全部通过=all([abs(cov - NOMINAL) <= GATE_THRESHOLDS['G1'],
                     w_new >= GATE_THRESHOLDS['G2'] * w_pure,
                     rec_sorted >= GATE_THRESHOLDS['G3'],
                     escape <= GATE_THRESHOLDS['G4']]))


def loss_magnitudes(root, tail=10):
    """新臂训练记录末 tail 轮的损失分项均值（监控保真项与 pinball 的相对量级）。"""
    rows = []
    for cohort, _ in COHORTS:
        path = root / f'{NEW_ARM}_{cohort}' / '验证训练记录.jsonl'
        if not path.is_file():
            continue
        records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
        used = records[-tail:]
        keys = ['loss_pinball_used', 'loss_pinball', 'loss_pinball_q50', 'loss_fid', 'loss_total'] + \
               [f'loss_fid_{k}' for k in FID_KEYS]
        row = dict(队列=cohort, 轮次区间=f'{used[0]["epoch"]}–{used[-1]["epoch"]}', 记录数=len(used))
        for key in keys:
            vals = [r['train'][key] for r in used if key in r.get('train', {})]
            row[key] = sum(vals) / len(vals) if vals else float('nan')
        rows.append(row)
    return rows


def write_tables(root, data):
    labels = [f'H{i}' for i in range(1, 33)]
    path = root / '表格' / '逐时距校准汇总.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['臂', '队列', '点口径', '预测范围'] + INTERVAL_KEYS + ['width_ratio_h1'])
        for arm in ARMS:
            for cohort, _ in COHORTS:
                payload = data[arm][cohort]
                views = [(SORTED, 'interval_metrics')] if arm == 'P0对照' else \
                        [(SORTED, 'interval_metrics'), (TRUE_MEDIAN, 'interval_metrics_true_median')]
                for view, key in views:
                    block = payload.get(key)
                    if not block:
                        continue
                    w1 = _mean(block, 'width', 'H1')
                    for lab in labels:
                        row = [arm, cohort, view, lab] + [_mean(block, m, lab) for m in INTERVAL_KEYS]
                        row.append(_mean(block, 'width', lab) / w1 if w1 else float('nan'))
                        w.writerow(row)
    print(f'[表格] {path}')

    path = root / '表格' / '分阶段统计保真汇总.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['臂', '队列', '点口径', '预测范围'] + STAGE_KEYS)
        for arm in ARMS:
            for cohort, _ in COHORTS:
                payload = data[arm][cohort]
                views = [SORTED] if arm == 'P0对照' else [SORTED, TRUE_MEDIAN]
                for view in views:
                    block = _block(payload, view)
                    for lab in STAGES:
                        w.writerow([arm, cohort, view, lab] + [_mean(block, m, lab) for m in STAGE_KEYS])
    print(f'[表格] {path}')

    path = root / '表格' / '逸出与置换.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['臂', '队列', '众数置换', '真中位数通道', '逸出占比', '元素数'])
        for arm in ARMS:
            for cohort, _ in COHORTS:
                perm = data[arm][cohort].get('quantile_permutation')
                if perm:
                    w.writerow([arm, cohort, ''.join(map(str, perm['modal_permutation'])),
                                perm['median_channel'], perm['escape'], perm['n_elements']])
    print(f'[表格] {path}')

    path = root / '表格' / '门槛判定.csv'
    rows = [gate_row(data, cohort) for cohort, _ in COHORTS]
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f'[表格] {path}')

    rows = loss_magnitudes(root)
    if rows:
        path = root / '表格' / '损失分项量级.csv'
        with path.open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f'[表格] {path}')


def write_figure(root, data, scale):
    plt = _font()
    hs = list(range(1, 33))
    labels = [f'H{h}' for h in hs]
    colors = {'P0对照': 'tab:gray', '纯概率': 'tab:blue', NEW_ARM: 'tab:red', TRUE_MEDIAN: 'tab:orange'}
    fig, axes = plt.subplots(4, 2, figsize=(13, 17))
    for col, (cohort, _) in enumerate(COHORTS):
        ax = axes[0][col]
        for arm in ARMS:
            block = data[arm][cohort].get('interval_metrics')
            if block:
                ax.plot(hs, [_mean(block, 'coverage', l) for l in labels], 'o-', ms=3,
                        color=colors[arm], label=arm)
        ax.axhline(NOMINAL, color='k', ls=':', lw=1, label=f'名义 {NOMINAL}')
        ax.set_xlabel('预测时距 h (TR)'); ax.set_ylabel('区间覆盖率')
        ax.set_title(f'{cohort} [q0.1,q0.9] 覆盖率'); ax.set_ylim(0, 1)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)

        ax = axes[1][col]
        for arm in ARMS:
            block = data[arm][cohort].get('interval_metrics')
            if block:
                ax.plot(hs, [_mean(block, 'width', l) for l in labels], 'o-', ms=3,
                        color=colors[arm], label=arm)
        ax.set_xlabel('预测时距 h (TR)'); ax.set_ylabel('平均区间宽度')
        ax.set_title(f'{cohort} 区间宽度随时距变化'); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        metrics = ['std_ratio', 'psd_shape_pcc', 'fc_pcc']
        names = ['幅值比 std_ratio', 'PSD形状 PCC', 'FC模式 PCC']
        ax = axes[2][col]
        width = 0.25
        for i, arm in enumerate(ARMS):
            block = data[arm][cohort]['trajectory_metrics']
            ax.bar(np.arange(len(metrics)) + (i - 1) * width,
                   [_mean(block, m, 'H17_32') for m in metrics], width,
                   color=colors[arm], label=arm)
        ax.axhline(1.0, color='k', ls=':', lw=1)
        ax.set_xticks(np.arange(len(metrics))); ax.set_xticklabels(names)
        ax.set_ylabel('H17–32 指标值')
        ax.set_title(f'{cohort} 长程统计保真（点口径=sorted median）')
        ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=8)

        ax = axes[3][col]
        groups = [('纯概率', data['纯概率'][cohort]['trajectory_metrics'], colors['纯概率']),
                  (f'{NEW_ARM}·sorted', _block(data[NEW_ARM][cohort], SORTED), colors[NEW_ARM]),
                  (f'{NEW_ARM}·真通道', _block(data[NEW_ARM][cohort], TRUE_MEDIAN), colors[TRUE_MEDIAN]),
                  ('P0对照', data['P0对照'][cohort]['trajectory_metrics'], colors['P0对照'])]
        width = 0.2
        for i, (name, block, color) in enumerate(groups):
            ax.bar(np.arange(len(metrics)) + (i - 1.5) * width,
                   [_mean(block, m, 'H17_32') for m in metrics], width, color=color, label=name)
        ax.axhline(1.0, color='k', ls=':', lw=1)
        ax.set_xticks(np.arange(len(metrics))); ax.set_xticklabels(names)
        ax.set_ylabel('H17–32 指标值')
        ax.set_title(f'{cohort} 新臂双口径 vs 两参照（逸出 '
                     f'{data[NEW_ARM][cohort]["quantile_permutation"]["escape"]:.1%}）')
        ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=7)
    fig.suptitle(f'概率分段保真损失：{scale}（测试集，被试等权）')
    fig.tight_layout()
    path = root / '图片' / '概率分段保真对照.pdf'
    fig.savefig(path)
    plt.close(fig)
    print(f'[图片] {path}')


def _table(lines, header, rows):
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)


def write_diagnostic_section(root, lines):
    """机制诊断：振荡路径自身保真 + 逐 head 通道分离（由诊断脚本产出的 CSV）。"""
    path = root / '表格' / '逸出与振荡诊断.csv'
    if not path.is_file():
        return
    with path.open(encoding='utf-8-sig') as f:
        diag = list(csv.DictReader(f))

    def pick(arm, cohort, obj):
        return next((r for r in diag if r['臂'] == arm and r['队列'] == cohort
                     and r['对象'] == obj), None)

    lines += ['', '## 机制诊断：振荡路径与逐 head 通道（H17–32，只读推理）', '',
              '把 `oscillation_pred` 反归一化后当作点轨迹，用与主评价同一口径计算；'
              'head 通道为**排序前**的各分位角色通道。脚本见 `复现代码/诊断_逸出与振荡.py`，'
              '明细见 `表格/逸出与振荡诊断.csv`。', '']
    rows = []
    for arm in ARMS:
        for cohort, _ in COHORTS:
            osc, point = pick(arm, cohort, '振荡'), pick(arm, cohort, '点输出sorted')
            if not osc:
                continue
            row = [arm, cohort, f'{float(osc["std_ratio"]):.3f}', f'{float(osc["psd_shape_pcc"]):.3f}',
                   f'{float(point["std_ratio"]):.3f}', f'{float(point["psd_shape_pcc"]):.3f}',
                   f'{float(osc["gate均值"]):.4f}']
            med = pick(arm, cohort, f'head通道{osc["真中位数通道"]}') if osc['真中位数通道'] else None
            if med:
                others = [pick(arm, cohort, f'head通道{i}') for i in range(3)
                          if str(i) != osc['真中位数通道']]
                others = [o for o in others if o]
                row += [f'{float(med["std_ratio"]):.3f}', f'{float(med["psd_shape_pcc"]):.3f}',
                        f'{sum(float(o["std_ratio"]) for o in others)/len(others):.3f}',
                        f'{sum(float(o["psd_shape_pcc"]) for o in others)/len(others):.3f}']
            else:
                row += ['—', '—', '—', '—']
            rows.append(row)
    _table(lines, ['臂', '队列', '振荡 std', '振荡 PSD', '点输出 std', '点输出 PSD', 'gate均值',
                   '真中位数通道 std', '真中位数通道 PSD', '端点通道 std均值', '端点通道 PSD均值'], rows)
    lines += ['', '- 事实：新臂**振荡路径自身**的长程 std_ratio 高于纯概率臂与 P0对照（见上表），'
              '而三臂振荡的 PSD 形状 PCC 都≈0.61–0.62（架构决定，与损失口径无关）。',
              '- 推断：长程 q50 pinball 是压平振荡的直接原因——移除它并换成谱/FC 保真项后，'
              '振荡不再被拉向平坦条件中位数。这与融合试点的失败机制（pinball 压平主导 median 的振荡）'
              '互为正反证据，支持"根因在损失口径而非架构"的判断。',
              '- 事实：保真增益集中在**真中位数通道**，两个端点通道（q10/q90 角色）仍平坦'
              '（std/PSD 接近纯概率臂）——保真项按设计只作用于中位数，端点仍由全H pinball 支配。',
              '- 推断（caveat）：端点平坦而中位数振荡，意味着区间中心近似平坦、中位数在宽区间内摆动；'
              '覆盖率按真值计算仍达名义（见上表），但"区间随中位数振荡平移"这一性质本设计并不提供。']


def write_summary(root, data, scale):
    lines = [f'# 概率分段保真损失：{scale}总结', '',
             '## 设计', '',
             '- 旗标：`--probabilistic True --long_phase_primary False --probabilistic_fidelity True`'
             '（CLI-only，默认 None=原 pinball 口径逐位等价；禁与振荡融合/long_phase_primary 组合）。',
             '- 损失口径（治本）：`L = mean_{q∈{0.1,0.9}} PB_q(H1–32) + 0.5·PB_0.5(H1–16) + L_fid`，'
             '各段按自身有效元素归一；长程 H17–32 **去掉拉平中位数的 q50 pinball**，改在中位数 m 上加',
             '  `L_fid = 0.02·10·[frequency_l1(m[16:32]) + psd_shape_l1(m[16:32])] + 0.02·5·fc_mse(m[16:32])'
             ' + 0.3/3·ΔHuber(m[16:32]) + 0.2·temporal_pcc_loss(m) + 0.03·mean_{s∈{0,8,16}} temporal_pcc_loss(m[s:s+16])`。',
             '  倍数取 P0-A `SEGMENT_PROFILES` 长程档、基值取 json loss 节 λ，**固定不自适应、无学习参数**'
             '（保旧概率 training_state 续训兼容）；边界门控复刻 P0（complete/valid/corr 方差）。',
             '- 不改 forward 混合逻辑：振荡来源与纯概率臂一致，唯一差异是损失口径，构成干净消融。',
             '- 三臂同数据/划分/batch/轮数/seed（' + (
                 '10% 子集、P1-B 划分、batch32、150轮、seed2024' if PROFILE == 'subset' else
                 '全量 AAL116、官方全量划分、batch64/eval128、150轮、8样本/被试、seed2024/sampling20261009')
             + '、staged 选模 EMA best）；P0对照与纯概率臂' + (
                 '复用既有同划分权重' if PROFILE == 'subset' else
                 '取登记正式权重（纯概率与全量臂 sha 一致）') + '，未重训。',
             '- 双口径：`sorted`=排序后 median（与历史臂可比）；`真中位数通道`=排序前 head 中由众数置换定位的 '
             'q50 角色通道（未被逸出元素污染）。逸出占比 = 1 − `argsort(unsorted,-1)` 众数置换占比。', '',
             '## 权重与选模轮次', '']
    _table(lines, ['臂', '队列', 'best轮次(1-based)', 'SHA256前12位'],
           [[arm, cohort, str(data[arm][cohort]['checkpoint'].get('epoch_1based')),
             str(data[arm][cohort]['checkpoint'].get('sha256', ''))[:12]]
            for arm in ARMS for cohort, _ in COHORTS])

    lines += ['', '## 区间校准（测试集，被试等权，sorted 口径）', '']
    rows = []
    for arm in ARMS:
        for cohort, _ in COHORTS:
            block = data[arm][cohort].get('interval_metrics')
            if not block:
                continue
            w1, w32 = _mean(block, 'width', 'H1'), _mean(block, 'width', 'H32')
            rows.append([arm, cohort, f'{_mean(block,"coverage","H1"):.3f}',
                         f'{_mean(block,"coverage","H8"):.3f}', f'{_mean(block,"coverage","H32"):.3f}',
                         f'{_stage_mean(block,"coverage",17,32):.3f}', f'{w1:.3f}', f'{w32:.3f}',
                         f'{w32/w1:.2f}' if w1 else 'nan',
                         f'{_stage_mean(block,"median_mae",1,8):.3f}',
                         f'{_stage_mean(block,"median_mae",17,32):.3f}'])
    _table(lines, ['臂', '队列', 'cov H1', 'cov H8', 'cov H32', 'cov H17–32', 'width H1',
                   'width H32', 'width增宽倍数', 'medianMAE H1–8', 'medianMAE H17–32'], rows)

    lines += ['', '## 长程统计保真（H17–32，双口径）', '']
    rows = []
    for arm in ARMS:
        for cohort, _ in COHORTS:
            for view in ([SORTED] if arm == 'P0对照' else [SORTED, TRUE_MEDIAN]):
                block = _block(data[arm][cohort], view)
                rows.append([arm, cohort, view] + [f'{_mean(block,m,"H17_32"):.3f}' for m in
                                                   ['std_ratio', 'psd_shape_pcc', 'fc_pcc', 'fc_mse',
                                                    'temporal_pcc', 'mae']])
    _table(lines, ['臂', '队列', '点口径', 'std_ratio', 'PSD形状PCC', 'FC模式PCC', 'FC_MSE',
                   'TemporalPCC', 'MAE'], rows)

    lines += ['', '## 短程守护（H1–8，sorted 口径）', '']
    _table(lines, ['臂', '队列', 'MAE', 'TemporalPCC', 'std_ratio', 'PSD形状PCC'],
           [[arm, cohort] + [f'{_mean(data[arm][cohort]["trajectory_metrics"],m,"H1_8"):.3f}'
                             for m in ['mae', 'temporal_pcc', 'std_ratio', 'psd_shape_pcc']]
            for arm in ARMS for cohort, _ in COHORTS])

    lines += ['', '## 逸出与分位置换（概率臂）', '']
    rows = []
    for arm in ARMS:
        for cohort, _ in COHORTS:
            perm = data[arm][cohort].get('quantile_permutation')
            if perm:
                rows.append([arm, cohort, ''.join(map(str, perm['modal_permutation'])),
                             str(perm['median_channel']), f'{perm["escape"]:.4f}',
                             str(perm['n_elements'])])
    _table(lines, ['臂', '队列', '众数置换', '真中位数通道', '逸出占比', '元素数'], rows)

    mag = loss_magnitudes(root)
    if mag:
        lines += ['', '## 损失分项量级（新臂训练记录末10轮均值）', '',
                  '`loss_pinball_q50`/`loss_pinball` 为全H原始诊断值（q50 长程段不入 total）；'
                  '`loss_pinball_used` 为实际入 total 的 pinball；`loss_fid_*` 为各保真项原始值（未乘系数）。', '']
        keys = ['loss_pinball_used', 'loss_pinball_q50', 'loss_fid', 'loss_total'] + \
               [f'loss_fid_{k}' for k in FID_KEYS]
        _table(lines, ['队列', '轮次区间'] + keys,
               [[r['队列'], r['轮次区间']] + [f'{r[k]:.4f}' for k in keys] for r in mag])

    lines += ['', '## 四门槛判定（分队列，测试集）', '',
              f'- G1 校准：|cov(H17–32) − {NOMINAL}| ≤ {GATE_THRESHOLDS["G1"]}',
              f'- G2 宽度保持：H17–32 平均段宽 ≥ {GATE_THRESHOLDS["G2"]}× 纯概率同段宽',
              f'- G3 保真补回：(std_new − std_pure)/(std_P0 − std_pure) ≥ {GATE_THRESHOLDS["G3"]}'
              '（H17_32，主口径 sorted；真通道口径并列报告）',
              f'- G4 逸出：逸出占比 ≤ {GATE_THRESHOLDS["G4"]:.0%}', '']
    grows = [gate_row(data, cohort) for cohort, _ in COHORTS]
    _table(lines, ['队列', 'cov H17–32', 'G1', '段宽比(新/纯)', 'G2', 'G3补回 sorted',
                   'G3补回 真通道', 'G3', '逸出占比', 'G4', '全部通过'],
           [[g['队列'], f'{g["cov_H17_32"]:.3f}', '✓' if g['G1_通过'] else '✗',
             f'{g["G2_宽度比"]:.3f}', '✓' if g['G2_通过'] else '✗',
             f'{g["G3_补回_sorted"]:.3f}', f'{g["G3_补回_真通道"]:.3f}',
             '✓' if g['G3_通过'] else '✗', f'{g["逸出占比"]:.4f}',
             '✓' if g['G4_通过'] else '✗', '✓' if g['全部通过'] else '✗'] for g in grows])

    write_diagnostic_section(root, lines)

    lines += ['', '## 结论（事实与推断分离）', '']
    for g in grows:
        cohort = g['队列']
        new, pure, p0 = (data[a][cohort] for a in (NEW_ARM, '纯概率', 'P0对照'))
        nt, pt, p0t = (_block(new, SORTED), pure['trajectory_metrics'], p0['trajectory_metrics'])
        tt = _block(new, TRUE_MEDIAN)
        lines.append(
            f'- {cohort} 事实：长程覆盖 {g["cov_H17_32"]:.3f}（距名义 {g["G1_偏差"]:.3f}）；'
            f'段宽为纯概率的 {g["G2_宽度比"]:.3f} 倍，增宽 {g["增宽倍数"]:.2f}×'
            f'（纯概率 {g["纯概率增宽倍数"]:.2f}×）；'
            f'H17–32 std_ratio sorted { _mean(nt,"std_ratio","H17_32"):.3f} / 真通道 '
            f'{_mean(tt,"std_ratio","H17_32"):.3f}（纯概率 {_mean(pt,"std_ratio","H17_32"):.3f} / '
            f'P0 {_mean(p0t,"std_ratio","H17_32"):.3f}），补回差距 {g["G3_补回_sorted"]:.1%}'
            f'（真通道 {g["G3_补回_真通道"]:.1%}）；'
            f'PSD形状PCC sorted {_mean(nt,"psd_shape_pcc","H17_32"):.3f} / 真通道 '
            f'{_mean(tt,"psd_shape_pcc","H17_32"):.3f}（纯概率 {_mean(pt,"psd_shape_pcc","H17_32"):.3f} / '
            f'P0 {_mean(p0t,"psd_shape_pcc","H17_32"):.3f}）；逸出 {g["逸出占比"]:.2%}。')
    passed = [g['队列'] for g in grows if g['全部通过']]
    failed = [(g['队列'], [name for name, ok in
                           (('G1', g['G1_通过']), ('G2', g['G2_通过']),
                            ('G3', g['G3_通过']), ('G4', g['G4_通过'])) if not ok])
              for g in grows if not g['全部通过']]
    if passed and not failed:
        if PROFILE == 'subset':
            lines.append(f'- **判定：四门槛在 {"、".join(passed)} 全部通过**，支持向用户提请全量验证；'
                         '是否全量、是否登记为官方长程不确定性协议由用户决定，本脚本不自动改动正式配置与权重。')
        else:
            lines.append(f'- **判定：四门槛在 {"、".join(passed)} 全部通过**，全量验证成立；'
                         '是否登记为官方长程不确定性协议由用户决定，本脚本不自动改动正式配置与权重。')
    else:
        for cohort, names in failed:
            tail = '不建议据此全量。' if PROFILE == 'subset' else '不建议据此登记为官方协议。'
            lines.append(f'- **判定：{cohort} 未达门槛（{"、".join(names)} 未通过）**，{tail}')
        if any('G3' in names for _, names in failed):
            lines.append('- G3 不足的机制解读（推断，需诊断佐证）：端点 q10/q90 的全H pinball 仍经共享 '
                         'trunk/振荡路径间接压平振荡（与融合失败同机制但更弱）；可考虑放大谱/FC 系数或'
                         '改走"median±学习半宽"重参数化（解耦 width 与 osc，本次未实现）。')
        if any('G4' in names for _, names in failed):
            lines.append('- G4 不足说明 head 分位角色在元素间频繁置换，sorted 口径点指标受污染；'
                         '应以真中位数通道口径复核保真，并考虑固定分位角色（如取消 sort 或加分位单调约束）。')
    lines += [
        ('- caveat：10% 子集弱模型、单 seed（2024）；' if PROFILE == 'subset'
         else '- caveat：全量数据、单 seed（2024）；') +
        '选模为 staged 点口径（概率臂以 sorted median 参与选模），'
        '并非按区间校准或长程保真选模；各臂 best 轮次见上表；P0对照 MAE 与概率臂 median MAE 口径不同'
        '（振荡以统计保真换逐点精度），不可直接判优劣；固定系数不复现 P0 的自适应加权平衡；'
        '真中位数通道口径按全测试集众数置换定位，若逸出高则该口径本身也含少量污染。',
        ('- 待决：是否全量、是否调整系数、是否登记为官方协议，均由用户决定。' if PROFILE == 'subset'
         else '- 待决：是否调整系数、是否登记为官方协议，均由用户决定。'), '']
    path = root / '说明' / '实验总结.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    print(f'[说明] {path}')


def main():
    global PROFILE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['subset', 'full'], default='subset',
                        help='subset=10%%子集三臂对照；full=官方全量权重对照')
    parser.add_argument('--exp_root', default='',
                        help='新臂实验目录（默认按 profile 取子集/全量目录）')
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--skip_eval', action='store_true', help='复用已有评价 JSON，不重跑推理')
    parser.add_argument('--scale', default='',
                        help='图/总结标题用的规模描述（默认按 profile 生成）')
    args = parser.parse_args()
    PROFILE = args.profile
    root = Path(args.exp_root) if args.exp_root else (EXP if PROFILE == 'subset' else FULL_EXP)
    scale = args.scale or ('10% 子集从头试点' if PROFILE == 'subset' else '全量从头验证')
    ckpts = arm_checkpoints(PROFILE, root)
    for sub in ('表格', '图片', '说明', '评价'):
        (root / sub).mkdir(parents=True, exist_ok=True)
    data = {}
    for arm in ARMS:
        data[arm] = {}
        for cohort, _ in COHORTS:
            ckpt = ckpts[arm][cohort]
            out_dir = root / '评价' / f'{arm}_{cohort}'
            json_path = out_dir / '指标_测试集.json'
            if args.skip_eval and json_path.is_file():
                data[arm][cohort] = json.loads(json_path.read_text(encoding='utf-8'))
                print(f'[skip] {arm}_{cohort} 复用 {json_path}')
                continue
            if not ckpt.is_file():
                raise SystemExit(f'缺少权重 {ckpt}（请先完成训练）')
            print(f'=== 评价 {arm}_{cohort}: {ckpt}', flush=True)
            data[arm][cohort] = evaluate_arm(ckpt, out_dir, args.device)
    write_tables(root, data)
    write_figure(root, data, scale)
    write_summary(root, data, scale)


if __name__ == '__main__':
    main()