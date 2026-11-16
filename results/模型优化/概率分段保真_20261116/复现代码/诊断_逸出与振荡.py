# coding=utf-8
"""诊断：三臂振荡路径保真 + 分位角色置换/逸出 + 各 head 通道长程保真（只读推理）。

回答"分段保真损失是否真的把振荡统计量学进中位数通道"：
  1) 把 `oscillation_pred` 反归一化后当作点轨迹，用与主评价同一口径
     （h32_stage_metrics + 被试等权）算 std_ratio/psd_shape_pcc/fc_pcc，并报告
     correction_gate 在指定阶段的均值——若新臂振荡自身仍被压平，说明端点 pinball
     经共享 trunk 间接拉平（与融合失败同机制但更弱）。
  2) 逐 head 通道（排序前）算同一口径保真，并按跨批累加的置换计数给出众数置换、
     真中位数通道与逸出占比：固定索引会误判分位角色，故必须用置换定位。

用法（仓库根目录，三臂训练完成后）：
    python results/模型优化/概率分段保真_20261116/复现代码/诊断_逸出与振荡.py --device cuda:1
    python results/模型优化/概率分段保真_20261116/复现代码/诊断_逸出与振荡.py --profile full --device cuda:1
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parents[1]
FULL_EXP = ROOT / 'results/模型优化/概率分段保真_全量_20261116'
NEW_ARM = '概率保真'
ARMS = ['P0对照', '纯概率', NEW_ARM]
COHORTS = [('HC', 'base_best.pt'), ('MDD', 'finetuned_best.pt')]
KEYS = ('std_ratio', 'psd_shape_pcc', 'fc_pcc', 'mae', 'temporal_pcc')


def arm_checkpoints(profile, exp_root):
    """{臂: {队列: 权重路径}}；与汇总脚本同一对照口径。"""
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


def main():
    from analysis import next_point_eval as npe
    from analysis.probabilistic_eval import permutation_counts, summarize_permutation_counts
    from main import forecast_batch
    from model import load_model_checkpoint
    from models.tfm import QUANTILES
    from train.forecast_metrics import H32_STAGE_LABELS, h32_stage_metrics
    from utils.common import set_seed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['subset', 'full'], default='subset',
                        help='subset=10%%子集三臂对照；full=官方全量权重对照')
    parser.add_argument('--exp_root', default='', help='新臂实验目录（默认按 profile 取）')
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--stage', default='H17_32', choices=list(H32_STAGE_LABELS))
    ns = parser.parse_args()
    idx = H32_STAGE_LABELS.index(ns.stage)
    lo, hi = (17, 32) if ns.stage == 'H17_32' else (1, 8)
    device = torch.device(ns.device)
    torch.set_num_threads(4)
    root = Path(ns.exp_root) if ns.exp_root else (EXP if ns.profile == 'subset' else FULL_EXP)
    ckpts = arm_checkpoints(ns.profile, root)
    (root / '表格').mkdir(parents=True, exist_ok=True)
    rows = []
    q = len(QUANTILES)
    for arm in ARMS:
        for cohort, _ in COHORTS:
            ckpt = ckpts[arm][cohort]
            if not ckpt.is_file():
                raise SystemExit(f'缺少权重 {ckpt}（请先完成训练）')
            set_seed(2024)
            model, args, bundle = load_model_checkpoint(str(ckpt), device)
            args.data_root = str(ROOT / args.data_root)
            loader, _, _ = npe.build_next_point_loader(args, 'test', condition_bundle=bundle)
            objects = ['振荡', '点输出sorted'] + [f'head通道{i}' for i in range(q)]
            chunks = {name: [] for name in objects}
            chunks.update(gate=[], subj=[])
            counts = np.zeros(q ** q, dtype=np.int64)
            with torch.no_grad():
                for batch in loader:
                    x, target, mask, anchor, cond = forecast_batch(batch, device)
                    pred, info = model(x, condition=cond, return_tokens=True)
                    osc = info['oscillation_pred']
                    osc_d = (model.rev_norm(osc.unsqueeze(-1), 'denorm',
                                            stats=info['norm_stats']).squeeze(-1)
                             if model.rev_norm is not None else osc)
                    probabilistic = pred.ndim == 4
                    trajectories = {'振荡': osc_d,
                                    '点输出sorted': pred[..., 1] if probabilistic else pred}
                    if probabilistic:
                        unsorted = info['quantiles_unsorted']
                        counts += permutation_counts(unsorted.cpu().numpy())
                        for i in range(q):
                            trajectories[f'head通道{i}'] = unsorted[..., i]
                    for name, tensor in trajectories.items():
                        st = h32_stage_metrics(tensor, target, mask, anchor, include_local=True)
                        chunks[name].append({k: v[:, idx].cpu().numpy() for k, v in st.items()})
                    chunks['gate'].append(info['oscillation_gate'][..., lo - 1:hi].mean(-1).cpu().numpy())
                    chunks['subj'].extend(map(str, batch['subj_id']))
            subj = np.asarray(chunks['subj'])
            gate = float(np.nanmean(np.concatenate(chunks['gate'])))
            perm = summarize_permutation_counts(counts, q) if counts.sum() else None
            present = ['振荡', '点输出sorted'] + (
                [f'head通道{i}' for i in range(q)] if perm else [])
            for name in present:
                arrays = {k: np.concatenate([d[k] for d in chunks[name]])[:, None] for k in KEYS}
                agg = npe.aggregate_columns(arrays, subj, [ns.stage])
                row = dict(臂=arm, 队列=cohort, 对象=name, 阶段=ns.stage, gate均值=gate,
                           众数置换=''.join(map(str, perm['modal_permutation'])) if perm else '',
                           真中位数通道=perm['median_channel'] if perm else '',
                           逸出占比=perm['escape'] if perm else '')
                row.update({m: agg[m][ns.stage]['mean'] for m in KEYS})
                rows.append(row)
            msg = ' | '.join(f'{r["对象"]}: std={r["std_ratio"]:.4f} psd={r["psd_shape_pcc"]:.4f}'
                             for r in rows[-len(present):])
            extra = (f' | 置换={perm["modal_permutation"]} 真中位数通道={perm["median_channel"]} '
                     f'逸出={perm["escape"]:.4f}') if perm else ''
            print(f'[{arm}/{cohort}] {msg} | gate={gate:.4f}{extra}', flush=True)
    path = root / '表格' / '逸出与振荡诊断.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f'[表格] {path}')


if __name__ == '__main__':
    main()