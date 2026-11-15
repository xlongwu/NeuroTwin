# coding=utf-8
"""诊断：三臂**振荡路径自身**的长程统计保真与门控强度（只读推理，不训练）。

回答"融合为何没能恢复统计保真"：把 `info['oscillation_pred']` 反归一化后当作点轨迹，
用与主评价同一口径（h32_stage_metrics + 被试等权）算 std_ratio/psd_shape_pcc/fc_pcc，
并报告 correction_gate 在 H17–32 的均值。若融合臂振荡自身被压平（std_ratio 下降），
说明 pinball 把主导 median 的振荡拉向平坦条件中位数，架构混合无法弥补损失口径差异。

用法（仓库根目录，三臂训练完成后）：
    python results/模型优化/概率振荡融合_20261115/复现代码/诊断_振荡路径保真.py --device cuda:1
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

ARMS = [('P0对照', ROOT / 'results/模型优化/长程P1半自回归_20261114', '对照'),
        ('纯概率', ROOT / 'results/模型优化/长程概率预测_20261114', '概率'),
        ('概率振荡', EXP, '概率振荡')]
COHORTS = [('HC', 'base_best.pt'), ('MDD', 'finetuned_best.pt')]
KEYS = ('std_ratio', 'psd_shape_pcc', 'fc_pcc', 'mae', 'temporal_pcc')


def main():
    from analysis import next_point_eval as npe
    from main import forecast_batch
    from model import load_model_checkpoint
    from train.forecast_metrics import H32_STAGE_LABELS, h32_stage_metrics
    from utils.common import set_seed
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--stage', default='H17_32', choices=list(H32_STAGE_LABELS))
    ns = parser.parse_args()
    idx = H32_STAGE_LABELS.index(ns.stage)
    lo, hi = (17, 32) if ns.stage == 'H17_32' else (1, 8)
    device = torch.device(ns.device)
    torch.set_num_threads(4)
    (EXP / '表格').mkdir(parents=True, exist_ok=True)
    rows = []
    for arm, arm_root, prefix in ARMS:
        for cohort, best in COHORTS:
            ckpt = arm_root / f'{prefix}_{cohort}' / best
            if not ckpt.is_file():
                raise SystemExit(f'缺少权重 {ckpt}（请先完成训练）')
            set_seed(2024)
            model, args, bundle = load_model_checkpoint(str(ckpt), device)
            args.data_root = str(ROOT / args.data_root)
            loader, _, _ = npe.build_next_point_loader(args, 'test', condition_bundle=bundle)
            chunks = {'振荡': [], '点输出': [], 'gate': [], 'subj': []}
            with torch.no_grad():
                for batch in loader:
                    x, target, mask, anchor, cond = forecast_batch(batch, device)
                    pred, info = model(x, condition=cond, return_tokens=True)
                    osc = info['oscillation_pred']
                    osc_d = (model.rev_norm(osc.unsqueeze(-1), 'denorm',
                                            stats=info['norm_stats']).squeeze(-1)
                             if model.rev_norm is not None else osc)
                    point = pred[..., 1] if pred.ndim == 4 else pred
                    for key, t in (('振荡', osc_d), ('点输出', point)):
                        st = h32_stage_metrics(t, target, mask, anchor, include_local=True)
                        chunks[key].append({k: v[:, idx].cpu().numpy() for k, v in st.items()})
                    chunks['gate'].append(info['oscillation_gate'][..., lo - 1:hi].mean(-1).cpu().numpy())
                    chunks['subj'].extend(map(str, batch['subj_id']))
            subj = np.asarray(chunks['subj'])
            gate = float(np.nanmean(np.concatenate(chunks['gate'])))
            for key in ('振荡', '点输出'):
                arrays = {k: np.concatenate([d[k] for d in chunks[key]])[:, None] for k in KEYS}
                agg = npe.aggregate_columns(arrays, subj, [ns.stage])
                row = dict(臂=arm, 队列=cohort, 对象=key, 阶段=ns.stage, gate均值=gate)
                row.update({m: agg[m][ns.stage]['mean'] for m in KEYS})
                rows.append(row)
            print(f'[{arm}/{cohort}] ' + ' | '.join(
                f'{r["对象"]}: std_ratio={r["std_ratio"]:.4f} psd={r["psd_shape_pcc"]:.4f}'
                for r in rows[-2:]) + f' | gate={gate:.4f}', flush=True)
    path = EXP / '表格' / '振荡路径诊断.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f'[表格] {path}')


if __name__ == '__main__':
    main()