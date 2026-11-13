# coding=utf-8
"""一次性测试集最终检查（小规模数据说明.txt：测试集保留给最终检查，不用于迭代选模）。

对每个已完成臂的 HC/MDD best 权重执行 analysis.evaluate(--splits test)，
从各 run 的 评估_test/指标_测试集.json 提取分段 MAE/Temporal PCC，
汇总到 表格/测试集最终检查.csv。须在全部臂训练完成后运行一次。

用法（任意目录，脚本自动切到仓库根）：
    python results/模型优化/时间Token化_小规模验证_20261112/复现代码/最终测试评估.py
"""
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                     # 权重内 split_file 为仓库相对路径

EXP = Path(__file__).resolve().parents[1]
ARMS = ['对照', 'C', 'B', 'BC', 'AC', 'A']
STAGES = [('HC', 'pretrain', 'base_best.pt'), ('MDD', 'finetune', 'finetuned_best.pt')]
SEGMENTS = ['H1_8', 'H9_16', 'H17_32', 'H1_32']


def main():
    import torch
    from analysis.evaluate import evaluate
    device = 'cuda:1' if torch.cuda.is_available() else 'cpu'
    rows = []
    for arm in ARMS:
        for suffix, mode, best_name in STAGES:
            run_dir = EXP / f'{arm}_{suffix}'
            ckpt = run_dir / best_name
            if not ckpt.is_file():
                print(f'[skip] {arm}_{suffix}: 无 {best_name}')
                continue
            out_dir = run_dir / '评估_test'
            print(f'[eval] {arm}_{suffix} → {out_dir}')
            evaluate(str(ckpt), str(out_dir), eval_splits=('test',), device=device)
            report = json.loads((out_dir / '指标_测试集.json').read_text(encoding='utf-8'))
            traj = report['trajectory_metrics']
            row = {'实验臂': arm, '阶段': suffix}
            for seg in SEGMENTS:
                row[f'MAE_{seg}'] = round(traj['mae'][seg]['mean'], 6)
                row[f'PCC_{seg}'] = round(traj['temporal_pcc'][seg]['mean'], 6)
            rows.append(row)
    if not rows:
        raise SystemExit('没有可评估的权重')
    csv_path = EXP / '表格' / '测试集最终检查.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[表格] {csv_path}（{len(rows)} 行）')


if __name__ == '__main__':
    main()