# coding=utf-8
"""汇总时间Token化小规模验证各臂指标（验证集，EMA best）。

读取各 run 的 验证训练记录.jsonl，按 val metric_selection_h32 取最佳轮，
输出 表格/验证指标对比.csv（含守护判定：H1–8 MAE 相对对照退化 ≤5%）与
图片/验证曲线.pdf。测试集最终检查由 analysis.evaluate 单独执行，不在此脚本。

用法（仓库根目录）：
    python results/模型优化/时间Token化_小规模验证_20261112/复现代码/汇总指标.py
"""
import argparse
import csv
import json
from pathlib import Path

ARMS = ['对照', 'C', 'B', 'BC', 'AC', 'A']
ARM_LABEL = {'对照': 'Control', 'C': 'C (conv)', 'B': 'B (multiscale)',
             'BC': 'BC (multi+conv)', 'AC': 'AC (overlap+conv)', 'A': 'A (overlap)'}
STAGES = [('HC', 'pretrain'), ('MDD', 'finetune')]
METRICS = ['metric_selection_h32',
           'metric_mae_h1_8', 'metric_temporal_pcc_h1_8',
           'metric_mae_h9_16', 'metric_temporal_pcc_h9_16',
           'metric_mae_h17_32', 'metric_temporal_pcc_h17_32',
           'metric_mae_h1_32', 'metric_temporal_pcc_h1_32']
GUARD_LIMIT = 0.05


def load_run(run_dir: Path):
    path = run_dir / '验证训练记录.jsonl'
    if not path.is_file():
        return None
    records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not records:
        return None
    best = min(records, key=lambda r: r['val']['metric_selection_h32'])
    last_name = 'base_last.pt' if run_dir.name.endswith('_HC') else 'finetuned_last.pt'
    finished = (run_dir / last_name).is_file()
    return {'best': best, 'records': records, 'n_epochs': len(records),
            'early_stopped': finished and len(records) < 150,
            'incomplete': not finished}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp_root', default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    root = Path(args.exp_root)
    (root / '表格').mkdir(exist_ok=True)
    (root / '图片').mkdir(exist_ok=True)

    rows, curves = [], {}
    for suffix, mode in STAGES:
        control = None
        for arm in ARMS:
            run_dir = root / f'{arm}_{suffix}'
            info = load_run(run_dir)
            if info is None:
                continue
            val = info['best']['val']
            row = {'实验臂': arm, '阶段': suffix, '最佳轮次': info['best']['epoch'],
                   '总轮数': info['n_epochs'],
                   '是否早停': '是' if info['early_stopped'] else ('未完成' if info['incomplete'] else '否')}
            row.update({m.replace('metric_', '').upper(): round(val[m], 6) for m in METRICS})
            if arm == '对照':
                control = val['metric_mae_h1_8']
                row['H1_8_MAE相对对照变化'] = ''
                row['守护判定'] = '基准'
            elif control is not None:
                delta = (val['metric_mae_h1_8'] - control) / control
                row['H1_8_MAE相对对照变化'] = f'{delta * 100:+.2f}%'
                row['守护判定'] = '通过' if delta <= GUARD_LIMIT else '不通过'
            rows.append(row)
            curves.setdefault(suffix, {})[arm] = [
                (r['epoch'], r['val']['metric_selection_h32']) for r in info['records']]

    if not rows:
        raise SystemExit('未找到任何 run 的 验证训练记录.jsonl')
    csv_path = root / '表格' / '验证指标对比.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[表格] {csv_path}（{len(rows)} 行）')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    for ax, (suffix, mode_name) in zip(axes, STAGES):
        for arm, points in curves.get(suffix, {}).items():
            xs, ys = zip(*points)
            ax.plot(xs, ys, label=ARM_LABEL.get(arm, arm), linewidth=1.2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Val selection score (lower is better)')
        ax.set_title(f'{suffix} ({mode_name})')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle('Tokenization ablation on 10% subset (validation, EMA)')
    fig.tight_layout()
    pdf_path = root / '图片' / '验证曲线.pdf'
    fig.savefig(pdf_path)
    print(f'[图片] {pdf_path}')

    for row in rows:
        print(f"{row['实验臂']}_{row['阶段']}: best@{row['最佳轮次']} "
              f"score={row['SELECTION_H32']} MAE_H1_8={row['MAE_H1_8']} "
              f"PCC_H1_8={row['TEMPORAL_PCC_H1_8']} 守护={row['守护判定']}")


if __name__ == '__main__':
    main()