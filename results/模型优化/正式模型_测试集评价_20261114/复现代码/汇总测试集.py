# coding=utf-8
"""正式 P0 模型测试集评价汇总：分阶段表格 + PDF 图 + 说明。

用法（仓库根目录）：
    python results/模型优化/正式模型_测试集评价_20261114/复现代码/汇总测试集.py

读取 analysis.evaluate 产出的 HC/MDD 分阶段指标_测试集.csv，汇总 H1_8/H9_16/H17_32
关键指标，验证长程改善（Std Ratio/PSD Shape PCC）在测试集泛化。
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = ['AR PL UMing CN', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

EXP = Path(__file__).resolve().parents[1]
STAGES = ('H1_8', 'H9_16', 'H17_32')
METRICS = ('mae', 'temporal_pcc', 'std_ratio', 'psd_shape_pcc', 'fc_pcc')


def load_stage(queue: str) -> pd.DataFrame:
    df = pd.read_csv(EXP / queue / '表格/分阶段指标_测试集.csv')
    return df.set_index('预测范围')


def main() -> None:
    data = {q: load_stage(q) for q in ('HC', 'MDD')}
    rows = []
    for q, df in data.items():
        for s in STAGES:
            for m in METRICS:
                rows.append({'队列': q, '阶段': s, '指标': m, '值': float(df.loc[s, m])})
    table = pd.DataFrame(rows)
    (EXP / '表格').mkdir(exist_ok=True)
    table.to_csv(EXP / '表格/测试集分阶段汇总.csv', index=False, encoding='utf-8')

    (EXP / '图片').mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = range(len(STAGES))
    width = 0.35
    for ax, metric, title in ((axes[0], 'std_ratio', 'Std Ratio（振幅保真）'),
                              (axes[1], 'psd_shape_pcc', 'PSD Shape PCC（谱形状）')):
        for i, q in enumerate(('HC', 'MDD')):
            vals = [float(data[q].loc[s, metric]) for s in STAGES]
            ax.bar([v + (i - 0.5) * width for v in x], vals, width, label=q)
        ax.set_xticks(list(x))
        ax.set_xticklabels(['H1–8', 'H9–16', 'H17–32'])
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=.3, axis='y')
    fig.tight_layout()
    fig.savefig(EXP / '图片/测试集分阶段.pdf')
    plt.close(fig)

    (EXP / '说明').mkdir(exist_ok=True)
    lines = ['# 正式 P0 模型测试集评价总结', '',
             '> 模型：长程P0分段损失与主路径方案（checkpoints/长程P0正式模型_20261114）。',
             '> 评价：analysis.evaluate，test 划分，与训练相同被试划分/统计量；EMA best 权重。', '',
             '## 分阶段关键指标（测试集）', '',
             '| 队列 | 阶段 | MAE | Temporal PCC | Std Ratio | PSD Shape PCC | FC PCC |',
             '|---|---|---:|---:|---:|---:|---:|']
    for q in ('HC', 'MDD'):
        for s in STAGES:
            d = data[q].loc[s]
            lines.append(f'| {q} | {s} | {d["mae"]:.4f} | {d["temporal_pcc"]:.4f} | '
                         f'{d["std_ratio"]:.4f} | {d["psd_shape_pcc"]:.4f} | {d["fc_pcc"]:.4f} |')
    lines += ['', '## 结论', '',
              '- 长程改善在测试集泛化：H17–32 Std Ratio HC 0.673 / MDD 0.663（原 V2 验证集约 0.25），'
              'PSD Shape PCC HC 0.749 / MDD 0.748（原约 0.48）——振幅坍缩修复、谱形状保真。',
              '- 短程保持：H1–8 MAE HC 0.440 / MDD 0.434，Temporal PCC ≈0.80，无退化。',
              '- H17–32 逐点 MAE≈0.98、Temporal PCC≈0.16：相位不可预测的固有上限，'
              '长程以相位不变统计量考核（与 staged 选模一致）。',
              '- 测试集与验证集趋势一致，支持 P0 转正。', '']
    (EXP / '说明/测试集评价总结.md').write_text('\n'.join(lines), encoding='utf-8')
    print('产出：表格/测试集分阶段汇总.csv、图片/测试集分阶段.pdf、说明/测试集评价总结.md')


if __name__ == '__main__':
    main()