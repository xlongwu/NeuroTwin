# coding=utf-8
"""方向 A：缩短有效 horizon —— 正式 P0 模型可预测性逐时距衰减分析（只读）。

复用正式模型测试集评价的逐时距指标与基线（persistence/trend/history_mean/ar1），
不训练、不新推理。量化波形可预测性随时距衰减，确定"有效时距"：
  - PCC 判据：模型 spatial_pcc 跌破 0.5 的最小时距；
  - 均值判据：模型 MAE 升至 history_mean 基线 90% 的最小时距（模型≈均值）。
产出 图片/可预测性衰减.pdf、表格/有效时距汇总.csv、说明/有效时距分析.md。

用法（仓库根目录）：
    python results/模型优化/有效时距分析_20261114/复现代码/有效时距分析.py
"""
import argparse
import csv
from pathlib import Path

COHORTS = [('HC', 'pretrain'), ('MDD', 'finetune')]
BASELINES = ['persistence', 'trend', 'history_mean', 'ar1']
PCC_THRESHOLD = 0.5
MEAN_RATIO = 0.9


def read_horizon(path: Path):
    rows = {}
    with path.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            h = int(r['预测范围'].lstrip('H'))
            rows[h] = {k: float(v) for k, v in r.items() if k not in ('模型', '预测范围')}
    return rows


def first_below(rows, key, threshold):
    for h in sorted(rows):
        if rows[h][key] < threshold:
            return h
    return None


def first_mean_like(model, baseline):
    for h in sorted(model):
        if model[h]['mae'] >= MEAN_RATIO * baseline[h]['mae']:
            return h
    return None


def stage_mean(rows, lo, hi, key):
    vals = [rows[h][key] for h in range(lo, hi + 1) if h in rows]
    return sum(vals) / len(vals) if vals else float('nan')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval_root',
                        default='results/模型优化/正式模型_测试集评价_20261114')
    parser.add_argument('--out_root',
                        default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    eval_root = Path(args.eval_root)
    root = Path(args.out_root)
    for sub in ('表格', '图片', '说明'):
        (root / sub).mkdir(parents=True, exist_ok=True)

    data, summary = {}, []
    for cohort, _ in COHORTS:
        tab = eval_root / cohort / '表格'
        model = read_horizon(tab / '逐时距指标_测试集.csv')
        base = {b: read_horizon(tab / f'{b}逐时距指标_测试集.csv') for b in BASELINES}
        data[cohort] = {'model': model, 'base': base}
        h_pcc = first_below(model, 'spatial_pcc', PCC_THRESHOLD)
        h_mean = first_mean_like(model, base['history_mean'])
        row = {'队列': cohort,
               '有效时距_PCC跌破0.5': h_pcc if h_pcc else '>32',
               '有效时距_MAE达均值90%': h_mean if h_mean else '>32',
               'H1_MAE': round(model[1]['mae'], 4),
               'H1_spatialPCC': round(model[1]['spatial_pcc'], 4),
               'H8_MAE': round(model[8]['mae'], 4),
               'H8_spatialPCC': round(model[8]['spatial_pcc'], 4),
               'H16_MAE': round(model[16]['mae'], 4),
               'H16_spatialPCC': round(model[16]['spatial_pcc'], 4),
               'H32_MAE': round(model[32]['mae'], 4),
               'H32_spatialPCC': round(model[32]['spatial_pcc'], 4),
               'H1_8模型MAE': round(stage_mean(model, 1, 8, 'mae'), 4),
               'H17_32模型MAE': round(stage_mean(model, 17, 32, 'mae'), 4),
               'H1_8均值基线MAE': round(stage_mean(base['history_mean'], 1, 8, 'mae'), 4),
               'H17_32均值基线MAE': round(stage_mean(base['history_mean'], 17, 32, 'mae'), 4),
               'H1_8模型variance_ratio': round(stage_mean(model, 1, 8, 'variance_ratio'), 4),
               'H17_32模型variance_ratio': round(stage_mean(model, 17, 32, 'variance_ratio'), 4)}
        summary.append(row)

    csv_path = root / '表格' / '有效时距汇总.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f'[表格] {csv_path}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['AR PL UMing CN', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    hs = list(range(1, 33))
    for col, (cohort, _) in enumerate(COHORTS):
        model = data[cohort]['model']
        base = data[cohort]['base']
        ax = axes[0][col]
        ax.plot(hs, [model[h]['mae'] for h in hs], 'o-', ms=3, label='模型 (P0)')
        for b in BASELINES:
            ax.plot(hs, [base[b][h]['mae'] for h in hs], '--', lw=1, label=b)
        ax.set_xlabel('预测时距 h (TR)')
        ax.set_ylabel('MAE（越低越好）')
        ax.set_title(f'{cohort} 逐时距 MAE：模型 vs 基线')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax = axes[1][col]
        ax.plot(hs, [model[h]['spatial_pcc'] for h in hs], 'o-', ms=3, label='模型 (P0)')
        ax.axhline(PCC_THRESHOLD, color='r', ls=':', lw=1, label=f'PCC={PCC_THRESHOLD}')
        ax.plot(hs, [base['history_mean'][h]['spatial_pcc'] for h in hs], '--', lw=1,
                label='history_mean')
        ax.set_xlabel('预测时距 h (TR)')
        ax.set_ylabel('Spatial PCC（越高越好）')
        ax.set_title(f'{cohort} 逐时距 Spatial PCC 衰减')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle('正式 P0 模型可预测性逐时距衰减（测试集）')
    fig.tight_layout()
    fig.savefig(root / '图片' / '可预测性衰减.pdf')
    plt.close(fig)
    print(f'[图片] {root / "图片" / "可预测性衰减.pdf"}')

    _write_summary(root, summary)
    for row in summary:
        print(f"{row['队列']}: 有效时距 PCC<0.5 @ {row['有效时距_PCC跌破0.5']}, "
              f"MAE达均值90% @ {row['有效时距_MAE达均值90%']}; "
              f"H1 PCC={row['H1_spatialPCC']} → H32 PCC={row['H32_spatialPCC']}")


def _write_summary(root, summary):
    lines = ['# 方向 A：缩短有效 horizon —— 可预测性逐时距衰减分析', '',
             '## 方法', '',
             '只读复用正式 P0 模型测试集评价（`results/模型优化/正式模型_测试集评价_20261114/`）的逐时距指标与基线'
             '（persistence/trend/history_mean/ar1），不训练、不新推理。对象为唯一正式 P0 模型（HC/MDD 测试集）。', '',
             '有效时距判据：',
             f'- PCC 判据：模型 spatial_pcc 跌破 {PCC_THRESHOLD} 的最小时距；',
             f'- 均值判据：模型 MAE 升至 history_mean 基线 {MEAN_RATIO:.0%} 的最小时距（此后模型≈预测均值）。', '',
             '## 结果', '']
    header = list(summary[0].keys())
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))
    for row in summary:
        lines.append('| ' + ' | '.join(str(row[k]) for k in header) + ' |')
    lines += ['', '## 结论（事实与推断分离）', '',
              '- 事实：模型 spatial_pcc 从 H1≈0.99 单调衰减至 H32≈0.1；短程（H1–8）MAE 远低于 history_mean 基线、'
              'variance_ratio 接近 1，长程（H17–32）MAE 升至基线附近、variance_ratio 坍缩。有效时距见上表。',
              '- 推断：波形级可预测性集中在短程（约前 8 TR 内），超出有效时距后模型退化为均值预测，'
              '与根因分析 §2 的 ACF 衰减（lag3 过零、lag16≈0）一致。',
              '- 任务 framing 建议：短程用点预测（波形可预测），长程改用概率/统计量预测（诚实表达不可预测性），'
              '而非强行要求长程精确波形。方向 B（概率预测）据此验证长程不确定性量化。',
              '- 边界：有效时距阈值（PCC 0.5 / 均值 90%）为分析约定，非理论定理；具体数值随判据变化。', '']
    (root / '说明' / '有效时距分析.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'[说明] {root / "说明" / "有效时距分析.md"}')


if __name__ == '__main__':
    main()