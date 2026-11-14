# coding=utf-8
"""汇总概率预测（分位数回归）小规模试点：逐时距区间校准评价 + 对照点参照。

对 概率_HC/概率_MDD best 权重运行 analysis.probabilistic_eval（测试集），
读取逐时距 coverage/width/median 指标，产出：
  表格/概率校准汇总.csv、图片/概率校准.pdf、说明/实验总结.md。
核心判定：coverage≈名义 0.8 且 width 随 H1→H32 增宽（诚实的长程不确定性）。
点参照复用 P1-B 对照（long_phase_primary 混淆，仅作粗略参照）。

用法（仓库根目录，训练完成后）：
    python results/模型优化/长程概率预测_20261114/复现代码/汇总概率.py --device cuda:1
"""
import argparse
import csv
import json
import sys
from pathlib import Path

# 以文件方式运行时仓库根不在 sys.path，显式加入以便 import 项目模块。
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

COHORTS = [('HC', 'pretrain', 'base_best.pt'), ('MDD', 'finetune', 'finetuned_best.pt')]
NOMINAL = 0.8
METRICS = ['coverage', 'width', 'pinball', 'median_mae', 'median_spatial_pcc']


def _font():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['AR PL UMing CN', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp_root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--skip_eval', action='store_true', help='复用已有评价 JSON，不重跑推理')
    parser.add_argument('--scale', default='10% 子集从头试点', help='规模描述（用于图题/总结标题）')
    args = parser.parse_args()
    root = Path(args.exp_root)
    for sub in ('表格', '图片', '说明'):
        (root / sub).mkdir(exist_ok=True)

    from analysis.probabilistic_eval import evaluate_probabilistic
    data = {}
    for cohort, mode, best in COHORTS:
        ckpt = root / f'概率_{cohort}' / best
        if not ckpt.is_file():
            raise SystemExit(f'缺少权重 {ckpt}（请先完成训练）')
        out_dir = root / cohort
        json_path = out_dir / '指标_测试集.json'
        if not (args.skip_eval and json_path.is_file()):
            evaluate_probabilistic(str(ckpt), str(out_dir), splits=('test',), device=args.device)
        payload = json.loads(json_path.read_text(encoding='utf-8'))
        data[cohort] = payload['interval_metrics']

    hs = list(range(1, 33))
    labels = [f'H{h}' for h in hs]

    def series(cohort, metric):
        block = data[cohort].get(metric, {})
        return [block.get(lab, {}).get('mean', float('nan')) for lab in labels]

    # 汇总表（每队列 × 时距）
    csv_path = root / '表格' / '概率校准汇总.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['队列', '预测范围'] + METRICS + ['width_ratio_h1'])
        for cohort, _, _ in COHORTS:
            width = series(cohort, 'width')
            w1 = width[0]
            for i, lab in enumerate(labels):
                row = [cohort, lab] + [series(cohort, m)[i] for m in METRICS]
                row.append(width[i] / w1 if w1 else float('nan'))
                w.writerow(row)
    print(f'[表格] {csv_path}')

    plt = _font()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for col, (cohort, _, _) in enumerate(COHORTS):
        ax = axes[0][col]
        ax.plot(hs, series(cohort, 'coverage'), 'o-', ms=3, label='覆盖率')
        ax.axhline(NOMINAL, color='r', ls=':', lw=1, label=f'名义 {NOMINAL}')
        ax.set_xlabel('预测时距 h (TR)'); ax.set_ylabel('区间覆盖率')
        ax.set_title(f'{cohort} [q0.1,q0.9] 覆盖率（名义0.8）')
        ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax = axes[1][col]
        ax.plot(hs, series(cohort, 'width'), 'o-', ms=3, color='g', label='区间宽度')
        ax.set_xlabel('预测时距 h (TR)'); ax.set_ylabel('平均区间宽度')
        ax.set_title(f'{cohort} 区间宽度随时距变化')
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(f'概率预测（分位数回归）区间校准：{args.scale}（测试集）')
    fig.tight_layout()
    fig.savefig(root / '图片' / '概率校准.pdf')
    plt.close(fig)
    print(f'[图片] {root / "图片" / "概率校准.pdf"}')

    _write_summary(root, data, series, hs, args.scale)


def _stage(series_fn, cohort, metric, lo, hi):
    vals = [series_fn(cohort, metric)[h - 1] for h in range(lo, hi + 1)]
    vals = [v for v in vals if v == v]
    return sum(vals) / len(vals) if vals else float('nan')


def _write_summary(root, data, series, hs, scale='10% 子集从头试点'):
    lines = [f'# 概率预测（分位数回归）：{scale}总结', '',
             '## 设计', '',
             '- 变体：`--probabilistic True --long_phase_primary False`，分位数 (0.1,0.5,0.9)，QuantileLoss（pinball，无学习权重）。',
             '- 关闭主路径混合：避免 alpha(h) 压缩长程区间造成"区间随时距增宽"假阴性；振荡广播到所有分位数仅作共同平移。',
             f'- out_proj 形状 [1,256]→[3,256] 无法热启动正式 P0，故从头 HC→MDD 150 轮，GPU1，seed2024（{scale}）。',
             '- 核心判定：区间覆盖率≈名义 0.8 且宽度随 H1→H32 增宽（诚实表达长程不可预测性）。点参照仅作粗略参照（long_phase_primary 混淆）。', '',
             '## 逐时距校准（测试集，被试等权）', '']
    header = ['队列', 'cov H1', 'cov H8', 'cov H16', 'cov H32', 'cov H17–32',
              'width H1', 'width H32', 'width增宽倍数', 'medianMAE H1–8', 'medianMAE H17–32']
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))
    for cohort, _, _ in COHORTS:
        cov = series(cohort, 'coverage'); wid = series(cohort, 'width')
        wg = wid[31] / wid[0] if wid[0] else float('nan')
        row = [cohort, f'{cov[0]:.3f}', f'{cov[7]:.3f}', f'{cov[15]:.3f}', f'{cov[31]:.3f}',
               f'{_stage(series, cohort, "coverage", 17, 32):.3f}',
               f'{wid[0]:.3f}', f'{wid[31]:.3f}', f'{wg:.2f}',
               f'{_stage(series, cohort, "median_mae", 1, 8):.3f}',
               f'{_stage(series, cohort, "median_mae", 17, 32):.3f}']
        lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', '## 结论（事实与推断分离）', '',
              '- 事实：见上表与 图片/概率校准.pdf。覆盖率曲线相对名义 0.8 的位置、宽度随时距的变化趋势为核心证据。',
              '- 推断：若长程覆盖率接近名义且宽度单调增宽，说明分位数回归能诚实表达"长程不可预测"的不确定性，'
              '与方向 A（有效时距≈8TR）和根因分析（长程波形不可预测）一致——长程宜用概率/区间而非精确波形。',
              '- 点预测参照：median MAE 与 P1-B 点对照比较仅作粗略参照（本臂关闭 long_phase_primary，中位数非 FFT 锚定，非同口径）。',
              '- caveat：10% 弱模型、单 seed、150 轮可能未完全收敛；分位数交叉已在 forward 排序修复；MDD 冻结 10 轮后区间才适应。',
              '- 待决：是否将概率预测作为长程正式方向由用户决定，不自动采纳。', '']
    (root / '说明' / '实验总结.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'[说明] {root / "说明" / "实验总结.md"}')
    for cohort, _, _ in COHORTS:
        cov = series(cohort, 'coverage'); wid = series(cohort, 'width')
        print(f'{cohort}: cov H1/H32={cov[0]:.3f}/{cov[31]:.3f}, '
              f'width H1/H32={wid[0]:.3f}/{wid[31]:.3f}, 增宽倍数={wid[31]/wid[0]:.2f}')


if __name__ == '__main__':
    main()