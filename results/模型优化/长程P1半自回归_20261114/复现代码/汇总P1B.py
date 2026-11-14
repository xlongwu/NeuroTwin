# coding=utf-8
"""汇总 P1-B 半自回归分段解码小规模试点各臂指标（验证集，EMA best）。

读取各 run 的 验证训练记录.jsonl，按 val metric_selection_h32（staged 协议，
两臂同口径可比）取最佳轮，输出：
  表格/对照汇总.csv（含守护判定：H1–8 MAE 相对对照退化 ≤5%）
  图片/验证曲线.pdf（selection 曲线）
  图片/分阶段对照.pdf（MAE / TemporalPCC 分阶段柱状对照）
  说明/实验总结.md（事实对照 + 谨慎结论）
测试集最终检查由 analysis.evaluate 单独执行，不在此脚本。

用法（仓库根目录）：
    python results/模型优化/长程P1半自回归_20261114/复现代码/汇总P1B.py
"""
import argparse
import csv
import json
from pathlib import Path

ARMS = ['对照', 'P1B']
ARM_LABEL = {'对照': 'Control (P0)', 'P1B': 'P1-B (semi-AR)'}
STAGES = [('HC', 'pretrain'), ('MDD', 'finetune')]
STAGE_KEYS = ['h1_8', 'h9_16', 'h17_32']
METRICS = ['metric_selection_h32', 'metric_mae_h1_32', 'metric_temporal_pcc_h1_32']
for _s in STAGE_KEYS:
    METRICS += [f'metric_mae_{_s}', f'metric_temporal_pcc_{_s}', f'metric_std_ratio_{_s}']
METRICS += ['metric_psd_shape_pcc_h9_16', 'metric_psd_shape_pcc_h17_32',
            'metric_fc_pcc_h17_32', 'metric_temporal_pcc_h17_24', 'metric_temporal_pcc_h25_32']
GUARD_LIMIT = 0.05
EPOCH_REF = 150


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
            'early_stopped': finished and len(records) < EPOCH_REF,
            'incomplete': not finished}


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
    args = parser.parse_args()
    root = Path(args.exp_root)
    for sub in ('表格', '图片', '说明'):
        (root / sub).mkdir(exist_ok=True)

    rows, curves, bestval = [], {}, {}
    for suffix, mode in STAGES:
        control = None
        for arm in ARMS:
            info = load_run(root / f'{arm}_{suffix}')
            if info is None:
                continue
            val = info['best']['val']
            bestval[(arm, suffix)] = val
            row = {'实验臂': arm, '阶段': suffix, '最佳轮次': info['best']['epoch'],
                   '总轮数': info['n_epochs'],
                   '是否早停': '是' if info['early_stopped'] else ('未完成' if info['incomplete'] else '否')}
            row.update({m.replace('metric_', '').upper(): round(val.get(m, float('nan')), 6) for m in METRICS})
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
    csv_path = root / '表格' / '对照汇总.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[表格] {csv_path}（{len(rows)} 行）')

    plt = _font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (suffix, mode_name) in zip(axes, STAGES):
        for arm, points in curves.get(suffix, {}).items():
            xs, ys = zip(*points)
            ax.plot(xs, ys, label=ARM_LABEL.get(arm, arm), linewidth=1.2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Val selection score (staged, lower better)')
        ax.set_title(f'{suffix} ({mode_name})')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle('P1-B semi-autoregressive pilot on 10% subset (validation, EMA)')
    fig.tight_layout()
    fig.savefig(root / '图片' / '验证曲线.pdf')
    plt.close(fig)
    print(f'[图片] {root / "图片" / "验证曲线.pdf"}')

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for col, (suffix, mode_name) in enumerate(STAGES):
        for row_i, (metric, title) in enumerate([('metric_mae', 'MAE (lower better)'),
                                                 ('metric_temporal_pcc', 'Temporal PCC (higher better)')]):
            ax = axes[row_i][col]
            width = 0.35
            for j, arm in enumerate(ARMS):
                val = bestval.get((arm, suffix))
                if val is None:
                    continue
                ys = [val.get(f'{metric}_{s}', float('nan')) for s in STAGE_KEYS]
                ax.bar([i + (j - 0.5) * width for i in range(len(STAGE_KEYS))], ys,
                       width, label=ARM_LABEL.get(arm, arm))
            ax.set_xticks(range(len(STAGE_KEYS)))
            ax.set_xticklabels(['H1–8', 'H9–16', 'H17–32'])
            ax.set_title(f'{suffix} {title}')
            ax.grid(alpha=0.3, axis='y')
            ax.legend(fontsize=8)
    fig.suptitle('P1-B per-stage comparison (validation best, EMA)')
    fig.tight_layout()
    fig.savefig(root / '图片' / '分阶段对照.pdf')
    plt.close(fig)
    print(f'[图片] {root / "图片" / "分阶段对照.pdf"}')

    _write_summary(root, rows, bestval)
    for row in rows:
        print(f"{row['实验臂']}_{row['阶段']}: best@{row['最佳轮次']} "
              f"score={row['SELECTION_H32']} MAE_H1_8={row['MAE_H1_8']} "
              f"PCC_H9_16={row['TEMPORAL_PCC_H9_16']} 守护={row['守护判定']}")


def _write_summary(root, rows, bestval):
    lines = ['# P1-B 半自回归分段解码：小规模从头对照试点总结', '',
             '## 设计', '',
             '- 变体：`--semi_autoregressive True`，受限反馈 H9–24（H9–16 读 H1–8 预测、H17–24 读 H1–8+H9–16 预测；H1–8/H25–32 独立解码），scheduled sampling 教师比例 0.5。',
             '- 新增 `cpm_head.chunk_feedback`（chunk_proj + feedback_logit，prediction adapter）；默认关闭逐位等价正式 P0。',
             '- 因新增参数无法从正式 P0 严格热启动，采用 10% 子集从头训练 + 同臂对照（对照=P0 默认，实验=P0+P1-B），各 HC→MDD 150 轮，batch 32，GPU1，seed 2024。',
             '- 划分与 Token 化消融逐位一致；选模 staged 协议两臂同口径可比。指标为弱模型相对对照，不与正式 P0 绝对值跨比。', '',
             '## 验证集 best 对照（EMA）', '']
    header = ['臂/阶段', 'best@', 'selection', 'MAE H1–8', 'PCC H1–8', 'MAE H9–16', 'PCC H9–16',
              'StdRatio H17–32', 'PSD H17–32', 'FC H17–32', '守护']
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))
    for row in rows:
        def g(k):
            v = row.get(k, float('nan'))
            return f'{v:.4f}' if isinstance(v, (int, float)) else str(v)
        lines.append('| ' + ' | '.join([
            f"{row['实验臂']}/{row['阶段']}", str(row['最佳轮次']), g('SELECTION_H32'),
            g('MAE_H1_8'), g('TEMPORAL_PCC_H1_8'), g('MAE_H9_16'), g('TEMPORAL_PCC_H9_16'),
            g('STD_RATIO_H17_32'), g('PSD_SHAPE_PCC_H17_32'), g('FC_PCC_H17_32'),
            row['守护判定']]) + ' |')
    lines += ['', '## 守护判定', '',
              'H1–8 MAE 相对对照退化 ≤5% 为通过（见上表守护列）。', '',
              '## 结论（事实与推断分离）', '',
              '- 事实：见上表两臂 per-stage 指标差异与守护判定。',
              '- 推断边界：P1-B 主要假设改善 H9–16 轨迹连贯性；长程 H17–32 上限受 BOLD 信号可预测性约束（根因分析 §2），反馈机制未必能突破。需结合 H9–16/H17–24 指标变化判断。',
              '- 待验证：本试点为 10% 子集弱模型，若显示一致收益再议全量；是否采纳由用户决定，不自动转正。', '']
    (root / '说明' / '实验总结.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'[说明] {root / "说明" / "实验总结.md"}')


if __name__ == '__main__':
    main()