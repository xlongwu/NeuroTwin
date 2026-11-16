# coding=utf-8
"""P0 全量实验汇总：per-stage 对比官方 1108 基线 + 守护判定 + 曲线。

用法（仓库根目录）：
    python results/模型优化/长程P0分段损失与主路径_20261113/复现代码/汇总P0.py [EXP_ROOT]

选模口径：jsonl 的 val（EMA 验证）按 metric_selection_h32 取最优轮，与训练时
CheckpointSelector 一致。P0 用 staged 协议、官方用 original 协议，**selection
分数不可跨比**，本脚本只按 per-stage 指标对比。
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = ['AR PL UMing CN', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[4]
STAGES = ('h1_8', 'h9_16', 'h17_32')
METRICS = ('mae', 'temporal_pcc', 'std_ratio', 'psd_shape_pcc', 'fc_pcc')
OFFICIAL = {
    'HC': ROOT / '废弃方案与文件/checkpoints/多尺度相位协同预测方案_1108/neurotwin_pretrain/验证训练记录.jsonl',
    'MDD': ROOT / '废弃方案与文件/checkpoints/多尺度相位协同预测方案_1108/neurotwin_finetune/验证训练记录.jsonl',
}


def load_records(path: Path) -> list:
    if not path.is_file():
        raise FileNotFoundError(f'缺少验证记录: {path}')
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def best_record(records: list) -> dict:
    return min(records, key=lambda r: r['val']['metric_selection_h32'])


def stage_table(rec: dict) -> dict:
    return {f'{m}_{s}': rec['val'][f'metric_{m}_{s}'] for s in STAGES for m in METRICS}


def write_comparison(exp: Path, p0: dict, official: dict) -> Path:
    out = exp / '表格/P0对比.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ['队列,来源,轮次,selection协议,' + ','.join(f'{m}_{s}' for s in STAGES for m in METRICS)]
    for queue in ('HC', 'MDD'):
        for label, rec, protocol in (('官方1108', official[queue], 'original'),
                                     ('P0', p0[queue], 'staged')):
            vals = stage_table(rec)
            lines.append(f'{queue},{label},{rec["epoch"]},{protocol},'
                         + ','.join(f'{vals[k]:.6f}' for k in vals))
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


def guard_judgement(p0_hc: dict, off_hc: dict) -> list:
    p, o = stage_table(p0_hc), stage_table(off_hc)
    verdicts = []
    ratio = p['mae_h1_8'] / o['mae_h1_8']
    verdicts.append(('守护：H1–8 MAE 退化≤5%', ratio <= 1.05,
                     f'P0={p["mae_h1_8"]:.4f} / 官方={o["mae_h1_8"]:.4f}（{ratio:.3f}×）'))
    verdicts.append(('重点：H17–32 Std Ratio 回升（目标≥0.5）', p['std_ratio_h17_32'] >= 0.5,
                     f'P0={p["std_ratio_h17_32"]:.4f} / 官方={o["std_ratio_h17_32"]:.4f}'))
    verdicts.append(('重点：H17–32 PSD Shape PCC 改善',
                     p['psd_shape_pcc_h17_32'] > o['psd_shape_pcc_h17_32'],
                     f'P0={p["psd_shape_pcc_h17_32"]:.4f} / 官方={o["psd_shape_pcc_h17_32"]:.4f}'))
    verdicts.append(('重点：H17–32 FC PCC 改善', p['fc_pcc_h17_32'] > o['fc_pcc_h17_32'],
                     f'P0={p["fc_pcc_h17_32"]:.4f} / 官方={o["fc_pcc_h17_32"]:.4f}'))
    verdicts.append(('允许：H17–32 MAE 上升（去L1预期代价，仅报告）', True,
                     f'P0={p["mae_h17_32"]:.4f} / 官方={o["mae_h17_32"]:.4f}'))
    return verdicts


def write_curves(exp: Path, p0_records: list, off_records: list) -> Path:
    out = exp / '图片/P0曲线.pdf'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], 'metric_std_ratio_h17_32', 'H17–32 Std Ratio'),
                           (axes[1], 'metric_psd_shape_pcc_h17_32', 'H17–32 PSD Shape PCC')):
        for records, label in ((off_records, '官方1108（original选模）'),
                               (p0_records, 'P0（staged选模）')):
            ax.plot([r['epoch'] for r in records], [r['val'][key] for r in records], label=label)
        ax.set_xlabel('轮次')
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def write_summary(exp: Path, p0: dict, official: dict, verdicts: list,
                  p0_records: dict) -> Path:
    out = exp / '说明/实验总结.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    p, o = stage_table(p0['HC']), stage_table(official['HC'])
    lines = [
        '# P0 长程分段损失与主路径实验总结',
        '',
        '> 选模口径：EMA 验证（jsonl val）按 metric_selection_h32 取最优轮。',
        '> P0=staged 协议、官方=original 协议，selection 分数不可跨比，以下按 per-stage 指标对比。',
        '',
        '## HC per-stage 对比（best 轮）',
        '',
        '| 指标 | 官方1108 | P0 | 变化 |',
        '|---|---:|---:|---:|',
    ]
    for s in STAGES:
        for m in METRICS:
            k = f'{m}_{s}'
            lines.append(f'| {k} | {o[k]:.4f} | {p[k]:.4f} | {p[k]-o[k]:+.4f} |')
    lines += ['', '## 守护与重点判定（HC）', '', '| 判定 | 结果 | 数值 |', '|---|:---:|---|']
    for name, ok, detail in verdicts:
        lines.append(f'| {name} | {"通过" if ok else "**未通过**"} | {detail} |')
    mdd_recs = p0_records['MDD']
    pm, om = stage_table(p0['MDD']), stage_table(official['MDD'])
    mdd_ratio = pm['mae_h1_8'] / om['mae_h1_8']
    scores = [r['val']['metric_selection_h32'] for r in mdd_recs]
    lines += ['', '## MDD 阶段', '',
              f'- 实际训练 {len(mdd_recs)} 轮（patience=12 早停），staged 最优轮 {p0["MDD"]["epoch"]}；'
              f'分数自第 1 轮起平台（极差 {max(scores)-min(scores):.4f}）。',
              f'- H1–8 MAE：P0={pm["mae_h1_8"]:.4f} / 官方={om["mae_h1_8"]:.4f}'
              f'（{mdd_ratio:.3f}×，{"≤1.05 守护内" if mdd_ratio <= 1.05 else "**超 5% 守护**"}）',
              f'- H17–32 Std Ratio：{om["std_ratio_h17_32"]:.4f}→{pm["std_ratio_h17_32"]:.4f}；'
              f'PSD Shape PCC：{om["psd_shape_pcc_h17_32"]:.4f}→{pm["psd_shape_pcc_h17_32"]:.4f}',
              '- 说明：staged 协议下 MDD 微调分数无改善即早停，best 模型接近 HC 模型；'
              '官方 MDD 在 original 协议下训满 150 轮。选模协议不同，per-stage 指标可比。']
    lines += ['', '## 已知限制', '',
              '- alpha(H8)≈0.854，短程有 ~15% 振荡泄漏，H1–8 守护已监控。',
              '- H17–32 MAE 允许上升（去 L1 的预期代价）；若 Std Ratio>1.2 需幅值正则。',
              '- MDD 早停（22 轮）：staged 分数平台所致，非训练故障；是否延长/调整由用户决定。', '']
    out.write_text('\n'.join(lines), encoding='utf-8')
    return out


def main() -> None:
    exp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    p0, official, p0_records = {}, {}, {}
    for queue, name in (('HC', 'P0_HC'), ('MDD', 'P0_MDD')):
        records = load_records(exp / name / '验证训练记录.jsonl')
        p0_records[queue] = records
        p0[queue] = best_record(records)
        official[queue] = best_record(load_records(OFFICIAL[queue]))
    csv = write_comparison(exp, p0, official)
    pdf = write_curves(exp, p0_records['HC'], load_records(OFFICIAL['HC']))
    verdicts = guard_judgement(p0['HC'], official['HC'])
    md = write_summary(exp, p0, official, verdicts, p0_records)
    print(f'表格: {csv}\n曲线: {pdf}\n总结: {md}')
    for name, ok, detail in verdicts:
        print(f'[{"通过" if ok else "未通过"}] {name}: {detail}')


if __name__ == '__main__':
    main()