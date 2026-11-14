# coding=utf-8
"""P1-A 查询增强实验汇总：per-stage 对比 P0 基线 + query_scales 诊断 + 守护判定 + 曲线。

用法（仓库根目录）：
    python results/模型优化/长程P1查询增强_20261113/复现代码/汇总P1.py [EXP_ROOT]

对照=现有 P0_HC/P0_MDD best（staged 选模，不重训）。选模口径：jsonl 的 val（EMA）
按 metric_selection_h32 取最优轮。P1 比 P0 多训 150 轮，改善可能部分来自额外训练。
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

plt.rcParams['font.family'] = ['AR PL UMing CN', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[4]
STAGES = ('h1_8', 'h9_16', 'h17_32')
METRICS = ('mae', 'temporal_pcc', 'std_ratio', 'psd_shape_pcc', 'fc_pcc')
P0_ROOT = ROOT / 'results/模型优化/长程P0分段损失与主路径_20261113'
QS_KEY = 'cpm_head.dynamic_adapter.query_scales'


def load_records(path: Path) -> list:
    if not path.is_file():
        raise FileNotFoundError(f'缺少验证记录: {path}')
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def best_record(records: list) -> dict:
    return min(records, key=lambda r: r['val']['metric_selection_h32'])


def stage_table(rec: dict) -> dict:
    return {f'{m}_{s}': rec['val'][f'metric_{m}_{s}'] for s in STAGES for m in METRICS}


def query_scales(weight_path: Path) -> list:
    sd = torch.load(weight_path, map_location='cpu', weights_only=True)['state_dict']
    return sd[QS_KEY].tolist()


def write_comparison(exp: Path, p1: dict, p0: dict) -> Path:
    out = exp / '表格/P1对比.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ['队列,来源,轮次,' + ','.join(f'{m}_{s}' for s in STAGES for m in METRICS)]
    for queue in ('HC', 'MDD'):
        for label, rec in (('P0基线', p0[queue]), ('P1_A', p1[queue])):
            vals = stage_table(rec)
            lines.append(f'{queue},{label},{rec["epoch"]},'
                         + ','.join(f'{vals[k]:.6f}' for k in vals))
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


def guard_judgement(p1_hc: dict, p0_hc: dict) -> list:
    p, o = stage_table(p1_hc), stage_table(p0_hc)
    ratio = p['mae_h1_8'] / o['mae_h1_8']
    return [
        ('守护：H1–8 MAE 退化≤5%（vs P0）', ratio <= 1.05,
         f'P1={p["mae_h1_8"]:.4f} / P0={o["mae_h1_8"]:.4f}（{ratio:.3f}×）'),
        ('重点：H17–32 Std Ratio 优于 P0', p['std_ratio_h17_32'] > o['std_ratio_h17_32'],
         f'P1={p["std_ratio_h17_32"]:.4f} / P0={o["std_ratio_h17_32"]:.4f}'),
        ('重点：H17–32 PSD Shape PCC 优于 P0',
         p['psd_shape_pcc_h17_32'] > o['psd_shape_pcc_h17_32'],
         f'P1={p["psd_shape_pcc_h17_32"]:.4f} / P0={o["psd_shape_pcc_h17_32"]:.4f}'),
        ('重点：H17–32 FC PCC 优于 P0', p['fc_pcc_h17_32'] > o['fc_pcc_h17_32'],
         f'P1={p["fc_pcc_h17_32"]:.4f} / P0={o["fc_pcc_h17_32"]:.4f}'),
    ]


def write_curves(exp: Path, p1_records: list, p0_records: list) -> Path:
    out = exp / '图片/P1曲线.pdf'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], 'metric_std_ratio_h17_32', 'H17–32 Std Ratio'),
                           (axes[1], 'metric_psd_shape_pcc_h17_32', 'H17–32 PSD Shape PCC')):
        for records, label in ((p0_records, 'P0 基线'), (p1_records, 'P1-A 查询增强')):
            ax.plot([r['epoch'] for r in records], [r['val'][key] for r in records], label=label)
        ax.set_xlabel('轮次')
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def write_summary(exp: Path, p1: dict, p0: dict, verdicts: list,
                  p1_records: dict, qs: dict) -> Path:
    out = exp / '说明/实验总结.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    p, o = stage_table(p1['HC']), stage_table(p0['HC'])
    lines = [
        '# P1-A 查询增强实验总结',
        '',
        '> 干预：从 P0_HC best 热启动，加载后重置 query_scales=1.0（保持可训练），带 P0 三开关续训 150 轮。',
        '> 对照=现有 P0 best（staged 选模，EMA val 取最优轮）。P1 多训 150 轮，改善可能部分来自额外训练。',
        '',
        '## HC per-stage 对比（best 轮）',
        '',
        '| 指标 | P0 基线 | P1-A | 变化 |',
        '|---|---:|---:|---:|',
    ]
    for s in STAGES:
        for m in METRICS:
            k = f'{m}_{s}'
            lines.append(f'| {k} | {o[k]:.4f} | {p[k]:.4f} | {p[k]-o[k]:+.4f} |')
    lines += ['', '## 守护与重点判定（HC）', '', '| 判定 | 结果 | 数值 |', '|---|:---:|---|']
    for name, ok, detail in verdicts:
        lines.append(f'| {name} | {"通过" if ok else "**未通过**"} | {detail} |')
    lines += ['', '## query_scales 诊断（关键）', '',
              f'- P0_HC best：{qs["P0_HC"]}',
              f'- P1_HC best：{qs["P1_HC"]}',
              '- 解读：若 P1 终值仍被拉回 ~0.1，说明目标函数偏好弱查询（瓶颈是目标而非初始化）；'
              '若保持高位且指标改善，说明缩放瓶颈解除有效。']
    kept_high = min(qs['P1_HC']) > 0.5
    conclusion = ('缩放瓶颈可解除（模型接受强查询依赖），但长程统计量收益有限——'
                  '长程上限仍受信号可预测性约束。' if kept_high else
                  '模型把缩放拉回低位，说明目标函数偏好弱查询，瓶颈在目标而非初始化。')
    lines += [f'- 实测结论：{conclusion}', '']
    pm, om = stage_table(p1['MDD']), stage_table(p0['MDD'])
    mdd_recs = p1_records['MDD']
    mdd_ratio = pm['mae_h1_8'] / om['mae_h1_8']
    lines += ['## MDD 阶段', '',
              f'- 实际训练 {len(mdd_recs)} 轮，staged 最优轮 {p1["MDD"]["epoch"]}。',
              f'- H1–8 MAE：P1={pm["mae_h1_8"]:.4f} / P0={om["mae_h1_8"]:.4f}'
              f'（{mdd_ratio:.3f}×，{"≤1.05 守护内" if mdd_ratio <= 1.05 else "**超 5% 守护**"}）',
              f'- H17–32 Std Ratio：{om["std_ratio_h17_32"]:.4f}→{pm["std_ratio_h17_32"]:.4f}；'
              f'PSD Shape PCC：{om["psd_shape_pcc_h17_32"]:.4f}→{pm["psd_shape_pcc_h17_32"]:.4f}', '']
    lines += ['## 已知限制', '',
              '- 对照非" P0 续训"，P1 多训 150 轮的贡献无法与重置效应完全分离。',
              '- MDD 不重置 query_scales，继承 HC 适应值。', '']
    out.write_text('\n'.join(lines), encoding='utf-8')
    return out


def main() -> None:
    exp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    p1, p0, p1_records = {}, {}, {}
    for queue, name in (('HC', 'P1_HC'), ('MDD', 'P1_MDD')):
        records = load_records(exp / name / '验证训练记录.jsonl')
        p1_records[queue] = records
        p1[queue] = best_record(records)
        p0[queue] = best_record(load_records(P0_ROOT / f'P0_{queue}/验证训练记录.jsonl'))
    qs = {'P0_HC': query_scales(P0_ROOT / 'P0_HC/base_best.pt'),
          'P1_HC': query_scales(exp / 'P1_HC/base_best.pt')}
    csv = write_comparison(exp, p1, p0)
    pdf = write_curves(exp, p1_records['HC'], load_records(P0_ROOT / 'P0_HC/验证训练记录.jsonl'))
    verdicts = guard_judgement(p1['HC'], p0['HC'])
    md = write_summary(exp, p1, p0, verdicts, p1_records, qs)
    print(f'表格: {csv}\n曲线: {pdf}\n总结: {md}')
    print(f'query_scales P0_HC={qs["P0_HC"]} P1_HC={qs["P1_HC"]}')
    for name, ok, detail in verdicts:
        print(f'[{"通过" if ok else "未通过"}] {name}: {detail}')


if __name__ == '__main__':
    main()