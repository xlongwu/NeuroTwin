# coding=utf-8
"""复用已有全量测试指标，汇总当前两份正式模型；不训练、不运行推理。

仓库根目录运行：
    python results/模型优化/正式模型_测试集评价_20261116/复现代码/汇总正式模型.py
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
EXP = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/模型优化/概率分段保真_全量_20261116/评价'
REPORT = ROOT / 'docs/分析结果/正式模型测试集评价_20261116.md'
COHORTS = {'HC': 'pretrain', 'MDD': 'finetune'}
CONFIGS = {'P0': 'configs/neurotwin.json',
           '概率分段保真': 'configs/neurotwin_probabilistic.json'}
ARMS = {'P0': 'P0对照', '概率分段保真': '概率保真', '历史纯概率': '纯概率'}
STAGES = ('H1_8', 'H9_16', 'H17_32', 'H1_32')
METRICS = ('mae', 'temporal_pcc', 'std_ratio', 'psd_shape_pcc', 'fc_pcc', 'fc_mse')


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def mean(block: dict, metric: str, label: str) -> float:
    return block[metric][label]['mean']


def stage_mean(block: dict, metric: str, lo: int = 17, hi: int = 32) -> float:
    return sum(mean(block, metric, f'H{h}') for h in range(lo, hi + 1)) / (hi - lo + 1)


def load_sources(source: Path) -> tuple[dict, list[dict]]:
    """校验正式身份、实际权重及同队列评价口径，避免复用过期模型指标。"""
    data, records = {}, []
    configs = {name: read_json(ROOT / path) for name, path in CONFIGS.items()}
    for cohort, mode in COHORTS.items():
        group = {}
        for name, arm in ARMS.items():
            path = source / f'{arm}_{cohort}/指标_测试集.json'
            payload = read_json(path)
            protocol = payload['protocol']
            if (protocol['split'], protocol['horizon'], protocol['mode']) != ('test', 32, mode):
                raise ValueError(f'评价范围不匹配：{path}')
            record = {'模型': name, '队列': cohort,
                      '身份': '正式' if name in CONFIGS else '历史对照',
                      '评价来源': path.relative_to(ROOT).as_posix(),
                      '评价文件SHA256': sha256(path),
                      '权重SHA256': payload['checkpoint']['sha256'],
                      'best轮次': payload['checkpoint']['epoch_1based'],
                      '划分哈希': payload['split_hash'], '被试数': payload['n_subjects'],
                      '锚点数': payload['trajectory_metrics']['mae']['H1_32']['n_tasks']}
            if name in CONFIGS:
                config = configs[name]
                registered = config['weights'][mode]
                actual_sha = sha256(ROOT / registered['path'])
                if not (record['权重SHA256'] == registered['sha256'] == actual_sha):
                    raise ValueError(f'评价与正式权重SHA256不一致：{name}/{cohort}')
                if record['best轮次'] != registered['epoch']:
                    raise ValueError(f'评价与登记best轮次不一致：{name}/{cohort}')
                if protocol['probabilistic_fidelity'] != (name == '概率分段保真'):
                    raise ValueError(f'损失口径不匹配：{name}/{cohort}')
                record.update({'正式配置': CONFIGS[name], '配置文件SHA256': sha256(ROOT / CONFIGS[name]),
                               '正式权重': registered['path']})
            if name == 'P0':
                old_path = ROOT / f'results/模型优化/正式模型_测试集评价_20261114/{cohort}/指标_测试集.json'
                old = read_json(old_path)
                if old['protocol']['split_hash'] != payload['split_hash']:
                    raise ValueError(f'P0历史划分不匹配：{cohort}')
                for metric, labels in old['trajectory_metrics'].items():
                    for label, stats in labels.items():
                        if stats['mean'] != mean(payload['trajectory_metrics'], metric, label):
                            raise ValueError(f'P0历史指标不一致：{cohort}/{metric}/{label}')
                record['P0历史评价来源'] = old_path.relative_to(ROOT).as_posix()
                record['P0历史评价文件SHA256'] = sha256(old_path)
            group[name] = payload
            records.append(record)
        p0 = group['P0']
        for name, payload in group.items():
            if (payload['split_hash'], payload['n_subjects'], payload['protocol']['aggregation']) != (
                    p0['split_hash'], p0['n_subjects'], p0['protocol']['aggregation']):
                raise ValueError(f'被试划分或聚合口径不一致：{name}/{cohort}')
            # 分段区间平均沿用原门槛口径；完整H32时距拥有相同被试和锚点数。
            for block in (payload['trajectory_metrics'], payload['horizon_metrics'],
                          payload.get('interval_metrics', {})):
                for labels in block.values():
                    for stats in labels.values():
                        if (stats['n_subjects'], stats['n_tasks']) != (
                                p0['n_subjects'], p0['trajectory_metrics']['mae']['H1_32']['n_tasks']):
                            raise ValueError(f'指标样本数不一致：{name}/{cohort}')
        data[cohort] = group
    return data, records


def summarize(data: dict) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    stages, horizons, intervals, gates = [], [], [], []
    for cohort, group in data.items():
        for name in CONFIGS:
            payload = group[name]
            views = [('点预测' if name == 'P0' else 'sorted中位数', 'trajectory_metrics')]
            if name == '概率分段保真':
                views.append(('真中位数通道', 'trajectory_metrics_true_median'))
            for view, key in views:
                for stage in STAGES:
                    stages.append({'模型': name, '队列': cohort, '点口径': view, '阶段': stage,
                                   **{metric: mean(payload[key], metric, stage) for metric in METRICS}})
            for h in range(1, 33):
                block = payload['horizon_metrics']
                horizons.append({'模型': name, '队列': cohort, '时距': h,
                                 **{metric: mean(block, metric, f'H{h}')
                                    for metric in ('mae', 'rmse', 'spatial_pcc')}})
        new, pure, p0 = (group[name] for name in ('概率分段保真', '历史纯概率', 'P0'))
        block = new['interval_metrics']
        w1 = mean(block, 'width', 'H1')
        for h in range(1, 33):
            intervals.append({'模型': '概率分段保真', '队列': cohort, '时距': h,
                              **{metric: mean(block, metric, f'H{h}') for metric in
                                 ('coverage', 'width', 'pinball', 'median_mae', 'median_spatial_pcc')},
                              '相对H1宽度': mean(block, 'width', f'H{h}') / w1})
        coverage = stage_mean(block, 'coverage')
        width_ratio = stage_mean(block, 'width') / stage_mean(pure['interval_metrics'], 'width')
        std_p0 = mean(p0['trajectory_metrics'], 'std_ratio', 'H17_32')
        std_pure = mean(pure['trajectory_metrics'], 'std_ratio', 'H17_32')
        recovery = (mean(new['trajectory_metrics'], 'std_ratio', 'H17_32') - std_pure) / (std_p0 - std_pure)
        recovery_true = (mean(new['trajectory_metrics_true_median'], 'std_ratio', 'H17_32') - std_pure) / (std_p0 - std_pure)
        escape = new['quantile_permutation']['escape']
        gate = {'队列': cohort, 'cov_H17_32': coverage, 'G1_通过': abs(coverage - 0.8) <= 0.05,
                'G2_宽度比': width_ratio, 'G2_通过': width_ratio >= 0.9,
                'G3_补回_sorted': recovery, 'G3_补回_真通道': recovery_true, 'G3_通过': recovery >= 0.6,
                '逸出占比': escape, 'G4_通过': escape <= 0.1}
        gate['全部通过'] = all(gate[f'G{i}_通过'] for i in range(1, 5))
        gates.append(gate)
    return stages, horizons, intervals, gates


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def table(headers: list[str], rows: list[list]) -> list[str]:
    return ['| ' + ' | '.join(headers) + ' |',
            '|' + '|'.join('---' for _ in headers) + '|',
            *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]]


def write_report(path: Path, out: Path, data: dict, records: list[dict], stages: list[dict], gates: list[dict]) -> None:
    def link(target: Path) -> str:
        return Path(os.path.relpath(target, path.parent)).as_posix()

    lines = ['# 正式模型统一测试集评价（2026-11-16）', '',
             '> 复用已完成的全量测试评价；本次未重训、未重新推理。正式模型为 P0 与概率分段保真，纯概率仅为历史对照。', '',
             '## 主要结论', '',
             '两份正式模型分别承担短程点预测与长程概率区间。概率分段保真在 HC/MDD 的长程 H17–32 覆盖率为 '
             f'{gates[0]["cov_H17_32"]:.3f}/{gates[1]["cov_H17_32"]:.3f}（名义 0.8），'
             f'相对历史纯概率补回 P0 振幅保真差距的 {gates[0]["G3_补回_sorted"]:.1%}/{gates[1]["G3_补回_sorted"]:.1%}，四门槛均通过。[1–2]', '',
             '短程 H1–8 的 P0 MAE 为 0.440/0.434，概率中位数为 0.482/0.446；概率臂短程点误差略高。'
             '长程中位数 MAE 为 0.995/0.973，与 P0 的 0.988/0.973 接近；这体现点误差与统计保真的取舍，'
             '不能把本次结果表述为所有指标均改善。所有结论限于固定划分、单训练 seed 2024，尚无多 seed 稳健性证据。[1–2]', '',
             '## 正式身份与评价样本', '',
             'HC 测试集 231 人、1848 个锚点；MDD 264 人、2112 个锚点，每人 8 个锚点。'
             '同队列三臂的划分哈希、被试数、锚点数及聚合口径一致。输入为 116 ROI、64 TR 历史，'
             '输出未来 32 TR；TR=2 秒。沿用原始扫描前 32 TR 校准与历史 RevIN。'
             '训练数据来自用户指定的外部 AAL116 数据与官方固定划分；本次只读取评价文件和登记权重，未以仓库 data/ 替代。[1–3]', '']
    formal = [r for r in records if r['身份'] == '正式']
    lines += table(['模型', '队列', 'best轮次', '权重SHA256前12位', '划分哈希'],
                   [[r['模型'], r['队列'], r['best轮次'], r['权重SHA256'][:12], r['划分哈希']] for r in formal])
    lines += ['', '权重按当前正式配置登记；实际文件 SHA256 与评价来源完全一致。'
              '概率臂原评价路径指向训练产物，登记路径指向其同 SHA256 副本。'
              '复用 P0 的全部历史分阶段指标均值与 2026-11-14 正式评价逐项相等。[3–4]', '',
              '## 点预测与中位数：分阶段保真', '',
              'MAE 在固定校准后的 ROI 信号尺度计算；Temporal PCC 沿时序计算，Std Ratio 为时间标准差比（接近 1 表示振幅更接近真实），'
              'PSD Shape PCC 与 FC PCC 分别表示谱形状、功能连接模式相关。每个锚点先计算指标，被试内平均后跨被试等权；'
              '下表均为该均值，并非将各被试拼接后计算相关。概率臂使用排序后的 q0.5，P0 使用原点输出。[1–2]', '']
    main_rows = [r for r in stages if r['点口径'] != '真中位数通道']
    lines += table(['模型', '队列', '阶段', 'MAE', 'Temporal PCC', 'Std Ratio', 'PSD Shape PCC', 'FC PCC', 'FC MSE'],
                   [[r['模型'], r['队列'], r['阶段'], *[f'{r[m]:.4f}' for m in METRICS]] for r in main_rows])
    lines += ['', '长程逐点误差仍较大、Temporal PCC 较低，谱形状相关较高不代表逐点时序准确。'
              '现有结果支持长程统计保真的用途，不能据此证明相位不可预测的理论上限。'
              '不同训练目标的 MAE 可以作为同尺度描述性比较，不能单独决定点预测与区间模型的总体优劣。', '',
              '## 概率区间：覆盖与宽度', '',
              '区间为排序后 q0.1–q0.9，名义覆盖率 0.8；不是参数置信区间。'
              '段覆盖与段宽沿用原门槛口径，对 H17–32 的逐时距被试等权均值再等权平均；'
              '本数据各时距均为相同被试和锚点数。[1–2]', '']
    interval_rows = []
    for cohort in COHORTS:
        b = data[cohort]['概率分段保真']['interval_metrics']
        interval_rows.append([cohort, *[f'{mean(b, "coverage", f"H{h}"):.4f}' for h in (1, 8, 32)],
                              f'{stage_mean(b, "coverage"):.4f}',
                              f'{mean(b, "width", "H1"):.4f}', f'{mean(b, "width", "H32"):.4f}',
                              f'{mean(b, "width", "H32") / mean(b, "width", "H1"):.2f}'])
    lines += table(['队列', '覆盖H1', '覆盖H8', '覆盖H32', '覆盖H17–32', '宽度H1', '宽度H32', 'H32/H1'], interval_rows)
    lines += ['', 'H1 覆盖率约 0.941/0.941，高于名义 0.8，短程区间偏保守。'
              '宽度从 H1 到 H32 总体增宽，个别相邻时距会下降，不能称为逐时距严格单调。'
              '队列平均覆盖接近名义值，不代表每位被试、每个 ROI 或所有条件子群都已校准。', '',
              '## 四门槛复核与双口径诊断', '',
              'G1：长程覆盖距 0.8 不超过 0.05；G2：段宽至少为历史纯概率的 0.9 倍；'
              'G3：相对历史纯概率，Std Ratio 补回其与 P0 差距至少 60%；G4：逸出占比不超过 10%。'
              'G2/G3 使用历史纯概率作为研究基线，不把它列为现行正式模型。以下判定由来源 JSON 重算。[1–2]', '']
    lines += table(['队列', 'G1覆盖/通过', 'G2段宽比/通过', 'G3补回sorted/真通道/通过', 'G4逸出/通过', '全部通过'],
                   [[r['队列'], f'{r["cov_H17_32"]:.4f} / {r["G1_通过"]}',
                     f'{r["G2_宽度比"]:.4f} / {r["G2_通过"]}',
                     f'{r["G3_补回_sorted"]:.2%} / {r["G3_补回_真通道"]:.2%} / {r["G3_通过"]}',
                     f'{r["逸出占比"]:.4%} / {r["G4_通过"]}', r['全部通过']] for r in gates])
    lines += ['', '真中位数通道按排序前输出的全测试集众数置换定位；两队列众数置换均为 [0,2,1]，中位数通道为 2。'
              '逸出为非众数置换的元素占比，属于元素级诊断，不是被试等权覆盖率；'
              '真通道在少量逸出元素上仍可能偏离排序后中位数。[1–2]', '']
    true_rows = [r for r in stages if r['点口径'] == '真中位数通道' and r['阶段'] == 'H17_32']
    lines += table(['队列', '点口径', '长程MAE', 'Std Ratio', 'PSD Shape PCC', 'FC PCC'],
                   [[r['队列'], r['点口径'], *[f'{r[m]:.4f}' for m in ('mae', 'std_ratio', 'psd_shape_pcc', 'fc_pcc')]] for r in true_rows])
    lines += ['', '## 证据来源与复现', '']
    for number, cohort in enumerate(COHORTS, 1):
        sources = [r for r in records if r['队列'] == cohort]
        lines.append(f'[{number}] {cohort} 全量测试评价：' + '；'.join(
            f'[{r["模型"]}]({link(ROOT / r["评价来源"])})' for r in sources) + '。')
        lines.append('')
    lines += ['[3] 当前正式配置：' + '；'.join(
        f'[{name}]({link(ROOT / config)})' for name, config in CONFIGS.items()) + '。', '',
        f'[4] [P0 历史测试评价]({link(ROOT / "results/模型优化/正式模型_测试集评价_20261114/说明/测试集评价总结.md")})。', '',
        '来源文件哈希、完整权重 SHA256、正式权重相对路径、样本数与划分哈希见 '
        f'[权重与评价来源]({link(out / "表格/权重与评价来源.csv")})；原始文件中的旧机器绝对路径仅作历史来源，'
        '复现脚本不依赖这些绝对路径。', '',
        f'- [正式模型分阶段指标（含真通道）]({link(out / "表格/正式模型分阶段指标.csv")})',
        f'- [正式模型逐时距点指标]({link(out / "表格/正式模型逐时距点指标.csv")})',
        f'- [概率模型逐时距区间指标]({link(out / "表格/概率模型逐时距区间指标.csv")})',
        f'- [四门槛判定]({link(out / "表格/四门槛判定.csv")})',
        f'- [机器可读汇总]({link(out / "统一评价汇总.json")})', '',
        f'补充图沿用[原全量三臂对照 PDF]({link(SOURCE.parent / "图片/概率分段保真对照.pdf")})，'
        '其中纯概率是历史基线，三臂不代表三份正式模型；本次未生成额外图片。', '',
        '在仓库根目录、正式权重及现有评价文件均可用时运行：', '', '```bash',
        'python results/模型优化/正式模型_测试集评价_20261116/复现代码/汇总正式模型.py', '```', '',
        '本脚本使用 Python 标准库，只汇总既有评价并核对四份登记权重 SHA256；不访问原始数据、GPU或训练器。'
        '源评价与旧报告保留。本次没有重新验证数据加载或推理路径。', '',
        '## 限制与后续事项', '',
        '当前为固定划分、单训练 seed 2024，未进行多 seed 重训或置信区间估计；被试内多个锚点也不构成独立训练重复。'
        '同一测试集已被用于连续研究方向与登记判断，不能把多次测试集通过当作独立外部验证。'
        '选模仍依据验证集 staged 点指标，未按测试集区间指标重新选权重。', '',
        'A1 多 seed 复核按用户要求暂跳过。后续已完成短程H1校准试点与当前权重的描述性下游复核，'
        '见同目录《短程H1区间校准试点_20261116.md》及《正式模型下游复核_20261116.md》；'
        '本报告不改变模型、损失、训练设置和官方输出协议，也不把旧下游分析重标为当前权重结果。', '']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', type=Path, default=EXP)
    parser.add_argument('--report', type=Path, default=REPORT)
    args = parser.parse_args()
    out, report = args.out_dir.resolve(), args.report.resolve()
    data, records = load_sources(SOURCE)
    stages, horizons, intervals, gates = summarize(data)
    (out / '表格').mkdir(parents=True, exist_ok=True)
    for name, rows in [('正式模型分阶段指标', stages), ('正式模型逐时距点指标', horizons),
                       ('概率模型逐时距区间指标', intervals), ('四门槛判定', gates), ('权重与评价来源', records)]:
        write_csv(out / f'表格/{name}.csv', rows)
    payload = {'评价日期': '2026-11-16', '方式': '复用已有全量测试评价，未重训或重推理',
               '正式模型': list(CONFIGS), '来源': records, '分阶段指标': stages,
               '逐时距点指标': horizons, '逐时距区间指标': intervals, '四门槛': gates}
    (out / '统一评价汇总.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    write_report(report, out, data, records, stages, gates)
    print(f'完成：{report}；{out}（5张CSV、1份JSON）')
    for row in gates:
        print(f'{row["队列"]} 四门槛全部通过={row["全部通过"]}')


if __name__ == '__main__':
    main()
