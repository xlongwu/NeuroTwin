"""末个完整锚点的被试内oracle补充；只读旧推理缓存，不运行模型前向。"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from analysis import next_point_eval as npe
from analysis.long_horizon_ceiling import (
    DEFAULT_OUT as SOURCE_OUT, LAMBDAS, STAGE_BOUNDS, ridge_predict,
    ridge_stats, solve_ridge, temporal_roi, windows, write_csv,
)
from analysis.official_inference import COHORTS, CONFIGS, checked_loader
from model import ROOT
from utils.condition_schema import file_sha256

DEFAULT_OUT = ROOT / 'results/训练数据分析/长程可预测性末锚点补充_20261116'
PLAN = ROOT / '废弃方案与文件/docs/方案计划/长程可预测性末锚点修订方案.md'
REPORT = ROOT / '废弃方案与文件/docs/分析结果/长程可预测性末锚点补充_20261116.md'
SUBSETS = ('全视图', '保留窗不少于64')


def target_disjoint(cutoffs: np.ndarray, anchors: np.ndarray,
                    k: int = 64, h: int = 32) -> np.ndarray:
    """0基：拟合完整窗[t-K+1,t+H]不得触碰任何评价目标[a+1,a+H]。"""
    overlap = ((cutoffs[:, None] >= anchors[None, :] - h + 1) &
               (cutoffs[:, None] <= anchors[None, :] + k + h - 1))
    return ~overlap.any(axis=1)


def last_anchor_indices(data: dict) -> np.ndarray:
    """按被试排序，取缓存中每人的最大0基cutoff。"""
    indices = []
    for sid in np.unique(data['subjects']):
        choices = np.flatnonzero(data['subjects'] == sid)
        indices.append(choices[np.argmax(data['cutoff'][choices])])
    return np.asarray(indices, dtype=int)


def personal_predict(series: np.ndarray, anchor: int, fallback_lambda: float) -> tuple[dict, dict]:
    """步长1；λ选择严格隔离验证目标；不足时使用既有训练划分λ。"""
    candidates = np.arange(63, series.shape[-1]-32)
    retained = candidates[target_disjoint(candidates, np.array([anchor]))]
    if len(retained) < 5:
        raise ValueError(f'保留窗口不足5：T={series.shape[-1]}, a={anchor}, n={len(retained)}')
    x, y = windows(series, retained)
    query, _ = windows(series, np.array([anchor]))
    split = int(.8 * len(retained))
    validation = retained[split:]
    train = retained[:split]
    train = train[target_disjoint(train, validation)]
    info = {'记录TR': series.shape[-1], '诊断锚点0基': int(anchor), '诊断锚点1基': int(anchor+1),
            '总窗口数': len(candidates), '排除窗口数': len(candidates)-len(retained),
            '保留窗口数': len(retained), 'lambda拟合窗数': len(train), 'lambda选择窗数': len(validation),
            '验证隔离剔除数': split-len(train), 'lambda': float(fallback_lambda),
            'lambda来源': '既有训练划分群体lambda', 'lambda候选MSE': None}
    if len(train) >= 2:
        xt, yt = windows(series, train)
        xv, yv = windows(series, validation)
        stats = ridge_stats(xt, yt)
        losses = [float(np.mean((ridge_predict(xv, solve_ridge(stats, lam))-yv)**2)) for lam in LAMBDAS]
        info.update({'lambda': LAMBDAS[int(np.argmin(losses))], 'lambda来源': '自身末20%非评价窗口',
                     'lambda候选MSE': dict(zip(map(str, LAMBDAS), losses))})
    fitted = solve_ridge(ridge_stats(x, y), info['lambda'])
    predictions = {'被试内岭回归': ridge_predict(query, fitted).transpose(1, 0, 2).astype('float32')}
    distance = ((x - query)**2).sum(-1)
    nearest = np.argsort(distance, axis=-1, kind='stable')
    for count in (1, 5):
        selected = np.take_along_axis(y, nearest[:, :count, None], axis=1)
        predictions[f'类比top{count}'] = selected.mean(1)[None].astype('float32')
    return predictions, info


def read_cache(source: Path, name: str, cohort: str, identity: dict) -> tuple[dict, dict]:
    suffix = '_含原始通道' if name != 'P0' else ''
    stem = f'{name}_{cohort}_test{suffix}'
    metadata_path, array_path = source / '中间产物' / f'{stem}.json', source / '中间产物' / f'{stem}.npz'
    metadata = json.loads(metadata_path.read_text())
    if any(metadata.get(key) != value for key, value in identity.items()):
        raise ValueError(f'缓存身份与上一轮评价不一致：{stem}')
    if (metadata['split'], metadata['dtype']) != ('test', 'float32'):
        raise ValueError(f'缓存评价协议不匹配：{stem}')
    if name in CONFIGS:
        weight = json.loads(CONFIGS[name].read_text())['weights'][COHORTS[cohort]]
        if (weight['path'], weight['sha256']) != (metadata['权重'], metadata['权重SHA256']):
            raise ValueError(f'缓存与当前正式登记不一致：{stem}')
    if file_sha256(ROOT / metadata['权重']) != metadata['权重SHA256']:
        raise ValueError(f'缓存权重SHA256不匹配：{stem}')
    keys = ['subjects', 'cutoff', 'target', 'mask', 'anchor', 'pred']
    if name == '概率分段保真':
        keys.append('unsorted')
    with np.load(array_path) as saved:
        data = {key: saved[key] for key in keys}
    selected = last_anchor_indices(data)
    return ({key: values[selected] for key, values in data.items()},
            {'缓存文件': array_path.relative_to(source).as_posix(), '缓存SHA256': file_sha256(array_path),
             '元数据SHA256': file_sha256(metadata_path), '权重SHA256': metadata['权重SHA256']})


def load_owner(cohort: str):
    weight = json.loads(CONFIGS['P0'].read_text())['weights'][COHORTS[cohort]]
    saved = torch.load(ROOT / weight['path'], map_location='cpu', weights_only=True)['config']
    args = SimpleNamespace(**saved['args'])
    args.data_root, args.split_file = str(ROOT / args.data_root), str(ROOT / args.split_file)
    args.num_workers, args.persistent_workers = 0, False
    torch.set_num_threads(args.num_threads)
    loader, _, owner = checked_loader(args, saved['condition'], 'test')
    base = owner.base_dataset
    if (base.raw_dir.resolve() != (Path(args.data_root)/'AAL116_data'/'Data'/cohort).resolve()
            or args.calibration_length != 32):
        raise ValueError('实际数据源/前32TR校准不符合指定契约')
    return loader, owner, saved['condition']


def score(name: str, pred: np.ndarray, data: dict, subset: np.ndarray,
          cohort: str, label: str, tables: dict) -> tuple[dict, np.ndarray]:
    p, t, mask, subjects = pred[subset], data['target'][subset], data['mask'][subset], data['subjects'][subset]
    values = np.column_stack([np.nanmean(temporal_roi(p, t, mask, bounds), axis=1)
                              for bounds in STAGE_BOUNDS.values()])
    stage = npe.aggregate_columns({'temporal_pcc': values}, subjects, list(STAGE_BOUNDS))['temporal_pcc']
    for key, stats in stage.items():
        tables['同锚点分阶段指标'].append({'队列': cohort, '子集': label, '方法': name, '阶段': key, **stats})
    horizon = npe.aggregate_columns(npe.per_task_next_state(p, t, mask), subjects,
                                    [f'H{h}' for h in range(1, 33)])
    for h in range(1, 33):
        tables['同锚点逐时距指标'].append({'队列': cohort, '子集': label, '方法': name, '时距': h,
                                            **{metric: result[f'H{h}']['mean'] for metric, result in horizon.items()}})
    return stage, values[:, list(STAGE_BOUNDS).index('H17_32')]


def verdict(methods: dict) -> dict:
    def value(name):
        return methods[name]['H17_32']['mean']
    oracle = max(value('被试内岭回归'), value('类比top5'))
    historical = value('历史纯概率排序中位数')
    model_names = ['P0', '概率分段保真排序中位数', '概率分段保真真中位数通道', '历史纯概率排序中位数']
    best = max(model_names, key=value)
    gap = oracle-historical
    return {'O': oracle, 'M同视图历史纯概率': historical, 'O减M': gap,
            '同视图最好模型': best, '同视图最好模型PCC': value(best), 'O减最好模型': oracle-value(best),
            'O不大于0.25': oracle <= .25, 'O不小于0.35': oracle >= .35,
            'O灰区': .25 < oracle < .35, '间隙不小于0.15': gap >= .15}


def diagnose(cohort: str, ns, previous: dict, tables: dict) -> dict:
    old = previous['队列'][cohort]
    identities = {row['模型']: {key: value for key, value in row.items()
                               if key not in ('评价文件', '评价文件SHA256')} for row in old['来源']}
    data, p0_provenance = read_cache(ns.source_dir, 'P0', cohort, identities['P0'])
    loader, owner, bundle = load_owner(cohort)
    if bundle['split_hash'] != old['划分哈希']:
        raise ValueError('上一轮结果与实际固定划分不一致')
    view_subjects = sorted({owner.base_dataset.subject_ids[pos] for pos, _, _ in loader.dataset.tasks})
    if view_subjects != list(data['subjects']):
        raise ValueError('缓存与官方视图被试不一致')
    predictions = {'P0': data['pred']}
    provenance = {'P0': p0_provenance}
    for name in ('概率分段保真', '历史纯概率'):
        cached, provenance[name] = read_cache(ns.source_dir, name, cohort, identities[name])
        for key in ('subjects', 'cutoff', 'target', 'mask', 'anchor'):
            if not np.array_equal(cached[key], data[key]):
                raise ValueError(f'模型间诊断视图不一致：{cohort}/{name}/{key}')
        predictions[name+'排序中位数'] = cached['pred'][..., 1]
        if name == '概率分段保真':
            predictions[name+'真中位数通道'] = cached['unsorted'][..., old['分位通道']['median_channel']]
    details = []
    personal = {name: [] for name in ('被试内岭回归', '类比top1', '类比top5')}
    fallback = old['群体拟合']['lambda']
    for index, sid in enumerate(data['subjects']):
        series = np.asarray(owner.base_dataset.get_series(sid), dtype=np.float64)
        cutoff = int(data['cutoff'][index])
        if cutoff != series.shape[-1]-33:
            raise ValueError(f'缓存末锚点不等于最后完整H32锚点：{sid}')
        x, y = windows(series, np.array([cutoff]))
        if (not np.array_equal(y[:, 0], data['target'][index]) or
                not np.array_equal(x[:, 0, -1], data['anchor'][index])):
            raise ValueError(f'被试序列与缓存的尺度/目标不一致：{sid}')
        pred, info = personal_predict(series, cutoff, fallback)
        if info['保留窗口数'] != series.shape[-1]-127:
            raise ValueError('末锚点可用窗口数不等于T−127')
        details.append({'队列': cohort, '被试': str(sid), **info})
        for name in personal:
            personal[name].append(pred[name][0])
        if (index+1) % 50 == 0:
            print(f'[{cohort}] 被试内拟合 {index+1}/{len(data["subjects"])}', flush=True)
    predictions.update({name: np.stack(values) for name, values in personal.items()})
    counts = np.array([row['保留窗口数'] for row in details])
    results = {}
    for label, subset in zip(SUBSETS, (np.ones(len(counts), dtype=bool), counts >= 64)):
        methods = {}
        for name, pred in predictions.items():
            methods[name], per_subject = score(name, pred, data, subset, cohort, label, tables)
            if label == '全视图':
                for row, pcc in zip(details, per_subject):
                    row[name+'长程PCC'] = float(pcc)
        results[label] = {'人数': int(subset.sum()), '方法': methods, '判据': verdict(methods)}
        print(f'[{cohort}] {label} n={subset.sum()} {results[label]["判据"]}', flush=True)
    write_csv(ns.out_dir / f'中间产物/{cohort}逐被试诊断.csv',
              [{key: value for key, value in row.items() if key != 'lambda候选MSE'} for row in details])
    (ns.out_dir / f'中间产物/{cohort}逐被试拟合详情.json').write_text(
        json.dumps(details, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    np.savez_compressed(ns.out_dir / f'中间产物/{cohort}末锚点预测.npz',
                        **{name: value for name, value in data.items() if name != 'pred'}, **predictions)
    groups = Counter((row['记录TR'], row['保留窗口数'], row['lambda来源'], row['lambda']) for row in details)
    for key, count in sorted(groups.items()):
        tables['保留窗口与正则来源'].append(dict(zip(('队列', '记录TR', '保留窗口数', 'lambda来源', 'lambda', '人数'),
                                                        (cohort, *key, count))))
    return {'队列': cohort, '划分哈希': bundle['split_hash'], '视图': '每被试末个完整H32锚点（0基T−33）',
            '人数': len(counts), '保留窗口数最小中位最大': [int(counts.min()), float(np.median(counts)), int(counts.max())],
            '低样本沿用训练lambda人数': sum(row['lambda来源'] == '既有训练划分群体lambda' for row in details),
            '缓存来源': provenance, '子集': results}


def write_report(path: Path, result: dict, ns) -> None:
    findings = []
    for cohort, item in result['队列'].items():
        decision = item['子集']['全视图']['判据']
        findings.append(f'{cohort}：O={decision["O"]:.4f}，同视图M={decision["M同视图历史纯概率"]:.4f}，'
                        f'O−M={decision["O减M"]:+.4f}')
    lines = ['# 长程可预测性末锚点补充诊断（2026-11-16）', '', '；'.join(findings)+'。', '',
             '本次只补被试内岭回归、类比法和同锚点模型评分；模型输出全部复用已有缓存。'
             '群体岭回归、YW、频带和ROI分解未重跑，旧8锚点产物保留。', '',
             '## 同末锚点结果', '',
             '每被试一个末锚点；H17–32逐ROI相关后有效ROI平均，最后被试等权。'
             'O在队列均值层面取max(被试内岭回归,类比top-5)，M取同视图历史纯概率；未逐被试挑优。', '',
             '| 队列 | 子集 | 人数 | 被试内岭回归 | 类比top-1 | 类比top-5 | P0 | 保真排序/真通道 | 历史纯概率M | O | O−M |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for cohort, item in result['队列'].items():
        for label, subset in item['子集'].items():
            values = subset['方法']
            def pcc(name):
                return values[name]['H17_32']['mean']
            decision = subset['判据']
            lines.append(f'| {cohort} | {label} | {subset["人数"]} | {pcc("被试内岭回归"):.4f} | '
                         f'{pcc("类比top1"):.4f} | {pcc("类比top5"):.4f} | {pcc("P0"):.4f} | '
                         f'{pcc("概率分段保真排序中位数"):.4f}/{pcc("概率分段保真真中位数通道"):.4f} | '
                         f'{pcc("历史纯概率排序中位数"):.4f} | {decision["O"]:.4f} | {decision["O减M"]:+.4f} |')
    lines += ['', '## 判据', '']
    for label in SUBSETS:
        values = [item['子集'][label]['判据'] for item in result['队列'].values()]
        low = all(value['O不大于0.25'] for value in values)
        high = any(value['O不小于0.35'] for value in values)
        gap = any(value['间隙不小于0.15'] for value in values)
        lines.append(f'- {label}：两队列O≤0.25={low}；任一队列O≥0.35={high}；任一队列O−M≥0.15={gap}。')
    lines += ['', '绝对O阈值与同视图间隙分别判断。换成末锚点后不能继续以旧8锚点M=0.186/0.207计算差值。'
              '这些有限样本逐ROI估计器只能评价本次线性/类比族证据，不能证明严格理论上界，也不能将低估计器表现唯一归因于数据缺乏信号。', '',
              '本次O明显低于现有模型；更准确的结论是未观察到这些估计器可提取的额外个体化信号，'
              '不宜把O本身命名为数据的可预测性上限。重叠样本有限、正则化及非平稳性都可能限制被试内估计器。', '',
              '## 排除规则、λ与低样本', '',
              '采用0基索引：末锚点a=T−33，对应1基a=T−32。拟合窗的输入或目标碰到评价目标才排除，'
              '排除区间为a−31至a+95，含端点；剩余0基t=63至T−65，窗口数T−127。拟合步长1。'
              'T=230时103窗，T=140时13窗。', '',
              'λ仍从0.1、1、10、100选择：保留窗末20%作为选择集，训练窗再按相同规则隔离验证目标。'
              '选完λ后用全部保留窗重拟合。若隔离后不足2个训练窗，使用上一轮仅训练划分选定的λ=0.1，'
              '单独记录来源。逐被试的n、λ、验证隔离数、模型与oracle PCC见忽略目录。', '',
              '| 队列 | 保留窗数最小/中位/最大 | 沿用训练λ人数 |', '|---|---|---|']
    for cohort, item in result['队列'].items():
        lines.append(f'| {cohort} | {item["保留窗口数最小中位最大"]} | {item["低样本沿用训练lambda人数"]} |')
    lines += ['', 'n≥64敏感性仅筛选保留窗数，不改变各被试的λ或预测；子集的所有方法共享相同被试。'
              '重叠窗口高度相关，n不等于独立样本数；n≥64也不保证足够有效自由度。类比top-5候选允许相互重叠，'
              '不是五个独立重复。最短记录的结果不代表已完全掌握该被试动力学。', '',
              '## 复现与来源', '',
              '```bash', 'python -m analysis.long_horizon_personal_oracle', '```', '',
              '入口不调用神经网络前向传播；核对权重SHA256、缓存元数据、划分和实际序列目标/锚点。'
              '输出目录已存在则拒绝覆盖，重跑需指定新的`--out_dir`与`--report`。', '']
    root = Path(os.path.relpath(ns.out_dir.resolve(), path.parent.resolve())).as_posix()
    lines += [f'- [评价JSON]({root}/评价/末锚点诊断汇总.json)', f'- [分阶段表]({root}/表格/同锚点分阶段指标.csv)',
              f'- [窗口数与λ来源]({root}/表格/保留窗口与正则来源.csv)',
              f'- [逐被试n与指标]({root}/中间产物/HC逐被试诊断.csv)（HC）；'
              f'[MDD]({root}/中间产物/MDD逐被试诊断.csv)（含被试ID，仅本地忽略目录）',
              '- [事前修订登记](../方案计划/长程可预测性末锚点修订方案.md)',
              '- [原8锚点诊断](长程可预测性上限诊断_20261116.md)', '']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')
    summary = ['# 末锚点被试内oracle诊断总结', '',
               '| 队列 | 子集 | 人数 | O | 同视图M | O−M |', '|---|---|---|---|---|---|']
    for cohort, item in result['队列'].items():
        for label, subset in item['子集'].items():
            decision = subset['判据']
            summary.append(f'| {cohort} | {label} | {subset["人数"]} | {decision["O"]:.4f} | '
                           f'{decision["M同视图历史纯概率"]:.4f} | {decision["O减M"]:+.4f} |')
    report_link = Path(os.path.relpath(path.resolve(), (ns.out_dir/'说明').resolve())).as_posix()
    summary += ['', '模型同锚点评分来自已有缓存，没有重新推理；群体/YW/频带/ROI分析未重跑。'
                '低O只说明有限样本线性/类比估计器未提取出额外信号，不是严格上界证明。', '',
                f'[完整报告]({report_link})。', '']
    (ns.out_dir / '说明/实验总结.md').write_text('\n'.join(summary), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source_dir', type=Path, default=SOURCE_OUT)
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--cohorts', nargs='+', choices=COHORTS, default=list(COHORTS))
    parser.add_argument('--report', type=Path, default=REPORT)
    ns = parser.parse_args()
    if ns.out_dir.exists():
        raise FileExistsError('补充诊断输出目录已存在，请指定新的--out_dir')
    previous_path = ns.source_dir / '评价/诊断汇总.json'
    previous = json.loads(previous_path.read_text())
    for folder in ('评价', '表格', '中间产物', '说明'):
        (ns.out_dir / folder).mkdir(parents=True, exist_ok=True)
    tables = {name: [] for name in ('同锚点分阶段指标', '同锚点逐时距指标', '保留窗口与正则来源')}
    result = {'修订方案SHA256': file_sha256(PLAN), '原诊断汇总SHA256': file_sha256(previous_path),
              '新推理次数': 0, '正式协议是否改变': False, 'lambda候选': LAMBDAS,
              '评价目标排除': '[a−31,a+95]，含端点，0基索引', '拟合步长TR': 1, '队列': {}}
    with threadpool_limits(limits=4):
        for cohort in ns.cohorts:
            result['队列'][cohort] = diagnose(cohort, ns, previous, tables)
    for name, rows in tables.items():
        write_csv(ns.out_dir / f'表格/{name}.csv', rows)
    (ns.out_dir / '评价/末锚点诊断汇总.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    write_report(ns.report, result, ns)
    print('末锚点补充诊断完成；未重新推理或重跑已完成的群体/频带分析', flush=True)


if __name__ == '__main__':
    main()
