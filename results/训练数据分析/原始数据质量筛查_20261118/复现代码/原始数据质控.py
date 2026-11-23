"""逐文件检查 AAL116 模型输入，核对源 MAT 和外部固定划分。"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.io import loadmat

COHORTS = {'HC': 'pretrain', 'MDD': 'finetune'}
CAL = 32
ROIS = 116
HISTORY = 64
FUTURE = 32


def sid(path):
    return path.stem.removeprefix('ROISignals_')


def raw_array(path):
    mat = loadmat(path, variable_names=['Data', 'ROISignals'])
    keys = [name for name in ('Data', 'ROISignals') if name in mat]
    if len(keys) != 1:
        raise ValueError(f'预期唯一的 Data 或 ROISignals 矩阵: {path}')
    return keys[0], mat[keys[0]]


def metadata(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(book.active.values)
        headers = next(rows)
        id_col, version_col = headers.index('ID'), headers.index('Dataset')
        records = [(str(r[id_col]).strip(), str(r[version_col]).strip()) for r in rows if r[id_col] is not None]
        return dict(records), [k for k, n in Counter(k for k, _ in records).items() if n > 1]
    finally:
        book.close()


def signal_metrics(x):
    t, n = x.shape
    row = {'非有限值数': int((~np.isfinite(x)).sum()), '常量ROI数': '',
           '校准常量ROI数': '', '校准极低方差ROI数': '',
           '校准后极端ROI数': '', '校准后最大绝对值': '',
           '首32TR均值': '', '原始幅值中位数': '', '整段ROI标准差中位数': '',
           '全零TR数': '', '重复TR数': '', '最长连续重复TR数': '',
           '相邻TR重复数': '', '相邻TR首次重复帧': '',
           '重复ROI数': '', '差分峰值': '', '差分峰值倍数': '',
           '差分异常帧数': '', '差分异常帧': '', '差分峰帧': '',
           '差分峰ROI占比': '', '局部尖峰最大ROI占比': '',
           '全脑均值方差占比': '', '线性趋势R2中位数': '',
           '一阶自相关中位数': '', '高频能量占比中位数': '', '常量ROI列': ''}
    if row['非有限值数'] or t < 2 or n != ROIS:
        return row
    x = x.astype(np.float64)
    sd = x.std(axis=0)
    const = np.ptp(x, axis=0) == 0
    row.update({'常量ROI数': int(const.sum()),
                '常量ROI列': ';'.join(map(str, np.flatnonzero(const) + 1)),
                '全零TR数': int(np.all(x == 0, axis=1).sum()),
                '重复TR数': t - len(np.unique(x, axis=0)),
                '重复ROI数': n - len(np.unique(x.T, axis=0)),
                '原始幅值中位数': float(np.median(np.abs(x))),
                '整段ROI标准差中位数': float(np.median(sd))})
    equal_adjacent = np.all(x[1:] == x[:-1], axis=1)
    row['相邻TR重复数'] = int(equal_adjacent.sum())
    row['相邻TR首次重复帧'] = int(np.argmax(equal_adjacent) + 2) if equal_adjacent.any() else ''
    run_edges = np.flatnonzero(~np.r_[False, equal_adjacent, False])
    row['最长连续重复TR数'] = int(np.diff(run_edges).max())
    if t > CAL:
        cal = x[:CAL]
        cal_sd = cal.std(axis=0)
        scaled_after = np.abs((x[CAL:] - cal.mean(axis=0)) / np.sqrt(cal_sd**2 + 1e-6))
        row.update({'首32TR均值': float(cal.mean()),
                    '校准常量ROI数': int((np.ptp(cal, axis=0) == 0).sum()),
                    '校准极低方差ROI数': int(((cal_sd < 0.1 * sd) & ~const).sum()),
                    '校准后极端ROI数': int((scaled_after.max(axis=0) >= 15).sum()),
                    '校准后最大绝对值': float(scaled_after.max())})
    if const.all():
        return row
    z = (x[:, ~const] - x[:, ~const].mean(axis=0)) / sd[~const]
    delta = np.diff(z, axis=0)
    rms = np.sqrt(np.mean(delta**2, axis=1))
    median = np.median(rms)
    mad = 1.4826 * np.median(np.abs(rms - median))
    peak = np.argmax(rms)
    frames = np.flatnonzero((rms > max(3 * median, median + 8 * mad)) & (rms > 1.0))
    d_median = np.median(delta, axis=0)
    d_mad = 1.4826 * np.median(np.abs(delta - d_median), axis=0)
    high = np.abs(delta - d_median) > np.maximum(6 * d_mad, 1.0)
    power = np.abs(np.fft.rfft(z, axis=0))**2
    if t % 2 == 0:
        power[-1] *= 0.5  # Nyquist 频点没有可合并的负频率。
    high_freq = power[np.fft.rfftfreq(t) > 0.2].sum(axis=0) / power[1:].sum(axis=0)
    times = np.arange(t) - (t - 1) / 2
    trend = np.square(times @ z) / (times @ times) / t
    row.update({'差分峰值': float(rms[peak]), '差分峰帧': int(peak + 2),
                '差分峰值倍数': float(rms[peak] / median) if median else '',
                '差分异常帧数': int(len(frames)),
                '差分异常帧': ';'.join(map(str, frames + 2)),
                '差分峰ROI占比': float(high[peak].mean()),
                '局部尖峰最大ROI占比': float(high.mean(axis=1).max()),
                '全脑均值方差占比': float(np.var(z.mean(axis=1))),
                '线性趋势R2中位数': float(np.median(trend)),
                '高频能量占比中位数': float(np.median(high_freq)),
                '一阶自相关中位数': float(np.median(np.mean(z[:-1] * z[1:], axis=0)))})
    return row


def inspect(root: Path):
    rows, source, digests = [], {}, defaultdict(list)
    for group, mode in COHORTS.items():
        data = root / 'AAL116_data' / 'Data' / group
        raw = root / 'RAW' / group
        archive = raw / 'extreme_samples'
        data_ids = {sid(p) for p in data.glob('ROISignals_*.npz')}
        raw_ids = {sid(p) for p in raw.glob('ROISignals_*.mat')}
        archive_ids = {sid(p) for p in archive.glob('ROISignals_*.mat')}
        meta, duplicate_meta = metadata(root / f'Rest-meta-MDD-V1V2-Merged-{group}.xlsx')
        split_path = root / f'subject_split_{mode}.json'
        split = json.loads(split_path.read_text())
        split_pairs = [(i, segment) for segment in ('train', 'val', 'test') for i in split[segment]]
        assignment = dict(split_pairs)
        source[group] = {
            'ROI文件数': len(data_ids), 'RAW文件数': len(raw_ids),
            '固定划分人数': {k: len(split[k]) for k in ('train', 'val', 'test')},
            '划分声明总数': split['n_subjects'],
            '固定划分重复ID': sorted(k for k, n in Counter(i for i, _ in split_pairs).items() if n > 1),
            '划分缺ROI': sorted(assignment.keys() - data_ids),
            'ROI未进划分': sorted(data_ids - assignment.keys()),
            'ROI缺RAW': sorted(data_ids - raw_ids),
            'RAW缺ROI': sorted(raw_ids - data_ids),
            '条件表重复ID': duplicate_meta,
            'ROI缺条件表行': sorted(data_ids - meta.keys()),
            '条件表无ROI': sorted(meta.keys() - data_ids),
            '备份无ROI': sorted(archive_ids - data_ids),
        }
        for index, subject in enumerate(sorted(data_ids | raw_ids | assignment.keys() | archive_ids)):
            npz_path = data / f'ROISignals_{subject}.npz'
            raw_path = raw / f'ROISignals_{subject}.mat'
            backup_path = archive / raw_path.name
            row = {'队列': group, '被试': subject, '站点': subject.split('-')[0],
                   '条件表版本': meta.get(subject, ''), '固定划分': assignment.get(subject, ''),
                   'TR数': '', 'ROI数': '', 'ROI读取': '', 'RAW矩阵键': '', 'RAW形状': '',
                   'RAW与ROI前116列一致': '', 'RAW读取错误': '', '备份TR数': '',
                   '备份匹配起始帧': '', '备份读取错误': '', '完全相同信号ID': ''}
            try:
                with np.load(npz_path, allow_pickle=False) as obj:
                    x = obj['bold']
            except (OSError, ValueError, KeyError) as exc:
                row['ROI读取'] = str(exc)
                x = None
            if x is not None:
                if x.ndim != 2 or x.dtype.kind != 'f':
                    row['ROI读取'] = f'非法矩阵或类型 {x.shape}, {x.dtype}'
                    x = None
                else:
                    row['ROI读取'] = '成功'
                    row['TR数'], row['ROI数'] = x.shape
                    row.update(signal_metrics(x))
                    if row['非有限值数'] == 0 and x.shape[1] == ROIS:
                        canonical = x.astype('<f4')
                        canonical[canonical == 0] = 0
                        key = hashlib.sha256(canonical.tobytes()).hexdigest()
                        digests[(x.shape, key)].append(row)
            if subject in raw_ids:
                try:
                    key, y = raw_array(raw_path)
                    row['RAW矩阵键'] = key
                    row['RAW形状'] = '×'.join(map(str, y.shape))
                    if x is not None:
                        row['RAW与ROI前116列一致'] = bool(
                            np.array_equal(x, y[:, :ROIS].astype(x.dtype), equal_nan=True))
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    row['RAW读取错误'] = str(exc)
            if backup_path.is_file():
                try:
                    _, backup = raw_array(backup_path)
                    row['备份TR数'] = backup.shape[0]
                    if x is not None and backup.ndim == 2 and backup.shape[0] > 0:
                        candidate = backup[:, :ROIS].astype(x.dtype)
                        for start in np.flatnonzero((x == candidate[0]).all(axis=1)):
                            if np.array_equal(x[start:start + len(candidate)], candidate, equal_nan=True):
                                row['备份匹配起始帧'] = int(start + 1)
                                break
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    row['备份读取错误'] = str(exc)
            rows.append(row)
            if (index + 1) % 500 == 0:
                print(f'{group} {index + 1}/{len(data_ids)}', flush=True)
    for same in digests.values():
        if len(same) > 1:
            for row in same:
                row['完全相同信号ID'] = ';'.join(
                    f"{other['队列']}/{other['被试']}" for other in same if other is not row)
    return rows, source


def set_disposition(row: dict, site_requires_review: bool) -> None:
    hard = []
    if row['ROI读取'] != '成功' or row['ROI数'] != ROIS:
        hard.append('ROI矩阵缺失、不可读或维度错误')
    if row['RAW与ROI前116列一致'] is not True:
        hard.append('源MAT与ROI提取结果需要核对')
    if row.get('非有限值数'):
        hard.append('含非有限信号值')
    if row.get('常量ROI数'):
        hard.append(f"{row['常量ROI数']}个全程恒定ROI")
    if row['TR数'] != '' and row['TR数'] < HISTORY + FUTURE:
        hard.append(f"{row['TR数']} TR，不足完整预测窗口的{HISTORY + FUTURE} TR")
    if hard:
        row['清洗建议'] = '排除当前版本'
        row['理由'] = '；'.join(hard)
        return

    findings = []
    if row['差分异常帧数']:
        findings.append(f"{row['差分异常帧数']}个差分异常帧")
    if row['校准后极端ROI数']:
        findings.append(f"{row['校准后极端ROI数']}个ROI校准后绝对值达到15")
    if row['重复ROI数']:
        findings.append('存在完全重复的ROI')
    if row['重复TR数']:
        findings.append('存在完全重复的TR')
    if row['完全相同信号ID']:
        findings.append('其他ID存在完全相同的信号')

    high_priority = (
        (row['差分峰值倍数'] or 0) >= 5
        or (row['差分峰ROI占比'] or 0) >= 0.25
        or (row['校准后极端ROI数'] or 0) >= 4
    )
    if high_priority:
        row['清洗建议'] = '优先复核时序'
        if (row['差分峰值倍数'] or 0) >= 5:
            findings.append(f"差分峰值为被试中位数的{row['差分峰值倍数']:.2f}倍")
        if (row['差分峰ROI占比'] or 0) >= 0.25:
            findings.append(f"峰值帧涉及{row['差分峰ROI占比']:.1%}的ROI")
    elif site_requires_review:
        row['清洗建议'] = '暂缓混合分析，核对站点协议'
    elif findings:
        row['清洗建议'] = '常规复核时序'
    else:
        row['清洗建议'] = '本次未触发筛查规则'

    if site_requires_review:
        findings.append('站点高频能量及一阶自相关中位数显著偏离其他站点')
    row['理由'] = '；'.join(findings)


def group_by_site(rows: list[dict]) -> dict[str, list[dict]]:
    by_site = defaultdict(list)
    for row in rows:
        by_site[row['站点']].append(row)
    return dict(by_site)


def metric_median(rows: list[dict], field: str) -> float | str:
    values = [row[field] for row in rows if row.get(field, '') != '']
    return float(np.median(values)) if values else ''


def site_summary(rows: list[dict], by_site: dict[str, list[dict]]) -> list[dict]:
    summaries = []
    for site, members in [('全部站点', rows), *sorted(by_site.items())]:
        for cohort in ('合计', *COHORTS):
            subset = members if cohort == '合计' else [
                r for r in members if r['队列'] == cohort
            ]
            if not subset:
                continue
            counts = Counter(row['清洗建议'] for row in subset)
            lengths = Counter(r['TR数'] for r in subset if r['TR数'] != '')
            n_spike = sum(bool(r.get('差分异常帧数')) for r in subset)
            summaries.append({
                '站点': site,
                '队列': cohort,
                '扫描数': len(subset),
                'train': sum(r['固定划分'] == 'train' for r in subset),
                'val': sum(r['固定划分'] == 'val' for r in subset),
                'test': sum(r['固定划分'] == 'test' for r in subset),
                'TR数分布': ';'.join(f'{t}={n}' for t, n in sorted(lengths.items())),
                '排除当前版本': counts['排除当前版本'],
                '暂缓混合分析': counts['暂缓混合分析，核对站点协议'],
                '优先复核时序': counts['优先复核时序'],
                '常规复核时序': counts['常规复核时序'],
                '差分异常扫描数': n_spike,
                '差分异常扫描比例': n_spike / len(subset),
                '校准后极端扫描数': sum(bool(r.get('校准后极端ROI数')) for r in subset),
                '无条件表记录数': sum(r['条件表版本'] == '' for r in subset),
                **{key: metric_median(subset, key) for key in (
                    '高频能量占比中位数', '一阶自相关中位数', '原始幅值中位数',
                    '整段ROI标准差中位数',
                )},
            })
    return summaries


def write_table(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    rows, source = inspect(args.data_root)
    by_site = group_by_site(rows)
    flagged_sites = set()
    for site, members in by_site.items():
        high_freq = metric_median(members, '高频能量占比中位数')
        lag = metric_median(members, '一阶自相关中位数')
        # 扫描采样频率未知，站点筛查使用周期/TR 和无量纲自相关。
        if len(members) >= 10 and high_freq != '' and lag != '' and high_freq >= 0.25 and lag <= 0.5:
            flagged_sites.add(site)

    for row in rows:
        set_disposition(row, row['站点'] in flagged_sites)
    # 汇总表仍保留当前版本需要排除的数据，方便核对各级人数。
    order = {
        '排除当前版本': 0,
        '优先复核时序': 1,
        '暂缓混合分析，核对站点协议': 2,
        '常规复核时序': 3,
        '本次未触发筛查规则': 4,
    }
    rows.sort(key=lambda r: (order[r['清洗建议']], r['队列'], r['被试']))
    front = ('清洗建议', '队列', '被试', '站点', '固定划分', '理由')
    rows = [{**{key: row[key] for key in front}, **row} for row in rows]
    candidates = [row for row in rows if order[row['清洗建议']] < 4]

    args.out_dir.mkdir(exist_ok=True, parents=True)
    write_table(args.out_dir / '逐被试质控.csv', rows)
    write_table(args.out_dir / '清洗与排除候选.csv', candidates)
    write_table(args.out_dir / '分站点质控汇总.csv', site_summary(rows, by_site))
    print(json.dumps({
        '来源核对': {group: {
            key: len(value) if isinstance(value, list) else value for key, value in details.items()
        } for group, details in source.items()},
        '建议计数': dict(Counter(row['清洗建议'] for row in rows)),
        '优先核对站点': sorted(flagged_sites),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
