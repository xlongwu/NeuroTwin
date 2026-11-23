"""固定视图、零训练的长程可预测性诊断；不可估计的 oracle 保留缺失。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import toeplitz
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits

from analysis import next_point_eval as npe
from analysis.official_inference import COHORTS, cached_inference, checked_loader, load_official
from analysis.probabilistic_eval import quantile_permutation
from model import ROOT, load_model_checkpoint
from train.forecast_metrics import H32_STAGE_LABELS, _pcc, h32_stage_metrics
from utils.common import set_seed
from utils.condition_schema import file_sha256

DEFAULT_OUT = ROOT / 'results/训练数据分析/长程可预测性上限诊断_20261116'
SOURCE = ROOT / 'results/模型优化/概率分段保真_全量_20261116/评价'
PLAN = ROOT / '废弃方案与文件/docs/方案计划/长程可预测性上限诊断方案.md'
ARMS = {'P0': 'P0对照', '概率分段保真': '概率保真', '历史纯概率': '纯概率'}
LAMBDAS = (0.1, 1., 10., 100.)
FILTERS = ('原始', '主带0.01至0.1Hz', '敏感带0.01至0.08Hz',
           '敏感带0.01至0.15Hz', '高斯平滑1TR', '高斯平滑2TR')
NETWORKS = ('VN', 'SMN', 'DAN', 'SN', 'FN', 'DMN', 'LN')
STAGE_BOUNDS = {'H1_8': (0, 8), 'H9_16': (8, 16), 'H17_32': (16, 32),
                'H1_32': (0, 32), 'H17_24': (16, 24), 'H25_32': (24, 32)}


def candidate_cutoffs(length: int, k: int = 64, h: int = 32, stride: int = 8) -> np.ndarray:
    return np.arange(k - 1, length - h, stride, dtype=int)


def exclude_evaluation(cutoffs: np.ndarray, anchors: np.ndarray,
                       k: int = 64, h: int = 32) -> np.ndarray:
    """锚点为0基历史末位；±(K+H)含端点。空评价集合不排除任何窗口。"""
    return np.all(np.abs(cutoffs[:, None] - anchors[None, :]) > k + h, axis=1)


def windows(series: np.ndarray, cutoffs: np.ndarray, k: int = 64,
            h: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """[ROI,T] → [ROI,n,K]、[ROI,n,H]，历史按时间正序。"""
    return (series[:, cutoffs[:, None] + np.arange(1-k, 1)],
            series[:, cutoffs[:, None] + np.arange(1, h+1)])


def ridge_stats(x: np.ndarray, y: np.ndarray) -> dict:
    return {'n': x.shape[1], 'sx': x.sum(1), 'sy': y.sum(1),
            'xx': x.transpose(0, 2, 1) @ x, 'xy': x.transpose(0, 2, 1) @ y}


def add_stats(total: dict | None, value: dict) -> dict:
    if total is None:
        return {key: item.copy() if isinstance(item, np.ndarray) else item
                for key, item in value.items()}
    for key in total:
        total[key] += value[key]
    return total


def solve_ridge(stats: dict, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """逐ROI、含不惩罚截距，最小化 SSE + λ||W||²。"""
    n = stats['n']
    if n < 2:
        raise ValueError('岭回归至少需要两个拟合窗口')
    mx, my = stats['sx'] / n, stats['sy'] / n
    xx = stats['xx'] - n * mx[:, :, None] * mx[:, None, :]
    xy = stats['xy'] - n * mx[:, :, None] * my[:, None, :]
    weight = np.linalg.solve(xx + lam * np.eye(xx.shape[-1]), xy)
    return weight, my - np.einsum('rk,rkh->rh', mx, weight)


def ridge_predict(x: np.ndarray, fitted: tuple) -> np.ndarray:
    weight, intercept = fitted
    return x @ weight + intercept[:, None, :]


def within_subject(series: np.ndarray, anchors: np.ndarray) -> tuple[dict, dict]:
    """严格排除所有评价邻域；不足时不以零预测代替。λ只用末20%窗口选择。"""
    candidates = candidate_cutoffs(series.shape[1])
    retained = candidates[exclude_evaluation(candidates, anchors)]
    info = {'总窗口数': len(candidates), '排除窗口数': len(candidates)-len(retained),
            '保留窗口数': len(retained), '状态': '不可估计', 'lambda': None,
            '拟合窗口数': 0, '选择窗口数': 0, '验证隔离剔除数': 0}
    predictions = {}
    if len(retained):
        x, y = windows(series, retained)
        query, _ = windows(series, anchors)
        distance = ((query[:, :, None, :] - x[:, None, :, :]) ** 2).sum(-1)
        nearest = np.argsort(distance, axis=-1, kind='stable')
        # 相似性逐ROI计算，top-5不足五窗时缺失，避免改为top-min(5,n)。
        for top in (1, 5):
            if len(retained) >= top:
                selected = np.take_along_axis(y[:, None, :, :], nearest[..., :top, None], axis=2)
                predictions[f'类比top{top}'] = selected.mean(2).transpose(1, 0, 2).astype('float32')
        split = int(np.floor(.8 * len(retained)))
        validation = retained[split:]
        # 去掉跨越验证窗口原始TR范围的拟合窗，防止滑窗划分共享标签。
        train = retained[:split]
        if len(validation):
            train = train[train + 32 < validation[0] - 63]
        info.update({'拟合窗口数': len(train), '选择窗口数': len(validation),
                     '验证隔离剔除数': split-len(train)})
        if len(train) >= 2 and len(validation):
            xt, yt = windows(series, train)
            xv, yv = windows(series, validation)
            stats = ridge_stats(xt, yt)
            scores = [np.mean((ridge_predict(xv, solve_ridge(stats, lam))-yv)**2) for lam in LAMBDAS]
            lam = LAMBDAS[int(np.argmin(scores))]
            # 选完lambda后用全部非评价窗口重拟合，仍不接触评价邻域。
            predictions['被试内岭回归'] = ridge_predict(query, solve_ridge(ridge_stats(x, y), lam)).transpose(1, 0, 2).astype('float32')
            info.update({'状态': '可估计', 'lambda': lam})
    return predictions, info


def autocovariance(series: np.ndarray, maxlag: int = 128) -> np.ndarray:
    """每被试中心化的biased协方差，lag>=T为0；外层对训练被试等权。"""
    centered = series - series.mean(-1, keepdims=True)
    n = series.shape[-1]
    result = np.zeros((series.shape[0], maxlag+1))
    for lag in range(min(maxlag+1, n)):
        result[:, lag] = (centered[:, lag:] * centered[:, :n-lag]).sum(-1) / n
    return result


def yule_walker(cov: np.ndarray, order: int = 64, horizon: int = 32) -> dict:
    matrix = np.stack([toeplitz(row[:order]) for row in cov])
    coef = np.linalg.solve(matrix, cov[:, 1:order+1])
    innovation = cov[:, 0] - (coef * cov[:, 1:order+1]).sum(-1)
    if np.any(cov[:, 0] <= 0) or np.any(innovation <= 0):
        raise ValueError('YW协方差无正方差/正创新方差，无法计算平稳AR参照')
    impulse = np.zeros((len(cov), horizon))
    impulse[:, 0] = 1
    for h in range(1, horizon):
        count = min(h, order)
        impulse[:, h] = (coef[:, :count] * impulse[:, h-count:h][:, ::-1]).sum(-1)
    error = innovation[:, None] * np.cumsum(impulse**2, axis=-1)
    return {'coef': coef, 'error_variance': error,
            'pcc': np.sqrt(np.clip(1-error/cov[:, :1], 0, 1))}


def population_fit(base, subject_ids: list[str]) -> tuple[tuple, dict, dict]:
    """λ用训练划分内末20%被试选择；之后全部训练被试重拟合。"""
    subjects = sorted(subject_ids)
    split = int(.8 * len(subjects))
    fit, hold = None, None
    cov = None
    eligible = 0
    for index, sid in enumerate(subjects):
        series = np.asarray(base.get_series(sid), dtype=np.float64)
        acov = autocovariance(series)
        cov = acov if cov is None else cov + acov
        cutoffs = candidate_cutoffs(series.shape[-1])
        if len(cutoffs):
            eligible += 1
            stats = ridge_stats(*windows(series, cutoffs))
            if index < split:
                fit = add_stats(fit, stats)
            else:
                hold = add_stats(hold, stats)
        if (index+1) % 400 == 0:
            print(f'  群体统计 {index+1}/{len(subjects)}', flush=True)
    if fit is None or hold is None:
        raise ValueError('训练被试不足以构成群体岭回归内部拟合/选择划分')
    candidates = [solve_ridge(fit, lam) for lam in LAMBDAS]
    losses = np.zeros(len(LAMBDAS))
    count = 0
    for sid in subjects[split:]:
        series = np.asarray(base.get_series(sid), dtype=np.float64)
        cuts = candidate_cutoffs(series.shape[-1])
        if not len(cuts):
            continue
        x, y = windows(series, cuts)
        for j, fitted in enumerate(candidates):
            losses[j] += ((ridge_predict(x, fitted)-y)**2).sum()
        count += y.size
    lam = LAMBDAS[int(losses.argmin())]
    final = solve_ridge(add_stats(fit, hold), lam)
    info = {'训练被试数': len(subjects), '有效滑窗被试数': eligible,
            'lambda内部拟合被试数': split, 'lambda内部选择被试数': len(subjects)-split,
            'lambda': lam, 'lambda候选MSE': dict(zip(map(str, LAMBDAS), (losses/count).tolist())),
            '拟合窗口数': fit['n'], '窗口步长TR': 8, '训练样本加权': '滑窗等权；评价被试等权',
            'YW协方差': '训练被试等权；被试内中心化biased自协方差；短于lag的项为0'}
    return final, yule_walker(cov/len(subjects)), info


def filter_signal(values: np.ndarray, variant: str, tr: float = 2.) -> np.ndarray:
    """仅过滤预测H32，不拼入历史或额外真实未来；理想FFT带通为循环边界。"""
    if variant == '原始':
        return values
    if variant.startswith('高斯'):
        return gaussian_filter1d(values, 1 if variant == '高斯平滑1TR' else 2,
                                 axis=-1, mode='reflect').astype('float32')
    upper = {'主带0.01至0.1Hz': .1, '敏感带0.01至0.08Hz': .08,
             '敏感带0.01至0.15Hz': .15}[variant]
    bins = np.fft.rfftfreq(values.shape[-1], d=tr)
    keep = (bins >= .01) & (bins <= upper)
    return np.fft.irfft(np.fft.rfft(values, axis=-1) * keep, n=values.shape[-1], axis=-1).astype('float32')


def temporal_roi(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray,
                 bounds: tuple = (16, 32)) -> np.ndarray:
    """复用正式PCC算子；常量truth剔除、常量pred记0、需完整H32。"""
    lo, hi = bounds
    p = torch.as_tensor(pred[..., lo:hi]).float()
    t = torch.as_tensor(truth[..., lo:hi]).float()
    value = _pcc(p, t).masked_fill(t.std(-1, correction=0) <= 1e-8, float('nan'))
    value[~torch.as_tensor((mask > 0).all(-1))] = float('nan')
    return value.numpy()


def raw_regression(pred: np.ndarray, data: dict, registered: dict, key: str,
                   atol: float = 1e-6) -> dict:
    """逐项核对所有已登记阶段Temporal PCC及逐时距空间PCC，报告浮点误差。"""
    stages = h32_stage_metrics(torch.as_tensor(pred), torch.as_tensor(data['target']),
                              torch.as_tensor(data['mask']), torch.as_tensor(data['anchor']), include_local=True)
    stage = npe.aggregate_columns({'temporal_pcc': stages['temporal_pcc'].numpy()},
                                  data['subjects'], H32_STAGE_LABELS)
    horizon = npe.aggregate_columns(npe.per_task_next_state(pred, data['target'], data['mask']),
                                    data['subjects'], [f'H{h}' for h in range(1, 33)])
    comparisons = []
    blocks = [(stage['temporal_pcc'], registered[key]['temporal_pcc'], '阶段TemporalPCC')]
    hk = 'horizon_metrics_true_median' if key.endswith('true_median') else 'horizon_metrics'
    blocks.append((horizon['spatial_pcc'], registered[hk]['spatial_pcc'], '逐时距SpatialPCC'))
    for actual, expected, kind in blocks:
        for label, reference in expected.items():
            value = actual.get(label)
            if value is None:
                raise ValueError(f'原始口径缺少登记指标：{kind}/{label}')
            delta = abs(value['mean']-reference['mean'])
            if (delta > atol or (value['n_subjects'], value['n_tasks']) !=
                    (reference['n_subjects'], reference['n_tasks'])):
                raise ValueError(f'原始口径回归失败：{kind}/{label}，差值={delta}')
            comparisons.append({'类型': kind, '标签': label, '实际': value['mean'],
                                '登记': reference['mean'], '绝对差': delta,
                                '人数': value['n_subjects'], '锚点数': value['n_tasks']})
    return {'通过': True, '逐位完全相等': all(row['绝对差'] == 0 for row in comparisons),
            '绝对容差': atol, '最大绝对差': max(row['绝对差'] for row in comparisons), '逐项': comparisons}


def load_arm(name: str, cohort: str, device: str, batch_size: int):
    if name != '历史纯概率':
        return load_official(name, cohort, device, batch_size)
    # 存档仅历史对照；按登记SHA定位存档副本，不修改正式配置。
    archive = ROOT / '废弃方案与文件/configs/archive/neurotwin_probabilistic_superseded_20261115.json'
    cfg = json.loads(archive.read_text())
    weight = cfg['weights'][COHORTS[cohort]]
    checkpoint = ROOT / '废弃方案与文件' / weight['path']
    if file_sha256(checkpoint) != weight['sha256']:
        raise ValueError('历史纯概率权重SHA256与存档登记不一致')
    model, args, bundle = load_model_checkpoint(checkpoint, device)
    args.data_root, args.split_file = str(ROOT / args.data_root), str(ROOT / args.split_file)
    args.num_workers, args.persistent_workers, args.eval_batch_size = 0, False, batch_size
    identity = {'模型': name, '队列': cohort, '身份': '历史对照',
                '权重': checkpoint.relative_to(ROOT).as_posix(), '权重SHA256': weight['sha256'],
                '划分哈希': bundle['split_hash'], '运行设备': device,
                '训练seed': args.seed, '采样seed': args.sampling_seed}
    return model, args, bundle, identity


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def score_prediction(name: str, pred: np.ndarray, data: dict, cohort: str, atlas,
                     tables: dict, tr: float) -> dict:
    result = {}
    for variant in FILTERS:
        p, t = filter_signal(pred, variant, tr), filter_signal(data['target'], variant, tr)
        stage_values = {}
        for label, bounds in STAGE_BOUNDS.items():
            roi = temporal_roi(p, t, data['mask'], bounds)
            # 无预测的oracle整锚点NaN，不把缺失锚点当常量预测。
            roi[~np.isfinite(p).all((1, 2))] = np.nan
            valid_count = np.isfinite(roi).sum(-1)
            anchor_mean = np.divide(np.nansum(roi, axis=-1), valid_count,
                                    out=np.full(len(roi), np.nan), where=valid_count > 0)
            block = npe.aggregate_columns({'temporal_pcc': anchor_mean[:, None]}, data['subjects'], [label])
            stage_values[label] = block.get('temporal_pcc', {}).get(label)
            if label == 'H17_32' and variant in FILTERS[:2]:
                per_roi = npe.aggregate_columns({'pcc': roi}, data['subjects'], list(range(1, pred.shape[1]+1))).get('pcc', {})
                for r, info in per_roi.items():
                    row = atlas.iloc[int(r)-1]
                    tables['ROI分解'].append({'队列': cohort, '方法': name, '口径': variant,
                                               'ROI': int(r), '脑区': row['micro命名'],
                                               '网络': row['对应网络'], **info})
                for network in NETWORKS:
                    selected = roi[:, atlas['对应网络'].to_numpy() == network]
                    count = np.isfinite(selected).sum(-1)
                    means = np.divide(np.nansum(selected, axis=-1), count,
                                      out=np.full(len(selected), np.nan), where=count > 0)
                    block = npe.aggregate_columns({'pcc': means[:, None]}, data['subjects'], [network])
                    if block:
                        tables['网络分解'].append({'队列': cohort, '方法': name, '口径': variant,
                                                   '网络': network, **block['pcc'][network]})
        result[variant] = stage_values
        horizon = npe.aggregate_columns(npe.per_task_next_state(p, t, data['mask']),
                                        data['subjects'], [f'H{h}' for h in range(1, 33)])
        for h in range(1, 33):
            tables['逐时距指标'].append({'队列': cohort, '方法': name, '口径': variant, '时距': h,
                                          '状态': '可估计' if horizon else '不可估计',
                                          **{metric: info[f'H{h}']['mean'] for metric, info in horizon.items()
                                             if f'H{h}' in info}})
        for label, info in stage_values.items():
            if info:
                tables['分阶段频带指标'].append({'队列': cohort, '方法': name, '口径': variant,
                                                 '阶段': label, **info})
    return result


def diagnose_cohort(cohort: str, ns, atlas, tables: dict) -> dict:
    model, args, bundle, identity = load_arm('P0', cohort, ns.device, ns.batch_size)
    loader, _, owner = checked_loader(args, bundle, 'test')
    base = owner.base_dataset
    data_rows = [(base.subject_ids[pos], int(t)) for pos, t, _ in loader.dataset.tasks]
    subjects = np.array([sid for sid, t in data_rows])
    cutoffs = np.array([t for sid, t in data_rows])
    # 加载器实际源必须属于权重元数据指定外部AAL目录，无仓库数据替代。
    expected_raw = Path(args.data_root) / 'AAL116_data' / 'Data' / cohort
    if base.raw_dir.resolve() != expected_raw.resolve() or args.calibration_length != 32:
        raise ValueError('诊断数据源/校准不符合外部AAL116与前32TR契约')
    counts = []
    oracle_preds = {name: np.full((len(subjects), 116, 32), np.nan, dtype='float32')
                    for name in ('被试内岭回归', '类比top1', '类比top5')}
    for sid in np.unique(subjects):
        indices = np.flatnonzero(subjects == sid)
        series = np.asarray(base.get_series(sid), dtype=np.float64)
        preds, info = within_subject(series, cutoffs[indices])
        counts.append(info)
        for name, pred in preds.items():
            oracle_preds[name][indices] = pred
    # 个体ID与排除细节只进入gitignore中间产物；发布表只按长度/数量聚合。
    detail = [{'被试': sid, '记录TR': int(base.subject_n_tr[sid]), **info}
              for sid, info in zip(np.unique(subjects), counts)]
    write_csv(ns.out_dir / f'中间产物/{cohort}被试排除详情.csv', detail)
    from collections import Counter
    count_groups = Counter((row['记录TR'], row['总窗口数'], row['排除窗口数'], row['保留窗口数'],
                            row['拟合窗口数'], row['选择窗口数']) for row in detail)
    for key, count in sorted(count_groups.items()):
        tables['窗口排除统计'].append(dict(zip(('队列', '记录TR', '总窗口数', '排除窗口数', '保留窗口数',
                                                  '拟合窗口数', '选择窗口数', '人数'), (cohort, *key, count))))
    print(f'[{cohort}] 官方视图{len(np.unique(subjects))}人×8；被试内岭回归可估计{sum(x["状态"] == "可估计" for x in counts)}人', flush=True)
    train_subjects = owner.get_train_subjects()
    fitted, yw, fit_info = population_fit(base, train_subjects)
    pop = np.empty((len(subjects), 116, 32), dtype='float32')
    truth = np.empty_like(pop)
    anchor = np.empty((len(subjects), 116), dtype='float32')
    for sid in np.unique(subjects):
        indices = np.flatnonzero(subjects == sid)
        series = np.asarray(base.get_series(sid), dtype=np.float64)
        x, y = windows(series, cutoffs[indices])
        pop[indices] = ridge_predict(x, fitted).transpose(1, 0, 2)
        truth[indices] = y.transpose(1, 0, 2)
        anchor[indices] = series[:, cutoffs[indices]].T
    reference = dict(subjects=subjects, cutoff=cutoffs, target=truth, anchor=anchor,
                     mask=np.ones((len(subjects), 32), dtype='float32'))
    for roi in range(116):
        for h in range(32):
            tables['理论参照曲线'].append({'队列': cohort, 'ROI': roi+1, '时距': h+1,
                                             'PCC参照': yw['pcc'][roi, h], '预测误差方差': yw['error_variance'][roi, h]})
    result = {'队列': cohort, '测试人数': len(np.unique(subjects)), '锚点数': len(subjects),
              '固定视图排除的测试划分人数': len(owner.get_test_subjects())-len(np.unique(subjects)),
              '划分哈希': bundle['split_hash'], '源数据': '权重元数据data_root下AAL116_data/Data/'+cohort,
              '被试内岭回归有效人数': sum(x['状态'] == '可估计' for x in counts),
              '类比top5有效人数': int(np.isfinite(oracle_preds['类比top5']).all((1, 2)).sum() // 8),
              '群体拟合': fit_info, '理论参照': yw['pcc'].mean(0).tolist(), '方法': {}, '原始口径回归': {}, '来源': []}
    for name, pred in {'群体岭回归': pop, **oracle_preds}.items():
        result['方法'][name] = score_prediction(name, pred, reference, cohort, atlas, tables, args.tr_seconds)
    for name in ARMS:
        if name != 'P0':
            del model
            model, arm_args, arm_bundle, arm_identity = load_arm(name, cohort, ns.device, ns.batch_size)
        else:
            arm_args, arm_bundle, arm_identity = args, bundle, identity
        if arm_bundle['split_hash'] != bundle['split_hash']:
            raise ValueError('模型间划分不一致')
        set_seed(arm_args.seed)
        print(f'[{cohort}] 推理{ name }', flush=True)
        data = cached_inference(model, arm_args, arm_bundle, arm_identity, 'test', ns.device,
                                ns.out_dir / '中间产物', include_unsorted=name != 'P0')
        for key in ('subjects', 'cutoff', 'target', 'mask', 'anchor'):
            if not np.array_equal(data[key], reference[key]):
                raise ValueError(f'官方锚点/数据尺度不一致：{name}/{key}')
        source_path = SOURCE / f'{ARMS[name]}_{cohort}/指标_测试集.json'
        registered = json.loads(source_path.read_text())
        if (registered['checkpoint']['sha256'] != arm_identity['权重SHA256'] or
                registered['split_hash'] != bundle['split_hash']):
            raise ValueError('登记评价身份不一致')
        result['来源'].append({**arm_identity, '评价文件': source_path.relative_to(ROOT).as_posix(),
                               '评价文件SHA256': file_sha256(source_path)})
        views = [(name if name == 'P0' else name+'排序中位数',
                  data['pred'] if name == 'P0' else data['pred'][..., 1], 'trajectory_metrics')]
        if name == '概率分段保真':
            permutation = quantile_permutation(data['unsorted'])
            if permutation['median_channel'] != registered['quantile_permutation']['median_channel']:
                raise ValueError('真中位数通道与登记不一致')
            result['分位通道'] = permutation
            views.append((name+'真中位数通道', data['unsorted'][..., permutation['median_channel']],
                          'trajectory_metrics_true_median'))
        for view, point, metric_key in views:
            result['原始口径回归'][view] = raw_regression(point, data, registered, metric_key)
            result['方法'][view] = score_prediction(view, point, data, cohort, atlas, tables, args.tr_seconds)
            print(f'[{cohort}] {view} H17–32={result["方法"][view]["原始"]["H17_32"]["mean"]:.6f}', flush=True)
    result['预登记判定'] = adjudicate(result)
    return result


def adjudicate(result: dict) -> dict:
    """仅全视图可估计时允许O进入阈值，群体模型不能替代被试内O。"""
    complete = result['被试内岭回归有效人数'] == result['测试人数'] and result['类比top5有效人数'] == result['测试人数']
    if not complete:
        return {'O': None, '数据边界': '不可判定', '真实间隙': '不可判定', '灰区': '不可判定',
                '口径敏感': '不可判定（被试内oracle缺失）',
                '原因': '原±96TR排除规则下被试内oracle未覆盖完整官方视图，不能按低O处理'}
    value = max(result['方法'][name]['原始']['H17_32']['mean'] for name in ('被试内岭回归', '类比top5'))
    return {'O': value, '数据边界': '满足本队列阈值' if value <= .25 else '不满足',
            '真实间隙': '达到阈值' if value >= .35 else '未达到阈值',
            '灰区': .25 < value < .35}


def make_figures(out: Path, tables: dict, results: dict) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 借鉴oa-bio-plos-pcbi-1007396-f04的共享坐标小多图和方法颜色，避免混画不同PCC。
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42}):
        fig, axes = plt.subplots(1, len(results), figsize=(5*len(results), 3.5), squeeze=False)
        for ax, (cohort, result) in zip(axes[0], results.items()):
            ax.plot(range(1, 33), result['理论参照'], color='#4169e1', lw=1.8)
            ax.set(title=f'{cohort}: stationary AR(64) reference', xlabel='Horizon (TR)',
                   ylabel='Ensemble PCC reference', ylim=(0, 1))
            ax.axvspan(17, 32, color='#ffd700', alpha=.12)
        fig.tight_layout()
        fig.savefig(out / '图片/平稳线性理论参照.pdf')
        plt.close(fig)
        frame = pd.DataFrame(tables['逐时距指标'])
        fig, axes = plt.subplots(1, len(results), figsize=(5*len(results), 3.6), squeeze=False)
        names = ['P0', '概率分段保真排序中位数', '历史纯概率排序中位数', '群体岭回归']
        for ax, cohort in zip(axes[0], results):
            for name, color, label in zip(names, ['#4169e1', '#ff8c01', '#888888', '#e27a54'],
                                           ['P0', 'Fidelity median', 'Historical median', 'Population ridge']):
                selected = frame[(frame['队列'] == cohort) & (frame['方法'] == name) & (frame['口径'] == '原始')]
                ax.plot(selected['时距'], selected['spatial_pcc'], label=label, color=color)
            ax.set(title=cohort, xlabel='Horizon (TR)', ylabel='Spatial PCC', ylim=(-.05, 1.02))
            ax.axvspan(17, 32, color='#ffd700', alpha=.12)
            ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / '图片/逐时距空间相关对照.pdf')
        plt.close(fig)
        labels = ['P0', 'Fidelity median', 'Historical median', 'Population ridge']
        stage = pd.DataFrame(tables['分阶段频带指标'])
        fig, axes = plt.subplots(1, len(results), figsize=(5*len(results), 4), squeeze=False)
        for ax, cohort in zip(axes[0], results):
            selected = stage[(stage['队列'] == cohort) & (stage['阶段'] == 'H17_32')]
            grid = selected.pivot(index='口径', columns='方法', values='mean').reindex(index=FILTERS, columns=names).to_numpy()
            im = ax.imshow(grid, vmin=-1, vmax=1, cmap='RdBu_r', aspect='auto')
            for (i, j), value in np.ndenumerate(grid):
                ax.text(j, i, f'{value:.3f}', ha='center', va='center', fontsize=8,
                        color='white' if abs(value) > .6 else 'black')
            ax.set(title=cohort, xticks=range(4), xticklabels=labels, yticks=range(6),
                   yticklabels=['Raw', '0.01–0.10 Hz', '0.01–0.08 Hz', '0.01–0.15 Hz', 'Gaussian σ=1 TR', 'Gaussian σ=2 TR'])
            ax.tick_params(axis='x', rotation=28)
        fig.subplots_adjust(left=.15, right=.86, bottom=.25, wspace=.7)
        color_axis = fig.add_axes([.91, .25, .018, .6])
        fig.colorbar(im, cax=color_axis, label='H17–32 temporal PCC')
        fig.savefig(out / '图片/频带口径对照.pdf', bbox_inches='tight')
        plt.close(fig)
        roi = pd.DataFrame(tables['ROI分解'])
        # 用既有网络映射排序，保证原始与主带所有面板ROI逐列对应。
        mapping = roi[roi['方法'] == 'P0'][['ROI', '网络']].drop_duplicates().set_index('ROI')
        order = [int(r) for network in NETWORKS for r in mapping.index[mapping['网络'] == network]]
        sizes = np.array([(mapping['网络'] == network).sum() for network in NETWORKS])
        edges = np.cumsum(sizes)
        centers = edges-(sizes+1)/2
        fig, axes = plt.subplots(2, len(results), figsize=(6*len(results), 5), squeeze=False)
        for col, cohort in enumerate(results):
            for row, variant in enumerate(FILTERS[:2]):
                selected = roi[(roi['队列'] == cohort) & (roi['口径'] == variant)]
                grid = selected.pivot(index='方法', columns='ROI', values='mean').reindex(index=names, columns=order).to_numpy()
                ax = axes[row, col]
                im = ax.imshow(grid, vmin=-1, vmax=1, cmap='RdBu_r', aspect='auto', interpolation='nearest')
                for edge in edges[:-1]:
                    ax.axvline(edge-.5, color='white', lw=.5)
                ax.set(title=f'{cohort}: '+('raw' if row == 0 else '0.01–0.10 Hz'),
                       xticks=centers, xticklabels=NETWORKS, yticks=range(4), yticklabels=labels)
        fig.subplots_adjust(left=.15, right=.86, wspace=.65, hspace=.6)
        fig.colorbar(im, ax=list(axes.flat), label='H17–32 temporal PCC', shrink=.7)
        fig.savefig(out / '图片/长程脑区相关分布.pdf', bbox_inches='tight')
        plt.close(fig)


def write_report(path: Path, results: dict, ns) -> None:
    import os
    artifacts = Path(os.path.relpath(ns.out_dir.resolve(), path.parent.resolve())).as_posix()
    lines = ['# 长程可预测性上限诊断（2026-11-16）', '',
             '本次完成零训练诊断，但**不能确认数据边界或长程可预测性上限**。'
             '严格执行预登记的全部固定锚点±96 TR排除后，两队列没有剩余被试内拟合/类比窗口；'
             '主判据O不可估计。未放宽排除规则，也未用群体线性结果代替O。', '',
             '| 队列 | 官方视图人数/锚点 | 被试内岭回归有效人数 | 类比top5有效人数 | O |',
             '|---|---|---|---|---|']
    for cohort, result in results.items():
        lines.append(f'| {cohort} | {result["测试人数"]}/{result["锚点数"]} | {result["被试内岭回归有效人数"]} | '
                     f'{result["类比top5有效人数"]} | 不可估计 |')
    lines += ['', '固定视图的首末锚点覆盖合法区间，中间锚点的间距小于192 TR，排除邻域并集覆盖所有候选锚点。'
              '即使记录长度达到476 TR也不能留下非评价窗口。HC测试划分232人中1人仅94 TR，'
              '不足K64+H32，沿用正式视图排除，因此实际评价231人；未更换测试被试。', '',
              '## 已完成的可比评价', '',
              '下表是沿H17–32计算的Temporal PCC：逐ROI计算，对有效ROI取均值，再取被试内锚点均值，最后被试等权。'
              '滤波先对完整H32预测和真值同施，再截取阶段；不拼接历史或额外真值。', '',
              '| 队列 | 方法 | 原始 | 主带0.01–0.1Hz | 主带增量 |', '|---|---|---|---|---|']
    for cohort, result in results.items():
        for name, variants in result['方法'].items():
            raw, filtered = variants['原始']['H17_32'], variants[FILTERS[1]]['H17_32']
            if raw and filtered:
                lines.append(f'| {cohort} | {name} | {raw["mean"]:.4f} | {filtered["mean"]:.4f} | '
                             f'{filtered["mean"]-raw["mean"]:+.4f} |')
    lines += ['', '完整敏感带、Gaussian平滑、阶段指标及ROI/7网络表见产物目录。'
              '频带结果为补充视角，不改变正式逐点协议与登记数字。'
              'H32=64秒的FFT分辨率为0.015625 Hz；0.01–0.08与0.01–0.1的正频率bin分别为1–5与1–6。'
              '理想带通采用循环边界；Gaussian采用reflect边界，均不引入相位平移但存在短窗边界效应。', '',
              '## 理论参照和群体拟合', '',
              'YW仅使用训练划分、前32 TR固定校准信号，逐被试中心化，lag0–128 biased协方差被试等权后解AR64。'
              '创新方差乘冲激响应平方的累积和给出多步误差方差。该理论PCC是平稳AR过程的跨实现相关参照，'
              '**不等于官方16点有限窗去均值Temporal PCC**，因此不与O阈值直接比较。'
              '群体岭回归仅训练划分拟合；λ在训练被试排序后的末20%被试选择，随后全训练被试重拟合，'
              '不使用测试标签选择λ。其窗口样本等权，评价被试等权。', '',
              '| 队列 | 训练人数 | 群体λ | YW H1/H17/H32 |', '|---|---|---|---|']
    for cohort, result in results.items():
        info = result['群体拟合']
        curve = result['理论参照']
        lines.append(f'| {cohort} | {info["训练被试数"]} | {info["lambda"]} | '
                     f'{curve[0]:.4f}/{curve[16]:.4f}/{curve[31]:.4f} |')
    lines += ['', '## 预登记判据逐项对照', '',
              '- 两队列O≤0.25：不可判定，不能确认数据边界。',
              '- 任一队列O≥0.35：不可判定，不能由本诊断确认该主判据的模型间隙。',
              '- 0.25<O<0.35及连贯ROI/网络子集间隙：不可判定；ROI/网络表可定位群体模型描述性差异，不能替代被试内oracle证据。',
              '- 主带提升≥0.10且oracle同升：缺少被试内oracle，整体条件不可判定；模型/群体的频带变化仅单独报告。', '',
              '## 原始口径回归与复现', '',
              '全部已登记阶段Temporal PCC及H1–32 Spatial PCC逐项核对，同时核对人数、锚点数、划分和权重SHA256。'
              f'本次推理设备为{ns.device}，不同计算后端/批大小之间允许绝对误差1e-6；“容差通过”与“逐位相等”分别记录，'
              '不能把前者写成后者。', '',
              '| 队列 | 点口径 | 最大绝对差 | 逐位相等 |', '|---|---|---|---|']
    for cohort, result in results.items():
        for name, check in result['原始口径回归'].items():
            lines.append(f'| {cohort} | {name} | {check["最大绝对差"]:.3g} | {check["逐位完全相等"]} |')
    lines += ['', '```bash', f'python -m analysis.long_horizon_ceiling --device {ns.device}', '```', '',
              '默认目录已有完整结果时会拒绝覆盖；重跑请显式指定新的`--out_dir`和`--report`。', '',
              f'产物：[评价JSON]({artifacts}/评价/诊断汇总.json)、'
              f'[表格]({artifacts}/表格)、'
              f'[PDF图]({artifacts}/图片)。'
              '包含被试ID、逐锚点预测的缓存仅保存在gitignore排除的中间产物目录。', '',
              '事实：原排除规则无可用被试内数据；群体模型、频带结果如表。'
              '推断限制：失败的线性/类比估计器不能证明任何严格理论上界，模型高于逐ROI模型也不能把差值唯一归因于跨ROI信息。'
              '后续若要计算主判据，需另行登记独立扫描或修订逐锚点排除方案；本次未自行变更。', '']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')
    report_link = Path(os.path.relpath(path.resolve(), (ns.out_dir / '说明').resolve())).as_posix()
    summary = ['# 长程可预测性上限诊断总结', '',
               '按原预登记规则完成可执行分析。所有测试被试的候选窗口均被±96 TR排除，'
               '被试内岭回归和类比法不可估计，主判据O缺失，不能确认数据边界。', '',
               '| 队列 | 群体岭回归长程PCC | P0长程PCC |', '|---|---|---|']
    for cohort, result in results.items():
        values = result['方法']
        summary.append(f'| {cohort} | {values["群体岭回归"]["原始"]["H17_32"]["mean"]:.4f} | '
                       f'{values["P0"]["原始"]["H17_32"]["mean"]:.4f} |')
    summary += ['', '未训练神经网络，未修改正式配置、权重或评价协议。频带/ROI/网络表和PDF见同级产物目录。',
                '', f'[完整报告]({report_link})。', '']
    (ns.out_dir / '说明/实验总结.md').write_text('\n'.join(summary), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--cohorts', nargs='+', choices=COHORTS, default=list(COHORTS))
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--atlas', type=Path, help='默认读取权重元数据data_root下的AAL116.xlsx')
    parser.add_argument('--report', type=Path, default=ROOT / '废弃方案与文件/docs/分析结果/长程可预测性上限诊断_20261116.md')
    ns = parser.parse_args()
    for sub in ('中间产物', '表格', '评价', '图片', '说明'):
        (ns.out_dir / sub).mkdir(parents=True, exist_ok=True)
    if (ns.out_dir / '评价/诊断汇总.json').exists():
        raise FileExistsError('结果已存在，请指定新的--out_dir，避免覆盖已有诊断')
    # 从权重元数据取得数据根目录，不写机器绝对路径到产物或业务常量。
    _, args, _, _ = load_official('P0', ns.cohorts[0], ns.device, ns.batch_size)
    atlas = pd.read_excel(ns.atlas or Path(args.data_root) / 'AAL116.xlsx')
    if len(atlas) != 116 or set(atlas['对应网络']) != set(NETWORKS):
        raise ValueError('AAL116网络映射不匹配')
    atlas.loc[24, 'micro命名'], atlas.loc[25, 'micro命名'] = 'Frontal_Med_Orb_L', 'Frontal_Med_Orb_R'
    tables = {key: [] for key in ('窗口排除统计', '理论参照曲线', '逐时距指标', '分阶段频带指标', 'ROI分解', '网络分解')}
    results = {}
    with threadpool_limits(limits=4):
        for cohort in ns.cohorts:
            results[cohort] = diagnose_cohort(cohort, ns, atlas, tables)
            (ns.out_dir / f'评价/{cohort}诊断.json').write_text(json.dumps(results[cohort], ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    # 最好/最差10个ROI按方法、队列、口径分别列出。
    groups = {}
    for row in tables['ROI分解']:
        groups.setdefault((row['队列'], row['方法'], row['口径']), []).append(row)
    tables['脑区排名'] = []
    for rows in groups.values():
        ranked = sorted(rows, key=lambda x: x['mean'])
        for label, selected in [('最差', ranked[:10]), ('最好', ranked[-10:][::-1])]:
            tables['脑区排名'].extend({**row, '排名类型': label, '名次': i+1} for i, row in enumerate(selected))
    for name, rows in tables.items():
        write_csv(ns.out_dir / f'表格/{name}.csv', rows)
    payload = {'方案文件SHA256': file_sha256(PLAN),
               '脑区网络表SHA256': file_sha256(ns.atlas or Path(args.data_root) / 'AAL116.xlsx'),
               '正式协议是否改变': False,
               '排除规则': '所有官方评价锚点±96TR，包含端点', 'lambda候选': LAMBDAS,
               '主判据': 'O=max(被试内岭回归,类比top5)，只对完整官方视图判定', '队列': results}
    (ns.out_dir / '评价/诊断汇总.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    make_figures(ns.out_dir, tables, results)
    write_report(ns.report, results, ns)
    print(f'诊断完成：{ns.out_dir}；主判据缺失时不作上限结论', flush=True)


if __name__ == '__main__':
    main()
