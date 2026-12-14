"""第一阶段的时间尺度、ICC、指纹及站点保持统计；不拟合预测模型。"""
import json
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import stats


def autocorrelation_markers(series: np.ndarray) -> dict:
    """沿末轴估计有偏 ACF；ACW 为首次阈值交叉的线性插值，未交叉记缺失。

    最大 lag 为窗长的一半，另存删失标志，不能把观测窗上限当作实测 ACW。
    单位为 TR；常量序列所有指标缺失。
    """
    x = np.asarray(series, dtype=np.float64)
    x = x - x.mean(-1, keepdims=True)
    length = x.shape[-1]
    power = np.abs(np.fft.rfft(x, n=2 * length, axis=-1)) ** 2
    acf = np.fft.irfft(power, n=2 * length, axis=-1)[..., :length // 2 + 1]
    valid = acf[..., 0] > 1e-12
    acf = np.divide(acf, acf[..., :1], out=np.full_like(acf, np.nan),
                    where=valid[..., None])
    output = {'lag1': acf[..., 1]}
    for label, threshold in [('ACW0', 0.), ('ACW50', .5)]:
        crossed = acf[..., 1:] <= threshold
        found = crossed.any(-1) & valid
        index = crossed.argmax(-1) + 1
        before = np.take_along_axis(acf, (index - 1)[..., None], -1)[..., 0]
        after = np.take_along_axis(acf, index[..., None], -1)[..., 0]
        fraction = np.divide(before - threshold, before - after,
                             out=np.zeros_like(before), where=np.abs(before - after) > 1e-12)
        output[label] = np.where(found, index - 1 + fraction, np.nan)
        output[label + '_censored'] = valid & ~found
    return output


def icc_absolute(values: np.ndarray) -> np.ndarray:
    """ICC(2,1)：双向随机、单测量、绝对一致；输入 [被试,锚点,特征]。

    每特征仅使用所有锚点均完整的被试；不把缺失值当零。
    """
    x = np.asarray(values, dtype=float)
    if x.ndim == 2:
        x = x[..., None]
    result = np.full(x.shape[2:], np.nan)
    flat = x.reshape(x.shape[0], x.shape[1], -1)
    for j in range(flat.shape[-1]):
        z = flat[:, :, j]
        z = z[np.isfinite(z).all(1)]
        n, k = z.shape
        if n < 3 or k < 2:
            continue
        grand, row, col = z.mean(), z.mean(1), z.mean(0)
        msr = k * np.square(row - grand).sum() / (n - 1)
        msc = n * np.square(col - grand).sum() / (k - 1)
        mse = np.square(z - row[:, None] - col[None, :] + grand).sum() / ((n - 1) * (k - 1))
        denominator = msr + (k - 1) * mse + k * (msc - mse) / n
        if denominator > 1e-15:
            result.flat[j] = (msr - mse) / denominator
    return result


def anchor_cube(subjects: np.ndarray, values: np.ndarray) -> tuple:
    unique = np.unique(subjects)
    indices = [np.flatnonzero(subjects == s) for s in unique]
    if not all(len(i) == 8 for i in indices):
        raise ValueError('验证性分析要求每被试完整8锚点')
    return unique, np.stack([values[i] for i in indices])


def fingerprint(features: np.ndarray) -> dict:
    """四个早期锚点与四个晚期锚点分别聚合；双向检索，平局按分数计。

    Pearson 相似度，行向量常量视为无辨识信息，不能按数组首位获胜。
    """
    x = np.asarray(features, dtype=float)
    a, b = x[:, :4].mean(1), x[:, 4:].mean(1)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-15)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-15)
    similarity = a @ b.T
    def direction(s):
        tied = np.isclose(s, s.max(1, keepdims=True), atol=1e-10, rtol=0)
        correct = tied.diagonal() / tied.sum(1)
        return float(correct.mean())
    accuracy = (direction(similarity) + direction(similarity.T)) / 2
    off = ~np.eye(len(x), dtype=bool)
    self_sim = float(np.diag(similarity).mean())
    other_sim = float(similarity[off].mean())
    return {'识别率': accuracy, '混淆率': 1 - accuracy, '随机机会': 1 / len(x),
            '自相似度': self_sim,
            '他人相似度': other_sim,
            'I_diff': self_sim - other_sim,
            '被试数': len(x)}


def fc_edges(series: np.ndarray) -> np.ndarray:
    x = np.asarray(series, dtype=np.float32)
    x = x - x.mean(-1, keepdims=True)
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)
    matrix = x @ x.swapaxes(-1, -2)
    rows, cols = np.triu_indices(x.shape[-2], 1)
    return matrix[..., rows, cols]


def effective_horizon(pred: np.ndarray, target: np.ndarray, threshold: float = .2) -> np.ndarray:
    """每锚点的逐时距空间PCC首次低于0.2前的连续时距（0–32TR）。

    不将其解释为逐ROI时间PCC；后者在单个时点不能估计。
    """
    p, t = pred - pred.mean(1, keepdims=True), target - target.mean(1, keepdims=True)
    denom = np.linalg.norm(p, axis=1) * np.linalg.norm(t, axis=1)
    r = np.divide((p * t).sum(1), denom, out=np.full_like(denom, np.nan), where=denom > 1e-12)
    below = r < threshold
    return np.where(np.isfinite(r).all(1), np.where(below.any(1), below.argmax(1), pred.shape[-1]), np.nan)


def nuisance_design(age: np.ndarray, sex: np.ndarray, sites: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(age)), age,
                            *[(sex == s).astype(float) for s in np.unique(sex)[1:]],
                            *[(sites == s).astype(float) for s in np.unique(sites)[1:]]])


def residualize(values: np.ndarray, design: np.ndarray) -> np.ndarray:
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def site_permutation(x: np.ndarray, y: np.ndarray, design: np.ndarray, sites: np.ndarray,
                     *, permutations: int = 10000, seed: int = 2024) -> dict:
    """双侧 Freedman–Lane：站点内置换 y 残差；协变量固定。

    同次置换用于所有列，维持检验族内依赖。返回偏相关与残差回归系数。
    """
    x = residualize(np.asarray(x, float), design)
    y = residualize(np.asarray(y, float), design)
    if y.ndim == 1:
        y = y[:, None]
    xx = np.square(x).sum()
    yy = np.square(y).sum(0)
    if xx <= 1e-12:
        return {'r': np.full(y.shape[1], np.nan), 'beta': np.full(y.shape[1], np.nan),
                'p': np.full(y.shape[1], np.nan)}
    numerator = x @ y
    counts = np.zeros(y.shape[1], dtype=int)
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(sites == s) for s in np.unique(sites)]
    for start in range(0, permutations, 128):
        size = min(128, permutations - start)
        indices = np.tile(np.arange(len(x)), (size, 1))
        for block in blocks:
            indices[:, block] = np.array([rng.permutation(block) for _ in range(size)])
        # 对每次置换重新投影的 x 项等价于已残差化 x，无需大规模重复 OLS。
        perm = np.einsum('n,bnf->bf', x, y[indices], optimize=True)
        counts += (np.abs(perm) >= np.abs(numerator) - 1e-12).sum(0)
    valid = yy > 1e-12
    return {'r': np.where(valid, numerator / np.sqrt(xx * np.maximum(yy, 1e-30)), np.nan),
            'beta': np.where(valid, numerator / xx, np.nan),
            'p': np.where(valid, (counts + 1) / (permutations + 1), np.nan)}


def bootstrap_partial_r(x, y, design, sites, *, repeats=1000, seed=2024):
    """站点内被试 bootstrap，每次重拟合人口学/站点协变量。"""
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(sites == s) for s in np.unique(sites)]
    samples = []
    for _ in range(repeats):
        idx = np.concatenate([rng.choice(b, len(b), replace=True) for b in blocks])
        rx, ry = residualize(x[idx], design[idx]), residualize(y[idx], design[idx])
        denominator = np.linalg.norm(rx) * np.linalg.norm(ry, axis=0)
        samples.append(np.divide(rx @ ry, denominator, out=np.full_like(denominator, np.nan),
                                 where=denominator > 1e-12))
    return np.nanpercentile(samples, [2.5, 97.5], axis=0)


def split_half_rank(values: np.ndarray) -> np.ndarray:
    a, b = values[:, :4].mean(1), values[:, 4:].mean(1)
    return np.array([stats.spearmanr(left, right).statistic for left, right in zip(a, b)])


def resolve_site_matched_membership(
    subjects: np.ndarray,
    is_mdd: np.ndarray,
    demo: np.ndarray,
    valid: np.ndarray,
    sites: np.ndarray,
    *,
    split_file: Optional[Path] = None,
    min_per_group: int = 10,
    caliper: float = 5.0,
) -> set[str]:
    """解析站点内 1:1 年龄/性别匹配被试集合；若登记文件缺失则实时确定性计算。"""
    if split_file is not None and Path(split_file).is_file():
        pairs = json.loads(Path(split_file).read_text(encoding='utf-8'))['pairs']
        return {p[k] for p in pairs for k in ('hc', 'mdd')}

    from utils.site_subset import build_matched_subset

    subj_arr = np.asarray(subjects, str)
    mdd_mask = np.asarray(is_mdd, dtype=bool)
    ok = np.asarray(valid, dtype=bool) & np.isfinite(demo[:, :2]).all(axis=1)
    hc_ids = sorted(set(subj_arr[~mdd_mask].tolist()))
    mdd_ids = sorted(set(subj_arr[mdd_mask].tolist()))
    hc_demo: dict[str, dict[str, float]] = {}
    mdd_demo: dict[str, dict[str, float]] = {}
    for sid, flag, is_ok, row in zip(subj_arr, mdd_mask, ok, demo):
        if not is_ok:
            continue
        entry = {'Age': float(row[0]), 'Sex': float(row[1]), 'education': None}
        if flag:
            mdd_demo[sid] = entry
        else:
            hc_demo[sid] = entry
    if not hc_demo or not mdd_demo:
        return set()
    subset = build_matched_subset(
        hc_ids, mdd_ids, hc_demo, mdd_demo,
        min_per_group=int(min_per_group), caliper=float(caliper),
    )
    return {p[k] for p in subset['pairs'] for k in ('hc', 'mdd')}
