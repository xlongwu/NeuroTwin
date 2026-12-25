# coding=utf-8
"""Astra（V8 + LCR + PLS）可解释性分析共享工具。

本模块只做只读推理、特征提取与统计辅助：
- 冻结权重按显式路径加载并校验 SHA256；
- 使用权重登记的外部 AAL116 数据与固定划分；
- 所有条件口径保持与正式评估一致（HC 权重统一 `仅共享人口学`/hc3）；
- LCR 四臂（a* / 置零 / 无核 / 同范数随机旋转）通过推理期 hook 复用同一次
  主干前向，不修改任何模型源码或权重。
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from analysis.interpretability import fixed_revin
from analysis.mechanistic_features import mapped_condition, raw_phase_hook, woodbury_decomposition
from main import forecast_batch
from model import ROOT, default_data_root
from models.temporal_calibration import (
    FIT_LAGS,
    HELD_OUT_LAGS,
    TemporalCalibrator,
    lag_kernel,
    loading_directions,
    rotate_loadings,
    sample_distribution,
    shuffle_sample_time,
)
from train.forecast_metrics import H32_STAGE_LABELS, h32_stage_metrics
from train.losses import _get_triu_indices, correlation_matrix
from train.paired_horizon import paired_horizon_log_scores
from train.prob_losses import (
    energy_score_per_horizon,
    low_rank_gaussian_nll_per_horizon,
    temporal_variogram_pairs,
)
from utils.common import split_label
from utils.site_subset import parse_site

ALL_LAGS = FIT_LAGS + HELD_OUT_LAGS
DEFAULT_DATA_ROOT = None  # 由 CLI 或 checkpoint 元数据解析，禁止在业务逻辑中硬编码
SAMPLE_SEED = 20261010
DEFAULT_OUT = ROOT / 'results/NeuroTwin_V9_最终验证/机制与可解释性分析'
ASTRA_EXPECTED_SHA = {
    'HC': '9ed371aa7a1bf7e2af455a9f860e7a884bc7340abc951eb7e120f9ae47d89707',
    'MDD': '7eddc0e56b1e2e4715d7dd45b308a51f2f567c4f5377c8a8475ae1c9468f5c10',
}
COHORT_MODE = {'HC': 'pretrain', 'MDD': 'finetune'}
VIEW_DEMO = '仅共享人口学'
VIEW_FULL = '完整条件_描述性'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_data_root(data_root: Optional[str | Path]) -> Path:
    if data_root:
        return Path(data_root).expanduser().resolve()
    return Path(default_data_root()).resolve()


def load_prob_checkpoint(path: str | Path, device: torch.device):
    """严格加载 Astra/V8 概率权重。"""
    from analysis.prob_eval import _load_prob_checkpoint

    path = Path(path)
    model, args, bundle, _ = _load_prob_checkpoint(str(path), device)
    return model.eval(), args, bundle


def load_args_bundle(path: str | Path):
    """只读取权重配置中的 args/bundle（不构建模型），用于目标队列 loader。"""
    from train.optim import read_checkpoint
    from model import normalize_checkpoint_args
    raw = read_checkpoint(str(path))
    args = normalize_checkpoint_args(raw['config'])
    return args, raw['config']['condition']


def make_loader(args, bundle: dict, split: str, data_root: Optional[str | Path], batch_size: int):
    from analysis import next_point_eval as npe
    from model import normalize_checkpoint_args, resolve_checkpoint_data_paths
    from utils.condition_schema import ConditionStats, schema_for
    from main import split_hash

    args = type(args)(**vars(args))
    resolve_checkpoint_data_paths(args, data_root=str(data_root))
    args.num_workers = 0
    args.persistent_workers = False
    args.pin_memory = False
    args.eval_batch_size = int(batch_size)
    base_stats = ConditionStats.from_dict(schema_for(args.condition_group), bundle['stats'])
    # 使用 next_point_eval 的固定8锚点评估视图，覆盖 train/val/test 三种划分
    loader, subjects, owner = npe.build_next_point_loader(args, split, condition_bundle=bundle)
    actual_hash = split_hash(owner, args)
    if bundle.get('split_hash') and bundle['split_hash'] != actual_hash:
        raise ValueError(f'划分哈希 {actual_hash} 与 checkpoint {bundle["split_hash"]} 不一致')
    return loader, owner, actual_hash


def condition_stats_for(args, bundle: dict):
    from utils.condition_schema import ConditionStats, schema_for

    return ConditionStats.from_dict(schema_for(args.condition_group), bundle['stats'])


def view_for_source(source_cohort: str) -> str:
    """HC 权重统一仅共享人口学（hc3）；MDD 独立权重使用其原生条件。"""
    return VIEW_DEMO if source_cohort == 'HC' else VIEW_FULL


def mapped_cond(batch, owner, source_args, source_bundle: dict, view: str, device):
    stats = condition_stats_for(source_args, source_bundle)
    return mapped_condition(
        batch['subj_id'], owner.base_dataset.condition_table, stats, view, device
    )


def sample_seed_for(sample_seed: int, batch_index: int) -> int:
    """每批确定性采样种子；同一批次在所有模型/臂间共享，保证跨臂可配对。"""
    return int((int(sample_seed) * 1000003 + int(batch_index) * 7919 + 17) % (2 ** 31 - 1))


@contextmanager
def capture_cov_input(model):
    """捕获 TemporalCalibrator 输入（LCR 之前）的协方差字典。"""
    captured = {}
    cal = getattr(model, 'temporal_calibrator', None)
    if cal is not None:
        def pre_hook(module, args):
            captured['cov'] = args[0]
        handle = cal.register_forward_pre_hook(pre_hook)
    else:
        handle = None
    try:
        yield captured
    finally:
        if handle is not None:
            handle.remove()


def as_batch_param_tensor(value: torch.Tensor, batch: int, width: int) -> torch.Tensor:
    if value.ndim == 1:
        return value.unsqueeze(0).expand(batch, -1)
    if value.ndim == 2 and value.shape[0] == batch:
        return value
    raise ValueError(f'参数形状异常：{tuple(value.shape)}')


def cov_dict_from_aux(aux: dict, batch: int) -> dict:
    """从模型 aux 提取协方差所需字段，并补齐 batch 维。"""
    out = {
        'L': aux['L'],
        'sigma': aux['sigma'],
        'rho_z': as_batch_param_tensor(aux['rho_z'], batch, aux['rho_z'].shape[-1]),
        'rho_u': as_batch_param_tensor(aux['rho_u'], batch, aux['rho_u'].shape[-1]),
        'omega_z': as_batch_param_tensor(aux['omega_z'], batch, aux['omega_z'].shape[-1]),
        'freq_z_hz': as_batch_param_tensor(aux['freq_z_hz'], batch, aux['freq_z_hz'].shape[-1]),
    }
    if aux.get('omega_u') is not None:
        out['omega_u'] = as_batch_param_tensor(aux['omega_u'], batch, aux['omega_u'].shape[-1])
    if aux.get('freq_u_hz') is not None:
        out['freq_u_hz'] = as_batch_param_tensor(aux['freq_u_hz'], batch, aux['freq_u_hz'].shape[-1])
    return out


def lcr_arm_loadings(cov_pre: dict, coefficients: torch.Tensor, arm: str,
                    generator: torch.Generator) -> dict:
    """对同一 pre-LCR 协方差字典生成四臂载荷。

    arms: full (a=a*), zero (a=0), kernel_free (K_d=I), random (同 ||A_h||_F 随机反对称生成元).
    """
    if arm == 'full':
        directions = loading_directions(
            cov_pre['L'], cov_pre['sigma'], cov_pre['rho_z'], cov_pre['omega_z'], use_kernel=True
        )
        L = rotate_loadings(cov_pre['L'], directions, coefficients)
    elif arm == 'zero':
        directions = None
        L = cov_pre['L']
    elif arm == 'kernel_free':
        directions = loading_directions(
            cov_pre['L'], cov_pre['sigma'], cov_pre['rho_z'], cov_pre['omega_z'], use_kernel=False
        )
        L = rotate_loadings(cov_pre['L'], directions, coefficients)
    elif arm == 'random':
        directions = loading_directions(
            cov_pre['L'], cov_pre['sigma'], cov_pre['rho_z'], cov_pre['omega_z'], use_kernel=True
        )
        coeff = coefficients.to(directions)
        A_learned = (directions * coeff[None, None, :, None, None]).sum(dim=2)  # [B,H,r,r]
        b, h, r, _ = A_learned.shape
        raw = torch.randn((b, h, r, r), device=A_learned.device, dtype=A_learned.dtype,
                          generator=generator)
        G = 0.5 * (raw - raw.transpose(-1, -2))
        norm_g = G.square().sum(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-12)
        norm_a = A_learned.square().sum(dim=(-2, -1), keepdim=True).sqrt()
        G = G / norm_g * norm_a
        eye = torch.eye(r, device=A_learned.device, dtype=A_learned.dtype)
        Q = torch.linalg.solve(eye - G * 0.5, eye + G * 0.5)
        L = cov_pre['L'] @ Q
    else:
        raise ValueError(f'未知 LCR 臂：{arm}')
    out = {**cov_pre, 'L': L}
    if directions is not None:
        with torch.no_grad():
            A = (directions * coefficients.to(directions)[None, None, :, None, None]).sum(dim=2)
            out['lcr_A_fro'] = A.square().sum((-2, -1)).sqrt()  # [B,H]
            eye = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
            Q = torch.linalg.solve(eye - A * 0.5, eye + A * 0.5)
            out['lcr_Q'] = Q  # [B,H,r,r]
    return out


def _pcc_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    denom = (a.square().sum(-1, keepdim=True) * b.square().sum(-1, keepdim=True)).sqrt().clamp_min(1e-12)
    return (a * b).sum(-1) / denom.squeeze(-1)


def sample_psd_fc_metrics(samples: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                          *, windows=(('h17_32', slice(16, 32)), ('h1_32', slice(0, 32)))) -> dict:
    """采样轨迹 FC32 PCC 与 PSD 形状 PCC（每个 anchor 返回标量）。"""
    b, s_num, f, h = samples.shape
    samp = samples.float()
    tgt = target.float()
    complete = (mask > 0).all(dim=-1)
    iu = _get_triu_indices(f, samp.device)
    fc_s = correlation_matrix(samp.reshape(b * s_num, f, h))[:, iu[0], iu[1]].reshape(b, s_num, -1)
    fc_t = correlation_matrix(tgt)[:, iu[0], iu[1]]
    fc32 = _pcc_rows(fc_s, fc_t.unsqueeze(1).expand_as(fc_s)).mean(dim=1)
    fc32 = fc32.masked_fill(~complete, float('nan'))
    out = {'sample_fc32_pcc': fc32}
    # 全窗 PSD 形状 PCC 与 H17-32 PSD 形状 PCC
    for name, sl in windows:
        sub_s = samp[..., sl]
        sub_t = tgt[..., sl]
        varying = sub_t.std(dim=-1, correction=0) > 1e-8
        sc = sub_s - sub_s.mean(dim=-1, keepdim=True)
        tc = sub_t - sub_t.mean(dim=-1, keepdim=True)
        pp = torch.fft.rfft(sc, dim=-1, norm='ortho').abs().square()[..., 1:]
        tp = torch.fft.rfft(tc, dim=-1, norm='ortho').abs().square()[..., 1:]
        pcc = _pcc_rows(pp, tp.unsqueeze(1).expand_as(pp))
        pcc = pcc.masked_fill(~varying.unsqueeze(1), float('nan')).nanmean(dim=-1).mean(dim=1)
        pcc = pcc.masked_fill(~complete, float('nan'))
        out[f'sample_psd_shape_pcc_{name}'] = pcc
    return out


def residual_acf1_error(mu: torch.Tensor, target: torch.Tensor, samples: torch.Tensor) -> dict:
    """与训练/评估一致的残差 ACF1 误差（每个 anchor）。"""
    true = target - mu
    drawn = samples - mu.unsqueeze(1)
    true = true - true.mean(-1, keepdim=True)
    drawn = drawn - drawn.mean(-1, keepdim=True)
    t = ((true[..., 1:] * true[..., :-1]).sum(-1)
         / true.square().sum(-1).clamp_min(1e-8)).mean(1)
    s = ((drawn[..., 1:] * drawn[..., :-1]).sum(-1)
         / drawn.square().sum(-1).clamp_min(1e-8)).mean((1, 2))
    return {'residual_acf1_true': t, 'residual_acf1_sample': s, 'residual_acf1_error': (s - t).abs()}


def temporal_vs_metric(samples: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pair_err, pair_valid = temporal_variogram_pairs(samples, target, mask)
    w = pair_valid.to(pair_err.dtype)
    valid = pair_valid.any(dim=1)
    out = (pair_err * w).sum(-1) / w.sum(-1).clamp_min(1.0)
    return out.masked_fill(~valid, float('nan'))


def placeholder():
    return None


def _valid_lag_marginal(nll_h: torch.Tensor, mask: torch.Tensor, lag: int) -> torch.Tensor:
    """按配对有效掩码计算 (nll_h+nll_{h+d})/2 的对均均值 [B]。"""
    valid = mask > 0
    pair_valid = valid[:, :-lag] & valid[:, lag:]
    w = pair_valid.to(nll_h.dtype)
    num = ((nll_h[:, :-lag] + nll_h[:, lag:]) * 0.5 * w).sum(1)
    den = w.sum(1).clamp_min(1.0)
    return torch.where(w.sum(1) > 0, num / den, torch.full_like(num, float('nan')))


def delta_pls_from_scores(mu: torch.Tensor, target: torch.Tensor, cov: dict,
                          mask: torch.Tensor, lags=ALL_LAGS, chunk_size: int = 128):
    """返回 joint/independent PLS 逐 lag 得分与相对单帧边缘的纯依赖增益 ΔPLS_d [B,D]。"""
    with torch.no_grad():
        nll_h, _ = low_rank_gaussian_nll_per_horizon(
            mu, target, cov['L'], cov['sigma'], per_dim=True
        )
        lags = tuple(lags)
        sums, counts = paired_horizon_log_scores(mu, target, cov, mask, lags=lags,
                                                 chunk_size=chunk_size)
        score = (sums / counts.clamp_min(1)).masked_fill(counts == 0, float('nan'))
        delta = {}
        for j, lag in enumerate(lags):
            marg = _valid_lag_marginal(nll_h, mask, lag)
            delta[lag] = score[:, j] - marg
        return nll_h, score, delta


def acf_markers_numpy(series: np.ndarray) -> dict:
    """向量化有偏 ACF 标记（与 pathology_dynamics.autocorrelation_markers 一致）。"""
    x = np.asarray(series, dtype=np.float64)
    x = x - x.mean(-1, keepdims=True)
    length = x.shape[-1]
    power = np.abs(np.fft.rfft(x, n=2 * length, axis=-1)) ** 2
    acf = np.fft.irfft(power, n=2 * length, axis=-1)[..., :length // 2 + 1]
    valid = acf[..., 0] > 1e-12
    acf = np.divide(acf, acf[..., :1], out=np.full_like(acf, np.nan),
                    where=valid[..., None])
    out = {'lag1': acf[..., 1]}
    for label, threshold in [('ACW0', 0.0), ('ACW50', 0.5)]:
        crossed = acf[..., 1:] <= threshold
        found = crossed.any(-1) & valid
        index = crossed.argmax(-1) + 1
        before = np.take_along_axis(acf, (index - 1)[..., None], -1)[..., 0]
        after = np.take_along_axis(acf, index[..., None], -1)[..., 0]
        fraction = np.divide(before - threshold, before - after,
                             out=np.zeros_like(before), where=np.abs(before - after) > 1e-12)
        out[label] = np.where(found, index - 1 + fraction, np.nan)
        out[label + '_censored'] = valid & ~found
    return out


def continuation_acw_features(history: torch.Tensor, target: torch.Tensor, mu: torch.Tensor,
                              samples: torch.Tensor) -> dict:
    """真实 96TR、均值延拓与 S=24 系综延拓的 ACW-0/ACW-50/lag-1 逐 ROI 标记 [B,F]。"""
    hist = history.detach().float().cpu().numpy()  # [B,F,K]
    tgt = target.detach().float().cpu().numpy()    # [B,F,H]
    mu_np = mu.detach().float().cpu().numpy()
    ens_np = samples.detach().float().cpu().numpy()  # [B,S,F,H]
    out = {}
    true_series = np.concatenate([hist, tgt], axis=-1)
    mean_series = np.concatenate([hist, mu_np], axis=-1)
    for label, series in (('true', true_series), ('mean', mean_series)):
        markers = acf_markers_numpy(series)
        for key in ('lag1', 'ACW0', 'ACW50'):
            out[f'acw_{label}_{key}'] = markers[key].astype(np.float32)
        for key in ('ACW0_censored', 'ACW50_censored'):
            out[f'acw_{label}_{key}'] = markers[key].astype(np.float32)
    # 系综延拓：每条采样轨迹独立计算后对 S 求均值
    ens_list = []
    for s in range(ens_np.shape[1]):
        series = np.concatenate([hist, ens_np[:, s]], axis=-1)
        markers = acf_markers_numpy(series)
        ens_list.append(np.stack([markers['lag1'], markers['ACW0'], markers['ACW50']], axis=0))
    ens = np.nanmean(np.stack(ens_list, axis=1), axis=1).astype(np.float32)  # [3,B,F]
    out['acw_ens_lag1'] = ens[0]
    out['acw_ens_ACW0'] = ens[1]
    out['acw_ens_ACW50'] = ens[2]
    return out


def load_metadata(data_root: str | Path) -> pd.DataFrame:
    """读取元信息总表并派生 TR / 低头动敏感性列。"""
    root = Path(data_root)
    path = root / '元数据与预处理整理' / '汇总表' / '被试级全量元信息与预处理总表.csv'
    if not path.is_file():
        raise FileNotFoundError(f'缺少元信息总表：{path}')
    df = pd.read_csv(path, low_memory=False)
    df['Subject_ID'] = df['Subject_ID'].astype(str).str.strip()
    for col in ('Age', 'Sex', 'Mean_FD_Jenkinson', 'Local_TR_sec', 'Paper_TR_ms',
                'Max_Trans_mm', 'Max_Rot_deg', 'Mean_FD_Power'):
        if col in df.columns:
            arr = pd.to_numeric(df[col], errors='coerce').astype(float)
            df[col] = arr.mask(arr < 0)
    if 'Site_ID' in df.columns:
        df['site'] = df['Site_ID'].fillna('').astype(str).str.strip()
    else:
        df['site'] = [parse_site(s) for s in df['Subject_ID']]
    local_tr = df['Local_TR_sec'] if 'Local_TR_sec' in df.columns else pd.Series(np.nan, index=df.index)
    paper_tr = df['Paper_TR_ms'] if 'Paper_TR_ms' in df.columns else pd.Series(np.nan, index=df.index)
    df['Effective_TR_sec'] = local_tr.fillna(paper_tr / 1000.0)
    df['Is_TR_2s'] = (df['Effective_TR_sec'].notna()
                      & np.isclose(df['Effective_TR_sec'], 2.0, atol=0.05))
    max_trans = df['Max_Trans_mm'] if 'Max_Trans_mm' in df.columns else pd.Series(np.nan, index=df.index)
    max_rot = df['Max_Rot_deg'] if 'Max_Rot_deg' in df.columns else pd.Series(np.nan, index=df.index)
    fd = df['Mean_FD_Jenkinson'] if 'Mean_FD_Jenkinson' in df.columns else pd.Series(np.nan, index=df.index)
    fd_pow = df['Mean_FD_Power'] if 'Mean_FD_Power' in df.columns else pd.Series(np.nan, index=df.index)
    hm_valid = np.isfinite(max_trans) & np.isfinite(max_rot) & np.isfinite(fd) & np.isfinite(fd_pow)
    df['Uniform_LowMotion_Pass'] = (hm_valid & ~((max_trans > 3.0) | (max_rot > 3.0))
                                    & ~(fd > 0.2))
    return df


def align_metadata(subjects, meta: pd.DataFrame) -> dict:
    """按 Subject_ID 对齐元信息，返回年龄/性别/FD/站点/敏感性掩码。"""
    df = meta.set_index('Subject_ID', drop=False)
    subj = [str(s) for s in subjects]
    missing = [s for s in subj if s not in df.index]
    if missing:
        raise ValueError(f'元信息缺少被试：{missing[:5]}')
    rows = df.loc[subj]
    age = rows['Age'].to_numpy(np.float64)
    sex = rows['Sex'].to_numpy(np.float64)
    fd = rows['Mean_FD_Jenkinson'].to_numpy(np.float64)
    sites = rows['site'].astype(str).to_numpy()
    valid = np.isfinite(age) & np.isfinite(sex) & np.isfinite(fd)
    is_tr2 = rows['Is_TR_2s'].to_numpy(bool)
    low_motion = rows['Uniform_LowMotion_Pass'].to_numpy(bool)
    return {
        'age': age, 'sex': sex, 'fd': fd, 'sites': sites, 'valid': valid,
        'is_tr2': is_tr2, 'low_motion': low_motion,
    }
