# coding=utf-8
"""M1 系综动力学保真：S=24 轨迹指纹 I_diff、INT/ACW 延拓层级与 Slow-5/4 复小波 Kuramoto 亚稳态。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import stats
import torch

from analysis.aal_atlas import load_analysis_atlas
from analysis.interpretability import check_metadata, dump, load_npz, save_npz
from analysis.interpretability_report import inference_rows, write_csv
from analysis.mechanistic_features import mapped_condition, raw_phase_hook
from analysis.normative_markers import native_covariates
from analysis.official_inference import (COHORTS, OFFICIAL_NAME, load_registered,
                                         registered_target_loader)
from analysis.pathology_dynamics import (anchor_cube, autocorrelation_markers,
                                         fc_edges, fingerprint, icc_absolute)
from main import forecast_batch
from model import ROOT, default_data_root
from models.probabilistic import DEFAULT_SAMPLE_SEED
from utils.common import set_seed
from utils.condition_schema import ConditionStats, file_sha256, schema_for

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'
VIEW = '仅共享人口学'
NETWORK_ORDER = ('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN')
PROTOCOL = {
    '版本': 1, '方案': OFFICIAL_NAME, 'seed': 2024,
    'sample_seed': DEFAULT_SAMPLE_SEED, 'num_samples': 24,
    '数据': '独立 test；每被试 8 固定完整 K64/H32 锚点；条件口径仅共享人口学',
    '内容': '真实 vs 均值 vs S=24 系综指纹 I_diff；INT/ACW 延拓层级；Slow-5/4 复小波 Kuramoto 同步性与亚稳态',
}


def compute_kuramoto_markers(phase_raw: torch.Tensor, freqs_hz: np.ndarray,
                             networks: np.ndarray) -> dict[str, np.ndarray]:
    """由特征投影前小波实/虚部计算 Slow-5 与 Slow-4 频带 Kuramoto 同步性与亚稳态。

    Args:
        phase_raw: [B, F, H, M, 4] (modes_r, modes_i, modes_abs, rel)
    """
    modes_r = phase_raw[..., 0].float().cpu().numpy()
    modes_i = phase_raw[..., 1].float().cpu().numpy()
    amp = np.hypot(modes_r, modes_i)
    unit = (modes_r + 1j * modes_i) / np.maximum(amp, 1e-12)  # [B, F, H, M]
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    bands = {
        'Slow5': (freqs >= 0.010) & (freqs < 0.027),
        'Slow4': (freqs >= 0.027) & (freqs <= 0.073),
    }
    regions = [('全脑', np.ones(len(networks), dtype=bool)),
               *[(net, networks == net) for net in NETWORK_ORDER]]
    out = {}
    for band_name, mask in bands.items():
        if not mask.any():
            continue
        band_unit = unit[..., mask]  # [B, F, H, M_b]
        for reg_name, sel in regions:
            # 跨选中 ROI 与频带内模态计算瞬时 Kuramoto 序参量 |mean(exp(i theta))|
            r_t = np.abs(band_unit[:, sel].mean(axis=(1, 3)))  # [B, H]
            out[f'{band_name}_同步性_{reg_name}'] = r_t.mean(axis=-1).astype(np.float32)
            out[f'{band_name}_亚稳态_{reg_name}'] = r_t.std(axis=-1, ddof=0).astype(np.float32)
    return out


def compute_batch_ensemble(model, x: torch.Tensor, target: torch.Tensor,
                           condition: dict, freqs_hz: np.ndarray,
                           networks: np.ndarray) -> dict[str, np.ndarray]:
    """单次前向启用 S=24 重参数采样与原始相位 hook，计算指纹、INT 与 Kuramoto。"""
    with torch.no_grad(), raw_phase_hook(model) as captured:
        mu, aux = model(
            x, condition=condition,
            num_samples=24, sample_seed=DEFAULT_SAMPLE_SEED,
            return_tokens=False,
        )
    if len(captured) != 1:
        raise ValueError('每次前向应恰好捕获一个原始小波特征张量')

    hist_np = x[:, :, 0].float().cpu().numpy()       # [B, F, 64]
    tgt_np = target.float().cpu().numpy()             # [B, F, 32]
    mu_np = mu.float().cpu().numpy()                  # [B, F, 32]
    samp_np = aux['samples'].float().cpu().numpy()    # [B, S, F, 32]
    L_f = aux['L'].float()
    sig_f = aux['sigma'].float()
    cov_mean = (torch.matmul(L_f, L_f.transpose(-1, -2)) + torch.diag_embed(sig_f.square())).mean(dim=1)
    iu_r, iu_c = np.triu_indices(cov_mean.shape[-1], 1)
    cov_edges = cov_mean.cpu().numpy()[:, iu_r, iu_c]

    b, s_num, f, _ = samp_np.shape
    samp_fc = fc_edges(samp_np.reshape(b * s_num, f, -1)).reshape(b, s_num, -1).mean(axis=1)

    result = {
        '指纹_真实历史FC': fc_edges(hist_np).astype(np.float32),
        '指纹_均值预测FC': fc_edges(mu_np).astype(np.float32),
        '指纹_系综平均FC': samp_fc.astype(np.float32),
        '指纹_预测协方差': cov_edges.astype(np.float32),
    }

    # INT / ACW：真实 96TR、均值延拓 96TR、S=24 系综延拓均值
    real_ext = np.concatenate([hist_np, tgt_np], axis=-1)
    mean_ext = np.concatenate([hist_np, mu_np], axis=-1)
    for src_name, series in (('真实延拓', real_ext), ('均值延拓', mean_ext)):
        ac = autocorrelation_markers(series)
        for k in ('lag1', 'ACW0', 'ACW50'):
            result[f'{src_name}_{k}'] = ac[k].astype(np.float32)
            if k != 'lag1':
                result[f'{src_name}_{k}_censored'] = ac[f'{k}_censored']

    samp_ext = np.concatenate([np.repeat(hist_np[:, None], s_num, axis=1), samp_np], axis=-1)
    ac_s = autocorrelation_markers(samp_ext.reshape(b * s_num, f, -1))
    for k in ('lag1', 'ACW0', 'ACW50'):
        arr = ac_s[k].reshape(b, s_num, f)
        valid_cnt = np.isfinite(arr).sum(axis=1)
        mean_arr = np.where(valid_cnt > 0, np.nansum(arr, axis=1) / np.maximum(valid_cnt, 1), np.nan)
        result[f'系综延拓_{k}'] = mean_arr.astype(np.float32)
        if k != 'lag1':
            result[f'系综延拓_{k}_censored'] = ac_s[f'{k}_censored'].reshape(b, s_num, f).mean(axis=1)

    result.update(compute_kuramoto_markers(captured[0], freqs_hz, networks))
    return result


def collect_unit(name: str, source: str, target: str, ns) -> Path:
    model, source_args, source_bundle, source_id = load_registered(
        name, source, ns.device, ns.batch_size, data_root=ns.data_root)
    loader, _, owner, target_args, target_bundle = registered_target_loader(
        name, target, 'test', ns.batch_size, data_root=ns.data_root)
    atlas_path = Path(target_args.data_root) / 'AAL116.xlsx'
    atlas = load_analysis_atlas(atlas_path)
    networks = atlas['对应网络'].astype(str).to_numpy()
    freqs_hz = model.phase_forecast.physical_frequencies_hz().detach().cpu().numpy()

    folder = ns.out_dir / '中间产物/系综动力学' / f'{name}_{source}权重_{target}'
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {
        **PROTOCOL, '来源权重': source_id, '目标队列': target,
        '目标划分哈希': target_bundle['split_hash'],
        '目标条件表SHA256': owner.base_dataset.condition_table.merged_sha256,
        '图谱SHA256': file_sha256(atlas_path),
        '代码SHA256': file_sha256(Path(__file__)),
        'batch_size': ns.batch_size,
    }
    check_metadata(folder / '身份.json', protocol)
    if (folder / '完成.json').exists():
        del model, loader, owner
        return folder

    stats_obj = ConditionStats.from_dict(schema_for(source_args.condition_group), source_bundle['stats'])
    started = time.monotonic()
    for number, batch in enumerate(loader):
        path = folder / f'批次_{number:04d}.npz'
        anchor_subjects = np.asarray(batch['subj_id'], str)
        cutoff = batch['cutoff'].numpy()
        if path.exists():
            saved = load_npz(path)
            if (not np.array_equal(saved['subjects'], anchor_subjects)
                    or not np.array_equal(saved['cutoff'], cutoff)):
                raise ValueError('系综动力学断点与固定锚点不一致')
        else:
            x, target_fut, mask, _, _ = forecast_batch(batch, torch.device(ns.device))
            if not torch.all(mask > 0):
                raise ValueError('系综动力学需要完整 K64/H32 窗口')
            cond = mapped_condition(batch['subj_id'], owner.base_dataset.condition_table,
                                    stats_obj, VIEW, ns.device)
            arrays = compute_batch_ensemble(model, x, target_fut, cond, freqs_hz, networks)
            arrays['subjects'] = anchor_subjects
            arrays['cutoff'] = cutoff
            save_npz(path, **arrays)
        if number % 8 == 0 or number == len(loader) - 1:
            print(f'[系综动力学 {source}→{target}] {number+1}/{len(loader)} ({time.monotonic()-started:.1f}s)',
                  flush=True)
        if ns.limit_batches and number + 1 >= ns.limit_batches:
            break

    if not ns.limit_batches:
        table = owner.base_dataset.condition_table
        unique = np.unique(np.concatenate([load_npz(p)['subjects'] for p in sorted(folder.glob('批次_*.npz'))]))
        values, valid = table.align(unique)
        save_npz(folder / '临床协变量.npz', subjects=unique, values=values, valid=valid,
                 fields=np.asarray([s.name for s in table.specs], str))
        dump(folder / '完成.json', {'被试数': len(unique), '锚点数': len(loader.dataset)})

    del model, loader, owner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return folder


def summarize_all(ns) -> None:
    atlas = load_analysis_atlas(Path(ns.data_root) / 'AAL116.xlsx')
    networks = atlas['对应网络'].astype(str).to_numpy()
    rois = atlas['micro命名'].astype(str).to_numpy()
    root = ns.out_dir / '中间产物/系综动力学'

    finger_rows = []
    int_rows = []
    kura_rows = []
    unit_cache = {}

    for source in ('HC', 'MDD'):
        for target in ('HC', 'MDD'):
            folder = root / f'{OFFICIAL_NAME}_{source}权重_{target}'
            if not (folder / '完成.json').exists():
                raise ValueError(f'系综动力学单元未全量完成：{folder.name}')
            chunks = defaultdict(list)
            for p in sorted(folder.glob('批次_*.npz')):
                d = load_npz(p)
                for k, v in d.items():
                    chunks[k].append(v)
            merged = {k: np.concatenate(v) for k, v in chunks.items()}
            clinical = load_npz(folder / '临床协变量.npz')
            anchor_subjs = merged['subjects']

            for key in [k for k in merged if k.startswith('指纹_')]:
                subjs, fc_cube = anchor_cube(anchor_subjs, merged[key])
                finger_rows.append({
                    '模型': OFFICIAL_NAME, '来源权重队列': source, '目标队列': target,
                    '表征': key.removeprefix('指纹_'), '检索口径': '前四对后四锚点均值',
                    **fingerprint(fc_cube),
                })
                pairs = []
                for q in range(1, 8):
                    pair = np.stack([fc_cube[:, 0]] * 4 + [fc_cube[:, q]] * 4, axis=1)
                    pairs.append(fingerprint(pair))
                finger_rows.append({
                    '模型': OFFICIAL_NAME, '来源权重队列': source, '目标队列': target,
                    '表征': key.removeprefix('指纹_'), '检索口径': '首锚点对其余七锚点_双向均值',
                    **{k: float(np.mean([p[k] for p in pairs])) for k in pairs[0]},
                })

            # INT/ACW 真实 vs 均值 vs 系综保真（按全脑与 7 网络提取）
            int_mat, int_labels, kura_mat, kura_labels = [], [], [], []
            for src_name in ('真实延拓', '均值延拓', '系综延拓'):
                for metric_k in ('lag1', 'ACW0', 'ACW50'):
                    arr = merged[f'{src_name}_{metric_k}']  # [N_anchor, 116]
                    for reg_name, sel in [('全脑', np.ones(116, dtype=bool)),
                                          *[(n, networks == n) for n in NETWORK_ORDER]]:
                        int_mat.append(arr[:, sel].mean(axis=1, keepdims=True))
                        int_labels.append((f'{src_name}_{metric_k}', reg_name))
            int_mat = np.concatenate(int_mat, axis=1)
            subjs_i, int_cube = anchor_cube(anchor_subjs, int_mat)
            int_icc = icc_absolute(int_cube)
            int_mean = int_cube.mean(axis=1)

            # 记录真实与预测延拓在 7 网络水平的相关性与删失率
            for pred_src in ('均值延拓', '系综延拓'):
                for metric_k in ('lag1', 'ACW0', 'ACW50'):
                    for reg_name in ('全脑', *NETWORK_ORDER):
                        idx_r = int_labels.index((f'真实延拓_{metric_k}', reg_name))
                        idx_p = int_labels.index((f'{pred_src}_{metric_k}', reg_name))
                        vr, vp = int_mean[:, idx_r], int_mean[:, idx_p]
                        ok = np.isfinite(vr) & np.isfinite(vp)
                        r_val = float(stats.pearsonr(vr[ok], vp[ok]).statistic) if ok.sum() > 3 and vr[ok].std() > 1e-12 and vp[ok].std() > 1e-12 else np.nan
                        censor_key = f'{pred_src}_{metric_k}_censored'
                        censor_rate = float(np.mean(merged[censor_key])) if censor_key in merged else 0.0
                        int_rows.append({
                            '模型': OFFICIAL_NAME, '来源权重队列': source, '目标队列': target,
                            '延拓口径': pred_src, '指标': metric_k, '脑区或网络': reg_name,
                            'n': int(ok.sum()), '真实均值': float(np.nanmean(vr)), '预测均值': float(np.nanmean(vp)),
                            '真实预测相关r': r_val, '预测ICC': float(int_icc[idx_p]),
                            '真实ICC': float(int_icc[idx_r]), '预测删失比例': censor_rate,
                        })

            k_keys = sorted(k for k in merged if k.startswith(('Slow5_', 'Slow4_')))
            k_mat = np.stack([merged[k] for k in k_keys], axis=1)
            subjs_k, k_cube = anchor_cube(anchor_subjs, k_mat)
            k_icc = icc_absolute(k_cube)
            k_labels = [(k.rsplit('_', 1)[0], k.rsplit('_', 1)[1]) for k in k_keys]

            if not np.array_equal(subjs_i, clinical['subjects']):
                order = [clinical['subjects'].tolist().index(s) for s in subjs_i]
                clinical = {k: v[order] if k in ('subjects', 'values', 'valid') else v for k, v in clinical.items()}
            demo, valid, sites = native_covariates(clinical)
            unit_cache[(source, target)] = {
                'subjects': subjs_i, 'demo': demo, 'valid': valid, 'sites': sites,
                'int_mean': int_mean, 'int_icc': int_icc, 'int_labels': int_labels,
                'k_mean': k_cube.mean(axis=1), 'k_icc': k_icc, 'k_labels': k_labels,
            }

    # 跨权重 HC vs MDD 组间置换检验（INT 与 Kuramoto）
    int_group_rows = []
    for source in ('HC', 'MDD'):
        hc = unit_cache[(source, 'HC')]
        mdd = unit_cache[(source, 'MDD')]
        x = np.r_[np.zeros(len(hc['subjects'])), np.ones(len(mdd['subjects']))]
        valid = np.r_[hc['valid'], mdd['valid']]
        sites = np.r_[hc['sites'], mdd['sites']]
        demo = np.r_[hc['demo'], mdd['demo']]

        gate_int = (hc['int_icc'] >= 0.5) & (mdd['int_icc'] >= 0.5)
        rows = inference_rows(
            x, np.r_[hc['int_mean'], mdd['int_mean']], valid, sites, demo,
            hc['int_labels'], gate_int, f'M1_时间尺度_{source}权重_组差',
        )
        for r in rows:
            r['来源权重队列'] = source
        int_group_rows.extend(rows)

        gate_k = (hc['k_icc'] >= 0.5) & (mdd['k_icc'] >= 0.5)
        rows_k = inference_rows(
            x, np.r_[hc['k_mean'], mdd['k_mean']], valid, sites, demo,
            hc['k_labels'], gate_k, f'M1_Kuramoto_{source}权重_组差',
        )
        for j, r in enumerate(rows_k):
            r.update({
                '来源权重队列': source,
                'HC_ICC': float(hc['k_icc'][j]), 'MDD_ICC': float(mdd['k_icc'][j]),
                'HC均值': float(np.nanmean(hc['k_mean'][:, j])),
                'MDD均值': float(np.nanmean(mdd['k_mean'][:, j])),
            })
        kura_rows.extend(rows_k)

    write_csv(ns.out_dir / '表格/M1_系综个体指纹识别.csv', finger_rows)
    write_csv(ns.out_dir / '表格/M1_时间尺度系综保真.csv', int_rows)
    write_csv(ns.out_dir / '表格/M1_时间尺度组间检验.csv', int_group_rows)
    write_csv(ns.out_dir / '表格/M1_复小波Kuramoto同步与亚稳态.csv', kura_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--source_cohorts', nargs='+', choices=list(COHORTS), default=list(COHORTS))
    parser.add_argument('--target_cohorts', nargs='+', choices=list(COHORTS), default=list(COHORTS))
    parser.add_argument('--data_root', type=Path, default=default_data_root())
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--stage', choices=['compute', 'summarize', 'all'], default='all')
    parser.add_argument('--limit_batches', type=int, default=None)
    ns = parser.parse_args()
    if ns.batch_size < 8 or ns.batch_size % 8:
        raise ValueError('batch_size 必须是 8 的正整数倍')
    ns.out_dir = ns.out_dir.resolve()
    for d in ('表格', '说明', '中间产物'):
        (ns.out_dir / d).mkdir(parents=True, exist_ok=True)
    if ns.stage in ('compute', 'all'):
        set_seed(2024)
        for source in ns.source_cohorts:
            for target in ns.target_cohorts:
                collect_unit(OFFICIAL_NAME, source, target, ns)
    if ns.stage in ('summarize', 'all') and not ns.limit_batches:
        summarize_all(ns)


if __name__ == '__main__':
    main()
