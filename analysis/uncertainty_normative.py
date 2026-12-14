# coding=utf-8
"""M2 空间协方差分解与混淆分离 + M3 原生生成式常模、LLR 与回路收敛性检验（纯 CPU）。"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import torch

from analysis.aal_atlas import load_analysis_atlas, roi_display_names
from analysis.interpretability import dump, load_npz
from analysis.interpretability_report import inference_rows, write_csv
from analysis.next_point_eval import bh_fdr
from analysis.normative_markers import native_covariates
from analysis.official_inference import CONFIGS, OFFICIAL_NAME
from analysis.pathology_dynamics import anchor_cube, icc_absolute, residualize
from model import ROOT, default_data_root, load_model_config, verify_checkpoint_hash
from utils.site_subset import parse_site

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'
NETWORK_ORDER = ('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN')


def load_rho_parameters(atlas: pd.DataFrame) -> list[dict]:
    cfg = load_model_config(CONFIGS[OFFICIAL_NAME])
    rows = []
    rois = atlas['micro命名'].to_numpy(str)
    nets = atlas['对应网络'].to_numpy(str)
    max_rho = float(cfg['probabilistic']['max_rho'])
    freq_max_hz = float(cfg['probabilistic'].get('temporal_freq_max_hz', 0.15))
    for cohort, mode in (('HC', 'pretrain'), ('MDD', 'finetune')):
        w = cfg['weights'][mode]
        ckpt_path = ROOT / w['path']
        verify_checkpoint_hash(ckpt_path, w['sha256'])
        payload = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        sd = payload['state_dict']
        rho_z = max_rho * torch.sigmoid(sd['cov_head.rho_z_logits'].float()).numpy()
        rho_u = max_rho * torch.sigmoid(sd['cov_head.rho_u_logits'].float()).numpy()
        for k, val in enumerate(rho_z):
            rows.append({'权重队列': cohort, '参数类型': 'rho_z_模态', '编号': k + 1,
                         '名称': f'Mode_{k+1}', '网络': '全脑共享', '数值': float(val)})
        for i, val in enumerate(rho_u):
            rows.append({'权重队列': cohort, '参数类型': 'rho_u_ROI', '编号': i + 1,
                         '名称': rois[i], '网络': nets[i], '数值': float(val)})
        if 'cov_head.freq_z_logits' in sd:
            freq_z = freq_max_hz * torch.sigmoid(sd['cov_head.freq_z_logits'].float()).numpy()
            for k, val in enumerate(freq_z):
                rows.append({'权重队列': cohort, '参数类型': 'freq_z_Hz_模态', '编号': k + 1,
                             '名称': f'Mode_{k+1}', '网络': '全脑共享', '数值': float(val)})
    return rows


def parse_graph_mechanism_state_dict(sd: dict, cohort: str) -> list[dict]:
    """解析单个权重字典中的有符号图偏置与 Loop Core 时距图门控参数。"""
    rows: list[dict] = []
    layer_idx = 0
    while f'blocks.{layer_idx}.attn_roi.beta' in sd:
        beta = sd[f'blocks.{layer_idx}.attn_roi.beta'].float().numpy()
        for h, val in enumerate(beta):
            rows.append({
                '权重队列': cohort, '模块': f'EncoderBlock_{layer_idx + 1}',
                '参数类型': 'beta_结构先验', '轮次或层': layer_idx + 1,
                '编号': h + 1, '名称': f'Head_{h + 1}', '数值': float(val),
            })
        sign_key = f'blocks.{layer_idx}.attn_roi.beta_sign'
        if sign_key in sd:
            beta_sign = sd[sign_key].float().numpy()
            for h, val in enumerate(beta_sign):
                rows.append({
                    '权重队列': cohort, '模块': f'EncoderBlock_{layer_idx + 1}',
                    '参数类型': 'beta_sign_有符号图', '轮次或层': layer_idx + 1,
                    '编号': h + 1, '名称': f'Head_{h + 1}', '数值': float(val),
                })
        layer_idx += 1

    if 'cpm_head.loop_core.beta_steps' in sd:
        beta_steps = sd['cpm_head.loop_core.beta_steps'].float().numpy()
        for step in range(beta_steps.shape[0]):
            for h, val in enumerate(beta_steps[step]):
                rows.append({
                    '权重队列': cohort, '模块': 'LoopCore',
                    '参数类型': 'beta_steps_结构先验', '轮次或层': step + 1,
                    '编号': h + 1, '名称': f'Head_{h + 1}', '数值': float(val),
                })

    if 'cpm_head.loop_core.beta_sign_steps' in sd:
        sign_steps = sd['cpm_head.loop_core.beta_sign_steps'].float().numpy()
        for step in range(sign_steps.shape[0]):
            for h, val in enumerate(sign_steps[step]):
                rows.append({
                    '权重队列': cohort, '模块': 'LoopCore',
                    '参数类型': 'beta_sign_steps_有符号图', '轮次或层': step + 1,
                    '编号': h + 1, '名称': f'Head_{h + 1}', '数值': float(val),
                })

    if 'cpm_head.loop_core.graph_horizon_logits' in sd:
        gamma_h = (2.0 * torch.sigmoid(sd['cpm_head.loop_core.graph_horizon_logits'].float())).numpy()
        for step in range(gamma_h.shape[0]):
            for h, val in enumerate(gamma_h[step]):
                rows.append({
                    '权重队列': cohort, '模块': 'LoopCore',
                    '参数类型': 'graph_horizon_gate', '轮次或层': step + 1,
                    '编号': h + 1, '名称': f'H{h + 1}', '数值': float(val),
                })
    return rows


def load_graph_mechanism_parameters() -> list[dict]:
    cfg = load_model_config(CONFIGS[OFFICIAL_NAME])
    rows: list[dict] = []
    for cohort, mode in (('HC', 'pretrain'), ('MDD', 'finetune')):
        w = cfg['weights'][mode]
        ckpt_path = ROOT / w['path']
        verify_checkpoint_hash(ckpt_path, w['sha256'])
        payload = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        rows.extend(parse_graph_mechanism_state_dict(payload['state_dict'], cohort))
    return rows


def _load_test_cell(out_dir: Path, source: str, cohort: str):
    folder = out_dir / '中间产物/特征' / f'{OFFICIAL_NAME}_{source}权重_{cohort}_仅共享人口学_test'
    if not (folder / '完成.json').exists():
        raise ValueError(f'特征单元未全量完成：{folder.name}')
    chunks = {}
    for p in sorted(folder.glob('批次_*.npz')):
        d = load_npz(p)
        for k, v in d.items():
            if k == 'anchor_subjects' or k.startswith('锚点_标记_'):
                chunks.setdefault(k, []).append(v)
    merged = {k: np.concatenate(v) for k, v in chunks.items()}
    subj_feat = load_npz(folder / '被试特征.npz')
    clinical = load_npz(folder / '临床协变量.npz')
    if not np.array_equal(subj_feat['subjects'], clinical['subjects']):
        order = [clinical['subjects'].tolist().index(s) for s in subj_feat['subjects']]
        clinical = {k: v[order] if k in ('subjects', 'values', 'valid') else v for k, v in clinical.items()}
    demo, valid, sites = native_covariates(clinical)
    return {'anchor': merged, 'subject': subj_feat, 'clinical': clinical,
            'demo': demo, 'valid': valid, 'sites': sites}


def _site_eta2(values: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """计算 116 个 ROI 对站点分组的单因素方差解释度 eta^2。"""
    uniq, inv = np.unique(sites, return_inverse=True)
    grand = np.nanmean(values, axis=0)
    ss_tot = np.nansum((values - grand) ** 2, axis=0)
    ss_bet = np.zeros(values.shape[1], dtype=np.float64)
    for k in range(len(uniq)):
        sel = inv == k
        if sel.sum() > 0:
            ss_bet += sel.sum() * (np.nanmean(values[sel], axis=0) - grand) ** 2
    return np.divide(ss_bet, ss_tot, out=np.full(values.shape[1], np.nan), where=ss_tot > 1e-12)


def run_m2_analysis(out_dir: Path, atlas: pd.DataFrame) -> None:
    rho_rows = load_rho_parameters(atlas)
    write_csv(out_dir / '表格/M2_AR1持续性参数对比.csv', rho_rows)
    write_csv(out_dir / '表格/M2_有符号图偏置与时距门控参数.csv', load_graph_mechanism_parameters())

    rois = atlas['micro命名'].to_numpy(str)
    nets = atlas['对应网络'].to_numpy(str)
    names_cn = roi_display_names(atlas)

    cells = {(src, tgt): _load_test_cell(out_dir, src, tgt)
             for src in ('HC', 'MDD') for tgt in ('HC', 'MDD')}

    cov_rows = []
    sep_rows = []
    osc_rows = []

    for source in ('HC', 'MDD'):
        hc, mdd = cells[(source, 'HC')], cells[(source, 'MDD')]
        # 提取 SVR, 结构化方差, 局灶方差, 协方差有效秩, 谱熵（及可选个体振子阻尼/主频）
        markers = [
            ('SVR', rois), ('结构化方差', rois), ('局灶方差', rois),
            ('协方差有效秩', ['全脑']), ('协方差谱熵', ['全脑']),
        ]
        if ('锚点_标记_振子阻尼均值' in hc['anchor']
                and '锚点_标记_振子主频Hz均值' in hc['anchor']):
            markers.extend([('振子阻尼均值', ['全脑']), ('振子主频Hz均值', ['全脑'])])
        mat_hc, mat_mdd, labels, icc_hc_list, icc_mdd_list = [], [], [], [], []
        for mk, region_names in markers:
            key = f'锚点_标记_{mk}'
            s_h, c_h = anchor_cube(hc['anchor']['anchor_subjects'], hc['anchor'][key])
            s_m, c_m = anchor_cube(mdd['anchor']['anchor_subjects'], mdd['anchor'][key])
            if not np.array_equal(s_h, hc['subject']['subjects']) or not np.array_equal(s_m, mdd['subject']['subjects']):
                raise ValueError('M2 锚点聚合被试顺序与被试特征不一致')
            mat_hc.append(c_h.mean(axis=1))
            mat_mdd.append(c_m.mean(axis=1))
            icc_hc_list.append(icc_absolute(c_h))
            icc_mdd_list.append(icc_absolute(c_m))
            labels.extend((mk, str(r)) for r in region_names)

        y_hc = np.concatenate(mat_hc, axis=1)
        y_mdd = np.concatenate(mat_mdd, axis=1)
        icc_h = np.concatenate(icc_hc_list)
        icc_m = np.concatenate(icc_mdd_list)
        gate = (icc_h >= 0.5) & (icc_m >= 0.5)
        x = np.r_[np.zeros(len(hc['subject']['subjects'])), np.ones(len(mdd['subject']['subjects']))]
        valid = np.r_[hc['valid'], mdd['valid']]
        sites = np.r_[hc['sites'], mdd['sites']]
        demo = np.r_[hc['demo'], mdd['demo']]

        rows = inference_rows(x, np.r_[y_hc, y_mdd], valid, sites, demo, labels, gate,
                              f'M2_空间协方差_{source}权重_组差')
        for j, r in enumerate(rows):
            r.update({
                '来源权重队列': source,
                'HC_ICC': float(icc_h[j]), 'MDD_ICC': float(icc_m[j]),
                'HC均值': float(np.nanmean(y_hc[:, j])),
                'MDD均值': float(np.nanmean(y_mdd[:, j])),
            })
            if labels[j][1] in rois:
                idx_roi = int(np.where(rois == labels[j][1])[0][0])
                r['网络'] = nets[idx_roi]
                r['中文名称'] = names_cn[idx_roi]
            else:
                r['网络'] = '全脑'
                r['中文名称'] = '全脑'
        cov_rows.extend(rows)

        # 站点效应 eta^2 vs MDD 病理偏相关 |r| 在 SVR / 结构化方差 / 局灶方差 间的分离检验
        # 仅取 116 ROI
        comp_stats = {}
        for mk in ('局灶方差', '结构化方差', 'SVR'):
            idx = [j for j, (m, _) in enumerate(labels) if m == mk]
            yh, ym = y_hc[:, idx], y_mdd[:, idx]
            eta_hc = _site_eta2(yh[hc['valid']], hc['sites'][hc['valid']])
            eta_all = _site_eta2(np.r_[yh, ym][valid], sites[valid])
            abs_r = np.array([abs(rows[j]['偏相关r']) if np.isfinite(rows[j]['偏相关r']) else np.nan for j in idx])
            comp_stats[mk] = (eta_hc, eta_all, abs_r)
            sep_rows.append({
                '来源权重队列': source, '指标': mk, '对比': '汇总',
                'HC站点eta2均值': float(np.nanmean(eta_hc)), 'HC站点eta2中位数': float(np.nanmedian(eta_hc)),
                '全样本站点eta2均值': float(np.nanmean(eta_all)),
                'MDD组差绝对偏r均值': float(np.nanmean(abs_r)), 'MDD组差绝对偏r中位数': float(np.nanmedian(abs_r)),
            })
        for left, right in (('局灶方差', 'SVR'), ('局灶方差', '结构化方差'), ('SVR', '结构化方差')):
            for label_stat, idx_stat in (('HC站点eta2', 0), ('全样本站点eta2', 1), ('MDD组差绝对偏r', 2)):
                a, b = comp_stats[left][idx_stat], comp_stats[right][idx_stat]
                ok = np.isfinite(a) & np.isfinite(b)
                p_w = float(stats.wilcoxon(a[ok], b[ok]).pvalue) if ok.sum() >= 10 else np.nan
                sep_rows.append({
                    '来源权重队列': source, '指标': f'{left} vs {right}', '对比': label_stat,
                    'HC站点eta2均值': float(np.nanmean(a[ok] - b[ok])),
                    'HC站点eta2中位数': float(np.nanmedian(a[ok] - b[ok])),
                    '全样本站点eta2均值': np.nan, 'MDD组差绝对偏r均值': np.nan,
                    'MDD组差绝对偏r中位数': p_w,
                })

        # 主模态网络对齐度汇总
        for tgt_name, cell in (('HC', hc), ('MDD', mdd)):
            align = cell['subject']['cov_mode_net_align']  # [N, 3, 7]
            mean_a = align.mean(axis=0)
            for mode_i in range(mean_a.shape[0]):
                for net_i, net_name in enumerate(NETWORK_ORDER):
                    cov_rows.append({
                        '检验族': f'M2_协方差主模态网络对齐_{source}权重',
                        '来源权重队列': source, '标记': f'主模态{mode_i+1}_对齐度',
                        '脑区或网络': f'{tgt_name}_{net_name}', '网络': net_name, '中文名称': net_name,
                        'n': len(align), '站点数': int(len(np.unique(cell['sites']))),
                        '状态': '描述性', '偏相关r': float(mean_a[mode_i, net_i]),
                        '回归系数': np.nan, 'CI下限': np.nan, 'CI上限': np.nan,
                        'p': np.nan, 'q': np.nan, 'HC_ICC': np.nan, 'MDD_ICC': np.nan,
                        'HC均值': float(mean_a[mode_i, net_i]), 'MDD均值': np.nan,
                    })

        if 'osc_rho_z' in hc['subject'] and 'osc_freq_z_hz' in hc['subject']:
            y_osc_h = np.concatenate([hc['subject']['osc_rho_z'], hc['subject']['osc_freq_z_hz']], axis=1)
            y_osc_m = np.concatenate([mdd['subject']['osc_rho_z'], mdd['subject']['osc_freq_z_hz']], axis=1)
            n_modes = hc['subject']['osc_rho_z'].shape[1]
            osc_labels = (
                [('复振子阻尼rho_z', f'Mode_{k + 1}') for k in range(n_modes)]
                + [('复振子主频Hz', f'Mode_{k + 1}') for k in range(n_modes)]
            )
            o_rows = inference_rows(
                x, np.r_[y_osc_h, y_osc_m], valid, sites, demo,
                osc_labels, np.ones(len(osc_labels), dtype=bool),
                f'M2_复振子参数_{source}权重_组差',
            )
            for j, r in enumerate(o_rows):
                r.update({
                    '来源权重队列': source,
                    'HC均值': float(np.nanmean(y_osc_h[:, j])),
                    'MDD均值': float(np.nanmean(y_osc_m[:, j])),
                })
            osc_rows.extend(o_rows)

    write_csv(out_dir / '表格/M2_空间协方差分解与网络对齐.csv', cov_rows)
    write_csv(out_dir / '表格/M2_站点噪声与病理协变分离检验.csv', sep_rows)
    if osc_rows:
        write_csv(out_dir / '表格/M2_个体复振子参数组间检验.csv', osc_rows)


def _circuit_masks(atlas: pd.DataFrame) -> dict[str, np.ndarray]:
    rois = atlas['micro命名'].to_numpy(str)
    nets = atlas['对应网络'].to_numpy(str)
    masks = {net: (nets == net) for net in NETWORK_ORDER}
    masks['扣带'] = np.char.startswith(rois, 'Cingulum')
    return masks


def _extreme_deviation_convergence(
    z_hc: np.ndarray, z_mdd: np.ndarray,
    sites_hc: np.ndarray, sites_mdd: np.ndarray,
    atlas: pd.DataFrame, family: str,
    repeats: int = 10000, seed: int = 2024,
) -> list[dict]:
    """在 |z| > 1.96 与 |z| > 2.6 下区分正负偏离，对比 ROI 级 vs 回路级重合率（相对 HC 置换零分布）。"""
    rois = atlas['micro命名'].astype(str).to_numpy()
    circuits = _circuit_masks(atlas)
    z_all = np.vstack([z_hc, z_mdd])
    n_hc, n_mdd = len(z_hc), len(z_mdd)
    is_mdd = np.r_[np.zeros(n_hc, dtype=bool), np.ones(n_mdd, dtype=bool)]
    sites_all = np.r_[sites_hc, sites_mdd]
    rng = np.random.default_rng(seed)
    site_blocks = [np.flatnonzero(sites_all == s) for s in np.unique(sites_all)]

    rows = []
    for tau in (1.96, 2.6):
        for direction, mask_fn in (('正偏离', lambda z: z > tau), ('负偏离', lambda z: z < -tau)):
            exc = mask_fn(z_all)  # [N, 116]
            # 1. 个体偏离负荷（极端 ROI 数）
            burden_hc = exc[:n_hc].sum(axis=1)
            burden_mdd = exc[n_hc:].sum(axis=1)
            l2_hc = np.linalg.norm(np.where(exc[:n_hc], z_hc, 0.0), axis=1)
            l2_mdd = np.linalg.norm(np.where(exc[n_hc:], z_mdd, 0.0), axis=1)
            rows.append({
                '特征族': family, '阈值': tau, '方向': direction, '层级': '个体负荷', '脑区或回路': '极端ROI数',
                'MDD重合率或均值': float(burden_mdd.mean()), 'HC重合率或均值': float(burden_hc.mean()),
                '差值': float(burden_mdd.mean() - burden_hc.mean()),
                'p': float(stats.mannwhitneyu(burden_mdd, burden_hc, alternative='two-sided').pvalue),
                'q': np.nan,
            })
            rows.append({
                '特征族': family, '阈值': tau, '方向': direction, '层级': '个体负荷', '脑区或回路': '极端偏离L2范数',
                'MDD重合率或均值': float(l2_mdd.mean()), 'HC重合率或均值': float(l2_hc.mean()),
                '差值': float(l2_mdd.mean() - l2_hc.mean()),
                'p': float(stats.mannwhitneyu(l2_mdd, l2_hc, alternative='two-sided').pvalue),
                'q': np.nan,
            })

            # 2. ROI 级最大与平均重合率
            roi_rate_mdd = exc[n_hc:].mean(axis=0)
            roi_rate_hc = exc[:n_hc].mean(axis=0)
            top_roi = int(np.argmax(roi_rate_mdd))
            rows.append({
                '特征族': family, '阈值': tau, '方向': direction, '层级': 'ROI级汇总',
                '脑区或回路': f'最大ROI({rois[top_roi]})',
                'MDD重合率或均值': float(roi_rate_mdd[top_roi]),
                'HC重合率或均值': float(roi_rate_hc[top_roi]),
                '差值': float(roi_rate_mdd[top_roi] - roi_rate_hc[top_roi]),
                'p': np.nan, 'q': np.nan,
            })
            rows.append({
                '特征族': family, '阈值': tau, '方向': direction, '层级': 'ROI级汇总',
                '脑区或回路': '全部116ROI均值',
                'MDD重合率或均值': float(roi_rate_mdd.mean()),
                'HC重合率或均值': float(roi_rate_hc.mean()),
                '差值': float(roi_rate_mdd.mean() - roi_rate_hc.mean()),
                'p': np.nan, 'q': np.nan,
            })

            # 3. 回路级重合率 + 站点保持标签置换零分布检验
            circuit_names = list(circuits.keys())
            circuit_hit = np.column_stack([exc[:, m].any(axis=1) for m in circuits.values()])  # [N, C]
            obs_mdd = circuit_hit[is_mdd].mean(axis=0)
            obs_hc = circuit_hit[~is_mdd].mean(axis=0)
            obs_diff = obs_mdd - obs_hc

            exceed = np.zeros(len(circuit_names), dtype=int)
            for start in range(0, repeats, 250):
                cnt = min(250, repeats - start)
                null_diff = np.empty((cnt, len(circuit_names)), dtype=np.float64)
                for b_i in range(cnt):
                    perm_mdd = is_mdd.copy()
                    for blk in site_blocks:
                        perm_mdd[blk] = rng.permutation(perm_mdd[blk])
                    null_diff[b_i] = circuit_hit[perm_mdd].mean(axis=0) - circuit_hit[~perm_mdd].mean(axis=0)
                exceed += (null_diff >= obs_diff[None, :] - 1e-12).sum(axis=0)

            p_vals = (exceed + 1) / (repeats + 1)
            q_vals = bh_fdr(p_vals)
            for cname, rm, rh, pv, qv in zip(circuit_names, obs_mdd, obs_hc, p_vals, q_vals):
                rows.append({
                    '特征族': family, '阈值': tau, '方向': direction, '层级': '回路级',
                    '脑区或回路': cname,
                    'MDD重合率或均值': float(rm), 'HC重合率或均值': float(rh),
                    '差值': float(rm - rh), 'p': float(pv), 'q': float(qv),
                })
    return rows


def _auc_bootstrap_perm(y_true: np.ndarray, scores: np.ndarray, sites: np.ndarray,
                        repeats: int = 1000, perms: int = 10000, seed: int = 2024) -> dict:
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(scores)
    y, s, st = y_true[ok], scores[ok], sites[ok]
    if len(np.unique(y)) != 2:
        return {'auc': np.nan, 'ci_lo': np.nan, 'ci_hi': np.nan, 'p': np.nan, 'n': int(len(y))}
    obs = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(st == site) for site in np.unique(st)]
    boots = []
    for _ in range(repeats):
        idx = np.concatenate([rng.choice(b, len(b), replace=True) for b in blocks])
        if len(np.unique(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], s[idx]))
    ci = np.nanpercentile(boots, [2.5, 97.5]) if boots else [np.nan, np.nan]
    exceed = 0
    for _ in range(perms):
        perm_y = y.copy()
        for b in blocks:
            perm_y[b] = rng.permutation(perm_y[b])
        if roc_auc_score(perm_y, s) >= obs - 1e-12:
            exceed += 1
    return {'auc': obs, 'ci_lo': float(ci[0]), 'ci_hi': float(ci[1]),
            'p': float((exceed + 1) / (perms + 1)), 'n': int(len(y))}


def run_m3_analysis(out_dir: Path, atlas: pd.DataFrame) -> None:
    rois = atlas['micro命名'].to_numpy(str)
    nets = atlas['对应网络'].to_numpy(str)
    names_cn = roi_display_names(atlas)

    hc_on_hc = _load_test_cell(out_dir, 'HC', 'HC')
    mdd_on_hc = _load_test_cell(out_dir, 'HC', 'MDD')
    hc_on_mdd = _load_test_cell(out_dir, 'MDD', 'HC')
    mdd_on_mdd = _load_test_cell(out_dir, 'MDD', 'MDD')

    # 1. HC-twin 原生生成式常模偏离（组差 + ICC）
    native_markers = [
        ('NLL', ['全脑']), ('NLL_H1_8', ['全脑']), ('NLL_H17_32', ['全脑']),
        ('马氏距离', ['全脑']), ('马氏_网络子空间', ['全脑']), ('马氏_局灶正交', ['全脑']),
        ('动态残差z', rois), ('动态残差绝对z', rois),
    ]
    mat_hc, mat_mdd, labels, icc_h_l, icc_m_l = [], [], [], [], []
    for mk, region_names in native_markers:
        key = f'锚点_标记_{mk}'
        s_h, c_h = anchor_cube(hc_on_hc['anchor']['anchor_subjects'], hc_on_hc['anchor'][key])
        s_m, c_m = anchor_cube(mdd_on_hc['anchor']['anchor_subjects'], mdd_on_hc['anchor'][key])
        mat_hc.append(c_h.mean(axis=1))
        mat_mdd.append(c_m.mean(axis=1))
        icc_h_l.append(icc_absolute(c_h))
        icc_m_l.append(icc_absolute(c_m))
        labels.extend((mk, str(r)) for r in region_names)

    y_hc = np.concatenate(mat_hc, axis=1)
    y_mdd = np.concatenate(mat_mdd, axis=1)
    icc_h, icc_m = np.concatenate(icc_h_l), np.concatenate(icc_m_l)
    x = np.r_[np.zeros(len(y_hc)), np.ones(len(y_mdd))]
    valid = np.r_[hc_on_hc['valid'], mdd_on_hc['valid']]
    sites = np.r_[hc_on_hc['sites'], mdd_on_hc['sites']]
    demo = np.r_[hc_on_hc['demo'], mdd_on_hc['demo']]
    native_rows = inference_rows(
        x, np.r_[y_hc, y_mdd], valid, sites, demo, labels,
        (icc_h >= 0.5) & (icc_m >= 0.5), 'M3_HC孪生原生常模_组差',
    )
    for j, r in enumerate(native_rows):
        r.update({'HC_ICC': float(icc_h[j]), 'MDD_ICC': float(icc_m[j]),
                  'HC均值': float(np.nanmean(y_hc[:, j])), 'MDD均值': float(np.nanmean(y_mdd[:, j]))})
    write_csv(out_dir / '表格/M3_原生生成式常模偏离.csv', native_rows)

    # 2. 零样本对比生成式似然比 LLR = NLL_HC - NLL_MDD
    def _align_subjects(left, right):
        if not np.array_equal(left['subject']['subjects'], right['subject']['subjects']):
            raise ValueError('跨权重同一目标队列被试顺序不一致')

    _align_subjects(hc_on_hc, hc_on_mdd)
    _align_subjects(mdd_on_hc, mdd_on_mdd)
    llr_hc_h = hc_on_hc['subject']['nll_per_h'] - hc_on_mdd['subject']['nll_per_h']       # [N_hc, 32]
    llr_mdd_h = mdd_on_hc['subject']['nll_per_h'] - mdd_on_mdd['subject']['nll_per_h']    # [N_mdd, 32]
    llr_hc_roi = hc_on_hc['subject']['roi_nll_marginal'] - hc_on_mdd['subject']['roi_nll_marginal']
    llr_mdd_roi = mdd_on_hc['subject']['roi_nll_marginal'] - mdd_on_mdd['subject']['roi_nll_marginal']

    llr_summary = []
    for label_name, score_hc, score_mdd in (
        ('全时距H1_32均值LLR', llr_hc_h.mean(axis=1), llr_mdd_h.mean(axis=1)),
        ('短程H1_8均值LLR', llr_hc_h[:, :8].mean(axis=1), llr_mdd_h[:, :8].mean(axis=1)),
        ('长程H17_32均值LLR', llr_hc_h[:, 16:].mean(axis=1), llr_mdd_h[:, 16:].mean(axis=1)),
    ):
        raw_scores = np.r_[score_hc, score_mdd]
        stat_raw = _auc_bootstrap_perm(x, raw_scores, sites)
        llr_summary.append({'口径': label_name, '协变量残差化': False, **stat_raw,
                            'HC均值': float(score_hc.mean()), 'MDD均值': float(score_mdd.mean())})
        # 在有效人口学/站点协变量内做组别无关站点/年龄/性别残差化评估（只用 HC-test+MDD-test 联合协变量矩阵无标签投影）
        from analysis.pathology_dynamics import nuisance_design
        ok = valid & np.isfinite(raw_scores)
        design = nuisance_design(demo[ok, 0], demo[ok, 1], sites[ok])
        res_scores = residualize(raw_scores[ok], design)
        stat_adj = _auc_bootstrap_perm(x[ok], res_scores, sites[ok])
        llr_summary.append({'口径': label_name, '协变量残差化': True, **stat_adj,
                            'HC均值': float(res_scores[x[ok] == 0].mean()),
                            'MDD均值': float(res_scores[x[ok] == 1].mean())})
    write_csv(out_dir / '表格/M3_零样本对比似然比LLR.csv', llr_summary)

    decomp_rows = []
    for h in range(32):
        decomp_rows.append({
            '维度': '时距', '编号': h + 1, '名称': f'H{h+1}', '网络': '全脑',
            'HC_LLR均值': float(llr_hc_h[:, h].mean()), 'MDD_LLR均值': float(llr_mdd_h[:, h].mean()),
            '差值_MDD减HC': float(llr_mdd_h[:, h].mean() - llr_hc_h[:, h].mean()),
        })
    for r in range(116):
        decomp_rows.append({
            '维度': 'ROI', '编号': r + 1, '名称': rois[r], '网络': nets[r],
            'HC_LLR均值': float(llr_hc_roi[:, r].mean()), 'MDD_LLR均值': float(llr_mdd_roi[:, r].mean()),
            '差值_MDD减HC': float(llr_mdd_roi[:, r].mean() - llr_hc_roi[:, r].mean()),
        })
    write_csv(out_dir / '表格/M3_LLR逐时距与脑区分解.csv', decomp_rows)

    # 3. 极端偏离与 ROI 异质 -> 回路收敛检验
    conv_rows = []
    # (a) 原生生成式动态残差 z_dyn（直接使用，已标准化）
    idx_z = [j for j, (m, _) in enumerate(labels) if m == '动态残差z']
    conv_rows.extend(_extreme_deviation_convergence(
        y_hc[:, idx_z], y_mdd[:, idx_z],
        hc_on_hc['sites'], mdd_on_hc['sites'], atlas, '原生动态残差z_dyn'
    ))
    # (b) 第二层 HC-train OLS 常模中通过负控与 ICC 门槛的核心 ROI 标记
    norm_folder = out_dir / '中间产物/常模' / f'{OFFICIAL_NAME}_HC权重'
    if (norm_folder / '完成.json').exists():
        n_hc = load_npz(norm_folder / 'HC_test_个体偏离.npz')
        n_mdd = load_npz(norm_folder / 'MDD_test_个体偏离.npz')
        n_labels = [tuple(x) for x in n_hc['labels']]
        sites_nhc = np.asarray([parse_site(s) for s in n_hc['subjects']])
        sites_nmdd = np.asarray([parse_site(s) for s in n_mdd['subjects']])
        pass_mask = (n_mdd['negative_control_pass'] & (n_hc['icc'] >= 0.5) & (n_mdd['icc'] >= 0.5)
                     & (n_hc['raw_icc'] >= 0.5) & (n_mdd['raw_icc'] >= 0.5))
        for mk in ('SVR', 'Slow5占比', 'Slow4占比', 'FC偏离', 'PSD形状偏离', '历史_ACW0', '历史_lag1'):
            cols = [n_labels.index((mk, r)) for r in rois if (mk, r) in n_labels]
            if len(cols) != 116:
                continue
            if pass_mask[cols].sum() < 20:
                continue
            zh = np.where(pass_mask[cols][None, :], n_hc['z'][:, cols], 0.0)
            zm = np.where(pass_mask[cols][None, :], n_mdd['z'][:, cols], 0.0)
            valid_hc = n_hc['known_site']
            valid_mdd = n_mdd['known_site']
            if valid_hc.sum() >= 20 and valid_mdd.sum() >= 20:
                conv_rows.extend(_extreme_deviation_convergence(
                    zh[valid_hc], zm[valid_mdd], sites_nhc[valid_hc], sites_nmdd[valid_mdd],
                    atlas, f'OLS常模_{mk}'
                ))
    write_csv(out_dir / '表格/M3_极端偏离与回路收敛检验.csv', conv_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--data_root', type=Path, default=default_data_root())
    ns = parser.parse_args()
    out_dir = ns.out_dir.resolve()
    for d in ('表格', '说明', '中间产物'):
        (out_dir / d).mkdir(parents=True, exist_ok=True)
    atlas = load_analysis_atlas(Path(ns.data_root) / 'AAL116.xlsx')
    run_m2_analysis(out_dir, atlas)
    run_m3_analysis(out_dir, atlas)
    dump(out_dir / '说明/M2_M3分析协议.json', {
        '方案': OFFICIAL_NAME, '主口径': '仅共享人口学',
        '置换次数': 10000, 'bootstrap次数': 1000, 'seed': 2024,
        '说明': 'M2 协方差分解/混淆分离与 M3 原生常模/LLR/回路收敛全部在独立 test 集完成',
    })


if __name__ == '__main__':
    main()
