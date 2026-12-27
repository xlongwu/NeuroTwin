# coding=utf-8
"""Q1.1 horizon-band coupling operator and Q1.2 DMD/permutation alignment.

Q1.1 computes the frozen-model local sensitivity of the predicted mean trajectory
to unit-RMS band-filtered perturbations of each input ROI at fixed history RevIN
statistics, and decomposes per-horizon response energy into inter-ROI interaction
and intra-ROI self-oscillation shares.  Q1.2 aggregates the preserved-marginal
temporal permutation test and aligns ensemble exact-DMD modalities with the
explicit complex AR(1) and learnable wavelet frequency grids.

No weight, model file, training configuration or raw data is modified.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch

from analysis.interpretability import fixed_revin, load_npz, save_npz
from analysis.interpretability_common import (
    ARCHIVE,
    BANDS,
    DEMO,
    NETWORKS,
    OUT,
    ROLES,
    SAMPLE_SEED,
    configure_threads,
    ensure_dirs,
    find_archive_cell,
    get_model_and_stats,
    load_archive_batches,
    load_feature_arrays,
    repeat_condition,
    expand_revin_stats,
    rms_band_component,
    validate_archive_identity,
    write_csv,
    write_json,
    collect_subject_batches,
)
from model import ROOT

PROTOCOL = {
    '方案': 'V8机制与可解释性分析1217-Q1',
    'Q1.1口径': '固定原始历史RevIN均值/标准差；在pre-affine标准化历史空间对每个ROI施加unit-RMS频带滤波波形的+0.02方向有限差分，读取预测均值H1-32响应',
    '频带': {'Slow5': [0.010, 0.027], 'Slow4': [0.027, 0.073],
             'MidHigh': [0.073, 0.25]},
    '算子能量': 'J[j,i,h]=Δμ_i(h)/δ；E_intra=mean_i J[i,i,h]^2；E_inter=mean_i sum_{j!=i} J[i,j,h]^2；R_inter=E_inter/(E_inter+E_intra)',
    '抽样': '每个权重×队列单元固定均匀抽取4名test被试，每名取锚点0与4；每单元8锚点×3频带',
    'Q1.2': '复AR(1)显式8模态f_z/rho_z与小波13物理频点对照96 TR Exact DMD主导复模态（真实目标与S=24系综）',
    '边界': '模型内局部线性因果/振荡分解，非真实神经抑制或生物因果；DMD短窗与最大模长选模存在方法偏差',
}


def _operator_worker(task: dict) -> dict:
    configure_threads(task.get('threads', 4))
    source, target = task['source'], task['target']
    data_root = Path(task['data_root'])
    model, _ = get_model_and_stats(source, data_root, device='cpu')
    delta = float(task.get('delta', 0.02))
    x_all = task['x'].float()
    cond_all = task['cond']
    anchor_indices = np.asarray(task['anchor_index'], dtype=int)
    n_anchor = x_all.shape[0]
    bands = list(BANDS)
    e_intra = np.full((n_anchor, len(bands), 32), np.nan, dtype=np.float64)
    e_inter = np.full_like(e_intra, np.nan)
    r_inter = np.full_like(e_intra, np.nan)
    device = torch.device('cpu')
    model.eval()
    started = time.monotonic()
    for a in range(n_anchor):
        xa = x_all[a:a + 1].to(device)
        ca = {key: value[a:a + 1].to(device) for key, value in cond_all.items()}
        mean, stdev = model.rev_norm._get_statistics(xa)
        stats = (mean, stdev)
        with torch.inference_mode(), fixed_revin(model, stats):
            baseline, _ = model(xa, condition=ca, num_samples=0)
        mu0 = baseline[0].float().cpu()  # [F, H]
        pre_affine = (xa - mean) / stdev  # [1, F, 1, T]
        grid = pre_affine[:, :, 0, :]  # [1, F, T]
        rows = torch.arange(xa.shape[1], device=device)
        for b_idx, band in enumerate(bands):
            component = rms_band_component(grid, band)[0]  # [F, T] unit RMS
            # Build perturbed raw histories with fixed baseline RevIN statistics.
            x_pert = xa.repeat(xa.shape[1], 1, 1, 1)
            x_pert[rows, rows, 0, :] += stdev[0, :, 0, :] * (delta * component)
            cond_rep = repeat_condition(ca, xa.shape[1])
            stats_b = expand_revin_stats(stats, xa.shape[1])
            with torch.inference_mode(), fixed_revin(model, stats_b):
                prediction, _ = model(x_pert, condition=cond_rep, num_samples=0)
            # prediction [j, i, h]
            jac = (prediction.float().cpu() - mu0[None]) / delta
            diag = jac[rows, rows, :]  # [F, H]
            intra_h = diag.square().mean(dim=0)
            total_h = jac.square().sum(dim=0).mean(dim=0)
            inter_h = (total_h - intra_h).clamp_min(0.0)
            e_intra[a, b_idx] = intra_h.numpy()
            e_inter[a, b_idx] = inter_h.numpy()
            r_inter[a, b_idx] = (inter_h / total_h.clamp_min(1e-18)).numpy()
        print(
            f'[Q1.1 {source}->{target} {task["subject"]} anchor{anchor_indices[a]}] '
            f'{time.monotonic()-started:.1f}s', flush=True)
    return {
        'subject': task['subject'],
        'anchor_index': anchor_indices,
        'e_intra': e_intra,
        'e_inter': e_inter,
        'r_inter': r_inter,
    }


def run_operators(ns) -> None:
    out = Path(ns.out_dir)
    root = out / '中间产物/时距频带算子'
    root.mkdir(parents=True, exist_ok=True)
    protocol_path = out / '说明/Q1.1_时距频带算子协议.json'
    write_json(protocol_path, {**PROTOCOL, 'delta': ns.delta,
                               '每单元被试数': ns.subjects_per_cell,
                               '每被试锚点': ns.anchors})
    tasks = []
    for source in ROLES:
        for target in ROLES:
            cell = root / f'{source}_{target}'
            cell.mkdir(parents=True, exist_ok=True)
            batches, meta = collect_subject_batches(
                source, target, Path(ns.data_root), max_subjects=ns.subjects_per_cell,
                spread=True, anchor_indices=ns.anchors)
            write_json(cell / '抽样协议.json', meta)
            for batch in batches:
                path = cell / f'{batch["subject"]}.npz'
                if path.exists():
                    continue
                tasks.append({
                    'source': source, 'target': target,
                    'data_root': str(ns.data_root), 'subject': batch['subject'],
                    'x': batch['x'], 'cond': batch['cond'],
                    'anchor_index': batch['anchor_index'],
                    'delta': ns.delta, 'threads': ns.threads_per_worker,
                    'out_path': str(path),
                })
    if tasks:
        with ProcessPoolExecutor(
            max_workers=min(ns.workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=configure_threads, initargs=(ns.threads_per_worker,),
        ) as pool:
            for result in pool.map(_operator_worker, tasks):
                pass  # worker returns and caller saves below only if needed
    # Worker currently returns arrays; save per-subject cache through a second
    # lightweight pass is avoided by writing in the worker wrapper.
    # (See _saving_worker below.)


def _saving_worker(task: dict) -> str:
    result = _operator_worker(task)
    path = Path(task['out_path'])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(
        temporary, subject=result['subject'],
        anchor_index=result['anchor_index'],
        e_intra=result['e_intra'], e_inter=result['e_inter'],
        r_inter=result['r_inter'])
    temporary.replace(path)
    return str(path)


def compute_operators(ns) -> None:
    out = Path(ns.out_dir)
    root = out / '中间产物/时距频带算子'
    root.mkdir(parents=True, exist_ok=True)
    write_json(out / '说明/Q1.1_时距频带算子协议.json', {
        **PROTOCOL, 'delta': ns.delta, '每单元被试数': ns.subjects_per_cell,
        '每被试锚点': ns.anchors,
    })
    tasks = []
    for source in ROLES:
        for target in ROLES:
            cell = root / f'{source}_{target}'
            cell.mkdir(parents=True, exist_ok=True)
            batches, meta = collect_subject_batches(
                source, target, Path(ns.data_root),
                max_subjects=ns.subjects_per_cell, spread=True,
                anchor_indices=ns.anchors)
            write_json(cell / '抽样协议.json', meta)
            for batch in batches:
                path = cell / f'{batch["subject"]}.npz'
                if path.exists():
                    continue
                tasks.append({
                    'source': source, 'target': target,
                    'data_root': str(ns.data_root), 'subject': batch['subject'],
                    'x': batch['x'], 'cond': batch['cond'],
                    'anchor_index': batch['anchor_index'],
                    'delta': ns.delta, 'threads': ns.threads_per_worker,
                    'out_path': str(path),
                })
    if tasks:
        with ProcessPoolExecutor(
            max_workers=min(ns.workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=configure_threads, initargs=(ns.threads_per_worker,),
        ) as pool:
            for i, done in enumerate(pool.map(_saving_worker, tasks), 1):
                print(f'[Q1.1] {i}/{len(tasks)} saved {Path(done).name}', flush=True)


def summarize_operators(ns) -> None:
    out = Path(ns.out_dir)
    root = out / '中间产物/时距频带算子'
    rows = []
    summary_protocol = {}
    for source in ROLES:
        for target in ROLES:
            files = sorted((root / f'{source}_{target}').glob('*.npz'))
            if not files:
                raise FileNotFoundError(f'Q1.1 未计算：{source}->{target}')
            chunks_i, chunks_e, chunks_r, anchor_ids, subjects = [], [], [], [], []
            for path in files:
                data = load_npz(path)
                chunks_i.append(data['e_intra'])
                chunks_e.append(data['e_inter'])
                chunks_r.append(data['r_inter'])
                anchor_ids.append(data['anchor_index'])
                subjects.extend([path.stem] * len(data['anchor_index']))
            e_intra = np.concatenate(chunks_i)
            e_inter = np.concatenate(chunks_e)
            r_inter = np.concatenate(chunks_r)
            anchor_ids = np.concatenate(anchor_ids)
            n_anchor = len(subjects)
            n_subject = len(files)
            # Split-anchor reliability of R_inter: anchor 0 versus anchor 4.
            anchor_groups = np.unique(anchor_ids)
            split_r = {}
            for band_idx, band in enumerate(BANDS):
                if len(anchor_groups) >= 2:
                    a, b = anchor_groups[0], anchor_groups[-1]
                    va = r_inter[anchor_ids == a, band_idx].ravel()
                    vb = r_inter[anchor_ids == b, band_idx].ravel()
                    ok = np.isfinite(va) & np.isfinite(vb)
                    split_r[band] = float(np.corrcoef(va[ok], vb[ok])[0, 1]) if ok.sum() > 2 else np.nan
                else:
                    split_r[band] = np.nan
            summary_protocol[f'{source}->{target}'] = {
                '被试数': n_subject, '锚点数': n_anchor,
                '半锚点R_inter相关': split_r,
                'R_inter_mean': np.nanmean(r_inter, axis=0).tolist(),
            }
            for b_idx, band in enumerate(BANDS):
                for h in range(32):
                    rows.append({
                        '来源权重': source, '目标队列': target,
                        '频带': band, '时距': f'H{h+1}',
                        'E_intra': float(np.nanmean(e_intra[:, b_idx, h])),
                        'E_inter': float(np.nanmean(e_inter[:, b_idx, h])),
                        'R_inter': float(np.nanmean(r_inter[:, b_idx, h])),
                        'R_inter锚点标准差': float(np.nanstd(r_inter[:, b_idx, h], ddof=1))
                        if n_anchor > 1 else np.nan,
                        '被试数': n_subject, '锚点数': n_anchor,
                        '半锚点相关r': split_r[band],
                    })
    write_csv(out / '表格/Q1_时距频带耦合算子.csv', rows)
    write_json(out / '说明/Q1.1_时距频带算子汇总.json', summary_protocol)


def summarize_internal(ns) -> None:
    from analysis.interpretability_common import load_registered, OFFICIAL_NAME

    out = Path(ns.out_dir)
    data_root = Path(ns.data_root)
    rows = []
    summary_rows = []
    for source in ROLES:
        model, args, bundle, identity = load_registered(
            OFFICIAL_NAME, source, 'cpu', 8, data_root=data_root)
        def add(kind, index, value):
            rows.append({'来源权重': source, '参数类型': kind,
                         '索引': str(index), '数值': float(value)})
        add('lambda_soft_prior', 'global',
            model.sc_prior.lambda_logit.sigmoid().item())
        add('delta_scale_softplus', 'global',
            torch.nn.functional.softplus(model.sc_prior.delta_scale).item())
        for name, param in model.named_parameters():
            if name.endswith('attn_roi.beta'):
                for j, v in enumerate(param.detach().cpu().tolist(), 1):
                    add(name, f'head{j}', v)
            elif name.endswith('attn_roi.beta_sign'):
                for j, v in enumerate(param.detach().cpu().tolist(), 1):
                    add(name, f'head{j}', v)
        loop = model.cpm_head.loop_core
        for step in range(loop.beta_steps.shape[0]):
            for head in range(loop.beta_steps.shape[1]):
                add('loop_beta_steps', f'step{step+1}_head{head+1}',
                    loop.beta_steps[step, head].item())
                add('loop_beta_sign_steps', f'step{step+1}_head{head+1}',
                    loop.beta_sign_steps[step, head].item())
        gate_h = 2.0 * torch.sigmoid(loop.graph_horizon_logits.detach().cpu())
        for step in range(gate_h.shape[0]):
            for h in range(gate_h.shape[1]):
                add('graph_horizon_gate', f'step{step+1}_H{h+1}', gate_h[step, h].item())
        alpha = model._horizon_alpha_buf.detach().cpu().numpy()
        for h, v in enumerate(alpha, 1):
            add('alpha_horizon', f'H{h}', v)
        freqs = model.phase_forecast.physical_frequencies_hz().detach().cpu().numpy()
        scales = model.phase_forecast.physical_scales_sec().detach().cpu().numpy()
        for j, v in enumerate(freqs, 1):
            add('wavelet_freq_Hz', f'mode{j}', v)
        for j, v in enumerate(scales, 1):
            add('wavelet_scale_sec', f'scale{j}', v)
        rz, ru = model.cov_head.rho_values()
        fz = model.cov_head.freq_values()
        for j in range(len(rz)):
            add('ar1_rho_z_base', f'mode{j+1}', rz[j].item())
            add('ar1_freq_z_base_Hz', f'mode{j+1}', fz[j].item())
        for j in range(len(ru)):
            add('ar1_rho_u_base', f'roi{j+1}', ru[j].item())
        summary_rows.append({
            '来源权重': source,
            'lambda_soft_prior': model.sc_prior.lambda_logit.sigmoid().item(),
            'encoder_beta_sign_negative_heads': int((torch.cat([
                b.attn_roi.beta_sign.detach().cpu() for b in model.blocks]) < 0).sum()),
            'encoder_beta_sign_total_heads': int(sum(len(b.attn_roi.beta_sign) for b in model.blocks)),
            'loop_beta_sign_negative': int((loop.beta_sign_steps.detach().cpu() < 0).sum()),
            'loop_beta_sign_total': int(loop.beta_sign_steps.numel()),
            'graph_horizon_gate_mean': float(gate_h.mean()),
            'graph_horizon_gate_min': float(gate_h.min()),
            'graph_horizon_gate_max': float(gate_h.max()),
            'wavelet_freq_min_Hz': float(freqs.min()),
            'wavelet_freq_max_Hz': float(freqs.max()),
            'ar1_freq_min_Hz': float(fz.min()),
            'ar1_freq_max_Hz': float(fz.max()),
        })
    write_csv(out / '表格/Q1_内部机制参数.csv', rows)
    write_csv(out / '表格/Q1_内部机制摘要.csv', summary_rows)

    # Path shares from the frozen archived path decomposition summaries.
    share_rows = []
    network_rows = []
    for source in ROLES:
        for target in ROLES:
            folder = find_archive_cell(ARCHIVE, '路径分解', source, target)
            validate_archive_identity(folder, source, target, data_root)
            summary = folder / '汇总.npz'
            if not summary.exists():
                raise FileNotFoundError(f'缺少路径分解汇总：{summary}')
            data = load_npz(summary)
            stages = ('H1–8', 'H9–16', 'H17–32')
            alpha = data['alpha']
            for s, stage in enumerate(stages):
                sel = slice(0, 8) if s == 0 else (slice(8, 16) if s == 1 else slice(16, 32))
                share_rows.append({
                    '来源权重': source, '目标队列': target, '阶段': stage,
                    'CPM份额': float(data['stage_share'][:, s, 0].mean()),
                    '基础振荡份额': float(data['stage_share'][:, s, 1].mean()),
                    '门控份额': float(data['stage_share'][:, s, 2].mean()),
                    'alpha均值': float(alpha[sel].mean()),
                    '门控均值': float(data['gate_subject'].mean()),
                    '被试数': int(data['n_subjects'][0]),
                    '锚点数': int(data['n_anchors'][0]),
                })
                for k, network in enumerate(data['network_names']):
                    network_rows.append({
                        '来源权重': source, '目标队列': target, '阶段': stage,
                        '网络': str(network),
                        'CPM份额': float(data['network_share'][k, s, 0]),
                        '基础振荡份额': float(data['network_share'][k, s, 1]),
                        '门控份额': float(data['network_share'][k, s, 2]),
                    })
    write_csv(out / '表格/Q1_路径份额.csv', share_rows)
    write_csv(out / '表格/Q1_网络路径份额.csv', network_rows)


def summarize_q1_2(ns) -> None:
    out = Path(ns.out_dir)
    data_root = Path(ns.data_root)
    # Preserved-marginal temporal permutation summary from the archived V8 audit.
    perm_file = out / '表格/M1_M2_冻结推理与时距置换.csv'
    perm_rows = []
    if perm_file.exists():
        frame = pd.read_csv(perm_file)
        for _, row in frame[frame['口径'].isin(['原始采样', '跨时距置换', '实AR1'])].iterrows():
            perm_rows.append({
                '来源权重': row['权重'], '目标队列': row['队列'], '口径': row['口径'],
                '指标': row['指标'], 'n': int(row['n']), '均值': float(row['均值']),
                '配对差值': row['配对差值'], '配对p': row['配对p'],
                '配对q': row['配对q'], 'ICC': row['ICC'],
            })
    protocol_file = out / '说明/冻结推理协议.json'
    if protocol_file.exists():
        checks = json.loads(protocol_file.read_text())
        for c in checks:
            perm_rows.append({
                '来源权重': 'HC' if c['权重'].startswith('32d1') else 'MDD',
                '目标队列': 'HC' if c['划分'].startswith('6bd4') else 'MDD',
                '口径': '保空间破时间置换不变性',
                '指标': '边际/空间协方差最大误差',
                'n': c['锚点数'],
                '均值': max(c['边际方差最大误差'], c['空间协方差最大误差'], c['样本均值最大误差']),
                '配对差值': np.nan, '配对p': np.nan, '配对q': np.nan,
                'ICC': np.nan,
            })
    write_csv(out / '表格/Q1_保空间置换汇总.csv', perm_rows)

    # Ensemble DMD alignment against explicit AR(1) and wavelet grids.
    dmd_rows = []
    align_summary = {}
    for source in ROLES:
        for target in ROLES:
            dmd_folder = find_archive_cell(ARCHIVE, '小波与几何_完整', source, target)
            dmd_meta = validate_archive_identity(dmd_folder, source, target, data_root)
            dmd = load_archive_batches(
                dmd_folder, ['subjects', 'cutoff', 'base', 'dmd', 'osc', 'Slow5', 'Slow4'])
            feature, _ = load_feature_arrays(
                source, target, data_root,
                ['subjects', 'anchor_subjects', 'cutoff', 'osc_freq_z_hz', 'osc_rho_z',
                 '标记_SVR', '标记_振子主频Hz均值', '标记_振子阻尼均值'])
            # Align by anchor subject order; both are frozen loader order.
            if len(dmd['subjects']) != len(feature['anchor_subjects']):
                raise ValueError('DMD 与特征锚点数不一致')
            if not np.array_equal(dmd['subjects'].astype(str), feature['anchor_subjects'].astype(str)):
                # Try subject-level alignment through unique subject order.
                raise ValueError('DMD 与特征锚点被试顺序不一致')
            model, stats = get_model_and_stats(source, data_root)
            freqs = model.phase_forecast.physical_frequencies_hz().detach().cpu().numpy()
            subject_rows = []
            for s in np.unique(feature['subjects'].astype(str)):
                mask = feature['subjects'].astype(str) == s
                ar_freq = feature['osc_freq_z_hz'][mask][0]
                ar_rho = feature['osc_rho_z'][mask][0]
                # Per-anchor DMD from matching subject anchors.
                amask = dmd['subjects'].astype(str) == s
                d = dmd['dmd'][amask]  # [8,25,2]
                freq_anchor = d[..., 0]
                mod_anchor = d[..., 1]
                real_f = freq_anchor[:, 0]
                ens_f = freq_anchor[:, 1:]
                ens_mod = mod_anchor[:, 1:]
                ens_f_valid = ens_f[np.isfinite(ens_f) & (ens_f >= 0.002) & (ens_f <= 0.25)]
                ens_mod_valid = ens_mod[np.isfinite(ens_mod)]
                # Best modes: AR(1) mode with strongest damping, nearest frequency.
                if len(ens_f_valid) == 0:
                    continue
                ens_med = float(np.median(ens_f_valid))
                # Nearest AR1 mode and nearest wavelet grid frequency.
                dist_ar = np.min(np.abs(ar_freq - ens_med))
                dist_wave = np.min(np.abs(freqs - ens_med))
                dominant_mode = int(np.argmax(ar_rho))
                ar_dominant_f = float(ar_freq[dominant_mode])
                subject_rows.append({
                    '来源权重': source, '目标队列': target,
                    '真实DMD主频Hz中位数': float(np.nanmedian(real_f)),
                    '系综DMD主频Hz中位数': ens_med,
                    '系综DMD模长中位数': float(np.median(ens_mod_valid)),
                    'AR1主频Hz均值': float(ar_freq.mean()),
                    'AR1主导模态主频Hz': ar_dominant_f,
                    'AR1主导模态阻尼': float(ar_rho[dominant_mode]),
                    '距最近AR1频点Hz': float(dist_ar),
                    '距最近小波频点Hz': float(dist_wave),
                })
            sr = pd.DataFrame(subject_rows)
            if len(sr) > 3:
                corr_ar = float(np.corrcoef(sr['系综DMD主频Hz中位数'], sr['AR1主导模态主频Hz'])[0, 1])
                corr_real = float(np.corrcoef(sr['系综DMD主频Hz中位数'], sr['真实DMD主频Hz中位数'])[0, 1])
                modularity = float(np.corrcoef(sr['系综DMD模长中位数'],
                                               sr['AR1主导模态阻尼'])[0, 1])
            else:
                corr_ar = corr_real = modularity = np.nan
            align_summary[f'{source}->{target}'] = {
                '被试数': int(len(sr)),
                '系综DMD主频中位数Hz': float(sr['系综DMD主频Hz中位数'].median()),
                '真实DMD主频中位数Hz': float(sr['真实DMD主频Hz中位数'].median()),
                '与AR1主导模态频率相关r': corr_ar,
                '与真实窗口DMD频率相关r': corr_real,
                'DMD模长与AR1阻尼相关r': modularity,
                '距最近AR1频点中位Hz': float(sr['距最近AR1频点Hz'].median()),
                '距最近小波频点中位Hz': float(sr['距最近小波频点Hz'].median()),
                'AR1频点网格Hz': [float(x) for x in np.sort(np.unique(
                    np.round(feature['osc_freq_z_hz'].ravel(), 6)))],
                '小波频点网格Hz': [float(x) for x in np.round(freqs, 6)],
                'DMD帧数': 96,
                '系综样本数': 24,
            }
            dmd_rows.extend(subject_rows)
    if dmd_rows:
        frame = pd.DataFrame(dmd_rows)
        # remove mojibake column name if present
        frame = frame.rename(columns={
            '系综DMD模长中位数': '系综DMD模长中位数'})
        write_csv(out / '表格/Q1_系综DMD模态逐被试.csv', dmd_rows)
    align_rows = [{'单元': k, **{kk: (json.dumps(vv, ensure_ascii=False)
                                     if isinstance(vv, list) else vv)
                                for kk, vv in v.items()}}
                  for k, v in align_summary.items()]
    write_csv(out / '表格/Q1_系综DMD与AR1对齐汇总.csv', align_rows)
    write_json(out / '说明/Q1.2_DMD对齐协议.json', {
        **PROTOCOL, '对齐单元': align_summary,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--threads_per_worker', type=int, default=4)
    parser.add_argument('--subjects_per_cell', type=int, default=4)
    parser.add_argument('--anchors', type=int, nargs='+', default=[0, 4])
    parser.add_argument('--delta', type=float, default=0.02)
    parser.add_argument('--stage', choices=['compute', 'tables', 'all'], default='all')
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    ensure_dirs(args.out_dir)
    if args.stage in ('compute', 'all'):
        compute_operators(args)
    if args.stage in ('tables', 'all'):
        summarize_operators(args)
        summarize_internal(args)
        summarize_q1_2(args)
        print('[Q1] tables complete', flush=True)


if __name__ == '__main__':
    main()
