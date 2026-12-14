# coding=utf-8
"""预测路径分解：CPM 头与 FFT 锚定振荡经 alpha(h) 与门控混合。

只读推理，不训练、不修改模型/配置/权重。对正式概率方案 HC/MDD 两份权重分别作用于
HC/MDD 两个目标队列，共 4 个单元；每人 8 个固定 H32 锚点。

流程：
1. 单次前向取 cpm_prediction、oscillation_pred、oscillation_gate 与 RevIN 统计量；
2. 在归一化空间重建 alpha*cpm + (1-alpha)*osc + gate*osc，验证与正式输出一致；
3. 汇总逐时距、逐 ROI、逐网络的路径份额；
4. 消融 CPM 项或振荡项，测 H1–8 MAE、H17–32 PSD 形状 PCC 与 FC PCC 变化。

用法：
    python -m analysis.path_decomposition --device cuda:0 --batch_size 32 --stage all
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
import torch

from analysis.aal_atlas import load_analysis_atlas
from analysis.official_inference import (MODELS, OFFICIAL_NAME, ROLES, load_registered,
                                         registered_target_loader)
from analysis.interpretability import (check_metadata, denormalize_path, dump, load_npz,
                                      prediction_path_terms, save_npz)
from analysis.mechanistic_features import mapped_condition
from analysis.pathology_dynamics import icc_absolute
from main import forecast_batch
from model import ROOT, default_data_root
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from train.forecast_metrics import h32_stage_metrics, network_spectral_metrics, sample_long_horizon_metrics
from train.prob_losses import (energy_score_per_horizon,
                               low_rank_gaussian_nll_per_horizon,
                               variogram_score_components)
from utils.common import set_seed
from utils.condition_schema import ConditionStats, file_sha256, schema_for

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'
VIEW = '仅共享人口学'
SHARES = ('CPM', '基础振荡', '门控')
STAGES = ('H1_8', 'H9_16', 'H17_32')
STAGE_SLICE = {'H1_8': slice(0, 8), 'H9_16': slice(8, 16), 'H17_32': slice(16, 32)}
STAGE_INDEX = {'H1_8': 1, 'H9_16': 2, 'H17_32': 3}
METRICS = (
    'H1_8_MAE', 'H9_16_MAE', 'H17_32_PSD形状PCC', 'FC64_PCC',
    '采样_H17_32_PSD形状PCC', '采样_FC64_PCC', '采样_dFC变异性比',
    'NLL', 'ES', 'VS',
)
CONDITIONS = ('完整', '仅CPM', '仅振荡', '仅对角_L置零', '关闭复振子_omega置零', '关闭AR1_rho置零')
SHARE_COLORS = {'CPM': '#7F9FCB', '基础振荡': '#F4665B', '门控': '#E3B23C'}
PROTOCOL = {
    '版本': 3, '方案': OFFICIAL_NAME, 'seed': 2024, 'sample_seed': DEFAULT_SAMPLE_SEED, 'num_samples': 24,
    '权重': '正式概率方案 HC/MDD 权重分别作用于 HC/MDD 目标队列，共 4 单元',
    '数据': '独立 test；每人 8 个固定完整 K64/H32 锚点；K=64 TR，H=32 TR，TR=2 s',
    '条件口径': '仅共享人口学（Sex/Age/education）；来源权重冻结 schema 与统计量，缺失字段保持缺失',
    '分解空间': 'RevIN 归一化空间；pred = alpha*cpm + (1-alpha)*osc + gate*osc',
    '份额': '逐锚点逐 ROI 逐时距的绝对贡献占比',
    '消融': 'CPM 项置零、振荡项置零、L=0 仅对角协方差、omega_z=0 关闭复振子旋转、rho_z=rho_u=omega_z=0 关闭 AR(1)',
    '验收': '重建误差中位数 < 1e-4；CPM 份额 H1–8 的 8 锚点 ICC(2,1) 中位数 ≥ 0.5',
    '证据等级': '模型内路径与概率头消融；不是真实神经机制或治疗因果',
}


# ----------------------------------------------------------------------------
# 计算
# ----------------------------------------------------------------------------
def unit_key(model, source, target):
    return f'{model}｜{source}权重→{target}'


def metric_vector(pred, cpm_only, osc_only, L, sigma, rho_z, rho_u, history_tail, target, mask, anchor, omega_z=None):
    """每个条件十个指标，返回 [B, 6 条件, 10 指标]。"""
    oz = torch.zeros_like(rho_z) if omega_z is None else omega_z
    zero_L = torch.zeros_like(L)
    zero_rz = torch.zeros_like(rho_z)
    zero_ru = torch.zeros_like(rho_u)
    zero_oz = torch.zeros_like(oz)
    specs = (
        (pred, L, sigma, rho_z, rho_u, oz),
        (cpm_only, L, sigma, rho_z, rho_u, oz),
        (osc_only, L, sigma, rho_z, rho_u, oz),
        (pred, zero_L, sigma, rho_z, rho_u, oz),
        (pred, L, sigma, rho_z, rho_u, zero_oz),
        (pred, L, sigma, zero_rz, zero_ru, zero_oz),
    )
    values = []
    for mu_c, L_c, sig_c, rz_c, ru_c, oz_c in specs:
        stage = h32_stage_metrics(mu_c, target, mask, anchor)
        net = network_spectral_metrics(mu_c, target, mask, history_tail)
        nll_bh, _ = low_rank_gaussian_nll_per_horizon(mu_c, target, L_c, sig_c, per_dim=True)
        samples = reparameterized_complex_ar1_sample(
            mu_c, L_c, sig_c, rz_c, ru_c, oz_c, num_samples=24, seed=DEFAULT_SAMPLE_SEED
        )
        samp_net = sample_long_horizon_metrics(samples, target, mask, history_tail)
        es_bh = energy_score_per_horizon(samples, target)
        _, _, vs_sp_bh, vs_tp_b = variogram_score_components(samples, target, mask=mask, p=0.5)
        vs_b = 0.5 * (vs_sp_bh.mean(-1) + vs_tp_b)
        values.append(torch.stack([
            stage['mae'][:, STAGE_INDEX['H1_8']],
            stage['mae'][:, STAGE_INDEX['H9_16']],
            stage['psd_shape_pcc'][:, STAGE_INDEX['H17_32']],
            net['fc64_pcc'],
            samp_net['sample_psd_shape_pcc_h17_32'],
            samp_net['sample_fc64_pcc'],
            samp_net['sample_dfc_variability_ratio'],
            nll_bh.mean(-1),
            es_bh.mean(-1),
            vs_b,
        ], -1))
    return torch.stack(values, 1)


def anchor_blocks(anchor_subjects):
    """把同一批内每人 8 个连续锚点分组；不完整锚点直接报错。"""
    subjects, blocks = [], []
    for index, subject in enumerate(anchor_subjects):
        if not subjects or subjects[-1] != subject:
            subjects.append(subject)
            blocks.append([])
        blocks[-1].append(index)
    if len(set(subjects)) != len(subjects):
        raise ValueError('同一被试的锚点在本批内不连续')
    if any(len(block) != 8 for block in blocks):
        raise ValueError('每名被试必须恰好 8 个锚点，且不跨批')
    return subjects, np.asarray(blocks)


def collect_unit(model, source_identity, source_args, source_bundle, target, loader,
                 owner, target_args, target_bundle, ns):
    folder = (ns.out_dir / '中间产物/路径分解'
              / f'{source_identity["模型"]}_权重{source_identity["队列"]}_目标{target}')
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {**PROTOCOL, '来源权重': source_identity, '目标队列': target,
                '目标划分哈希': target_bundle['split_hash'],
                '目标条件表SHA256': owner.base_dataset.condition_table.merged_sha256,
                '图谱SHA256': file_sha256(Path(target_args.data_root) / 'AAL116.xlsx'),
                '代码SHA256': file_sha256(Path(__file__)),
                'batch_size': ns.batch_size, '设备': ns.device}
    check_metadata(folder / '身份.json', protocol)
    stats = ConditionStats.from_dict(schema_for(source_args.condition_group),
                                     source_bundle['stats'])
    device = torch.device(ns.device)
    started = time.monotonic()
    for number, batch in enumerate(loader):
        path = folder / f'批次_{number:04d}.npz'
        anchor_subjects = np.asarray(batch['subj_id'], str)
        cutoff = batch['cutoff'].numpy()
        if path.exists():
            saved = load_npz(path)
            if (not np.array_equal(saved['anchor_subjects'], anchor_subjects)
                    or not np.array_equal(saved['cutoff'], cutoff)):
                raise ValueError('路径分解断点与固定锚点不一致')
            continue
        x, target_future, mask, anchor, _ = forecast_batch(batch, device)
        if not torch.all(mask > 0):
            raise ValueError('路径分解需要完整 K64/H32 窗口')
        condition = mapped_condition(batch['subj_id'], owner.base_dataset.condition_table,
                                     stats, VIEW, ns.device)
        with torch.no_grad():
            pred, terms, reconstructed, revin_stats, aux = prediction_path_terms(
                model, x, condition)
            cpm_only = denormalize_path(model, terms[0], revin_stats)
            osc_only = denormalize_path(model, terms[1] + terms[2], revin_stats)
        share = torch.stack([term.abs() for term in terms], -1)
        share = share / share.sum(-1, keepdim=True).clamp_min(1e-12)
        share = share.float().cpu().numpy()
        gate = aux['oscillation_gate'].mean(-1).float().cpu().numpy()
        metrics = metric_vector(
            pred, cpm_only, osc_only,
            aux['L'], aux['sigma'], aux['rho_z'], aux['rho_u'],
            x[:, :, 0, -32:], target_future, mask, anchor,
            omega_z=aux.get('omega_z'),
        ).cpu().numpy()
        reconstruction = (reconstructed - pred).abs()
        subjects, blocks = anchor_blocks(anchor_subjects)
        share_subject = np.stack([share[index].mean(0) for index in blocks])
        metrics_subject = np.stack([metrics[index].mean(0) for index in blocks])
        data = {
            'share_subject': share_subject.astype(np.float32),
            'metrics_subject': metrics_subject.astype(np.float32),
            'gate_subject': np.stack([gate[index].mean() for index in blocks]).astype(np.float32),
            'recon_max': reconstruction.amax((1, 2)).cpu().numpy().astype(np.float32),
            'recon_mean': reconstruction.mean((1, 2)).cpu().numpy().astype(np.float32),
            'n_anchors': np.asarray([len(index) for index in blocks]),
            'anchor_subjects': anchor_subjects, 'subjects': np.asarray(subjects, str),
            'cutoff': cutoff,
        }
        for stage, sl in STAGE_SLICE.items():
            anchor_share = share[..., sl, :].mean(2)        # [B, F, 3]
            for j, name in enumerate(SHARES):
                data[f'icc_{j}_{stage}'] = np.stack(
                    [anchor_share[index][..., j].astype(np.float32) for index in blocks])
        save_npz(path, **data)
        if number % 8 == 0 or number == len(loader) - 1:
            print(f'[{folder.name}] {number+1}/{len(loader)}，'
                  f'{time.monotonic()-started:.1f}s', flush=True)
        if ns.limit_batches and number + 1 >= ns.limit_batches:
            break
    limited = bool(ns.limit_batches and ns.limit_batches < len(loader))
    dump(folder / '完成.json', {'批次数': min(len(loader), ns.limit_batches or len(loader)),
                                '锚点数': len(loader.dataset),
                                '状态': '冒烟（未完成全量）' if limited else '完成'})
    return folder


def aggregate_unit(folder, ns, target_args, target_bundle, atlas):
    summary_path = folder / '汇总.npz'
    if summary_path.exists():
        return
    files = sorted(folder.glob('批次_*.npz'))
    if not files:
        raise ValueError(f'没有可汇总的批次：{folder}')
    chunks = defaultdict(list)
    seen = set()
    anchor_count = 0
    for path in files:
        data = load_npz(path)
        subjects = data['subjects'].tolist()
        if seen & set(subjects):
            raise ValueError('同一被试跨批出现，不能直接拼接')
        seen.update(subjects)
        anchor_count += int(data['n_anchors'].sum())
        for key in ('share_subject', 'metrics_subject', 'gate_subject', 'recon_max',
                    'recon_mean', 'n_anchors', 'subjects', 'cutoff'):
            chunks[key].append(data[key])
        for stage in STAGES:
            for j in range(len(SHARES)):
                chunks[f'icc_{j}_{stage}'].append(data[f'icc_{j}_{stage}'])
    merged = {key: np.concatenate(value) for key, value in chunks.items()}
    subjects = merged['subjects']
    if len(np.unique(subjects)) != len(subjects):
        raise ValueError('被试编号重复')
    share = merged['share_subject'].astype(np.float64)          # [n, F, H, 3]
    n = len(share)
    horizon_subject = share.mean(1)                             # [n, H, 3]
    roi_share = share.mean(0)                                   # [F, H, 3]
    stage_share = np.stack([roi_share[..., sl, :].mean(1) for sl in STAGE_SLICE.values()], 1)
    networks = atlas['对应网络'].to_numpy()
    network_names = ('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN')
    network_share = np.stack([
        np.stack([stage_share[networks == name, s].mean(0)
                  for s in range(len(STAGES))], 0)
        for name in network_names])
    metrics = merged['metrics_subject'].astype(np.float64).reshape(n, len(CONDITIONS), len(METRICS))
    icc = np.stack([np.stack([icc_absolute(merged[f'icc_{j}_{stage}'])
                              for j in range(len(SHARES))])
                    for stage in STAGES])                   # [2, 3, F]
    save_npz(summary_path,
             subjects=subjects,
             share_subject=share.astype(np.float32),
             metrics_subject=metrics.astype(np.float32),
             gate_subject=merged['gate_subject'].astype(np.float64),
             horizon_share_mean=horizon_subject.mean(0).astype(np.float64),
             horizon_share_sem=(horizon_subject.std(0, ddof=1)
                                / np.sqrt(n)).astype(np.float64),
             roi_share=roi_share.astype(np.float64),
             stage_share=stage_share.astype(np.float64),
             network_share=network_share.astype(np.float64),
             network_names=np.asarray(network_names, str),
             metrics_mean=metrics.mean(0).astype(np.float64),
             icc=icc.astype(np.float64),
             alpha=np.asarray([1.0 - 0.8 / (1.0 + np.exp(-(h / 32 - 0.4) * 10))
                               for h in range(1, 33)]),
             n_anchors=np.asarray([anchor_count]),
             n_subjects=np.asarray([n]),
             recon_max=merged['recon_max'].astype(np.float64),
             recon_mean=merged['recon_mean'].astype(np.float64))
    dump(folder / '汇总完成.json', {'被试数': n, '锚点数': anchor_count,
                                   '目标划分哈希': target_bundle['split_hash'],
                                   '目标数据根': target_args.data_root})


# ----------------------------------------------------------------------------
# 表格
# ----------------------------------------------------------------------------
def unit_folders(ns):
    root = ns.out_dir / '中间产物/路径分解'
    return sorted(path for path in root.glob('*_权重*_目标*') if (path / '汇总.npz').exists())


def read_unit(folder):
    identity = json.loads((folder / '身份.json').read_text(encoding='utf-8'))
    source = identity['来源权重']
    label = unit_key(source['模型'], source['队列'], identity['目标队列'])
    return label, source, identity, load_npz(folder / '汇总.npz')


def global_share_icc(folder, stage, share_index=0):
    """全脑 ROI 均值份额的 8 锚点 ICC；仅作补充口径，不替代逐 ROI 验收。"""
    cubes = [np.load(path)[f'icc_{share_index}_{stage}']
             for path in sorted(folder.glob('批次_*.npz'))]
    values = np.concatenate(cubes).mean(-1)[:, :, None]
    return float(icc_absolute(values)[0])


def write_tables(ns, atlas):
    rows_horizon, rows_roi, rows_network, rows_summary, rows_ablation, rows_accept = (
        [], [], [], [], [], [])
    names = atlas['中文名称'].fillna(atlas['micro命名']).to_numpy()
    networks = atlas['对应网络'].to_numpy()
    for folder in unit_folders(ns):
        label, source, identity, data = read_unit(folder)
        alpha = data['alpha']
        for h in range(32):
            row = {'来源权重': source['队列'], '目标队列': identity['目标队列'],
                   '时距': f'H{h+1}', 'alpha': alpha[h]}
            row.update({f'{name}份额': data['horizon_share_mean'][h, j]
                        for j, name in enumerate(SHARES)})
            rows_horizon.append(row)
        for s, stage in enumerate(STAGES):
            for roi in range(116):
                row = {'来源权重': source['队列'], '目标队列': identity['目标队列'],
                       '阶段': stage.replace('_', '–'), 'ROI序号': roi + 1,
                       '中文名称': names[roi], '网络': networks[roi]}
                row.update({f'{name}份额': data['stage_share'][roi, s, j]
                            for j, name in enumerate(SHARES)})
                rows_roi.append(row)
            for k, network in enumerate(data['network_names']):
                row = {'来源权重': source['队列'], '目标队列': identity['目标队列'],
                       '阶段': stage.replace('_', '–'), '网络': network}
                row.update({f'{name}份额': data['network_share'][k, s, j]
                            for j, name in enumerate(SHARES)})
                rows_network.append(row)
            row = {'来源权重': source['队列'], '目标队列': identity['目标队列'],
                   '阶段': stage.replace('_', '–'), '被试数': int(data['n_subjects'][0]),
                   '锚点数': int(data['n_anchors'][0]),
                   '门控均值': data['gate_subject'].mean(), 'alpha均值': alpha[STAGE_SLICE[stage]].mean()}
            row.update({f'{name}份额': data['stage_share'][:, s, j].mean()
                        for j, name in enumerate(SHARES)})
            rows_summary.append(row)
        full = data['metrics_mean'][0]
        for c, condition in enumerate(CONDITIONS):
            values = data['metrics_mean'][c]
            row = {'来源权重': source['队列'], '目标队列': identity['目标队列'],
                   '路径口径': condition}
            for m, metric in enumerate(METRICS):
                row[metric] = values[m]
                row[f'Δ{metric}'] = values[m] - full[m]
            rows_ablation.append(row)
        reconstruction = data['recon_max']
        cpm_icc = data['icc'][0, 0]
        row = {'来源权重': source['队列'], '目标队列': identity['目标队列'],
               '重建误差中位数': np.nanmedian(reconstruction),
               '重建误差95分位': np.nanpercentile(reconstruction, 95),
               '重建误差最大值': np.nanmax(reconstruction),
               'CPM份额ICC中位数_H1–8': np.nanmedian(cpm_icc),
               'CPM份额ICC≥0.5比例_H1–8': np.mean(cpm_icc >= .5),
               '全脑CPM份额ICC_H1–8': global_share_icc(folder, 'H1_8'),
               '全脑CPM份额ICC_H17–32': global_share_icc(folder, 'H17_32')}
        for i, stage in enumerate(STAGES):
            for j, name in enumerate(SHARES):
                row[f'{name}份额ICC中位数_{stage.replace("_", "–")}'] = np.nanmedian(data['icc'][i, j])
        row['是否通过'] = bool(np.nanmedian(reconstruction) < 1e-4
                             and np.nanmedian(cpm_icc) >= .5)
        rows_accept.append(row)
    table = ns.out_dir / '表格'
    table.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows_horizon)
    frame.to_csv(table / '路径份额_逐时距.csv', index=False, encoding='utf-8-sig')
    frame = pd.DataFrame(rows_roi)
    frame.to_csv(table / '路径份额_脑区.csv', index=False, encoding='utf-8-sig')
    frame = pd.DataFrame(rows_network)
    frame.to_csv(table / '路径份额_网络.csv', index=False, encoding='utf-8-sig')
    frame = pd.DataFrame(rows_summary)
    frame.to_csv(table / '路径份额_汇总.csv', index=False, encoding='utf-8-sig')
    frame = pd.DataFrame(rows_ablation)
    frame.to_csv(table / '路径消融_指标.csv', index=False, encoding='utf-8-sig')
    frame = pd.DataFrame(rows_accept)
    frame.to_csv(table / '路径分解_验收.csv', index=False, encoding='utf-8-sig')


# ----------------------------------------------------------------------------
# 图件
# ----------------------------------------------------------------------------
def configure_fonts():
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['AR PL UMing CN']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['font.size'] = 8.5
    plt.rcParams['axes.linewidth'] = .8
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['xtick.direction'] = 'out'
    plt.rcParams['ytick.direction'] = 'out'
    plt.rcParams['xtick.major.width'] = .8
    plt.rcParams['ytick.major.width'] = .8
    plt.rcParams['legend.frameon'] = False
    plt.rcParams['savefig.dpi'] = 300


def style_axis(ax, grid_axis='y'):
    if grid_axis:
        ax.grid(axis=grid_axis, color='#DCDCDC', lw=.5, alpha=.75)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8, length=3, width=.7)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'[图] {path}', flush=True)


def figure_horizon(ns, units, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), sharex=True, sharey=True)
    x = np.arange(1, 33)
    for ax, (label, source, identity, data) in zip(axes.ravel(), units):
        values = data['horizon_share_mean']
        ax.axvspan(1, 8, color='#F3F3F3', lw=0, zorder=0)
        ax.stackplot(x, values[:, 0], values[:, 1], values[:, 2],
                     colors=[SHARE_COLORS[name] for name in SHARES],
                     labels=SHARES, lw=0, alpha=.92)
        ax.set_xlim(1, 32)
        ax.set_ylim(0, 1)
        ax.set_xticks([1, 8, 16, 24, 32])
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_title(label, loc='left', fontsize=8.8, fontweight='bold', pad=5)
        style_axis(ax, grid_axis=None)
    for ax in axes[1]:
        ax.set_xlabel('预测时距 H（TR，1 TR = 2 s）')
    for ax in axes[:, 0]:
        ax.set_ylabel('绝对贡献占比')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.02),
               fontsize=8, handlelength=1.4)
    save(fig, out_dir / '图1_预测路径份额随时距变化.pdf')


def figure_roi(ns, units, atlas, out_dir):
    order = [index for name in ('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN')
             for index in np.where(atlas['对应网络'].to_numpy() == name)[0]]
    networks = atlas['对应网络'].to_numpy()[order]
    edges = [0] + list(np.cumsum([np.sum(networks == name)
                                  for name in ('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN')]))
    ticks = [(edges[i] + edges[i + 1] - 1) / 2 for i in range(7)]
    matrices = {}
    for stage in STAGES:
        matrices[stage] = np.stack([data['stage_share'][order, STAGES.index(stage), 0]
                                    for _, _, _, data in units], 1)
    limit = max(np.abs(matrices[stage] - matrices[stage].mean(0, keepdims=True)).max()
                for stage in STAGES)
    fig, axes = plt.subplots(1, len(STAGES), figsize=(9.6, 7.3), sharey=True)
    for ax, (letter, stage) in zip(axes, zip('abc', STAGES)):
        matrix = matrices[stage]
        deviation = (matrix - matrix.mean(0, keepdims=True)) * 100
        image = ax.imshow(deviation, aspect='auto', cmap='RdBu_r', vmin=-limit * 100,
                          vmax=limit * 100, interpolation='nearest')
        ax.set_xticks(range(len(units)))
        ax.set_xticklabels([f'{source["队列"]}→{identity["目标队列"]}'
                            for _, source, identity, _ in units], rotation=32, ha='right',
                           fontsize=7.5)
        ax.set_yticks(ticks)
        ax.set_yticklabels(('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN'), fontsize=7.5)
        ax.set_title(f'({letter}) {stage.replace("_", "–")}｜绝对份额 '
                     f'{matrix.min():.3f}–{matrix.max():.3f}', loc='left',
                     fontsize=8.8, fontweight='bold', pad=6)
        for edge in edges[1:-1]:
            ax.axhline(edge - .5, color='white', lw=.8)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    cax = fig.add_axes([.915, .18, .018, .66])
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label('CPM 份额 - 单元均值（百分点）', fontsize=8)
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    cbar.ax.tick_params(labelsize=7.5)
    cbar.outline.set_linewidth(.6)
    fig.subplots_adjust(left=.09, right=.88, top=.94, bottom=.10, wspace=.08)
    fig.savefig(out_dir / '图2_脑区CPM路径份额_HC_MDD.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'[图] {out_dir / "图2_脑区CPM路径份额_HC_MDD.pdf"}', flush=True)


def figure_ablation(ns, units, out_dir):
    labels = [f'{source["队列"]}权重\n→{identity["目标队列"]}' for _, source, identity, _ in units]
    x = np.arange(len(units))
    styles = {
        '完整': ('o', '#333333', -.22),
        '仅CPM': ('s', SHARE_COLORS['CPM'], -.13),
        '仅振荡': ('^', SHARE_COLORS['基础振荡'], -.04),
        '仅对角_L置零': ('D', '#9B7FBF', .05),
        '关闭复振子_omega置零': ('v', '#E3B23C', .14),
        '关闭AR1_rho置零': ('P', '#6FAE7E', .23),
    }
    panels = [
        ('H1_8_MAE', '(a) 短程 H1–8 误差', 'MAE（越低越好）'),
        ('采样_H17_32_PSD形状PCC', '(b) 长程采样 PSD 保真', '采样 PSD 形状 PCC'),
        ('采样_FC64_PCC', '(c) 长程采样 FC64 保真', '采样 FC64 PCC'),
        ('NLL', '(d) 精确高斯负对数似然', 'NLL（越低越好）'),
        ('ES', '(e) 系综能量分数', 'Energy Score（越低越好）'),
        ('VS', '(f) 时空变异函数分数', 'Variogram Score（越低越好）'),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.8))
    for ax, (metric_name, title, ylabel) in zip(axes.ravel(), panels):
        m = METRICS.index(metric_name)
        values = {condition: np.asarray([data['metrics_mean'][c, m] for _, _, _, data in units])
                  for c, condition in enumerate(CONDITIONS)}
        for condition, (marker, color, offset) in styles.items():
            ax.plot(x + offset, values[condition], marker=marker, ls='none', ms=4.8,
                    mfc=color, mec='white', mew=.6, label=condition)
        for i in range(len(units)):
            for condition in ('仅CPM', '仅振荡'):
                delta = values[condition][i] - values['完整'][i]
                above = condition == '仅振荡'
                ax.annotate(f'{delta:+.3f}', (x[i] + styles[condition][2], values[condition][i]),
                            xytext=(0, 6 if above else -10),
                            textcoords='offset points',
                            ha='center', fontsize=6.0, color='#555555',
                            bbox=dict(fc='white', ec='none', alpha=.82, pad=.5))
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc='left', fontsize=8.8, fontweight='bold', pad=5)
        style_axis(ax)
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.03),
               fontsize=7.8, handletextpad=.3, columnspacing=1.1)
    save(fig, out_dir / '图3_路径消融对预测指标的影响.pdf')


def figure_icc(ns, units, out_dir):
    labels = [f'{source["队列"]}权重\n→{identity["目标队列"]}' for _, source, identity, _ in units]
    x = np.arange(len(units))
    offsets = {-1: -.18, 0: 0, 1: .18}
    fig, axes = plt.subplots(1, len(STAGES), figsize=(9.6, 3.1), sharey=True)
    for ax, (s, stage) in zip(axes, enumerate(STAGES)):
        for j, name in enumerate(SHARES):
            values = [data['icc'][s, j] for _, _, _, data in units]
            median = np.asarray([np.nanmedian(value) for value in values])
            lower = np.asarray([np.nanpercentile(value, 25) for value in values])
            upper = np.asarray([np.nanpercentile(value, 75) for value in values])
            ax.errorbar(x + offsets[j - 1], median, yerr=[median - lower, upper - median],
                        fmt='o', ms=5, color=SHARE_COLORS[name], ecolor=SHARE_COLORS[name],
                        elinewidth=1.1, capsize=2.2, label=name)
        ax.axhline(.5, color='#666666', lw=.9, ls='--')
        ax.text(.02, .52, '门槛 0.5', transform=ax.transAxes, fontsize=7, color='#666666')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylim(-.05, 1.02)
        ax.set_ylabel('ICC(2,1)' if s == 0 else '')
        ax.set_title(f'({"abc"[s]}) {stage.replace("_", "–")} 份额', loc='left',
                     fontsize=9, fontweight='bold', pad=6)
        style_axis(ax)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.04),
               fontsize=8, handletextpad=.3, columnspacing=1.2)
    save(fig, out_dir / '图4_路径份额的锚点信度.pdf')


def write_figures(ns):
    configure_fonts()
    atlas = load_analysis_atlas(Path(ns.data_root) / 'AAL116.xlsx')
    units = [read_unit(folder) for folder in unit_folders(ns)]
    if len(units) != 4:
        raise ValueError(f'绘图需要 4 个权重×队列单元，当前 {len(units)} 个')
    out_dir = ns.out_dir / '图片'
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_horizon(ns, units, out_dir)
    figure_roi(ns, units, atlas, out_dir)
    figure_ablation(ns, units, out_dir)
    figure_icc(ns, units, out_dir)


# ----------------------------------------------------------------------------
# 入口
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
    parser.add_argument('--source_cohorts', nargs='+', choices=list(ROLES), default=list(ROLES))
    parser.add_argument('--target_cohorts', nargs='+', choices=list(ROLES), default=list(ROLES))
    parser.add_argument('--data_root', default=str(default_data_root()))
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--stage', choices=['compute', 'tables', 'figures', 'all'], default='all')
    parser.add_argument('--limit_batches', type=int, default=None,
                        help='仅处理前 N 个批次；用于冒烟，勿用于正式产物')
    ns = parser.parse_args()
    if ns.batch_size < 8 or ns.batch_size % 8:
        raise ValueError('batch_size 必须是 8 的正整数倍')
    ns.out_dir = ns.out_dir.resolve()
    for name in ('中间产物', '说明', '图片', '表格'):
        (ns.out_dir / name).mkdir(parents=True, exist_ok=True)
    if ns.stage in ('compute', 'all'):
        atlas = load_analysis_atlas(Path(ns.data_root) / 'AAL116.xlsx')
        for name in ns.models:
            for target in ns.target_cohorts:
                set_seed(2024)
                loader, _, owner, target_args, target_bundle = registered_target_loader(
                    name, target, 'test', ns.batch_size, data_root=ns.data_root)
                for source in ns.source_cohorts:
                    set_seed(2024)
                    model, source_args, source_bundle, identity = load_registered(
                        name, source, ns.device, ns.batch_size, data_root=ns.data_root)
                    folder = collect_unit(model, identity, source_args, source_bundle, target,
                                          loader, owner, target_args, target_bundle, ns)
                    if not ns.limit_batches:
                        aggregate_unit(folder, ns, target_args, target_bundle, atlas)
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                del loader, owner
    if ns.stage in ('tables', 'all'):
        atlas = load_analysis_atlas(Path(ns.data_root) / 'AAL116.xlsx')
        write_tables(ns, atlas)
    if ns.stage in ('figures', 'all'):
        write_figures(ns)


if __name__ == '__main__':
    main()
