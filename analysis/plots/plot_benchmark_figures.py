# coding=utf-8
"""Generate publication-grade Chinese PDF figures for unified benchmark, normative audit, and multiseed replication.

Visual style follows plot-is-all-you-need gallery card `model-results-panel`:
  palette: #27348b (deep blue), #7b5fb8 (purple), #b5121b (deep red),
           #3b4899 (royal blue), #b8637e (muted rose), #64748b (neutral slate).
Only .pdf files are saved (per project convention), inside each section's 图片/ directory.
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-benchmark-fig-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_RESULTS_DIR = ROOT / 'results/NeuroTwin_V9_最终验证'

MODEL_COLORS = {
    'V8': '#64748b',
    'A-E1': '#3b4899',
    'A-E3': '#7b5fb8',
    'A-E3-Cal': '#b5121b',
    'G-E6': '#b8637e',
}
MODEL_ORDER = ['V8', 'A-E1', 'A-E3', 'A-E3-Cal', 'G-E6']


def _configure_fonts() -> None:
    for p in (
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/arphic/uming.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
    ):
        if Path(p).is_file():
            try:
                font_manager.fontManager.addfont(p)
            except Exception:
                pass
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'AR PL UMing CN', 'WenQuanYi Zen Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.linewidth'] = 0.8


def make_benchmark_figures() -> None:
    tdir = BENCHMARK_RESULTS_DIR / '统一性能评估/表格'
    fdir = BENCHMARK_RESULTS_DIR / '统一性能评估/图片'
    fdir.mkdir(parents=True, exist_ok=True)

    df_hc = pd.read_csv(tdir / '核心八指标主表_HC.csv').set_index('模型').reindex(MODEL_ORDER)
    df_md = pd.read_csv(tdir / '核心八指标主表_MDD.csv').set_index('模型').reindex(MODEL_ORDER)

    # Fig 1: Core 8 metrics (2x4 grid, HC vs MDD grouped bars)
    metrics = [
        ('MAE ↓', 'MAE (↓)'),
        ('RMSE ↓', 'RMSE (↓)'),
        ('Temporal PCC ↑', 'Temporal PCC (↑)'),
        ('Mean FC64 PCC ↑', 'Mean FC64 PCC (↑)'),
        ('Sample PSD PCC (H1-32) ↑', 'Sample PSD PCC H1–32 (↑)'),
        ('CRPS ↓', 'CRPS (↓)'),
        ('Energy Score ↓', 'Energy Score (↓)'),
        ('Variogram Score ↓', 'Variogram Score (↓)'),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.6))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.87, bottom=0.11, wspace=0.28, hspace=0.36)
    fig.suptitle('NeuroTwin V9 (A-E3-Cal) 核心八指标统一测试集对比（HC 218 / MDD 251，S=24）', fontsize=13.5, fontweight='bold')

    x = np.arange(len(MODEL_ORDER))
    w = 0.36
    for idx, (col, title) in enumerate(metrics):
        ax = axes[idx // 4, idx % 4]
        vh = df_hc[col].to_numpy(float)
        vm = df_md[col].to_numpy(float)
        bh = ax.bar(x - w / 2, vh, width=w, color='#27348b', edgecolor='white', linewidth=0.5, label='HC (N=218)')
        bm = ax.bar(x + w / 2, vm, width=w, color='#b5121b', alpha=0.85, edgecolor='white', linewidth=0.5, label='MDD (N=251)')
        # Zoom y-axis tightly around data range for readability while preserving visual honesty
        vals = np.concatenate([vh, vm])
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        pad = max((vmax - vmin) * 0.32, 1e-4)
        ax.set_ylim(vmin - pad * 0.55, vmax + pad * 0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(MODEL_ORDER, rotation=22, ha='right', fontsize=8.5)
        ax.set_title(f'({chr(97 + idx)}) {title}', loc='left', fontsize=10, fontweight='bold')
        ax.grid(axis='y', color='#d8dde6', linewidth=0.55, alpha=0.8)
        ax.set_axisbelow(True)
        # Highlight A-E3-Cal x-tick
        ax.get_xticklabels()[3].set_fontweight('bold')
        ax.get_xticklabels()[3].set_color('#b5121b')
        if idx == 0:
            ax.legend(fontsize=8, loc='upper right', frameon=True, framealpha=0.9)
    fig.savefig(fdir / '图1_五模型核心八指标对比.pdf', format='pdf', bbox_inches='tight')
    plt.close(fig)

    # Fig 2: Dynamics diagnostics (2x3 grid: G_k profiles, ACF1, far PSD, Slow-4/5, PLS_heldout, Sample FC64 vs N_eff)
    dh = pd.read_csv(tdir / '专项动力学诊断_HC.csv').set_index('模型').reindex(MODEL_ORDER)
    dm = pd.read_csv(tdir / '专项动力学诊断_MDD.csv').set_index('模型').reindex(MODEL_ORDER)
    lags = [1, 2, 3, 4, 5, 8]
    lag_cols = [f'G_{l}' for l in lags]

    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.2))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.10, wspace=0.27, hspace=0.35)
    fig.suptitle('专项动力学诊断：多滞后时间依赖增益、频谱保真与残差连续性', fontsize=13.5, fontweight='bold')

    # (a) HC G_k
    ax = axes[0, 0]
    for m in MODEL_ORDER:
        lw = 2.4 if m == 'A-E3-Cal' else 1.5
        ax.plot(range(len(lags)), dh.loc[m, lag_cols].to_numpy(float), marker='o', markersize=4.5,
                linewidth=lw, color=MODEL_COLORS[m], label=m)
    ax.axhline(0.0, color='#111111', linestyle='--', linewidth=0.9)
    ax.set_xticks(range(len(lags)))
    ax.set_xticklabels([f'lag {l}' for l in lags], fontsize=8.5)
    ax.set_ylabel('时间依赖增益 G_k (↑)')
    ax.set_title('(a) HC 多滞后依赖增益', loc='left', fontsize=10, fontweight='bold')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, ncol=2, frameon=True)

    # (b) MDD G_k
    ax = axes[0, 1]
    for m in MODEL_ORDER:
        lw = 2.4 if m == 'A-E3-Cal' else 1.5
        ax.plot(range(len(lags)), dm.loc[m, lag_cols].to_numpy(float), marker='o', markersize=4.5,
                linewidth=lw, color=MODEL_COLORS[m], label=m)
    ax.axhline(0.0, color='#111111', linestyle='--', linewidth=0.9)
    ax.set_xticks(range(len(lags)))
    ax.set_xticklabels([f'lag {l}' for l in lags], fontsize=8.5)
    ax.set_ylabel('时间依赖增益 G_k (↑)')
    ax.set_title('(b) MDD 多滞后依赖增益', loc='left', fontsize=10, fontweight='bold')
    ax.grid(alpha=0.25)

    # (c) Residual ACF1 error
    diag_panels = [
        (0, 2, 'residual_acf1_error', '残差 ACF1 误差 (↓)', '(c) 时间连续性: 残差 ACF1 误差'),
        (1, 0, 'sample_psd_pcc_h17_32', '远期 PSD PCC H17–32 (↑)', '(d) 远期频谱: 采样 PSD H17–32'),
        (1, 1, 'pls_heldout', 'PLS_heldout (↓)', '(e) 留出 lag 联合概率评分'),
        (1, 2, 'sample_band_slow4_error', 'Slow-4 相对功率误差 (↓)', '(f) Slow-4 频带保真'),
    ]
    for ri, ci, col, yl, title in diag_panels:
        ax = axes[ri, ci]
        ax.bar(x - w / 2, dh[col].to_numpy(float), width=w, color='#27348b', edgecolor='white', linewidth=0.5, label='HC')
        ax.bar(x + w / 2, dm[col].to_numpy(float), width=w, color='#b5121b', alpha=0.85, edgecolor='white', linewidth=0.5, label='MDD')
        ax.set_xticks(x)
        ax.set_xticklabels(MODEL_ORDER, rotation=22, ha='right', fontsize=8.5)
        ax.get_xticklabels()[3].set_fontweight('bold')
        ax.get_xticklabels()[3].set_color('#b5121b')
        ax.set_ylabel(yl)
        ax.set_title(title, loc='left', fontsize=10, fontweight='bold')
        ax.grid(axis='y', alpha=0.25)
        ax.set_axisbelow(True)
        if ri == 0 and ci == 2:
            ax.legend(fontsize=8, frameon=True)
    fig.savefig(fdir / '图2_五模型专项动力学诊断.pdf', format='pdf', bbox_inches='tight')
    plt.close(fig)


def make_normative_figures() -> None:
    tdir = BENCHMARK_RESULTS_DIR / '机制与可解释性分析/表格'
    fdir = BENCHMARK_RESULTS_DIR / '机制与可解释性分析/图片'
    fdir.mkdir(parents=True, exist_ok=True)

    dev_path = tdir / 'Q3_常模偏离校准前后对比_含FDR.csv'
    if not dev_path.is_file():
        return
    dev = pd.read_csv(dev_path)
    metrics_order = ['lag2 ΔPLS', 'OscFreq M6', 'OscFreq M2', 'OscFreq M3', 'lag1 ΔPLS', 'DMN SVR', 'OscRho 均值']
    e3 = dev[dev['模型'] == 'A-E3'].set_index('指标').reindex(metrics_order)
    cal = dev[dev['模型'] == 'A-E3-Cal'].set_index('指标').reindex(metrics_order)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.84, bottom=0.15, wspace=0.30)
    fig.suptitle('Q3 MDD 健康常模偏离复核：A-E3 与 A-E3-Cal（统一 HC-train 常模，含 BH-FDR）', fontsize=12.5, fontweight='bold')

    y = np.arange(len(metrics_order))[::-1]
    h = 0.34
    # (a) Partial r
    ax = axes[0]
    ax.barh(y + h / 2, e3['偏相关r'].to_numpy(float), height=h, color='#7b5fb8', edgecolor='white', label='A-E3')
    ax.barh(y - h / 2, cal['偏相关r'].to_numpy(float), height=h, color='#b5121b', edgecolor='white', label='A-E3-Cal')
    ax.axvline(0.0, color='#111111', linestyle='--', linewidth=0.9)
    for yi, m in zip(y, metrics_order):
        r = float(cal.loc[m, '偏相关r'])
        q = float(cal.loc[m, 'q_perm_7'])
        tag = f'q={q:.3f}' if q >= 0.001 else f'q={q:.1e}'
        ha = 'left' if r >= 0 else 'right'
        off = 0.006 if r >= 0 else -0.006
        ax.text(r + off, yi - h / 2, tag, va='center', ha=ha, fontsize=7.6, color='#222222')
    ax.set_yticks(y)
    ax.set_yticklabels(metrics_order, fontsize=9)
    ax.set_xlim(-0.18, 0.25)
    ax.set_xlabel('协变量控制后偏相关 r (MDD vs HC)')
    ax.set_title('(a) 组间偏相关效应量与 7 检验族 FDR', loc='left', fontsize=10, fontweight='bold')
    ax.grid(axis='x', alpha=0.25)
    ax.legend(fontsize=8.5, loc='lower right', frameon=True)

    # (b) 8-anchor ICC(2,1) in HC vs MDD for A-E3-Cal
    ax = axes[1]
    ax.barh(y + h / 2, cal['HC_ICC'].to_numpy(float), height=h, color='#27348b', edgecolor='white', label='HC ICC(2,1)')
    ax.barh(y - h / 2, cal['MDD_ICC'].to_numpy(float), height=h, color='#b8637e', edgecolor='white', label='MDD ICC(2,1)')
    ax.axvline(0.5, color='#111111', linestyle='--', linewidth=0.9, label='ICC=0.5 阈值')
    ax.set_yticks(y)
    ax.set_yticklabels(metrics_order, fontsize=9)
    ax.set_xlim(0.0, 1.02)
    ax.set_xlabel('8 锚点组内相关系数 ICC(2,1)')
    ax.set_title('(b) A-E3-Cal 常模偏离特征跨锚点信度', loc='left', fontsize=10, fontweight='bold')
    ax.grid(axis='x', alpha=0.25)
    ax.legend(fontsize=8.2, loc='lower right', frameon=True)

    fig.savefig(fdir / '图1_Q3常模偏离校准前后与FDR复核.pdf', format='pdf', bbox_inches='tight')
    plt.close(fig)


def make_multiseed_figures() -> None:
    tdir = BENCHMARK_RESULTS_DIR / '多随机种子验证/表格'
    if not (tdir / '三种子核心八指标_HC.csv').is_file():
        return
    fdir = BENCHMARK_RESULTS_DIR / '多随机种子验证/图片'
    fdir.mkdir(parents=True, exist_ok=True)
    hc = pd.read_csv(tdir / '三种子核心八指标_HC.csv').set_index('指标')
    md = pd.read_csv(tdir / '三种子核心八指标_MDD.csv').set_index('指标')
    show = ['mae_h1_32', 'rmse_h1_32', 'temporal_pcc_h1_32', 'mean_fc64_pcc',
            'sample_psd_pcc_h1_32', 'crps', 'energy_score', 'variogram_score']
    labels = ['MAE', 'RMSE', 'Temporal PCC', 'Mean FC64', 'Sample PSD', 'CRPS', 'ES', 'VS']
    fig, axes = plt.subplots(2, 4, figsize=(14.4, 7.0))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.12, wspace=0.30, hspace=0.38)
    fig.suptitle('A-E3-Cal (NeuroTwin V9) 三随机种子稳定性复核（Seed 2024 / 2025 / 2026）', fontsize=13, fontweight='bold')
    seeds = ['Seed-0', 'Seed-1', 'Seed-2']
    sx = np.arange(3)
    for i, (k, lbl) in enumerate(zip(show, labels)):
        ax = axes[i // 4, i % 4]
        vh = [float(hc.loc[k, s]) for s in seeds]
        vm = [float(md.loc[k, s]) for s in seeds]
        ax.plot(sx, vh, marker='o', color='#27348b', linewidth=1.8, label='HC')
        ax.plot(sx, vm, marker='s', color='#b5121b', linewidth=1.8, label='MDD')
        ax.set_xticks(sx)
        ax.set_xticklabels(['2024', '2025', '2026'], fontsize=8.5)
        ax.set_title(f'({chr(97 + i)}) {lbl}', loc='left', fontsize=9.8, fontweight='bold')
        ax.grid(alpha=0.25)
        if i == 0:
            ax.legend(fontsize=8, frameon=True)
    fig.savefig(fdir / '图1_三种子核心八指标稳定性.pdf', format='pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--only',
        choices=['all', 'benchmark', 'normative', 'multiseed', 't2', 't3', 't5'],
        default='all',
        help='选择绘图子集（benchmark/normative/multiseed；兼容旧别名 t2/t3/t5）',
    )
    args = parser.parse_args()
    _configure_fonts()
    if args.only in ('all', 'benchmark', 't2'):
        make_benchmark_figures()
    if args.only in ('all', 'normative', 't3'):
        make_normative_figures()
    if args.only in ('all', 'multiseed', 't5'):
        make_multiseed_figures()
    print(f'PDF figures generated ({args.only}) -> {BENCHMARK_RESULTS_DIR}', flush=True)


if __name__ == '__main__':
    main()
