"""Reproduce test-set figure panels from frozen checkpoints and evaluation tables."""
import json
import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import periodogram
from scipy.stats import norm, gaussian_kde

from analysis import local_osc_performance_eval as ev

ROOT = Path('results/局域复振子校准性能评估')
OUT = ROOT / '图片'
COHORTS = ('HC', 'MDD')
MODEL = '局域复振子校准版'


def table(number: int, cohort: str) -> pd.DataFrame:
    return pd.read_csv(next((ROOT / '表格').glob(f'表{number}_*_{cohort}.csv')))


def dynamics(x: torch.Tensor) -> dict:
    """Average within anchor, retaining separate mean and sample tracks."""
    centered = x - x.mean(-1, keepdim=True)
    unit = torch.nn.functional.normalize(centered, dim=-1)
    return dict(
        psd=periodogram(x.cpu().numpy(), fs=0.5)[1].mean((1, 2)),
        acf=torch.stack([(unit[..., k:] * unit[..., :-k]).sum(-1).mean((1, 2)) for k in range(1, 13)], -1)
        .cpu()
        .numpy(),
        var=x.unfold(-1, 8, 1).var(-1).mean((1, 2)).cpu().numpy(),
        fc=(unit @ unit.transpose(-1, -2)).mean(1).cpu().numpy(),
    )


@torch.inference_mode()
def collect(cohort: str, data_root: str, device: torch.device) -> dict:
    protocol = json.loads((ROOT / '说明/模型身份与评估协议.json').read_text())
    specs = {row['模型']: row for row in protocol['模型身份'][cohort]}
    settings = protocol['评估协议']
    if settings['采样数'] != 24 or settings['锚点数'] != 8:
        raise ValueError('These figures require 24 draws and eight test anchors')
    result = {}
    for spec in (specs[BASE], specs[MODEL]):
        calibrated = spec['模型'] == MODEL
        path = spec['权重路径']
        if ev._sha256(path) != spec['权重SHA256']:
            raise ValueError(path)
        model, args, bundle, _ = ev._load_prob_checkpoint(path, device)
        loader, owner, split = ev._build_cohort_loader_for_ckpt(args, bundle, 'test', data_root)
        # Keep original batches and seed offsets without multiprocessing data transfer.
        loader = torch.utils.data.DataLoader(
            loader.dataset, batch_sampler=loader.batch_sampler, collate_fn=loader.collate_fn
        )
        if split != spec['split_hash']:
            raise ValueError(split)
        if calibrated:
            reference = Path(path).parents[1] / 'calibration/shared_damping_reference.json'
            if ev._sha256(reference)[:12] not in spec['校准']:
                raise ValueError(reference)
            cal = ev.load_shared_damping_reference(
                reference,
                ref_key=f'{cohort}-train',
                alpha=0.0,
                enabled=True,
                model=model,
                expected_sha256=spec['权重SHA256'],
                expected_split_hash=split,
            )
            model = ev.SharedDampingForecast(model, cal, verify_binding=False).to(device)
        model.eval()
        view = ev.VIEW_DEMO if cohort == 'HC' else ev.VIEW_FULL
        rows = []
        sums = {}

        for i, batch in enumerate(loader):
            x, y, mask, _, _ = ev.forecast_batch(batch, device)
            if not mask.all():
                raise ValueError('Incomplete H32')
            cond = ev.mapped_cond(batch, owner, args, bundle, view, device)
            gen = torch.Generator(device=device).manual_seed(settings['采样种子'] + i)
            mu, aux = model(x, condition=cond, num_samples=24 if calibrated else 0, generator=gen)
            rows.extend(zip(batch['subj_id'], (mu - y).abs().mean((1, 2)).tolist()))
            if calibrated:
                samples = aux['samples']
                if i == 0:
                    cov = ev._cov_from_aux(aux, len(y))
                    sd = (cov['L'].square().sum(-1) + cov['sigma'].square()).sqrt()
                    result['example'] = (
                        x[0, 0, 0].cpu().numpy(),
                        y[0, 0].cpu().numpy(),
                        mu[0, 0].cpu().numpy(),
                        samples[0, :3, 0].cpu().numpy(),
                        sd[0, :, 0].cpu().numpy() * norm.ppf(0.95),
                    )
                for track, values in zip(('Observed', 'Mean', 'Sample'), (y[:, None], mu[:, None], samples)):
                    for key, array in dynamics(values).items():
                        sums[track, key] = sums.get((track, key), 0) + array.sum(0, dtype=float)
        grouped = pd.DataFrame(rows, columns=['id', 'mae']).groupby('id').mae
        if len(grouped) != spec['被试数'] or not grouped.size().eq(8).all():
            raise ValueError('Expected eight anchors per test subject')
        errors = grouped.mean()
        expected = table(1, cohort).set_index('模型').loc[spec['模型'], 'MAE ↓']
        np.testing.assert_allclose(errors.mean(), expected, atol=1e-6)
        if calibrated:
            pd.testing.assert_index_equal(base.index, errors.index)
            result['delta'] = (base - errors).to_numpy()
            result.update({k: v / len(rows) for k, v in sums.items()})
        else:
            base = errors
        print(cohort, spec['模型'], errors.mean())
    return result


INK, BLUE, ROSE, GREEN = '#27394a', '#266aab', '#c04c61', '#168477'
COLORS = (BLUE, ROSE)
BASE, PLS = '基础概率基线', 'PLS联合训练'
NAMES = ('Baseline', 'PLS', 'NeuroTwin')
H = np.arange(1, 33)


def page(title: str, labels: list[str], height: float = 6.4):
    fig, axes = plt.subplots(len(labels) // 2, 2, figsize=(10, height), squeeze=False)
    fig.subplots_adjust(
        left=0.10, right=0.965, top=1 - 0.91 / height, bottom=0.77 / height, hspace=0.55, wspace=0.37
    )
    fig.text(0.045, 1 - 0.32 / height, title, fontsize=16, weight='bold')
    for letter, ax, label in zip('abcdef', axes.flat, labels):
        ax.set_title(f'{letter}    {label}', loc='left', pad=10, weight='bold')
        ax.grid(axis='y', color='#e4eaef', lw=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5)
    return fig, axes.ravel()


def save(fig, name: str, note: str):
    fig.text(0.045, 0.14 / fig.get_figheight(), note, fontsize=8, color='#495d70')
    fig.savefig(OUT / (name + '.pdf'))
    plt.close(fig)


def forest(ax, items: list, xlabel: str):
    ax.axvline(0, color=INK, lw=0.9, ls='--')
    for j, cohort in enumerate(COHORTS):
        pairs = table(3, cohort).set_index(['对比', '指标'])
        for i, (_, metric, ref, sign) in enumerate(items):
            row = pairs.loc[(f'{MODEL} vs {ref}', metric)]
            mid = sign * row['配对差值']
            lo, hi = sorted(sign * row[['Boot95CI下限', 'Boot95CI上限']].to_numpy())
            y = -i + 0.11 - 0.22 * j
            ax.plot([lo, hi], [y, y], color=COLORS[j], lw=2)
            ax.scatter(
                mid,
                y,
                c=COLORS[j],
                marker='os'[j],
                s=30,
                edgecolor='white',
                lw=0.6,
                zorder=3,
                label=cohort if not i else None,
            )
    ax.set_yticks(-np.arange(len(items)), [r[0] for r in items])
    ax.set(xlabel=xlabel, ylim=(-len(items) + 0.5, 0.5))
    ax.locator_params(axis='x', nbins=5)


def accuracy():
    fig, (a, b, c, d) = page(
        'Forecast error across 32 steps',
        [
            'HC   /   218 participants',
            'MDD   /   251 participants',
            'MAE reduction by forecast window',
            'Paired MAE reduction   /   H1–32',
        ],
    )
    for j, (cohort, ax) in enumerate(zip(COHORTS, (a, b))):
        frame = table(4, cohort)
        stages = []
        curves = []
        for m, label, color, style in zip((BASE, PLS, MODEL), NAMES, (INK, ROSE, BLUE), ('-', ':', '--')):
            rows = frame[frame.模型 == m]
            curve = rows[rows.步号.notna()]
            curves.append(curve.MAE.to_numpy())
            ax.plot(H, curve.MAE, style, color=color, label=label, lw=1.8)
            stages.append(rows[rows.粒度 == '三段汇总'].MAE.to_numpy()[:3])
        ax.set(xlabel='Forecast horizon (TR)', ylabel='MAE', xticks=[1, 8, 16, 24, 32], ylim=(-0.025, 1))
        ax.legend(loc='lower right', fontsize=8)
        inset = ax.inset_axes([0.36, 0.39, 0.6, 0.24])
        inset.axhline(0, color=INK, lw=0.6, ls=':')
        inset.plot(H, curves[0] - curves[2], color=GREEN, lw=1.25)
        inset.set(xticks=[1, 16, 32], ylim=(-0.006, 0.043), yticks=[0, 0.03])
        inset.set_title('Baseline − NeuroTwin', fontsize=7, pad=2)
        inset.tick_params(labelsize=7, length=2, pad=1)
        c.bar(np.arange(3) + 0.18 * (2 * j - 1), stages[0] - stages[2], 0.34, color=COLORS[j], label=cohort)
    c.set_xticks(range(3), ['H1–8', 'H9–16', 'H17–32'])
    c.set_ylabel('Baseline − NeuroTwin')
    c.legend()
    forest(d, [(n, 'mae_h1_32', m, -1) for n, m in zip(NAMES[:2], (BASE, PLS))], 'Reference − NeuroTwin')
    save(
        fig,
        '图1_多步预测精度',
        'NeuroTwin shares its mean forecast with the uncalibrated oscillator.   •   Positive values favour NeuroTwin.   •   Subject bootstrap 95% CI.',
    )


def trajectories(data: dict):
    fig, axes = page(
        'BOLD forecasts and predictive uncertainty', [f'{c}   /   H1–{h}' for c in COHORTS for h in (8, 32)]
    )
    for ax, (cohort, stop) in zip(axes, [(c, h) for c in COHORTS for h in (8, 32)]):
        past, y, mu, draws, half = data[cohort]['example']
        t = H[:stop]
        n = stop * 2
        ax.axvline(0.5, color=INK, lw=0.8, ls=':')
        ax.plot(np.arange(1 - n, 1), past[-n:], color='#738695', label='History')
        ax.fill_between(
            t, (mu - half)[:stop], (mu + half)[:stop], color='#b9c9f4', alpha=0.55, label='90% Gaussian PI'
        )
        ax.plot(t, draws[:, :stop].T, lw=0.8, color=GREEN, alpha=0.65, label=['Draws', '_', '_'])
        ax.plot(t, y[:stop], color=INK, lw=1.65, label='Observed')
        ax.plot(t, mu[:stop], color=ROSE, lw=1.65, label='Mean')
        low = min(past.min(), y.min(), draws.min(), (mu - half).min())
        high = max(past.max(), y.max(), draws.max(), (mu + half).max())
        ax.set(
            xlabel='TR relative to forecast origin',
            ylabel='BOLD (z)',
            xlim=(1 - n, stop),
            ylim=(low - 0.2, high + 0.2),
        )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc='upper right',
        ncol=5,
        bbox_to_anchor=(0.97, 0.938),
        columnspacing=1.2,
    )
    save(
        fig,
        '图2_真实与生成轨迹',
        'First test window in each cohort, AAL region 1.   •   Left panels zoom into the same forecast.   •   Three of 24 draws shown.',
    )


def dynamics_page(data: dict):
    fig, (a, b, c, d) = page(
        'Temporal structure of the forecast',
        [
            'Mean power spectrum',
            'Integrated band power',
            'Autocorrelation',
            'Rolling variance relative to observations',
        ],
    )
    freq = np.fft.rfftfreq(32, 2)
    for i, (track, color) in enumerate(zip(('Observed', 'Mean', 'Sample'), (INK, ROSE, BLUE))):
        psd, acf, var = [np.mean([data[g][track, key] for g in COHORTS], 0) for key in ('psd', 'acf', 'var')]
        a.semilogy(freq[1:], psd[1:], 'o-', ms=3, color=color, label=track)
        power = [psd[(freq >= l) & (freq < r)].sum() * freq[1] for l, r in ((0.01, 0.027), (0.027, 0.073))]
        b.bar(np.arange(2) + (i - 1) * 0.24, power, 0.225, color=color)
        c.plot(H[:12], acf, 'o-', ms=3, color=color)
        if not i:
            observed = var
        d.plot(H[7:], var / observed, color=color, ls='-' if i else '--')
    a.legend()
    a.set(xlabel='Protocol frequency (Hz)', ylabel='PSD (z²/Hz)')
    b.set_xticks([0, 1], ['Slow-5  ·  1 bin', 'Slow-4  ·  3 bins'])
    b.set_ylabel('Power (z²)')
    c.set(xlabel='Lag (TR)', ylabel='ACF', xticks=[1, 3, 6, 9, 12])
    d.set(xlabel='End of 8-TR window', ylabel='Variance ratio', xticks=[8, 16, 24, 32])
    save(
        fig,
        '图3_长程动力学保真',
        'Equal cohort weights   •   H1–32 only   •   Nominal TR 2 s, spacing 0.015625 Hz   •   Slow-5 is descriptive only.   •   Samples scored individually.',
    )


def connectivity(data: dict):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), gridspec_kw={'width_ratios': [1, 1, 1, 1.26]})
    fig.subplots_adjust(left=0.07, right=0.975, bottom=0.21, top=0.82, wspace=0.26, hspace=0.3)
    fig.text(0.04, 0.93, 'Functional connectivity of generated trajectories', fontsize=16, weight='bold')
    for ax, title in zip(
        axes[0], ('a   Observed FC', 'b   Sample FC', 'c   Sample − observed', 'd   FC pattern correlation')
    ):
        ax.set_title(title, loc='left', pad=11, weight='bold')
    error_limit = max(abs(data[g]['Sample', 'fc'] - data[g]['Observed', 'fc']).max() for g in COHORTS)
    for j, cohort in enumerate(COHORTS):
        obs, sample = [data[cohort][k, 'fc'] for k in ('Observed', 'Sample')]
        for i, mat in enumerate((obs, sample, sample - obs)):
            ax = axes[j, i]
            bound = 1 if i < 2 else np.ceil(error_limit * 100) / 100
            im = ax.imshow(mat, vmin=-bound, vmax=bound, cmap='RdBu_r', interpolation='none')
            ax.set(
                xticks=[0, 57, 115], yticks=[0, 57, 115], xticklabels=[1, 58, 116], yticklabels=[1, 58, 116]
            )
            if not i:
                ax.set_ylabel(cohort, weight='bold')
            if j and i:
                bar = fig.add_axes([0.119 if i == 1 else 0.513, 0.116, 0.28 if i == 1 else 0.15, 0.014])
                fig.colorbar(im, cax=bar, orientation='horizontal', ticks=[-bound, 0, bound])
        ax = axes[j, 3]
        for t, (kind, color) in enumerate(zip(('Mean', 'Sample'), (ROSE, BLUE))):
            frame = table(t + 1, cohort)
            for offset, length in zip((-0.085, 0.085), (32, 64)):
                score = frame[f'{kind} FC{length} PCC ↑']
                ax.scatter(
                    np.arange(4) + offset,
                    score,
                    c=color,
                    marker='o' if length == 32 else 's',
                    label=f'{kind} {length}',
                    s=35,
                )
        ax.grid(axis='y', color='#e4eaef')
        ax.set_axisbelow(True)
        ax.set_xticks(range(4), ['Base', 'PLS', 'Osc.', 'Twin'])
        ax.set(ylim=(0.4, 0.94), yticks=[0.5, 0.7, 0.9], xlim=(-0.45, 3.45))
        if j:
            ax.legend(ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.15), columnspacing=0.9)
    save(
        fig,
        '图4_功能连接结构保真',
        'AAL 1–116   •   Matrices use future H1–32 only.   •   FC64 includes 32 observed TRs.   •   Osc. = uncalibrated oscillator, Twin = NeuroTwin.',
    )


def calibration():
    fig, (a, b, c, d) = page(
        'Marginal calibration and joint prediction scores',
        [
            'Central interval coverage',
            'CRPS by forecast horizon',
            'Paired score reduction',
            'Gaussian PIT density',
        ],
    )
    a.plot([0, 1], [0, 1], color=INK, lw=1, ls=':')
    d.axhline(1, color=INK, lw=1, ls=':')
    for g, color in zip(COHORTS, COLORS):
        cal = table(5, g)
        curve = cal[(cal.模型 == MODEL) & (cal.类型 == '校准曲线')]
        for k, (field, label) in enumerate(zip(('解析高斯覆盖率', '经验采样覆盖率'), ('Gaussian', 'Empirical'))):
            a.plot(
                curve.标称覆盖率,
                curve[field],
                ['o-', 's--'][k],
                color=color,
                ms=3,
                markerfacecolor='white' if k else color,
                label=f'{g}  {label}',
            )
        frame = table(4, g)
        for model, style in zip((BASE, MODEL), (':', '-')):
            b.plot(H, frame[(frame.模型 == model) & frame.步号.notna()].CRPS, style, color=color, lw=1.8)
        bins = cal[(cal.模型 == MODEL) & (cal.类型 == 'PIT分箱')]
        d.stairs(bins.PIT密度, np.linspace(0, 1, 21), baseline=None, color=color, label=g, lw=1.6)
    a.set(xlabel='Nominal probability', ylabel='Observed proportion', xlim=(0, 1), ylim=(0, 1))
    a.legend(loc='upper left', fontsize=7.5)
    b.set(xlabel='Forecast horizon (TR)', ylabel='CRPS', xticks=[1, 8, 16, 24, 32])
    b.text(0.97, 0.09, 'Solid   NeuroTwin\nDotted   Baseline', ha='right', transform=b.transAxes)
    forest(
        c,
        [('Energy', 'energy_score', BASE, -1), ('Variogram', 'variogram_score', BASE, -1)],
        'Baseline − NeuroTwin',
    )
    d.set(xlabel='Probability integral transform', ylabel='Density', xlim=(0, 1))
    d.legend()
    save(
        fig,
        '图5_概率校准与分布质量',
        'Empirical intervals use 24 draws.   •   Dotted guides in a and d indicate ideal calibration.   •   Paired subject bootstrap 95% CI.',
    )


def generalization(data: dict):
    fig, (a, b) = page(
        'Paired improvements across individuals',
        ['Individual MAE reduction', 'Mean improvement and 95% CI'],
        4.8,
    )
    rng = np.random.default_rng(20261225)
    a.axhline(0, color=INK, ls='--', lw=0.85)
    labels = []
    for i, (g, color) in enumerate(zip(COHORTS, COLORS)):
        v = data[g]['delta']
        y = np.linspace(v.min(), v.max(), 200)
        density = gaussian_kde(v)(y)
        a.fill_betweenx(
            y, i + 0.025, i + 0.025 + 0.34 * density / density.max(), color=color, alpha=0.65, lw=0
        )
        a.scatter(i - 0.055 - 0.28 * rng.random(len(v)), v, color=color, s=7, lw=0, alpha=0.55)
        a.scatter(i + 0.025, np.median(v), s=48, fc='white', ec=INK, zorder=4)
        labels.append(f'{g}   {sum(v>0)}/{len(v)} improved')
    a.set_xticks([0, 1], labels)
    a.set(ylabel='MAE   /   baseline − NeuroTwin', xlim=(-0.46, 1.46))
    forest(
        b,
        [
            (name, key, BASE, sign)
            for name, key, sign in [
                ('MAE', 'mae_h1_32', -1),
                ('RMSE', 'rmse_h1_32', -1),
                ('Temporal r', 'temporal_pcc_h1_32', 1),
                ('Mean FC64', 'mean_fc64_pcc', 1),
                ('Sample PSD', 'sample_psd_pcc_h1_32', 1),
                ('CRPS', 'crps', -1),
                ('Energy', 'energy_score', -1),
                ('Variogram', 'variogram_score', -1),
            ]
        ],
        'Improvement over baseline (native units)',
    )
    b.legend(loc='lower right', ncol=2)
    save(
        fig,
        '图6_个体配对改进与泛化',
        'Each dot represents one participant averaged over eight anchors.   •   Open circles mark medians.   •   Positive values favour NeuroTwin.',
    )


def supplement():
    fig, (a, b, c, d) = page(
        'Site variation and spatial uncertainty',
        [
            'Site-level MAE reduction',
            'Predictive variance components',
            'RMSE by forecast horizon',
            'Spatial correlation by horizon',
        ],
    )
    sites = pd.read_csv(next((ROOT / '表格').glob('表8_*')))
    sites = sites[sites.分层维度.str.startswith('主要采集站点')]
    names = sorted(sites.分层类别.unique())
    a.axhline(0, color=INK, lw=0.8)
    for j, (g, color) in enumerate(zip(COHORTS, COLORS)):
        sub = sites[sites.队列 == g]
        a.scatter([names.index(s) + 0.16 * j - 0.08 for s in sub.分层类别], -sub.差值_MAE, c=color, label=g)
        frame = table(5, g)
        rows = frame[(frame.模型 == MODEL) & (frame.类型 == '逐时距方差分解')]
        for key, style in zip(('总方差比_Pred除Emp', '低秩方差除Emp', '对角方差除Emp'), ('-', '--', ':')):
            b.plot(H, rows[key], style, color=color)
        metrics = table(4, g)
        for m, style in zip((BASE, MODEL), (':', '-')):
            curve = metrics[(metrics.模型 == m) & metrics.步号.notna()]
            c.plot(H, curve.RMSE, style, color=color)
            d.plot(H, curve.Spatial_PCC, style, color=color)
    a.set_xticks(range(len(names)), names, rotation=30)
    a.set_ylabel('Baseline − NeuroTwin')
    a.legend(loc='lower left', ncol=2)
    for ax, label in zip((b, c, d), ('Variance / residual variance', 'RMSE', 'Spatial PCC')):
        ax.set(xlabel='Forecast horizon (TR)', ylabel=label, xticks=[1, 8, 16, 24, 32])
    save(
        fig,
        '补图1_站点与协方差诊断',
        'Sites with n ≥ 10   •   b: total (solid), low rank (dashed), diagonal (dotted)   •   c–d: NeuroTwin (solid), baseline (dotted).',
    )


def network_supplement():
    fig, axes = page(
        'Additional trajectories and network diagnostics',
        [
            'HC   /   AAL region 43',
            'MDD   /   AAL region 43',
            'Dynamic FC pattern correlation',
            'Off-diagonal covariance correlation',
        ],
    )
    with np.load(ROOT / '中间产物/性能评估绘图缓存.npz') as cache:
        for j, cohort in enumerate(COHORTS):
            prefix = f'{cohort}__{MODEL}__ex_'
            ax = axes[j]
            ax.plot(H, cache[prefix + 'samples'][:5, 42].T, color=GREEN, lw=0.8, alpha=0.55)
            ax.plot(H, cache[prefix + 'target'][42], color=INK, lw=1.6, label='Observed')
            ax.plot(H, cache[prefix + 'mu'][42], color=ROSE, lw=1.6, label='Mean')
            ax.set(xlabel='Forecast horizon (TR)', ylabel='BOLD (z)', xticks=[1, 8, 16, 24, 32])
            ax.legend(ncol=2, fontsize=8)
            frame = table(6, cohort)
            for ax, key in zip(axes[2:], ('sample_dfc_pattern_pcc', 'spatial_cov_offdiag_pcc')):
                ax.plot(np.arange(4), frame[key], marker='os'[j], ls='none', color=COLORS[j], label=cohort)
                ax.set_xticks(range(4), ['Baseline', 'PLS', 'Oscillator', 'NeuroTwin'])
                ax.set_ylabel('Pearson r')
                ax.margins(x=0.15, y=0.3)
    axes[2].legend(ncol=2, loc='lower right', fontsize=8)
    save(
        fig,
        '补图2_采样轨迹与网络诊断',
        'Teal lines show five draws.   •   Dynamic FC uses 8-TR windows at stride 4.   •   Covariance comparison excludes diagonal entries.',
    )


def render(profiles: dict):
    OUT.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(
        {
            'font.size': 9,
            'axes.spines.right': False,
            'axes.spines.top': False,
            'axes.edgecolor': '#93a4b4',
            'axes.labelcolor': INK,
            'text.color': INK,
            'xtick.color': INK,
            'ytick.color': INK,
            'legend.frameon': False,
            'pdf.fonttype': 42,
            'axes.titlesize': 11,
        }
    ):
        accuracy()
        trajectories(profiles)
        dynamics_page(profiles)
        connectivity(profiles)
        calibration()
        generalization(profiles)
        supplement()
        network_supplement()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    render({c: collect(c, args.data_root, torch.device(args.device)) for c in COHORTS})
