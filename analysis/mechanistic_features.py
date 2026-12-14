"""正式概率方案的权重×双队列特征、概率协方差标记、Woodbury 常模偏离与固定窗口提取。

目标队列使用自己的登记划分；条件编码逐字段映射到来源权重的冻结schema/statistics。
不把HC缺失的临床字段伪装成有效零值，不在目标队列重新拟合条件统计量。
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis import next_point_eval as npe
from analysis.aal_atlas import load_analysis_atlas
from analysis.interpretability import (DEFAULT_OUT, check_metadata, checked_source, dump,
                                      load_npz, marker_arrays, save_npz)
from analysis.official_downstream import point
from analysis.official_inference import COHORTS, CONFIGS, OFFICIAL_NAME, checked_loader, load_official
from analysis.pathology_dynamics import anchor_cube, fc_edges
from main import forecast_batch
from model import (ROOT, default_data_root, normalize_checkpoint_args,
                   resolve_checkpoint_data_paths, verify_checkpoint_hash)
from train.prob_losses import low_rank_gaussian_nll_per_horizon
from utils.condition_schema import ConditionStats, file_sha256, schema_for

VIEWS = ('屏蔽评分', '仅共享人口学')
PROTOCOL = {
    '方案': OFFICIAL_NAME, '版本': 3, 'seed': 2024, '锚点': 8,
    '权重设计': '每份登记HC/MDD权重分别作用于两队列；每个权重内比较队列',
    '条件口径': {'屏蔽评分': 'HAMD/HAMA均视为缺失；临床预测口径',
                 '仅共享人口学': '仅Sex/Age/education有效；诊断与常模主口径'},
    '拟合边界': '参照/PCA/岭回归只在train/val拟合；独立test只评估',
    '表征': 'history_tokens逐ROI时间池化、多尺度状态、相位表征、条件向量、A_eff/A_func、gate、L_roi_norm、sigma_roi、future_features、SVR、Woodbury_DM2、Slow4/5、osc_rho_z/osc_freq_z_hz',
    'phase_raw': 'feature_proj输入的实部/虚部/幅值/reliability；相位以单位复数均值表示',
}


def target_loader(name, cohort, split, batch_size, data_root=None):
    """验证目标队列权重的划分身份，不误用来源权重的cohort哈希。"""
    cfg = json.loads(CONFIGS[name].read_text())
    weight = cfg['weights'][COHORTS[cohort]]
    path = ROOT / weight['path']
    verify_checkpoint_hash(path, weight['sha256'])
    saved = torch.load(path, map_location='cpu', weights_only=True)['config']
    args = normalize_checkpoint_args(saved)
    resolve_checkpoint_data_paths(args, data_root=data_root)
    args.num_workers, args.persistent_workers = 0, False
    args.eval_batch_size = batch_size
    loader, _, owner = checked_loader(args, saved['condition'], split)
    checked_source(args, owner, cohort)
    return loader, owner, args, saved['condition']


def woodbury_decomposition(
    pred_mean: torch.Tensor,
    target: torch.Tensor,
    L: torch.Tensor,
    sigma: torch.Tensor,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """FP32 Woodbury 恒等式：总马氏距离分解为网络协同子空间与局灶正交偏离。

    Args:
        pred_mean: [B, F, H]
        target:    [B, F, H]
        L:         [B, H, F, r]
        sigma:     [B, H, F]
    Returns:
        dict: nll_per_dim [B, H], dm2_total [B, H], dm2_net [B, H], dm2_orth [B, H],
              z_dyn [B, F, H], roi_nll_marginal [B, F]
    """
    with torch.autocast(device_type=pred_mean.device.type, enabled=False):
        mu_f = pred_mean.float()
        tgt_f = target.float()
        L_f = L.float()
        sig_f = sigma.float().clamp_min(eps)
        b, f, h = mu_f.shape

        nll_per_dim, mahal_per_dim = low_rank_gaussian_nll_per_horizon(
            mu_f, tgt_f, L_f, sig_f, per_dim=True, eps=eps
        )
        e = (tgt_f - mu_f).transpose(1, 2)  # [B, H, F]
        inv_sig = sig_f.reciprocal()
        ew = e * inv_sig  # [B, H, F]
        lw = L_f * inv_sig.unsqueeze(-1)  # [B, H, F, r]

        U, S, _ = torch.linalg.svd(lw, full_matrices=False)  # U: [B,H,F,r], S: [B,H,r]
        valid_s = (S > 1e-7).to(S.dtype)
        proj = torch.matmul(U.transpose(-1, -2), ew.unsqueeze(-1)).squeeze(-1) * valid_s
        ew_norm2 = ew.square().sum(dim=-1)
        proj_sq = proj.square()
        proj_norm2 = proj_sq.sum(dim=-1)
        dm2_orth = (ew_norm2 - proj_norm2).clamp_min(0.0)
        dm2_net = (proj_sq / (1.0 + S.square())).sum(dim=-1)
        dm2_total = dm2_orth + dm2_net

        lr_var = L_f.square().sum(dim=-1)  # [B, H, F]
        diag_var = sig_f.square()  # [B, H, F]
        marg_var = (lr_var + diag_var).clamp_min(1e-12)
        err_bhf = tgt_f.transpose(1, 2) - mu_f.transpose(1, 2)
        z_dyn_bhf = err_bhf / marg_var.sqrt()
        roi_nll_bhf = 0.5 * (math.log(2.0 * math.pi) + marg_var.log() + err_bhf.square() / marg_var)

        return {
            'nll_per_dim': nll_per_dim,
            'dm2_total': dm2_total,
            'dm2_net': dm2_net,
            'dm2_orth': dm2_orth,
            'dm2_per_dim_check': mahal_per_dim * float(f),
            'z_dyn': z_dyn_bhf.transpose(1, 2).contiguous(),
            'roi_nll_marginal': roi_nll_bhf.mean(dim=1),
        }


def mapped_condition(subjects, native_table, source_stats, view, device):
    if view not in VIEWS+('完整条件_描述性',):
        raise ValueError(f'未知条件口径：{view}')
    native, native_mask = native_table.align(subjects)
    names = [s.name for s in native_table.specs]
    specs = source_stats.specs
    values = np.full((len(subjects), len(specs)), np.nan, dtype=np.float32)
    mask = np.zeros_like(values, dtype=np.uint8)
    for j, spec in enumerate(specs):
        excluded = (spec.name in ('HAMD', 'HAMA') and view!='完整条件_描述性') or (view == '仅共享人口学' and j >= 3)
        if spec.name in names and not excluded:
            index = names.index(spec.name)
            values[:, j], mask[:, j] = native[:, index], native_mask[:, index]
    z, code = source_stats.encode(values, mask)
    return {'cond_z': torch.as_tensor(z, device=device, dtype=torch.float32),
            'cond_code': torch.as_tensor(code, device=device, dtype=torch.long),
            'cond_mask': torch.as_tensor(mask, device=device, dtype=torch.float32)}


@contextmanager
def raw_phase_hook(model):
    captured = []
    def capture(module, inputs):
        value = inputs[0]
        captured.append(value.detach().reshape(*value.shape[:-1], model.phase_forecast.modes, 4))
    handle = model.phase_forecast.feature_proj.register_forward_pre_hook(capture)
    try:
        yield captured
    finally:
        handle.remove()


def normalized_psd(value):
    x = value - value.mean(-1, keepdims=True)
    power = np.abs(np.fft.rfft(x, axis=-1))[..., 1:] ** 2
    return power / np.maximum(power.sum(-1, keepdims=True), 1e-12)


def feature_arrays(history, target, pred, aux, phase, freqs_hz=None, net_templates=None):
    """每列语义固定，训练只保存被试均值，test保留标记锚点用于ICC。"""
    output = {}
    for key in ('history_tokens', 'multiscale_state', 'phase_features'):
        value = aux[key]
        if key in ('history_tokens', 'phase_features'):
            value = value.mean(2)
        output[key] = value.flatten(1).float().cpu().numpy()
    if 'future_features' in aux:
        output['future_features'] = aux['future_features'].mean(2).flatten(1).float().cpu().numpy()
    output['condition_embedding'] = aux['condition_embedding'].float().cpu().numpy()
    for key in ('A_eff', 'A_func'):
        graph = aux['sc_prior'][key].float().cpu().numpy()
        i, j = np.triu_indices(graph.shape[-1], 1)
        output[key] = graph[:, i, j]
    gate = aux['oscillation_gate'].mean(-1).float().cpu().numpy()
    output['oscillation_gate'] = gate
    phase_np = phase.float().cpu().numpy()
    amplitude = phase_np[..., 2]
    unit = phase_np[..., :2] / np.maximum(amplitude[..., None], 1e-12)
    output['原始相位幅值'] = amplitude.mean((2, 3))
    output['原始相位余弦'] = unit[..., 0].mean((2, 3))
    output['原始相位正弦'] = unit[..., 1].mean((2, 3))
    output['相位reliability'] = phase_np[..., 3].mean((2, 3))
    p, t = point(pred).float().cpu().numpy(), target.float().cpu().numpy()
    output['预测FC'] = fc_edges(p)
    output['真实历史FC'] = fc_edges(history[:, :, 0].float().cpu().numpy())

    marker = marker_arrays(history, pred, target)
    marker = {k: v for k, v in marker.items() if not k.endswith(('_censored', '右删失'))}
    marker['PSD形状偏离'] = np.abs(normalized_psd(p) - normalized_psd(t)).mean(-1)

    def full_fc(x):
        z = x - x.mean(-1, keepdims=True)
        z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)
        return z @ z.swapaxes(-1, -2)

    marker['FC偏离'] = np.abs(full_fc(p) - full_fc(t)).sum(-1) / (p.shape[1] - 1)
    marker['相位reliability'] = output['相位reliability']
    marker['oscillation_gate'] = gate

    if 'L' in aux and 'sigma' in aux:
        L_f = aux['L'].float()
        sig_f = aux['sigma'].float().clamp_min(1e-6)
        output['L_roi_norm'] = L_f.norm(dim=-1).mean(dim=1).cpu().numpy()
        output['sigma_roi'] = sig_f.mean(dim=1).cpu().numpy()

        wb = woodbury_decomposition(point(pred), target, L_f, sig_f)
        f_dim = float(target.shape[1])
        marker['NLL'] = wb['nll_per_dim'].mean(-1, keepdim=True).cpu().numpy()
        marker['NLL_H1_8'] = wb['nll_per_dim'][:, :8].mean(-1, keepdim=True).cpu().numpy()
        marker['NLL_H17_32'] = wb['nll_per_dim'][:, 16:].mean(-1, keepdim=True).cpu().numpy()
        marker['马氏距离'] = (wb['dm2_total'].mean(-1, keepdim=True) / f_dim).cpu().numpy()
        marker['马氏_网络子空间'] = (wb['dm2_net'].mean(-1, keepdim=True) / f_dim).cpu().numpy()
        marker['马氏_局灶正交'] = (wb['dm2_orth'].mean(-1, keepdim=True) / f_dim).cpu().numpy()
        marker['动态残差z'] = wb['z_dyn'].mean(-1).cpu().numpy()
        marker['动态残差绝对z'] = wb['z_dyn'].abs().mean(-1).cpu().numpy()

        output['nll_per_h'] = wb['nll_per_dim'].cpu().numpy()
        output['dm2_per_h'] = wb['dm2_total'].cpu().numpy()
        output['dm2_net_per_h'] = wb['dm2_net'].cpu().numpy()
        output['dm2_orth_per_h'] = wb['dm2_orth'].cpu().numpy()
        output['roi_nll_marginal'] = wb['roi_nll_marginal'].cpu().numpy()

        lr_var = L_f.square().sum(dim=-1)
        diag_var = sig_f.square()
        tot_var = (lr_var + diag_var).clamp_min(1e-12)
        svr = lr_var / tot_var
        marker['SVR'] = svr.mean(dim=1).cpu().numpy()
        marker['结构化方差'] = lr_var.mean(dim=1).cpu().numpy()
        marker['局灶方差'] = diag_var.mean(dim=1).cpu().numpy()

        U_cov, S_cov, _ = torch.linalg.svd(L_f, full_matrices=False)
        eig = S_cov.square()
        prob = eig / eig.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        spec_ent = -(prob * prob.clamp_min(1e-12).log()).sum(dim=-1)
        eff_rank = torch.exp(spec_ent)
        marker['协方差谱熵'] = spec_ent.mean(dim=-1, keepdim=True).cpu().numpy()
        marker['协方差有效秩'] = eff_rank.mean(dim=-1, keepdim=True).cpu().numpy()

        if net_templates is not None:
            k_top = min(3, U_cov.shape[-1])
            u_top = U_cov[..., :k_top].abs()
            u_norm = u_top / u_top.norm(dim=2, keepdim=True).clamp_min(1e-12)
            tmpl = torch.as_tensor(net_templates, device=u_norm.device, dtype=u_norm.dtype)
            align = torch.einsum('bhfk,nf->bhkn', u_norm, tmpl).mean(dim=1)
            output['cov_mode_net_align'] = align.cpu().numpy()

        if 'rho_z' in aux and 'freq_z_hz' in aux:
            rz_f = aux['rho_z'].float()
            fz_f = aux['freq_z_hz'].float()
            if rz_f.ndim == 1:
                rz_f = rz_f.unsqueeze(0).expand(pred.shape[0], -1)
            if fz_f.ndim == 1:
                fz_f = fz_f.unsqueeze(0).expand(pred.shape[0], -1)
            output['osc_rho_z'] = rz_f.cpu().numpy()
            output['osc_freq_z_hz'] = fz_f.cpu().numpy()
            marker['振子阻尼均值'] = rz_f.mean(dim=-1, keepdim=True).cpu().numpy()
            marker['振子主频Hz均值'] = fz_f.mean(dim=-1, keepdim=True).cpu().numpy()

    if freqs_hz is not None:
        freqs = np.asarray(freqs_hz, dtype=np.float64)
        power = np.square(amplitude.astype(np.float64)).mean(axis=2)  # [B, F, M]
        tot_pow = np.maximum(power.sum(axis=-1), 1e-12)
        s5_mask = (freqs >= 0.010) & (freqs < 0.027)
        s4_mask = (freqs >= 0.027) & (freqs <= 0.073)
        s5_pow = power[..., s5_mask].sum(axis=-1) if s5_mask.any() else np.zeros_like(tot_pow)
        s4_pow = power[..., s4_mask].sum(axis=-1) if s4_mask.any() else np.zeros_like(tot_pow)
        marker['Slow5能量'] = s5_pow.astype(np.float32)
        marker['Slow4能量'] = s4_pow.astype(np.float32)
        marker['Slow5占比'] = (s5_pow / tot_pow).astype(np.float32)
        marker['Slow4占比'] = (s4_pow / tot_pow).astype(np.float32)

    output.update({'标记_' + key: value for key, value in marker.items()})
    return output


def _network_templates(atlas) -> np.ndarray:
    networks = atlas['对应网络'].astype(str).to_numpy()
    names = ('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN')
    rows = []
    for name in names:
        vec = (networks == name).astype(np.float32)
        norm = np.linalg.norm(vec)
        rows.append(vec / max(norm, 1e-12))
    return np.stack(rows, axis=0)


def extract_cell(model, source_args, source_bundle, identity, name, cohort, split, view, ns):
    loader, owner, target_args, target_bundle = target_loader(
        name, cohort, split, ns.batch_size, data_root=ns.data_root)
    folder = ns.out_dir / '中间产物/特征' / f'{name}_{identity["队列"]}权重_{cohort}_{view}_{split}'
    folder.mkdir(parents=True, exist_ok=True)
    atlas_path = Path(target_args.data_root) / 'AAL116.xlsx'
    atlas = load_analysis_atlas(atlas_path)
    net_templates = _network_templates(atlas)
    freqs_hz = model.phase_forecast.physical_frequencies_hz().detach().cpu().numpy()

    protocol = {**PROTOCOL, '来源权重': identity, '目标队列': cohort, 'split': split, '条件口径': view,
                '目标划分哈希': target_bundle['split_hash'], 'batch_size': ns.batch_size,
                '目标条件表SHA256': owner.base_dataset.condition_table.merged_sha256,
                '图谱SHA256': file_sha256(atlas_path),
                '图谱路径': str(atlas_path),
                '代码SHA256': file_sha256(Path(__file__))}
    check_metadata(folder / '身份.json', protocol)
    if (folder / '完成.json').exists():
        return
    stats = ConditionStats.from_dict(schema_for(source_args.condition_group), source_bundle['stats'])
    chunks = defaultdict(list)
    for number, batch in enumerate(loader):
        path = folder / f'批次_{number:05d}.npz'
        if path.exists():
            data = load_npz(path)
            if (not np.array_equal(data['anchor_subjects'], np.asarray(batch['subj_id'], str))
                    or not np.array_equal(data['cutoff'], batch['cutoff'].numpy())):
                raise ValueError('特征断点与目标队列固定锚点不一致')
        else:
            x, target, mask, _, _ = forecast_batch(batch, torch.device(ns.device))
            if not torch.all(mask > 0):
                raise ValueError('特征提取需要完整K64/H32窗口')
            condition = mapped_condition(batch['subj_id'], owner.base_dataset.condition_table,
                                         stats, view, ns.device)
            with torch.no_grad(), raw_phase_hook(model) as captured:
                pred, aux = model(x, condition=condition, return_tokens=True, return_future_features=True)
            if len(captured) != 1:
                raise ValueError('每次正式前向应恰好捕获一个原始相位特征')
            arrays = feature_arrays(x, target, pred, aux, captured[0],
                                    freqs_hz=freqs_hz, net_templates=net_templates)
            anchor_subjects = np.asarray(batch['subj_id'], str)
            subjects = np.unique(anchor_subjects)
            if any(np.sum(anchor_subjects == s) != 8 for s in subjects):
                raise ValueError('batch_size必须为8的倍数，且每个被试有完整8锚点')
            data = {key: np.stack([value[anchor_subjects == s].mean(0) for s in subjects])
                    for key, value in arrays.items()}
            data.update({'锚点_' + key: value for key, value in arrays.items() if key.startswith('标记_')})
            data['subjects'] = subjects
            data['anchor_subjects'] = anchor_subjects
            data['cutoff'] = batch['cutoff'].numpy()
            save_npz(path, **data)
        for key, value in data.items():
            if key not in ('anchor_subjects', 'cutoff') and not key.startswith(('窗口_', '锚点_')):
                chunks[key].append(value)
        if number % 32 == 0 or number == len(loader) - 1:
            print(f'[{folder.name}] {number+1}/{len(loader)}', flush=True)
        if ns.limit_batches and number + 1 >= ns.limit_batches:
            break
    merged = {key: np.concatenate(value) for key, value in chunks.items()}
    if len(np.unique(merged['subjects'])) != len(merged['subjects']):
        raise ValueError('被试跨批切分，不能直接合并被试均值')
    save_npz(folder / '被试特征.npz', **merged)
    table = owner.base_dataset.condition_table
    values, valid = table.align(merged['subjects'])
    save_npz(folder / '临床协变量.npz', subjects=merged['subjects'], values=values, valid=valid,
             fields=np.asarray([s.name for s in table.specs], str))
    if ns.limit_batches and ns.limit_batches < len(loader):
        dump(folder / '冒烟.json', {'被试数': len(merged['subjects']), '批次数': ns.limit_batches})
    else:
        dump(folder / '完成.json', {'被试数': len(merged['subjects']), '锚点数': len(loader.dataset),
                                    '固定划分人数': len(getattr(owner, split + '_subjects'))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--models', nargs='+', choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument('--source_cohorts', nargs='+', choices=list(COHORTS), default=list(COHORTS))
    parser.add_argument('--target_cohorts', nargs='+', choices=list(COHORTS), default=list(COHORTS))
    parser.add_argument('--splits', nargs='+', choices=['train', 'val', 'test'], default=['train', 'val', 'test'])
    parser.add_argument('--views', nargs='+', choices=VIEWS, default=list(VIEWS))
    parser.add_argument('--data_root', type=Path, default=default_data_root())
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit_batches', type=int, default=None)
    ns = parser.parse_args()
    if ns.batch_size < 8 or ns.batch_size % 8:
        raise ValueError('batch_size必须为8的正整数倍')
    ns.out_dir = ns.out_dir.resolve()
    for name in ns.models:
        for source in ns.source_cohorts:
            model, args, bundle, identity = load_official(
                name, source, ns.device, ns.batch_size, data_root=ns.data_root)
            for target in ns.target_cohorts:
                for split in ns.splits:
                    for view in ns.views:
                        extract_cell(model, args, bundle, identity, name, target, split, view, ns)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
