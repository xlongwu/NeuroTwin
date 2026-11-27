"""可解释与病理方案第一阶段：登记权重、全量独立test、每人8锚点。

python -m analysis.interpretability --device cuda:0 --part attribution --models 去增强
不训练、不改变模型文件；个体缓存及断点写入被git排除的中间产物。
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import copy
import json
import math
from pathlib import Path
import time
import types

import numpy as np
import pandas as pd
import torch
from numpy.polynomial.legendre import leggauss

from analysis.official_downstream import point
from analysis.official_inference import COHORTS, CONFIGS, checked_loader, load_official
from analysis.pathology_dynamics import autocorrelation_markers, effective_horizon, fc_edges
from main import forecast_batch
from model import ROOT
from utils.common import set_seed
from utils.condition_schema import file_sha256, schema_for

DEFAULT_OUT = ROOT / 'results/可解释与病理分析_20261123'
PROTOCOL = {
    '版本': 1, '阶段': 1, '数据': '独立test；全部可构造K64/H32窗口的被试；8个固定锚点',
    'IG步数': 32, '时间块TR': 8, 'ICC': 'ICC(2,1)双向随机绝对一致单测量',
    'ICC门槛': .5, '排名门槛': .6, '置换次数': 10000, 'seed': 2024,
    'bootstrap次数': 1000, 'ACF最大lag': '各窗长的一半',
    'ACW': '有偏ACF首次阈值交叉，线性插值；未交叉缺失且记录删失',
    '有效时距': '逐时距空间PCC首次低于0.2前连续TR，0–32；固定描述性定义',
    '归因坐标': '固定原始历史RevIN统计量；基线为训练被试等权的校准后ROI均值',
    '归因目标': 'H1–8 MAE（固定原历史stdev标准化）',
    '概率遮挡': '分位数pinball/覆盖率/宽度及分位值改变量；不由三分位数臆造KL',
    'Sanity': '原模型IG对照；CPM头、随后主干逆序4层累计随机化；历史时间置乱IG',
    '局限': '相邻锚点可能重叠；split-half不是独立重测；单seed；仅观察性关联',
}


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save_npz(path: Path, **arrays) -> None:
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def masked_scores(condition, args):
    result = {k: v.clone() for k, v in condition.items()}
    fields = [s.name for s in schema_for(args.condition_group)]
    for name in ('HAMD', 'HAMA'):
        if name in fields:
            for key in ('cond_z', 'cond_code', 'cond_mask'):
                result[key][:, fields.index(name)] = 0
    return result


def checked_source(args, owner, cohort):
    expected = Path(args.data_root) / 'AAL116_data' / 'Data' / cohort
    if args.bold_source != 'raw' or not expected.is_dir() or owner.base_dataset.raw_dir.resolve() != expected.resolve():
        raise ValueError('分析必须显式使用权重登记的外部AAL116原始数据，禁止回退')
    sets = [set(getattr(owner, s + '_subjects')) for s in ('train', 'val', 'test')]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError('训练/验证/独立测试被试交叠')
    if args.eval_anchors_per_subject != 8 or args.eval_context_length != 64 or args.cpm_horizon != 32:
        raise ValueError('正式分析要求K64/H32/8锚点')


def identity_for(args, identity, owner, ns):
    atlas = Path(args.data_root) / 'AAL116.xlsx'
    return {**identity, '协议': PROTOCOL, '图谱SHA256': file_sha256(atlas),
            '条件表SHA256': owner.base_dataset.condition_table.merged_sha256,
            '代码SHA256': file_sha256(Path(__file__)),
            '动力学代码SHA256': file_sha256(Path(__file__).with_name('pathology_dynamics.py')),
            '批大小': ns.batch_size, 'torch': torch.__version__,
            '真实数据目录': str(owner.base_dataset.raw_dir.resolve())}


def check_metadata(path, identity):
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError(f'已有产物身份不一致，请使用新输出目录：{path}')
    else:
        dump(path, identity)


def marker_arrays(history, pred, target):
    p = point(pred).detach().float().cpu().numpy()
    h = history.detach().float().cpu().numpy()[:, :, 0]
    t = target.detach().float().cpu().numpy()
    result = {}
    for source, series in [('历史', h), ('预测H32', p),
                           ('预测延拓', np.concatenate([h, p], -1)),
                           ('真实延拓', np.concatenate([h, t], -1))]:
        result.update({source + '_' + key: value for key, value in autocorrelation_markers(series).items()})
    result['短程MAE'] = np.abs(p[:, :, :8] - t[:, :, :8]).mean(-1)
    result['有效时距'] = effective_horizon(p, t)[:, None]
    if pred.ndim == 4:
        quantiles = pred.detach().float().cpu().numpy()
        width = quantiles[..., 2] - quantiles[..., 0]
        result['短程区间宽度'] = width[:, :, :8].mean(-1)
        result['长程区间宽度'] = width[:, :, 16:].mean(-1)
        time_axis = np.arange(1, width.shape[-1] + 1, dtype=float)
        centered = time_axis - time_axis.mean()
        result['区间宽度增长率'] = np.einsum('bfh,h->bf', width, centered) / (centered @ centered)
    result['有效时距右删失'] = (result['有效时距'] == 32)
    return result


def collect_markers(model, args, bundle, identity, owner, loader, ns):
    private = ns.out_dir / '中间产物' / '阶段一' / (identity['模型'] + '_' + identity['队列'])
    private.mkdir(parents=True, exist_ok=True)
    check_metadata(private / '身份_标记.json', identity)
    final = private / '标记与指纹.npz'
    if final.exists():
        return
    chunks = defaultdict(list)
    all_subjects = []
    started = time.monotonic()
    with torch.no_grad():
        for number, batch in enumerate(loader):
            path = private / f'标记批次_{number:04d}.npz'
            if path.exists():
                data = load_npz(path)
                if not np.array_equal(data['subjects'], np.asarray(batch['subj_id'], str)) or not np.array_equal(data['cutoff'], batch['cutoff'].numpy()):
                    raise ValueError('标记断点锚点不一致')
            else:
                x, target, mask, _, cond = forecast_batch(batch, torch.device(ns.device))
                if not torch.all(mask > 0):
                    raise ValueError('发现不完整H32测试窗')
                pred, aux = model(x, condition=cond, return_tokens=True)
                data = marker_arrays(x, pred, target)
                for key, value in [('真实历史FC', fc_edges(x[:, :, 0].cpu().numpy())),
                                   ('预测FC', fc_edges(point(pred).cpu().numpy())),
                                   ('history_tokens', aux['history_tokens'].mean(2).flatten(1).cpu().numpy())]:
                    data['指纹_' + key] = value
                graph = aux['sc_prior']['A_eff'].cpu().numpy()
                i, j = np.triu_indices(graph.shape[1], 1)
                data['指纹_A_eff'] = graph[:, i, j]
                data['oscillation_gate'] = aux['oscillation_gate'].mean(-1).cpu().numpy()
                if identity['队列'] == 'MDD':
                    masked, _ = model(x, condition=masked_scores(cond, args))
                    for key, value in marker_arrays(x, masked, target).items():
                        data['屏蔽评分_' + key] = value
                data['subjects'] = np.asarray(batch['subj_id'], str)
                data['cutoff'] = batch['cutoff'].numpy()
                save_npz(path, **data)
            for key, value in data.items():
                chunks[key].append(value)
            all_subjects.extend(data['subjects'])
            if number % 8 == 0 or number == len(loader) - 1:
                print(f'[{identity["模型"]}/{identity["队列"]}] 标记 {number+1}/{len(loader)}，{time.monotonic()-started:.1f}s', flush=True)
    unique, counts = np.unique(all_subjects, return_counts=True)
    if not np.all(counts == 8):
        raise ValueError('测试被试必须全部保留8锚点')
    save_npz(final, **{k: np.concatenate(v) for k, v in chunks.items()})
    eligible = set(unique)
    excluded = []
    for subject in sorted(set(owner.get_test_subjects()) - eligible):
        lo, hi = owner.base_dataset.legal_anchor_range(subject, 64, max_offset=32)
        if hi >= lo:
            raise ValueError('遗漏了具有合法窗口的测试被试')
        excluded.append({'被试': subject, 'TR数': owner.base_dataset.n_tr(subject), '原因': '无完整K64/H32窗口'})
    dump(private / '窗口排除名单.json', excluded)
    table = owner.base_dataset.condition_table
    values, valid = table.align(unique)
    save_npz(private / '临床协变量.npz', subjects=unique, values=values, valid=valid,
             fields=np.asarray([s.name for s in table.specs], str))
    dump(private / '标记完成.json', {'被试数': len(unique), '锚点数': len(all_subjects),
                                   '固定测试划分人数': len(owner.get_test_subjects()), '排除数': len(excluded)})


@contextmanager
def fixed_revin(model, stats):
    """保持原始历史的RevIN统计量；仅在分析进程临时hook，不改模型源码/权重。"""
    def replace(module, inputs, output):
        if inputs[1] == 'norm':
            return module.normalize_with(inputs[0], stats), stats
        return output
    handle = model.rev_norm.register_forward_hook(replace)
    try:
        yield
    finally:
        handle.remove()


def prediction_path_terms(model, x, condition=None):
    """只读前向，返回官方输出与 CPM/基础振荡/门控三项（归一化空间）。

    ``pred = alpha*cpm + (1-alpha)*osc + gate*osc``，三项求和后经同一 RevIN
    反归一化应严格复现官方输出；不做任何参数或前向修改。
    """
    pred, aux = model(x, condition=condition, return_tokens=True,
                      return_future_features=True)
    if pred.ndim != 3:
        raise ValueError('路径分解仅支持点预测模型')
    alpha = model._horizon_alpha(pred).view(1, 1, -1)
    cpm = aux['cpm_prediction']
    oscillation = aux['oscillation_pred']
    gate = aux['oscillation_gate']
    terms = (alpha * cpm, (1 - alpha) * oscillation, gate * oscillation)
    reconstructed = denormalize_path(model, sum(terms), aux['norm_stats'])
    return pred, terms, reconstructed, aux['norm_stats'], aux


def denormalize_path(model, value, stats):
    """逐 ROI 仿射反归一化；与正式前向的 RevIN 口径一致。"""
    if model.rev_norm is None:
        return value
    return model.rev_norm(value.unsqueeze(-1), 'denorm', stats=stats).squeeze(-1)


def short_loss(pred, target, stdev):
    return ((point(pred)[:, :, :8] - target[:, :, :8]) / stdev[:, :, 0]).abs().mean((1, 2))


def integrated_gradients(model, x, target, condition, baseline, stats, steps=32):
    """32 点 Gauss–Legendre 求积的路径积分；保留有符号 IG 与 completeness 残差。

    IG 是梯度沿 ``baseline→x`` 直线的积分；这里用 32 个 Gauss–Legendre 节点
    做数值求积（m=32，32 次梯度），对线性模型与梯形/中点一样精确，对强非线性
    路径的端点奇异性更稳健。基线须为非恒定波形，否则模型相关分母的截断会在
    端点产生虚假梯度尖峰。
    """
    nodes, weights = leggauss(steps)
    nodes, weights = (nodes + 1) / 2, weights / 2
    delta = x - baseline
    gradient_sum = torch.zeros_like(x)
    with fixed_revin(model, stats):
        for node, weight in zip(nodes, weights):
            z = (baseline + delta * float(node)).detach().requires_grad_(True)
            pred, _ = model(z, condition=condition)
            loss = short_loss(pred, target, stats[1])
            grad, = torch.autograd.grad(loss.sum(), z)
            gradient_sum += grad.detach() * float(weight)
        attribution = delta * gradient_sum
        with torch.no_grad():
            full, _ = model(x, condition=condition)
            base, _ = model(baseline, condition=condition)
            difference = short_loss(full, target, stats[1]) - short_loss(base, target, stats[1])
    error = attribution.sum((1, 2, 3)) - difference
    return attribution.detach(), error.detach(), difference.detach()


def attention_probabilities(module, x, adj):
    b, f, p, _ = x.shape
    qkv = module.qkv(x).permute(0, 2, 1, 3).reshape(b*p, f, 3, module.num_heads, module.head_dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(module.head_dim)
    bias = torch.log((adj + module.LOG_EPS).clamp_min(0))
    scores = scores.reshape(b, p, module.num_heads, f, f) + bias[:, None, None] * module.beta[None, None, :, None, None]
    return scores.softmax(-1), v


@contextmanager
def permuted_attention(module, generator):
    original = module.forward
    def forward(self, x, adj):
        b, f, p, d = x.shape
        attn, v = attention_probabilities(self, x, adj)
        order = torch.randperm(f, generator=generator, device=x.device)
        out = attn[..., order].flatten(0, 1) @ v
        out = self.out_proj(out.transpose(1, 2).reshape(b*p, f, d))
        return out.reshape(b, p, f, d).permute(0, 2, 1, 3)
    module.forward = types.MethodType(forward, module)
    try:
        yield
    finally:
        module.forward = original


def distribution_changes(base, changed, target):
    """每锚点归因遮挡指标；概率指标保留q维，点模型不伪造分布。"""
    p, q = point(base), point(changed)
    result = {'ΔMAE': (q - target).abs().mean((1, 2)) - (p - target).abs().mean((1, 2)),
              '输出改变量': (q - p).abs().mean((1, 2))}
    # 正规化功率谱差、非对角FC差均按完整H32计算。
    def psd(z):
        power = torch.fft.rfft(z - z.mean(-1, keepdim=True), dim=-1).abs().square()[..., 1:]
        return power / power.sum(-1, keepdim=True).clamp_min(1e-12)
    def fc(z):
        z = z - z.mean(-1, keepdim=True)
        z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        matrix = z @ z.transpose(-1, -2)
        i, j = torch.triu_indices(z.shape[1], z.shape[1], 1, device=z.device)
        return matrix[:, i, j]
    result['ΔPSD保真'] = (psd(q) - psd(target)).abs().mean((1, 2)) - (psd(p) - psd(target)).abs().mean((1, 2))
    result['ΔFC保真'] = (fc(q) - fc(target)).abs().mean(1) - (fc(p) - fc(target)).abs().mean(1)
    if base.ndim == 4:
        tau = base.new_tensor([.1, .5, .9])
        def pinball(z):
            error = target[..., None] - z
            return torch.maximum(tau * error, (tau - 1) * error).mean((1, 2, 3))
        def coverage(z):
            return ((target >= z[..., 0]) & (target <= z[..., 2])).float().mean((1, 2))
        result.update({'Δpinball': pinball(changed) - pinball(base),
                       'Δ覆盖率': coverage(changed) - coverage(base),
                       'Δ区间宽度': (changed[..., 2] - changed[..., 0] - base[..., 2] + base[..., 0]).mean((1, 2)),
                       '分位值改变量': (changed - base).abs().mean((1, 2, 3))})
    return result


def training_mean(owner, private):
    path = private / '训练均值.npz'
    if path.exists():
        return load_npz(path)['mean']
    subjects = owner.get_train_subjects()
    mean = np.mean([owner.base_dataset.get_series(s).mean(-1) for s in subjects], axis=0)
    save_npz(path, mean=mean, n=np.asarray(len(subjects)))
    return mean


def normalized_training_wave(name, target, ns):
    """训练被试等权的“校准后 ROI 均值”波形 [ROI,64]。

    逐被试按自身 RevIN 统计量标准化后跨被试、跨锚点等权平均；保留时间结构，
    避免恒定基线在模型相关分母截断处产生虚假梯度尖峰。只用目标队列 train。
    """
    from analysis.analysis_weights import registered_target_loader
    folder = ns.out_dir / '中间产物/阶段一/归因'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'训练归一化波形_{name}_{target}.npz'
    if path.exists():
        return load_npz(path)['wave']
    loader, _, _, _, _ = registered_target_loader(name, target, 'train', 128)
    total = np.zeros((116, 64), dtype=np.float64)
    count = 0
    with torch.no_grad():
        for number, batch in enumerate(loader):
            history = batch['x'][:, :, 0, :].float().numpy().astype(np.float64)
            mean = history.mean(-1, keepdims=True)
            stdev = np.sqrt(history.var(-1, keepdims=True) + 1e-5)
            total += ((history - mean) / stdev).sum(0)
            count += len(history)
            if number % 32 == 0:
                print(f'[训练波形 {target}] {number+1}/{len(loader)}', flush=True)
    wave = (total / count).astype(np.float32)
    save_npz(path, wave=wave, n=np.asarray(count))
    return wave


def reset_module(module):
    for child in module.modules():
        if hasattr(child, 'reset_parameters'):
            child.reset_parameters()


ATTRIBUTION_PROTOCOL = {
    '版本': 1, '阶段': 'I1', 'seed': 2024,
    '权重': '去数据增强基准 HC/MDD 分别作用于 HC/MDD 目标队列，共 4 单元',
    '数据': '独立 test；每人 8 个固定完整 K64/H32 锚点；K=64 TR，H=32 TR，TR=2 s',
    '条件口径': '仅共享人口学（Sex/Age/education）；来源权重冻结 schema 与统计量，缺失字段保持缺失',
    '归因目标': 'H1–8 预测损失（固定原历史 RevIN stdev 标准化）',
    'IG': '基线为训练被试等权的校准后 ROI 均值波形（映射回各锚点 RevIN 坐标）；m=32 点 Gauss–Legendre；保留有符号 IG 与 completeness 残差',
    '遮挡': '116 ROI × 8 个 8TR 块；遮挡块替换为基线；测 ΔMAE、ΔPSD 保真、ΔFC 保真',
    '注意力': '重算各层 SCGuidedROIAttention softmax；末层 ROI 注意力置换后测 H1–8 输出改变量',
    'Sanity': 'CPM 头、随后主干逆序 4 层累计随机化；输入时间置乱作额外对照',
    '证据等级': '特征重要性（模型内）；不是真实神经机制或治疗因果',
}
OCCLUSION_KEYS = ('短程_ΔMAE', '短程_输出改变量', '全程_ΔPSD保真', '全程_ΔFC保真')


def _occlusion_changes(base, changed, target):
    """base [B,F,H]，changed [B,G,F,H]，target [B,F,H]；各指标返回 [B,G]。"""
    groups = changed.shape[1]
    short_base = base[:, :, :8][:, None].expand(-1, groups, -1, -1)
    short_changed = changed[..., :8]
    short_target = target[:, :, :8][:, None].expand(-1, groups, -1, -1)
    result = {
        '短程_ΔMAE': ((short_changed - short_target).abs().mean((2, 3))
                    - (short_base - short_target).abs().mean((2, 3))),
        '短程_输出改变量': (short_changed - short_base).abs().mean((2, 3)),
    }
    full_base = base[:, None].expand(-1, groups, -1, -1)
    full_target = target[:, None].expand(-1, groups, -1, -1)

    def psd(z):
        power = torch.fft.rfft(z - z.mean(-1, keepdim=True), dim=-1).abs().square()[..., 1:]
        return power / power.sum(-1, keepdim=True).clamp_min(1e-12)

    def fc(z):
        centered = z - z.mean(-1, keepdim=True)
        centered = centered / centered.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        matrix = centered @ centered.transpose(-1, -2)
        i, j = torch.triu_indices(z.shape[-2], z.shape[-2], 1, device=z.device)
        return matrix[..., i, j]

    target_psd, target_fc = psd(full_target), fc(full_target)
    result['全程_ΔPSD保真'] = ((psd(changed) - target_psd).abs().mean((2, 3))
                           - (psd(full_base) - target_psd).abs().mean((2, 3)))
    result['全程_ΔFC保真'] = ((fc(changed) - target_fc).abs().mean(-1)
                          - (fc(full_base) - target_fc).abs().mean(-1))
    return result


def collect_attribution(model, source_args, source_bundle, source_identity, target, owner,
                        loader, target_args, target_bundle, wave, ns):
    """单单元 I1：来源权重 × 目标队列；每批把 occlusion_chunk 个遮挡副本拼成一次前向。"""
    from analysis.mechanistic_features import mapped_condition
    from utils.condition_schema import ConditionStats
    folder = (ns.out_dir / '中间产物/阶段一/归因'
              / f'{source_identity["模型"]}_权重{source_identity["队列"]}_目标{target}')
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {**ATTRIBUTION_PROTOCOL, '来源权重': source_identity, '目标队列': target,
                '目标划分哈希': target_bundle['split_hash'],
                '目标条件表SHA256': owner.base_dataset.condition_table.merged_sha256,
                '图谱SHA256': file_sha256(Path(target_args.data_root) / 'AAL116.xlsx'),
                '代码SHA256': file_sha256(Path(__file__)),
                '条件口径': ns.view, 'batch_size': ns.batch_size,
                'occlusion_chunk': ns.occlusion_chunk, '设备': ns.device}
    check_metadata(folder / '身份.json', protocol)
    wave_tensor = torch.as_tensor(wave, device=ns.device).view(1, wave.shape[0], 1, wave.shape[1])
    stats_object = ConditionStats.from_dict(schema_for(source_args.condition_group),
                                            source_bundle['stats'])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    rng = torch.Generator(device=ns.device).manual_seed(2024)
    started = time.monotonic()
    for number, batch in enumerate(loader):
        path = folder / f'归因批次_{number:04d}.npz'
        anchor_subjects = np.asarray(batch['subj_id'], str)
        cutoff = batch['cutoff'].numpy()
        if path.exists():
            data = load_npz(path)
            if (not np.array_equal(data['subjects'], anchor_subjects)
                    or not np.array_equal(data['cutoff'], cutoff)):
                raise ValueError('归因断点锚点不一致')
            continue
        # 每批的随机对照种子独立，断点续跑不改变已经登记的随机对照。
        rng.manual_seed(2024 + number)
        x, target_future, mask, _, _ = forecast_batch(batch, torch.device(ns.device))
        if not torch.all(mask > 0):
            raise ValueError('归因必须使用完整H32未来')
        condition = mapped_condition(batch['subj_id'], owner.base_dataset.condition_table,
                                     stats_object, ns.view, ns.device)
        stats = tuple(z.detach() for z in model.rev_norm._get_statistics(x))
        # 校准后训练均值波形映射回该锚点的原始 RevIN 坐标；非恒定，避免端点奇异性。
        baseline = stats[0] + stats[1] * wave_tensor
        with torch.no_grad():
            attention = []
            def capture(module, inputs, output):
                probabilities, _ = attention_probabilities(module, *inputs)
                attention.append(probabilities.mean((1, 2, 3)).cpu().numpy())
            handles = [b.attn_roi.register_forward_hook(capture) for b in model.blocks]
            try:
                full, _ = model(x, condition=condition)
            finally:
                for handle in handles:
                    handle.remove()
            with permuted_attention(model.blocks[-1].attn_roi, rng):
                permuted, _ = model(x, condition=condition)
            attention_delta = (point(full)[:, :, :8] - point(permuted)[:, :, :8]).abs().mean((1, 2))
        ig, error, loss_delta = integrated_gradients(model, x, target_future, condition,
                                                     baseline, stats)
        # B5同锚点grad×input对照：使用正式前向（重新估计RevIN），保持B5定义。
        z = x.detach().requires_grad_(True)
        pred, _ = model(z, condition=condition)
        grad, = torch.autograd.grad(
            (point(pred)[:, :, :8] - target_future[:, :, :8]).abs().mean((1, 2)).sum(), z)
        data = {'IG': ig.abs().squeeze(2).cpu().numpy(),
                'IG有符号和': ig.sum((1, 2, 3)).cpu().numpy(),
                'completeness残差': error.cpu().numpy(), '目标损失差': loss_delta.cpu().numpy(),
                'gradient乘input': (grad * z).abs().squeeze(2).detach().cpu().numpy(),
                '注意力': np.stack(attention, axis=1),
                '注意力置换输出改变量': attention_delta.cpu().numpy()}
        del pred, grad, z
        time_order = torch.randperm(x.shape[-1], generator=rng, device=x.device)
        random_input_ig, _, _ = integrated_gradients(model, x[..., time_order], target_future,
                                                     condition, baseline, stats)
        data['随机化_输入时间置乱'] = random_input_ig.abs().mean((2, 3)).cpu().numpy()
        # 累计随机化，使用拷贝，绝不重置正式模型或写回权重。
        randomized = copy.deepcopy(model)
        stages = [('CPM头', randomized.cpm_head),
                  *[(f'主干逆序{i+1}', block) for i, block in enumerate(reversed(randomized.blocks))]]
        with torch.random.fork_rng(devices=[torch.device(ns.device).index]
                                   if ns.device.startswith('cuda') else []):
            torch.manual_seed(2024 + number)
            for name, module in stages:
                reset_module(module)
                random_ig, _, _ = integrated_gradients(randomized, x, target_future, condition,
                                                       baseline, stats)
                data['随机化_' + name] = random_ig.abs().mean((2, 3)).cpu().numpy()
        del randomized
        # ROI×8TR块遮挡：116×8 位置按 occlusion_chunk 批量并行，保持固定 RevIN。
        positions = [(roi, block) for roi in range(x.shape[1]) for block in range(8)]
        values = {key: torch.empty(len(x), len(positions), device=ns.device)
                  for key in OCCLUSION_KEYS}
        with torch.no_grad():
            with fixed_revin(model, stats):
                full_fixed, _ = model(x, condition=condition)
            for start in range(0, len(positions), ns.occlusion_chunk):
                group = positions[start:start + ns.occlusion_chunk]
                occluded = x[:, None].expand(-1, len(group), -1, -1, -1).clone()
                for offset, (roi, block) in enumerate(group):
                    occluded[:, offset, roi, :, block * 8:(block + 1) * 8] = \
                        baseline[:, roi, :, block * 8:(block + 1) * 8]
                flat = occluded.flatten(0, 1)
                repeated_stats = (stats[0].repeat_interleave(len(group), 0),
                                  stats[1].repeat_interleave(len(group), 0))
                repeated_condition = {key: value.repeat_interleave(len(group), 0)
                                      for key, value in condition.items()}
                with fixed_revin(model, repeated_stats):
                    changed, _ = model(flat, condition=repeated_condition)
                changed = changed.reshape(len(x), len(group), *changed.shape[1:])
                for key, value in _occlusion_changes(full_fixed, changed, target_future).items():
                    values[key][:, start:start + len(group)] = value
                if start % (ns.occlusion_chunk * 29) == 0:
                    print(f'[{source_identity["队列"]}→{target}] 批次{number+1}/{len(loader)} '
                          f'遮挡 {start + len(group)}/{len(positions)}', flush=True)
        data.update({key: value.reshape(len(x), x.shape[1], 8).cpu().numpy()
                     for key, value in values.items()})
        data['subjects'], data['cutoff'] = anchor_subjects, cutoff
        save_npz(path, **data)
        elapsed = time.monotonic() - started
        dump(folder / '归因进度.json', {'已完成批次': number + 1, '总批次': len(loader),
                                     '耗时秒': elapsed, '状态': '运行中'})
        print(f'[{source_identity["队列"]}→{target}] 完整归因 {number+1}/{len(loader)}，'
              f'累计{elapsed:.1f}s', flush=True)
        if ns.limit_batches and number + 1 >= ns.limit_batches:
            break
    limited = bool(ns.limit_batches and ns.limit_batches < len(loader))
    dump(folder / '归因进度.json', {'已完成批次': min(len(loader), ns.limit_batches or len(loader)),
                                 '总批次': len(loader),
                                 '状态': '冒烟（未完成全量）' if limited else '全量完成'})
    if not limited:
        dump(folder / '归因完成.json', {'批次数': len(loader), '锚点数': len(loader.dataset),
                                     '目标划分哈希': target_bundle['split_hash'],
                                     '状态': '全量完成'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--part', choices=['markers', 'attribution'], required=True)
    parser.add_argument('--models', nargs='+', default=None)
    parser.add_argument('--cohorts', nargs='+', choices=list(COHORTS), default=list(COHORTS))
    parser.add_argument('--source_cohorts', nargs='+', choices=['HC', 'MDD'],
                        default=['HC', 'MDD'])
    parser.add_argument('--target_cohorts', nargs='+', choices=['HC', 'MDD'],
                        default=['HC', 'MDD'])
    parser.add_argument('--view', default='仅共享人口学')
    parser.add_argument('--occlusion_chunk', type=int, default=8)
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit_batches', type=int, default=None,
                        help='仅处理前 N 个批次；用于冒烟，勿用于正式产物')
    ns = parser.parse_args()
    if ns.batch_size < 8 or ns.batch_size % 8:
        raise ValueError('batch_size 必须是 8 的正整数倍')
    ns.out_dir = ns.out_dir.resolve()
    for directory in ('中间产物', '说明', '图片', '表格'):
        (ns.out_dir / directory).mkdir(parents=True, exist_ok=True)
    if ns.part == 'markers':
        ns.models = ns.models or list(CONFIGS)
        for name in ns.models:
            for cohort in ns.cohorts:
                set_seed(2024)
                model, args, bundle, identity = load_official(name, cohort, ns.device,
                                                              ns.batch_size)
                loader, _, owner = checked_loader(args, bundle, 'test')
                checked_source(args, owner, cohort)
                identity = identity_for(args, identity, owner, ns)
                collect_markers(model, args, bundle, identity, owner, loader, ns)
                del model, loader, owner
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return
    from analysis.analysis_weights import MODELS as REGISTRY, load_registered, registered_target_loader
    ns.models = ns.models or list(REGISTRY)
    if ns.occlusion_chunk < 1:
        raise ValueError('occlusion_chunk 必须为正整数')
    for name in ns.models:
        if name not in REGISTRY:
            raise ValueError(f'未登记的权重：{name}')
        for target in ns.target_cohorts:
            set_seed(2024)
            loader, _, owner, target_args, target_bundle = registered_target_loader(
                name, target, 'test', ns.batch_size)
            wave = normalized_training_wave(name, target, ns)
            for source in ns.source_cohorts:
                set_seed(2024)
                model, source_args, source_bundle, identity = load_registered(
                    name, source, ns.device, ns.batch_size)
                collect_attribution(model, source_args, source_bundle, identity, target, owner,
                                    loader, target_args, target_bundle, wave, ns)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            del loader, owner


if __name__ == '__main__':
    main()
