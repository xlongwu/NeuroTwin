"""可解释与病理方案第一阶段：四份正式权重、全量独立test、每人8锚点。

python -m analysis.interpretability --device cuda:1 --part markers
python -m analysis.interpretability --device cuda:0 --part attribution --models P0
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

from analysis.official_downstream import point
from analysis.official_inference import COHORTS, CONFIGS, checked_loader, load_official
from analysis.pathology_dynamics import autocorrelation_markers, effective_horizon, fc_edges
from main import forecast_batch
from model import ROOT
from utils.common import set_seed
from utils.condition_schema import file_sha256, schema_for

DEFAULT_OUT = ROOT / 'results/可解释与病理分析_20261117'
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


def short_loss(pred, target, stdev):
    return ((point(pred)[:, :, :8] - target[:, :, :8]) / stdev[:, :, 0]).abs().mean((1, 2))


def integrated_gradients(model, x, target, condition, baseline, stats, steps=32):
    """32个梯形区间（33次梯度）保留有符号IG，同时输出completeness残差。"""
    delta = x - baseline
    gradient_sum = torch.zeros_like(x)
    with fixed_revin(model, stats):
        for step in range(steps + 1):
            z = (baseline + delta * (step / steps)).detach().requires_grad_(True)
            pred, _ = model(z, condition=condition)
            loss = short_loss(pred, target, stats[1])
            grad, = torch.autograd.grad(loss.sum(), z)
            gradient_sum += grad.detach() * (.5 if step in (0, steps) else 1.)
        attribution = delta * gradient_sum / steps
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


def reset_module(module):
    for child in module.modules():
        if hasattr(child, 'reset_parameters'):
            child.reset_parameters()


def collect_attribution(model, args, identity, owner, loader, ns):
    private = ns.out_dir / '中间产物' / '阶段一' / (identity['模型'] + '_' + identity['队列'])
    private.mkdir(parents=True, exist_ok=True)
    check_metadata(private / '身份_归因.json', identity)
    mean = torch.as_tensor(training_mean(owner, private), device=ns.device).view(1, -1, 1, 1)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    rng = torch.Generator(device=ns.device).manual_seed(2024)
    started = time.monotonic()
    for number, batch in enumerate(loader):
        path = private / f'归因批次_{number:04d}.npz'
        if path.exists():
            data = load_npz(path)
            if not np.array_equal(data['subjects'], np.asarray(batch['subj_id'], str)) or not np.array_equal(data['cutoff'], batch['cutoff'].numpy()):
                raise ValueError('归因断点锚点不一致')
            continue
        # 每批的随机对照种子独立，断点续跑不改变已经登记的随机对照。
        rng.manual_seed(2024 + number)
        x, target, mask, _, cond = forecast_batch(batch, torch.device(ns.device))
        if not torch.all(mask > 0):
            raise ValueError('归因必须使用完整H32未来')
        stats = tuple(z.detach() for z in model.rev_norm._get_statistics(x))
        baseline = mean.expand_as(x)
        with torch.no_grad():
            attention = []
            def capture(module, inputs, output):
                probabilities, _ = attention_probabilities(module, *inputs)
                attention.append(probabilities.mean((1, 2, 3)).cpu().numpy())
            handles = [b.attn_roi.register_forward_hook(capture) for b in model.blocks]
            try:
                full, _ = model(x, condition=cond)
            finally:
                for handle in handles:
                    handle.remove()
            with permuted_attention(model.blocks[-1].attn_roi, rng):
                permuted, _ = model(x, condition=cond)
            attention_delta = (point(full)[:, :, :8] - point(permuted)[:, :, :8]).abs().mean((1, 2))
        ig, error, loss_delta = integrated_gradients(model, x, target, cond, baseline, stats)
        # B5同锚点grad×input对照：使用正式前向（重新估计RevIN），保持B5定义。
        z = x.detach().requires_grad_(True)
        pred, _ = model(z, condition=cond)
        grad, = torch.autograd.grad((point(pred)[:, :, :8] - target[:, :, :8]).abs().mean((1, 2)).sum(), z)
        data = {'IG': ig.abs().squeeze(2).cpu().numpy(),
                'IG有符号和': ig.sum((1, 2, 3)).cpu().numpy(),
                'completeness残差': error.cpu().numpy(), '目标损失差': loss_delta.cpu().numpy(),
                'gradient乘input': (grad * z).abs().squeeze(2).detach().cpu().numpy(),
                '注意力': np.stack(attention, axis=1), '注意力置换输出改变量': attention_delta.cpu().numpy()}
        del pred, grad, z
        time_order = torch.randperm(x.shape[-1], generator=rng, device=x.device)
        random_input_ig, _, _ = integrated_gradients(model, x[..., time_order], target, cond, baseline, stats)
        data['随机化_输入时间置乱'] = random_input_ig.abs().mean((2, 3)).cpu().numpy()
        # 累计随机化，使用拷贝，绝不重置正式模型或写回权重。
        randomized = copy.deepcopy(model)
        stages = [('CPM头', randomized.cpm_head),
                  *[(f'主干逆序{i+1}', block) for i, block in enumerate(reversed(randomized.blocks))]]
        with torch.random.fork_rng(devices=[torch.device(ns.device).index] if ns.device.startswith('cuda') else []):
            torch.manual_seed(2024 + number)
            for name, module in stages:
                reset_module(module)
                random_ig, _, _ = integrated_gradients(randomized, x, target, cond, baseline, stats)
                data['随机化_' + name] = random_ig.abs().mean((2, 3)).cpu().numpy()
        del randomized
        shuffled = x[..., torch.randperm(x.shape[-1], generator=rng, device=x.device)]
        random_ig, _, _ = integrated_gradients(model, shuffled, target, cond, baseline, stats)
        data['输入随机化'] = random_ig.abs().mean((2, 3)).cpu().numpy()
        # ROI×8TR块遮挡：所有116×8位置、所有被试、所有锚点，保持固定RevIN。
        effects = defaultdict(list)
        with torch.no_grad(), fixed_revin(model, stats):
            full_fixed, _ = model(x, condition=cond)
            for roi in range(x.shape[1]):
                for block in range(8):
                    occluded = x.clone()
                    occluded[:, roi, :, block*8:(block+1)*8] = baseline[:, roi, :, block*8:(block+1)*8]
                    changed, _ = model(occluded, condition=cond)
                    for key, value in distribution_changes(full_fixed[:, :, :8], changed[:, :, :8], target[:, :, :8]).items():
                        if key in ('ΔMAE', '输出改变量', 'Δpinball', 'Δ覆盖率', 'Δ区间宽度', '分位值改变量'):
                            effects['短程_' + key].append(value.cpu().numpy())
                    for key, value in distribution_changes(full_fixed, changed, target).items():
                        if key in ('ΔPSD保真', 'ΔFC保真'):
                            effects['全程_' + key].append(value.cpu().numpy())
                if roi % 29 == 0:
                    print(f'[{identity["模型"]}/{identity["队列"]}] 归因批次{number+1}/{len(loader)} 遮挡ROI {roi+1}/116', flush=True)
        data.update({k: np.stack(v, -1).reshape(len(x), 116, 8) for k, v in effects.items()})
        data['subjects'], data['cutoff'] = np.asarray(batch['subj_id'], str), batch['cutoff'].numpy()
        save_npz(path, **data)
        elapsed = time.monotonic() - started
        dump(private / '归因进度.json', {'已完成批次': number+1, '总批次': len(loader),
                                       '耗时秒': elapsed, '状态': '运行中'})
        print(f'[{identity["模型"]}/{identity["队列"]}] 完整归因 {number+1}/{len(loader)}，累计{elapsed:.1f}s', flush=True)
    dump(private / '归因完成.json', {'批次数': len(loader), '状态': '全量完成'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--part', choices=['markers', 'attribution'], required=True)
    parser.add_argument('--models', nargs='+', choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument('--cohorts', nargs='+', choices=list(COHORTS), default=list(COHORTS))
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    ns = parser.parse_args()
    ns.out_dir = ns.out_dir.resolve()
    for directory in ('中间产物', '说明', '图片', '表格'):
        (ns.out_dir / directory).mkdir(parents=True, exist_ok=True)
    for name in ns.models:
        for cohort in ns.cohorts:
            set_seed(2024)
            model, args, bundle, identity = load_official(name, cohort, ns.device, ns.batch_size)
            loader, _, owner = checked_loader(args, bundle, 'test')
            checked_source(args, owner, cohort)
            identity = identity_for(args, identity, owner, ns)
            if ns.part == 'markers':
                collect_markers(model, args, bundle, identity, owner, loader, ns)
            else:
                collect_attribution(model, args, identity, owner, loader, ns)
            del model, loader, owner
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
