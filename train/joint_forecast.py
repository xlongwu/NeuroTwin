"""Train the joint-trajectory candidate on the cleaned fixed AAL116 splits."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from main import build_data_loader, condition_batch
from model import ROOT, load_model_checkpoint, load_model_config, verify_checkpoint_hash
from models.joint_forecast import NeuroTwinJoint
from train.optim import ModelEMA
from utils.common import set_seed
from utils.condition_schema import ConditionStats, schema_for
from utils.dataloader import NextPointEvalView


MODES = ('pretrain', 'finetune')
COHORT = dict(zip(MODES, ('HC', 'MDD')))
DATA_FIELDS = ('history', 'target', 'point', 'cpm', 'features', 'history_mean')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_save(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def data_identity(root, mode):
    series = root / 'AAL116_data' / 'Data' / COHORT[mode]
    split = root / f'subject_split_{mode}.json'
    parts = json.loads(split.read_text(encoding='utf-8'))
    ids = [subject for part in ('train', 'val', 'test') for subject in parts[part]]
    disk = {path.stem.removeprefix('ROISignals_') for path in series.glob('ROISignals_*.npz')}
    if not disk or len(set(ids)) != len(ids) or set(ids) != disk:
        raise ValueError(f'{mode} 外部 NPZ 与划分缺失、重复或未全覆盖')
    manifest = hashlib.sha256()
    for path in sorted(series.glob('ROISignals_*.npz')):
        info = path.stat()
        manifest.update(f'{path.name}:{info.st_size}:{info.st_mtime_ns}\n'.encode())
    return {'split_sha256': sha(split), 'series_manifest': manifest.hexdigest(),
            'counts': {part: len(parts[part]) for part in ('train', 'val', 'test')},
            'condition_sha256': sha(root / f'Rest-meta-MDD-V1V2-Merged-{COHORT[mode]}.xlsx')}


def settings(args):
    cfg = load_model_config()
    weight = cfg['weights']['pretrain']
    source = ROOT / weight['path']
    verify_checkpoint_hash(source, weight['sha256'])
    dataset = {mode: data_identity(args.data_root, mode) for mode in MODES}
    # This development run keeps the official initialization and the surviving
    # assignments. A moved test subject could have been seen by the official HC model.
    prior = args.data_root / '质控归档_20261118' / '原始划分'
    for mode in MODES:
        filename = f'subject_split_{mode}.json'
        historical = json.loads((prior / filename).read_text(encoding='utf-8'))
        cleaned = json.loads((args.data_root / filename).read_text(encoding='utf-8'))
        if any(set(cleaned[p]) - set(historical[p]) for p in ('train', 'val', 'test')):
            raise ValueError(f'{mode} 清洗后存在跨历史划分移动，不能沿用 P0 初始化')
    identity = dict(dataset=dataset, source_sha256=weight['sha256'], seed=args.seed,
                    sketch_width=args.sketch_width, epochs=args.epochs, batch_size=args.batch_size,
                    cache_batch=args.cache_batch, device=args.device, samples=args.samples,
                    code={name: sha(ROOT / name) for name in (
                        'models/tfm.py', 'models/joint_forecast.py', 'train/joint_forecast.py',
                        'analysis/joint_forecast.py', 'utils/dataloader.py', 'model.py')})
    return source, identity


def shared_loader(args, saved, bundle, mode):
    run_args = SimpleNamespace(**vars(saved))
    run_args.mode = mode
    run_args.data_root = str(args.data_root)
    run_args.split_file = str(args.data_root / f'subject_split_{mode}.json')
    run_args.condition_file = f'Rest-meta-MDD-V1V2-Merged-{COHORT[mode]}.xlsx'
    run_args.augmentation = {'noise_std': 0.}
    run_args.num_workers = 0
    run_args.persistent_workers = False
    run_args.eval_batch_size = args.cache_batch
    stats = ConditionStats.from_dict(schema_for('hc3'), bundle['stats'])
    return build_data_loader(run_args, stats, inherit_all=True)


@torch.no_grad()
def encode_split(model, owner, mode, split, directory, args):
    path = directory / f'{COHORT[mode]}_{split}.pt'
    if path.exists():
        print(f'[缓存] 复用 {path.name}', flush=True)
        return torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if split == 'train':
        view = NextPointEvalView(owner.base_dataset, owner.train_dataset.subject_indices,
                                 context_length=64, anchors_per_subject=8,
                                 all_future_steps=32, anchor_min_future_steps=32)
        loader = torch.utils.data.DataLoader(view, batch_size=args.cache_batch)
    else:
        loader = getattr(owner, f'get_{split}')()
        view = loader.dataset
    size = len(view)
    data = {
        'history': torch.empty(size, 116, 64),
        'target': torch.empty(size, 116, 32),
        'point': torch.empty(size, 116, 32),
        'cpm': torch.empty(size, 116, 32),
        'features': torch.empty(size, 116, 32, args.sketch_width, dtype=torch.float16),
        'history_mean': torch.empty(size, 116),
    }
    subjects, cutoffs, start = [], [], 0
    for batch_index, batch in enumerate(loader):
        if not batch['future_mask'].bool().all():
            raise ValueError('联合似然需要完整 H32 监督')
        history = batch['x'].squeeze(2).to(args.device)
        cond = condition_batch(batch, args.device)
        point, cpm, features, history_mean = model.encode(history, cond)
        end = start + history.shape[0]
        for name, value in zip(DATA_FIELDS,
                               (history, batch['future'], point, cpm, features, history_mean)):
            data[name][start:end].copy_(value)
        subjects.extend(batch['subj_id'])
        cutoffs.extend(batch['cutoff'].tolist())
        start = end
        if batch_index % 40 == 0:
            print(f'[缓存] {COHORT[mode]} {split} {end}/{size}', flush=True)
    if start != size:
        raise RuntimeError(f'{COHORT[mode]} {split} 缓存中断')
    if not all(torch.isfinite(value).all() for value in data.values()):
        raise ValueError(f'{COHORT[mode]} {split} 含非有限信号或特征')
    data.update(subjects=subjects, cutoffs=cutoffs)
    atomic_save(path, data)
    return data


def combine(arrays, *keys):
    return {key: torch.cat([part[key] for part in arrays]) for key in keys}


def take(data, idx, device, *keys):
    return tuple(data[key][idx].to(device) for key in keys)


def point(model, data, idx, device):
    return model.center(*take(data, idx, device, 'point', 'cpm', 'features', 'history_mean'))


def optimize(stage, module, train_size, valid_size, loss, args, out, lr,
             *, batch_size=None, ema_decay=.995):
    """Epoch checkpoints recover optimizer, sampler and averaged best state."""
    best_file, state_file = out / f'{stage}_best.pt', out / f'{stage}_state.pt'
    batch_size = args.batch_size if batch_size is None else batch_size
    optimizer = torch.optim.AdamW((p for p in module.parameters() if p.requires_grad),
                                 lr=lr, weight_decay=.01)
    ema = ModelEMA(module, decay=ema_decay)
    order = torch.Generator().manual_seed(args.seed)
    best, stalled, start = math.inf, 0, 0
    budget = args.epochs[('中心', '群体分布', '个体分布').index(stage)]
    updates_per_epoch = math.ceil(train_size / batch_size)
    total_updates = budget * updates_per_epoch
    if state_file.exists():
        state = torch.load(state_file, map_location='cpu', weights_only=True)
        module.load_state_dict(state['model'])
        ema.ema.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer'])
        order.set_state(state['random'])
        best, stalled, start = state['best'], state['stalled'], state['epoch']
        print(f'[续训] {stage} 从第 {start + 1} 轮继续', flush=True)
    for epoch in range(start, budget) if stalled < 12 else ():
        total = 0.
        for step, idx in enumerate(torch.randperm(train_size, generator=order).split(batch_size)):
            progress = (epoch * updates_per_epoch + step) / total_updates
            optimizer.param_groups[0]['lr'] = lr * (.15 + .85 * (1 + math.cos(math.pi * progress)) / 2)
            value = loss(module, idx, True).mean()
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            optimizer.step()
            ema.update(module)
            total += float(value.detach()) * len(idx)
        with torch.no_grad():
            score = sum(float(loss(ema.ema, idx, False).sum())
                        for idx in torch.arange(valid_size).split(batch_size)) / valid_size
        if not math.isfinite(score) or not math.isfinite(total):
            raise FloatingPointError(f'{stage} 第 {epoch+1} 轮出现非有限训练或验证损失')
        if score < best:
            best, stalled = score, 0
            atomic_save(best_file, {'epoch': epoch + 1, 'score': score, 'model': ema.ema.state_dict()})
        else:
            stalled += 1
        atomic_save(state_file, dict(epoch=epoch + 1, best=best, stalled=stalled,
                                     model=module.state_dict(), ema=ema.ema.state_dict(),
                                     optimizer=optimizer.state_dict(), random=order.get_state()))
        record = dict(阶段=stage, 轮次=epoch+1, 训练损失=total/train_size, 验证损失=score, 最优=best)
        with (out / '验证训练记录.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        print(record, flush=True)
        if stalled >= 12:
            break
    best_state = torch.load(best_file, map_location='cpu', weights_only=True)
    module.load_state_dict(best_state['model'])
    return {key: best_state[key] for key in ('epoch', 'score')}


@torch.no_grad()
def empirical_dynamics(train, center, device):
    # Use training residuals only. Late residual covariance provides the fixed
    # signed spatial basis. Normalize global horizon amplitudes before fitting.
    late_cov = torch.zeros(116, 116, device=device)
    energy = torch.zeros(116, 32, device=device)
    for idx in torch.arange(len(train['point'])).split(128):
        residual = train['target'][idx].to(device) - point(center, train, idx, device)
        energy += residual.square().sum(0)
        late = residual[..., 16:].transpose(0, 1).reshape(116, -1)
        late_cov += late @ late.T
    late_cov /= len(train['point']) * 16
    energy /= len(train['point'])
    values, vectors = torch.linalg.eigh(late_cov)
    descending = values.flip(0)
    rank = int(torch.searchsorted(descending.cumsum(0), .55 * descending.sum())) + 1
    rank = max(3, min(rank, 6))
    basis = vectors[:, -rank:].flip(1)
    return basis, descending[:rank].clamp_min(1e-5), energy, late_cov


@torch.no_grad()
def repeat_profiles(dynamics, owners, device):
    grouped = []
    for owner in owners:
        base = owner.base_dataset
        for subject in owner.get_train_subjects():
            if base.n_tr(subject) >= 128:
                series = base.get_series(subject)
                grouped.append(torch.from_numpy(series[:, :128].copy()).view(116, 2, 64))
    if not grouped:
        return torch.empty(0, 2, 2, dynamics.basis.shape[1])
    return torch.cat([
        dynamics.profile(chunk.to(device).transpose(1, 2)).cpu()
        for chunk in torch.stack(grouped).split(128)])


@torch.no_grad()
def profile_cache(dynamics, data, device):
    return torch.cat([dynamics.profile(part.to(device)).cpu() for part in data['history'].split(256)])


def complete_training(model, train, val, owners, args, out):
    device = args.device
    epochs = {}
    hist_error = (train['target'] - train['history_mean'][..., None]).abs().mean((0, 1))
    base_error = (train['point'] - train['target']).abs().mean((0, 1))
    skill = (1 - base_error / hist_error.clamp_min(1e-5)).clamp(0, 1)
    smooth = torch.nn.functional.avg_pool1d(
        torch.nn.functional.pad(skill[None, None], (2, 2), mode='replicate'), 5, stride=1)[0, 0]
    weights = (smooth + .15).to(device)
    def center_loss(module, idx, train_phase):
        data = train if train_phase else val
        truth = data['target'][idx].to(device)
        return ((point(SimpleNamespace(center=module), data, idx, device) - truth).abs()
                * weights)[..., 8:].mean((1, 2))
    epochs['中心'] = optimize('中心', model.center, len(train['point']), len(val['point']),
                            center_loss, args, out, lr=.006)

    basis, eigenvalues, energy, covariance = empirical_dynamics(train, model, device)
    from models.joint_forecast import ResidualDynamics
    model.dynamics = ResidualDynamics(basis).to(device)
    dynamics = model.dynamics
    print(f'[联合训练] 训练残差确定因子秩 {basis.shape[1]}', flush=True)
    with torch.no_grad():
        remaining = covariance.diag() - basis.square() @ eigenvalues
        dynamics.log_loading.copy_(.5 * eigenvalues.log())
        dynamics.log_noise.copy_(.5 * remaining.clamp_min(.01).log())
        scale = (energy.mean(0) / energy[:, 16:].mean()).sqrt()
        dynamics.log_scale.copy_(scale[dynamics.knots].clamp_min(.01).log())
    paired = repeat_profiles(dynamics, owners, device)
    for data in (train, val):
        data['profile'] = profile_cache(dynamics, data, device)
        with torch.no_grad():
            data['center'] = torch.cat([
                point(model, data, idx, device).cpu()
                for idx in torch.arange(len(data['point'])).split(128)])
    dynamics.profile_mean.copy_(train['profile'].mean(0))
    dynamics.profile_std.copy_(train['profile'].std(0).clamp_min(.02))
    if len(paired):
        repeat_std = paired.std(0, correction=0).clamp_min(.001)
        corr = ((paired - paired.mean(0)).prod(1).mean(0) / repeat_std.prod(0)).clamp(0, 1)
        dynamics.reliability.copy_(corr)
    else:
        dynamics.reliability.zero_()
    dynamics.load_adjust.requires_grad_(False)
    dynamics.damp_adjust.requires_grad_(False)

    consistency_pairs = paired.to(device)
    def distribution_loss(personalized):
        def loss(module, idx, train_phase):
            data = train if train_phase else val
            center, target, profile = take(data, idx, device, 'center', 'target', 'profile')
            nll = module(center, profile if personalized else None).nll(target).mean(-1)
            if personalized and train_phase and len(consistency_pairs):
                change = module.adjustments(consistency_pairs[idx % len(paired)])
                nll = nll + .05 * (change[:, 0] - change[:, 1]).square().mean((1, 2))
            return nll
        return loss

    n_train, n_val = len(train['point']), len(val['point'])
    epochs['群体分布'] = optimize('群体分布', dynamics, n_train, n_val, distribution_loss(False),
                                args, out, lr=.008)
    dynamics.requires_grad_(False)
    dynamics.load_adjust.requires_grad_(True)
    dynamics.damp_adjust.requires_grad_(True)
    epochs['个体分布'] = optimize('个体分布', dynamics, n_train, n_val, distribution_loss(True),
                                args, out, lr=.015)
    with torch.no_grad():
        ratios = []
        for idx in torch.arange(n_val).split(args.batch_size):
            center, target, profile = take(val, idx, device, 'center', 'target', 'profile')
            std = dynamics(center, profile).variance()[..., 0].sqrt()
            ratios.append(((target[..., 0] - center[..., 0]).abs() / (1.2815515655 * std)).cpu())
        ratios = torch.cat(ratios).flatten()
        coverage = float((ratios <= 1).float().mean())
        multiplier = float(torch.quantile(ratios, .8)) if abs(coverage - .8) > .05 else 1.
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise FloatingPointError('验证集 H1 尺度校准不合法')
        previous = dynamics.log_scale[0].clone()
        dynamics.log_scale[0].add_(math.log(multiplier)).clamp_(-6, 3)
        epochs['H1校准'] = dict(验证原始覆盖=coverage,
                               共同尺度=float((dynamics.log_scale[0] - previous).exp()))
    return epochs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--epochs', type=int, nargs=3, default=[50, 60, 60])
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--cache-batch', type=int, default=32)
    parser.add_argument('--sketch-width', type=int, default=16)
    parser.add_argument('--samples', type=int, default=24)
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.out = args.out.resolve()
    if min(*args.epochs, args.batch_size, args.cache_batch, args.sketch_width, args.samples) < 1:
        parser.error('训练预算、batch、特征维度和采样数必须为正')
    torch.set_num_threads(4)
    set_seed(args.seed)
    args.device = str(torch.device(args.device))
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('当前环境无法连接 CUDA')
    source, identity = settings(args)
    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out / '运行协议.json'
    if record.exists():
        if json.loads(record.read_text(encoding='utf-8')) != identity:
            raise ValueError('恢复时运行协议变化，请选择新输出目录')
    else:
        record.write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[联合训练] {args.out} | {args.device} | {identity["dataset"]}', flush=True)
    backbone, saved, bundle = load_model_checkpoint(source, args.device)
    if args.sketch_width > backbone.dim:
        raise ValueError('特征投影宽度不能超过 CPM 宽度')
    generator = torch.Generator().manual_seed(args.seed)
    sketch = torch.linalg.qr(torch.randn(backbone.dim, args.sketch_width, generator=generator)).Q
    model = NeuroTwinJoint(backbone, sketch, torch.eye(116, 3)).to(args.device).eval()
    owners = [shared_loader(args, saved, bundle, mode) for mode in MODES]
    cache = args.out / '中间产物'
    cache.mkdir(exist_ok=True)
    checkpoint = args.out / 'joint_best.pt'
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location=args.device, weights_only=True)
        from models.joint_forecast import ResidualDynamics
        model.dynamics = ResidualDynamics(payload['state_dict']['dynamics.basis']).to(args.device)
        model.load_state_dict(payload['state_dict'], strict=True)
        epochs = payload['epochs']
    else:
        keys = DATA_FIELDS
        train, val = [
            combine([encode_split(model, owner, mode, split, cache, args)
                     for owner, mode in zip(owners, MODES)], *keys)
            for split in ('train', 'val')]
        epochs = complete_training(model, train, val, owners, args, args.out)
        atomic_save(checkpoint, dict(version=1, state_dict=model.state_dict(),
                                     backbone_args=vars(saved), condition=bundle, epochs=epochs,
                                     protocol=identity))
        del train, val
    from analysis.joint_forecast import evaluate_training_run
    evaluate_training_run(model, owners, args, cache, encode_split, epochs)


if __name__ == '__main__':
    main()
