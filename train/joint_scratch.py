"""Train the entire joint forecaster on HC, then fine-tune on MDD."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from main import (CheckpointSelector, build_data_loader, condition_batch,
                  parse_args as base_args, split_hash)
from model import ROOT, build_model_from_args, load_joint_checkpoint
from models.conditioning import ConditioningConfig
from models.joint_forecast import NeuroTwinJoint
from train.joint_forecast import COHORT, MODES, atomic_save, data_identity, encode_split, sha
from train.optim import ModelEMA, build_scheduler
from train.training_state import TrainingState, load_training_state, save_training_state
from utils.common import set_seed
from utils.condition_schema import DEMO_GROUP, ConditionStats, load_inherited_stats, schema_for


LOSS_NAMES = ('total', 'point_l1', 'joint_nll', 'mae_h1_8', 'mae_h9_16', 'mae_h17_32')


class JointLoss(nn.Module):
    """Duration-weighted L1 plus Gaussian residual NLL, one value per window."""

    def __init__(self):
        super().__init__()
        self.register_buffer('point_weights', torch.tensor([1.] * 8 + [.3] * 8 + [.15] * 16))
        self.nll_weight = .2

    def forward(self, distribution, truth):
        error = (distribution.center - truth).abs().mean(1)
        point = error @ self.point_weights / self.point_weights.sum()
        # Prevent variance from reweighting the gradients that fit the point center.
        residual_nll = replace(distribution, center=distribution.center.detach()).nll(truth).mean(-1)
        short, middle, long = [chunk.mean(-1) for chunk in error.split((8, 8, 16), -1)]
        return torch.stack((point + self.nll_weight * residual_nll, point, residual_nll,
                            short, middle, long), -1)


def transfer_hc(model, hc):
    """Copy the trained HC parameters, keeping only the MDD fields freshly initialized."""
    encoder = model.backbone.conditioner
    if hc['backbone_args']['mode'] != 'pretrain' or (
        hc['condition']['meta']['layout_hash'] != encoder.layout()['demo_layout_hash']
    ):
        raise ValueError('HC 初始化或共享人口学字段契约不一致')
    target = model.state_dict()
    legacy_phase_constants = {'backbone.phase_forecast.bins', 'backbone.phase_forecast.future_steps'}
    source = {key: value for key, value in hc['state_dict'].items()
              if key not in legacy_phase_constants or key in target}
    prefixes = ('backbone.conditioner.delta.',) + tuple(
        f'backbone.conditioner.features.{kind}.{name}.'
        for name in encoder.new_group for kind in ('continuous', 'categorical'))
    expected_new = {key for key in target if key.startswith(prefixes)}
    if set(source) - set(target) or set(target) - set(source) != expected_new:
        raise ValueError('HC→MDD 参数键不一致，新增参数仅允许临床字段适配器')
    target.update(source)
    model.load_state_dict(target, strict=True)


def build_components(args, mode, hc=None):
    if (mode == 'finetune') != (hc is not None):
        raise ValueError('MDD 微调需同一运行的 HC best，HC 阶段使用随机初始化')
    saved = base_args(['--mode', mode, '--data_root', str(args.data_root),
                       '--train_epochs', str(args.epochs),
                       '--batch_size', str(args.batch_size), '--eval_batch_size', str(args.cache_batch),
                       '--num_workers', '0', '--cache_in_memory', 'True'])
    saved.init_weight = saved.pretrained_weight = ''
    saved.from_scratch = mode == 'pretrain'
    saved.freeze_backbone_epochs = 0
    saved.unfreeze_last_layers = saved.tfm_layers
    saved.seed = args.seed
    base = None
    if hc is not None:
        base = load_inherited_stats(hc['condition']['stats'], schema_for(saved.condition_group),
                                    DEMO_GROUP)
    owner = build_data_loader(saved, base)
    bundle = dict(config=ConditioningConfig(
        group=saved.condition_group, arm=saved.condition_arm, d_demo=saved.cond_d_demo,
        d_new=saved.cond_d_new, cond_dim=saved.cond_dim, h_delta=saved.cond_h_delta,
        delta_style=saved.cond_delta_style, dropout_p=saved.cond_dropout_p,
        dropout_seed=saved.cond_dropout_seed).to_dict(),
        stats=owner.get_condition_stats().to_dict(), meta=owner.get_condition_meta(),
        split_hash=split_hash(owner, saved))
    backbone = build_model_from_args(saved, 'cpu', bundle)
    if not 0 < args.sketch_width <= backbone.dim or not 0 < args.rank <= backbone.features:
        raise ValueError('读出维度或随机因子秩超出模型维度')
    generator = torch.Generator().manual_seed(saved.seed)
    sketch = torch.linalg.qr(torch.randn(backbone.dim, args.sketch_width, generator=generator)).Q
    basis = torch.linalg.qr(torch.randn(backbone.features, args.rank, generator=generator)).Q
    model = NeuroTwinJoint(backbone, sketch, basis, train_backbone=True)
    if hc is not None:
        transfer_hc(model, hc)
    return model.to(args.device), saved, bundle, owner


def loss_batch(model, criterion, batch, device, amp):
    if not batch['future_mask'].bool().all():
        raise ValueError('联合训练要求完整 H32 目标')
    history = batch['x'].squeeze(2).to(device, non_blocking=True)
    truth = batch['future'].to(device, non_blocking=True)
    condition = condition_batch(batch, device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        distribution = model(history, condition)
    return criterion(distribution, truth)


@torch.no_grad()
def validate(model, criterion, owner, device, amp):
    model.eval()
    total = torch.zeros(len(LOSS_NAMES), device=device)
    count = 0
    for batch in owner.get_val():
        losses = loss_batch(model, criterion, batch, device, amp)
        total += losses.sum(0)
        count += len(losses)
    return dict(zip(LOSS_NAMES, (total / count).cpu().tolist()))


def save_loss_table(path: Path, records: list[dict]):
    if not records:
        return
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def train_model(model, criterion, saved, bundle, owner, args, protocol):
    device = torch.device(args.device)
    amp = device.type == 'cuda' and saved.amp
    generator = torch.Generator().manual_seed(saved.sampling_seed)
    train = DataLoader(owner.train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator,
                       pin_memory=device.type == 'cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=saved.lr_peak,
                                 weight_decay=saved.weight_decay, betas=(.9, .95),
                                 fused=device.type == 'cuda')
    scheduler = build_scheduler(optimizer, saved)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    ema = ModelEMA(model, decay=saved.ema_decay)
    selector = CheckpointSelector('total', patience=args.patience)
    state_path = args.out / 'training_state.pt'
    checkpoint = args.out / 'joint_best.pt'
    csv_path = args.out / '逐轮损失.csv'
    resume_objects = dict(model=model, criterion=criterion, optimizer=optimizer, scheduler=scheduler,
                          scaler=scaler, ema=ema, loader_generator=generator)
    progress = TrainingState()
    if state_path.exists():
        progress = load_training_state(state_path, **resume_objects)
        if progress.study.get('protocol') != protocol:
            raise ValueError('训练状态与当前运行协议不匹配')
    history = progress.study.get('loss_history', [])
    best_epoch = progress.study.get('best_epoch', 0)
    selector.best, selector.counter = progress.best_metric, progress.patience_counter
    step = progress.global_step
    save_loss_table(csv_path, history)
    print(f'[训练] 训练窗={len(train.dataset)} | batch={args.batch_size} | 每轮={len(train)} 批 '
          f'| epoch上限={args.epochs} | patience={args.patience} | 已完成={progress.epoch}',
          flush=True)
    if progress.early_stopped or progress.epoch >= args.epochs:
        return checkpoint
    with SummaryWriter(str(args.out / 'tensorboard/step'), purge_step=step + 1,
                       flush_secs=30) as batch_writer, SummaryWriter(
        str(args.out / 'tensorboard/epoch'), purge_step=progress.epoch + 1,
        flush_secs=30) as epoch_writer:
        for epoch in range(progress.epoch + 1, args.epochs + 1):
            start = monotonic()
            model.train()
            total = np.zeros(len(LOSS_NAMES), dtype=np.float64)
            seen = 0
            lr = optimizer.param_groups[0]['lr']
            for index, batch in enumerate(train, 1):
                optimizer.zero_grad(set_to_none=True)
                losses = loss_batch(model, criterion, batch, device, amp)
                means = losses.mean(0)
                means[0].backward()
                nn.utils.clip_grad_norm_(model.parameters(), saved.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                ema.update(model)
                values = np.asarray(means.detach().cpu().tolist())
                total += values * len(losses)
                seen += len(losses)
                step += 1
                for key, value in zip(LOSS_NAMES[:3], values[:3]):
                    batch_writer.add_scalar(f'Train/{key}', float(value), step)
                if index == 1 or index % 50 == 0:
                    print(f'[Step] epoch={epoch} batch={index}/{len(train)} step={step} '
                          f'total={values[0]:.6f} point={values[1]:.6f} nll={values[2]:.6f}',
                          flush=True)
            training = dict(zip(LOSS_NAMES, (total / seen).tolist()))
            validation = validate(ema.ema, criterion, owner, device, amp)
            improved, score = selector.step(validation)
            scheduler.step()
            if improved:
                best_epoch = epoch
                atomic_save(checkpoint, dict(version=1, state_dict=ema.ema.state_dict(),
                                             backbone_args=vars(saved), condition=bundle,
                                             epochs={'端到端': {'epoch': epoch, 'score': score}},
                                             protocol=protocol))
            record = dict(epoch=epoch, step=step, lr=lr, best_epoch=best_epoch,
                          patience_counter=selector.counter, seconds=monotonic() - start)
            for split, values in (('Train', training), ('Val', validation)):
                record.update({f'{split}/{key}': value for key, value in values.items()})
                for key, value in values.items():
                    epoch_writer.add_scalar(f'{split}/{key}', value, epoch)
            epoch_writer.add_scalar('Training/lr', lr, epoch)
            epoch_writer.add_scalar('Training/patience_counter', selector.counter, epoch)
            history.append(record)
            progress = TrainingState(epoch=epoch, global_step=step, best_metric=selector.best,
                                     best_metric_name='total', patience_counter=selector.counter,
                                     backbone_unfrozen=True, early_stopped=selector.should_stop,
                                     study={'protocol': protocol, 'loss_history': history,
                                            'best_epoch': best_epoch})
            save_training_state(state_path, **resume_objects, progress=progress)
            save_loss_table(csv_path, history)
            epoch_writer.flush()
            batch_writer.flush()
            print(f'[Epoch] {epoch}/{args.epochs} train={training["total"]:.6f} '
                  f'val={score:.6f} best_epoch={best_epoch} '
                  f'patience={selector.counter}/{args.patience} seconds={record["seconds"]:.1f}',
                  flush=True)
            if selector.should_stop:
                print(f'[早停] epoch={epoch}, best_epoch={best_epoch}', flush=True)
                break
    return checkpoint


def train_stages(args, protocol):
    checkpoints = {}
    for mode in MODES:
        set_seed(args.seed)
        stage = replace_args_out(args, mode)
        stage.out.mkdir(exist_ok=True)
        source = checkpoints.get('pretrain')
        hc = torch.load(source, map_location='cpu', weights_only=True) if source is not None else None
        model, saved, bundle, owner = build_components(stage, mode, hc)
        total = sum(p.numel() for p in model.parameters())
        live = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if live != total:
            raise RuntimeError(f'全模型训练发现被冻结的参数：{total - live}')
        initialization = {'kind': 'random'} if source is None else {
            'kind': 'hc_best', 'sha256': sha(source), 'epoch': hc['epochs']['端到端']['epoch']}
        stage_protocol = {**protocol, 'mode': mode, 'initialization': initialization}
        print(f'[初始化] {COHORT[mode]} {initialization} | trainable={live}/{total} '
              f'| basis_rank={args.rank} | device={args.device}', flush=True)
        checkpoints[mode] = train_model(model, JointLoss().to(args.device), saved, bundle,
                                        owner, stage, stage_protocol)
        del model, owner, hc
        if torch.device(args.device).type == 'cuda':
            torch.cuda.empty_cache()
    return checkpoints


def replace_args_out(args, mode):
    stage = argparse.Namespace(**vars(args))
    stage.out = args.out / ('HC预训练' if mode == 'pretrain' else 'MDD微调')
    return stage


def evaluate_stages(args, checkpoints):
    from analysis.joint_forecast import evaluate_training_run
    for mode, checkpoint in checkpoints.items():
        stage = replace_args_out(args, mode)
        if (stage.out / '评价/联合训练评估汇总.json').exists():
            continue
        model, saved, bundle = load_joint_checkpoint(checkpoint, args.device)
        stats = ConditionStats.from_dict(schema_for(saved.condition_group), bundle['stats'])
        owner = build_data_loader(saved, stats, inherit_all=True)
        cache = stage.out / '中间产物'
        cache.mkdir(exist_ok=True)
        epochs = torch.load(checkpoint, map_location='cpu', weights_only=True)['epochs']
        evaluate_training_run(model, [owner], stage, cache, encode_split, epochs,
                              modes=(mode,), point_path_label='端到端主干点路径')
        del model, owner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--patience', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--cache-batch', type=int, default=32)
    parser.add_argument('--sketch-width', type=int, default=16)
    parser.add_argument('--rank', type=int, default=6)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--samples', type=int, default=24)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.cache_batch, args.samples) < 1:
        parser.error('训练预算、batch、patience 与采样数必须为正')
    args.data_root, args.out = args.data_root.resolve(), args.out.resolve()
    torch.set_num_threads(4)
    set_seed(args.seed)
    if torch.device(args.device).type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('当前环境无法连接 CUDA')
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('当前 CUDA 设备不支持训练使用的 bfloat16')
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    protocol = dict(training_order=['HC_random', 'MDD_from_HC_best'],
                    dataset={mode: data_identity(args.data_root, mode) for mode in MODES},
                    settings={key: val for key, val in vars(args).items()
                              if key not in ('data_root', 'out')},
                    code={name: sha(ROOT / name) for name in (
                        'train/joint_scratch.py', 'train/joint_forecast.py', 'models/joint_forecast.py',
                        'models/tfm.py', 'model.py', 'main.py', 'configs/neurotwin.json',
                        'utils/condition_schema.py', 'utils/dataloader.py',
                        'analysis/joint_forecast.py')})
    args.out.mkdir(parents=True, exist_ok=True)
    identity_file = args.out / '运行协议.json'
    if identity_file.exists():
        if json.loads(identity_file.read_text(encoding='utf-8')) != protocol:
            raise ValueError('运行协议变化，请选择新的输出目录')
    else:
        identity_file.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    checkpoints = train_stages(args, protocol)
    evaluate_stages(args, checkpoints)


if __name__ == '__main__':
    main()
