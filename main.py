# coding=utf-8
"""NeuroTwin 唯一训练入口：HC 概率预训练 → MDD 条件微调。"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from time import monotonic

import torch
from tqdm import tqdm

from model import build_model_from_args, load_model_config
from models.conditioning import ConditioningConfig
from models.probabilistic import DEFAULT_SAMPLE_SEED
from models.temporal_calibration import FIT_LAGS, HELD_OUT_LAGS
from train.forecast_metrics import (H32_STAGE_LABELS, h32_stage_metrics,
                                    horizon_metrics, network_spectral_metrics,
                                    sample_long_horizon_metrics)
from train.optim import (ModelEMA, build_optimizer, build_scheduler, load_initial_weights,
                         read_checkpoint, save_checkpoint,
                         set_trainability, set_training_mode, unfreeze_while_preserving_state)
from train.prob_losses import ProbabilisticForecastLoss, compute_probabilistic_horizon_metrics
from train.paired_horizon import paired_horizon_log_scores, paired_horizon_metrics
from train.training_state import (TrainingState, load_training_state,
                                  read_training_state_metadata, restore_rng_state,
                                  save_training_state)
from utils.common import set_seed, str2bool
from utils.dataloader import NeuroTwinDataLoader
from utils.condition_schema import DEMO_GROUP, ConditionStats, load_inherited_stats, schema_for

def condition_batch(batch, device):
    """把字段级条件张量搬到 device，返回模型 ``condition=`` 所需的 dict 或 None。

    ``cond_raw`` 只服务诊断/置换对照，不进模型，因此这里刻意不透传。
    三个必需键缺一即报错：静默降级成「无条件」会让对照臂悄悄变成不同的模型。
    """
    if 'cond_z' not in batch:
        return None
    missing = [k for k in ('cond_z', 'cond_code', 'cond_mask') if k not in batch]
    if missing:
        raise KeyError(f'条件批次缺少必需键 {missing}')
    out = {
        'cond_z': batch['cond_z'].to(device, non_blocking=True),
        'cond_code': batch['cond_code'].to(device, non_blocking=True),
        'cond_mask': batch['cond_mask'].to(device, non_blocking=True),
    }
    if 'subject_index' in batch:
        out['subject_index'] = batch['subject_index'].to(device, non_blocking=True)
    return out


def split_hash(dl, args) -> str:
    """被试划分的规范哈希：所有对照臂必须共享同一 cohort/split（验收 F）。

    只依赖 train/val/test 的被试名单（排序后），因此不同 seed 的重复运行、以及
    同一划分下的不同条件臂得到相同哈希；名单变化立即暴露。
    """
    import hashlib
    import json
    payload = {'mode': str(args.mode),
               'train': sorted(dl.train_subjects),
               'val': sorted(dl.val_subjects),
               'test': sorted(dl.test_subjects)}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()[:16]


class CheckpointSelector:
    """按单一验证指标跟踪 best checkpoint 与 patience（指标越低越好）。

    指标键在构造时固定：单步与多步 MAE 量纲不同、数值不可比较，因此同一 run
    内不允许中途换判据，也不继承其他判据的历史 best 值。
    """

    def __init__(self, metric_key: str, metric_name: str = '', patience: int = 1):
        if not metric_key:
            raise ValueError('metric_key 不能为空')
        if int(patience) < 1:
            raise ValueError(f'patience 必须 >= 1，收到 {patience}')
        self.metric_key = metric_key
        self.metric_name = metric_name or metric_key
        self.patience = int(patience)
        self.best = float('inf')
        self.counter = 0

    def step(self, metrics) -> tuple:
        """消费一个 epoch 的验证指标，返回 ``(is_best, current)`` 并更新 patience。"""
        if self.metric_key not in metrics:
            raise KeyError(
                f'验证结果缺少选优指标 {self.metric_key}；'
                f'可用键示例: {sorted(k for k in metrics if k.startswith("metric_"))[:8]}')
        current = float(metrics[self.metric_key])
        if not math.isfinite(current):
            raise ValueError(
                f'{self.metric_key} 为非有限值 {current}，无法据此选优；'
                '请先排查该 epoch 的动态预测是否发散，而不是让 NaN 参与比较。')
        is_best = current < self.best
        if is_best:
            self.best = current
            self.counter = 0
        else:
            self.counter += 1
        return is_best, current

    @property
    def should_stop(self) -> bool:
        return self.counter >= self.patience


def check_seed_separation(args):
    """方案 §四：模型 seed / 采样 seed / Condition Dropout seed / 概率采样 sample_seed 必须是独立随机流。"""
    flags = ('seed', 'sampling_seed', 'cond_dropout_seed', 'sample_seed')
    absent = [f for f in flags if not hasattr(args, f)]
    if absent:
        raise ValueError(
            f'缺少随机来源参数 {absent}：请经 main.py 的 argparse 入口调用，'
            '不要构造缺参的 Namespace（方案 §四 的分离要求无法在没有取值的条件下核验）。')
    seen = {}
    for flag in flags:
        value = int(getattr(args, flag))
        if value in seen:
            raise ValueError(
                f'随机来源必须两两分离（方案 §四）：--{flag}={value} 与 '
                f'--{seen[value]} 同值。')
        seen[value] = flag


def condition_loader_kwargs(args, bundle=None) -> dict:
    group = args.condition_group
    base = (ConditionStats.from_dict(schema_for(group), bundle['stats'])
            if bundle is not None else None)
    return dict(condition_group=group, condition_file=args.condition_file or None,
                split_file=args.split_file or None, condition_base_stats=base,
                condition_stats_mode='inherit' if base is not None else 'fit')


def forecast_batch(batch, device):
    return (batch['x'].to(device, non_blocking=True),
            batch['future'].to(device, non_blocking=True),
            batch['future_mask'].to(device, non_blocking=True),
            batch['x_last'].to(device, non_blocking=True),
            condition_batch(batch, device))


def build_data_loader(args, base_stats=None, inherit_all=False):
    return NeuroTwinDataLoader(
        data_root=args.data_root, mode=args.mode, batch_size=args.batch_size,
        condition_group=args.condition_group, condition_file=args.condition_file or None,
        split_file=args.split_file or None, condition_base_stats=base_stats,
        condition_stats_mode='inherit' if inherit_all else 'fit',
        clinical_file=args.clinical_file, num_workers=args.num_workers,
        pin_memory=args.pin_memory, seed=args.seed, val_ratio=args.val_ratio,
        test_ratio=args.test_ratio, stratify_bins=args.stratify_bins,
        cache_in_memory=args.cache_in_memory, persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor, eval_batch_size=args.eval_batch_size,
        task_mode='next_timepoint', bold_source='raw', graph_source='history_fc',
        num_rois=args.num_rois, calibration_length=args.calibration_length,
        random_context=args.random_context, random_cutoff=args.random_cutoff,
        train_samples_per_subject=args.train_samples_per_subject,
        subject_cache_size=args.subject_cache_size, sampling_seed=args.sampling_seed,
        context_min=args.context_min, context_max=args.context_max, forecast_offsets=[1],
        eval_context_length=args.eval_context_length,
        eval_anchors_per_subject=args.eval_anchors_per_subject,
        train_rollout_steps=args.cpm_horizon, train_anchor_max_offset=args.cpm_horizon,
        eval_all_future_steps=args.cpm_horizon, eval_anchor_min_future_steps=args.cpm_horizon,
        eval_rollout_tasks_per_subject=0, eval_rollout_steps=0)


@torch.no_grad()
def evaluate_tfm(model, data_loader, criterion, device, args) -> dict:
    model.eval()
    amp = device.type == 'cuda' and bool(getattr(args, 'amp', False))
    num_samples = int(getattr(args, 'num_samples', 24))
    sample_seed = int(getattr(args, 'sample_seed', DEFAULT_SAMPLE_SEED))
    val_gen = torch.Generator(device=device).manual_seed(sample_seed)
    inner = getattr(model, '_orig_mod', model)
    report_pls = criterion.lambda_pls > 0 or getattr(inner, 'temporal_calibrator', None) is not None
    values = defaultdict(lambda: defaultdict(list))
    loss_sums = {}
    n_batches = 0
    for batch in data_loader:
        x, target, mask, anchor, cond = forecast_batch(batch, device)
        history_tail = x[:, :, 0, -32:]
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            pred, aux = model(x, condition=cond, num_samples=num_samples, generator=val_gen)
            paired = (paired_horizon_log_scores(pred, target, aux, mask,
                        lags=FIT_LAGS + HELD_OUT_LAGS) if report_pls else None)
            fit_pairs = (paired[0][:, :len(FIT_LAGS)], paired[1][:, :len(FIT_LAGS)]) if paired is not None else None
            loss, stats = criterion(
                pred, aux['L'], aux['sigma'], target, mask, anchor, history_tail,
                samples=aux['samples'], paired_scores=fit_pairs,
                subject_index=cond.get('subject_index') if cond is not None else None,
            )
        n_batches += 1
        for name, val in {**stats, 'metric_total': loss.detach()}.items():
            v_f = val.float()
            loss_sums[name] = v_f if name not in loss_sums else loss_sums[name] + v_f
        stages = h32_stage_metrics(pred, target, mask, anchor, include_local=True)
        steps = horizon_metrics(pred, target, mask, anchor)
        net_spec = network_spectral_metrics(
            pred, target, mask, history_tail,
            tr_seconds=float(getattr(args, 'tr_seconds', 2.0)),
            dfc_window=int(getattr(args, 'dfc_window', 8)),
            dfc_stride=int(getattr(args, 'dfc_stride', 4)),
        )
        sample_spec = sample_long_horizon_metrics(
            aux['samples'], target, mask, history_tail,
            tr_seconds=float(getattr(args, 'tr_seconds', 2.0)),
            dfc_window=int(getattr(args, 'dfc_window', 8)),
            dfc_stride=int(getattr(args, 'dfc_stride', 4)),
        )
        prob_h, prob_s = compute_probabilistic_horizon_metrics(
            pred, aux['L'], aux['sigma'], aux['samples'], target, mask
        )
        if paired is not None:
            prob_s.update(paired_horizon_metrics(*paired))
        # 小批量搬到 CPU，避免逐指标触发设备同步。
        stages = {k:v.cpu().tolist() for k,v in stages.items()}
        steps = {k:v.cpu().tolist() for k,v in steps.items()}
        net_spec = {k:v.cpu().tolist() for k,v in net_spec.items()}
        sample_spec = {k: v.cpu().tolist() for k, v in sample_spec.items()}
        prob_h_cpu = {k: v.cpu().tolist() for k, v in prob_h.items()}
        prob_s_cpu = {k: v.cpu().tolist() for k, v in prob_s.items()}
        for i, sid in enumerate(batch['subj_id']):
            skey = str(sid)
            for metric, rows in stages.items():
                for j, label in enumerate(H32_STAGE_LABELS):
                    if label == 'H1':
                        continue
                    val = rows[i][j]
                    if math.isfinite(val):
                        values[f'metric_{metric}_{label.lower()}'][skey].append(val)
            for metric, rows in steps.items():
                for j, val in enumerate(rows[i]):
                    if math.isfinite(val):
                        values[f'metric_{metric}_h{j+1}'][skey].append(val)
            for metric, rows in net_spec.items():
                val = rows[i]
                if math.isfinite(val):
                    values[f'metric_{metric}'][skey].append(val)
            for metric, rows in sample_spec.items():
                val = rows[i]
                if math.isfinite(val):
                    values[f'metric_{metric}'][skey].append(val)
            for metric, rows in prob_h_cpu.items():
                finite_all = [v for v in rows[i] if math.isfinite(v)]
                if finite_all:
                    values[f'metric_{metric}'][skey].append(sum(finite_all) / len(finite_all))
            for metric, rows in prob_s_cpu.items():
                val = rows[i]
                if math.isfinite(val):
                    values[f'metric_{metric}'][skey].append(val)
    metrics = {key: float((total / max(n_batches, 1)).cpu()) for key, total in loss_sums.items()}
    for name, subjects in values.items():
        means = [sum(rows)/len(rows) for rows in subjects.values()]
        metrics[name] = sum(means)/len(means)
        metrics[f'{name}_n_subjects'] = len(means)
    if getattr(inner, 'temporal_calibrator', None) is not None:
        for lag, value in zip(FIT_LAGS, inner.temporal_calibrator.coefficients):
            metrics[f'lcr_weight_lag{lag}'] = float(value.cpu())
    rho_z, rho_u = inner.cov_head.rho_values()
    metrics['cov_rho_z_mean'] = float(rho_z.mean().cpu())
    metrics['cov_rho_u_mean'] = float(rho_u.mean().cpu())
    freq_z = inner.cov_head.freq_values()
    metrics['cov_freq_z_mean_hz'] = float(freq_z.mean().cpu())
    freq_u = inner.cov_head.local_freq_values()
    if freq_u is not None:
        metrics['cov_freq_u_mean_hz'] = float(freq_u.mean().cpu())
        metrics['cov_freq_u_std_hz'] = float(freq_u.std(unbiased=False).cpu())
    gate_vals = 2.0 * torch.sigmoid(inner.cpm_head.loop_core.graph_horizon_logits.float())
    metrics['loop_graph_gate_h1_8'] = float(gate_vals[:, :8].mean().cpu())
    metrics['loop_graph_gate_h17_32'] = float(gate_vals[:, 16:].mean().cpu())
    sign_params = [b.attn_roi.beta_sign.detach().abs().float() for b in inner.blocks]
    sign_params.append(inner.cpm_head.loop_core.beta_sign_steps.detach().abs().float().reshape(-1))
    metrics['graph_beta_sign_abs_mean'] = float(torch.cat(sign_params).mean().cpu())
    # FC/dFC 感知 staged 选模（长程 PSD/FC/dFC 取采样轨口径，另留均值轨诊断值）与联合概率选模
    metrics['metric_selection_h32_mean'] = (
        0.40 * metrics['metric_mae_h1_8']
        + 0.20 * metrics['metric_mae_h9_16']
        + 0.15 * (1.0 - metrics.get('metric_psd_shape_pcc_h17_32', 0.0))
        + 0.10 * (1.0 - metrics.get('metric_temporal_pcc_h1_8', 0.0))
        + 0.15 * (1.0 - metrics.get('metric_fc64_pcc', 0.0))
        + 0.10 * (1.0 - metrics.get('metric_dfc_pattern_pcc', 0.0))
        + 0.05 * abs(1.0 - metrics.get('metric_dfc_variability_ratio', 0.0))
    )
    metrics['metric_selection_h32'] = (
        0.40 * metrics['metric_mae_h1_8']
        + 0.20 * metrics['metric_mae_h9_16']
        + 0.15 * (1.0 - metrics.get('metric_sample_psd_shape_pcc_h17_32', 0.0))
        + 0.10 * (1.0 - metrics.get('metric_temporal_pcc_h1_8', 0.0))
        + 0.15 * (1.0 - metrics.get('metric_sample_fc64_pcc', 0.0))
        + 0.10 * (1.0 - metrics.get('metric_sample_dfc_pattern_pcc', 0.0))
        + 0.05 * abs(1.0 - metrics.get('metric_sample_dfc_variability_ratio', 0.0))
    )
    metrics['metric_selection_prob'] = (
        0.50 * metrics['metric_selection_h32']
        + 0.25 * metrics['metric_energy_score']
        + 0.25 * metrics['metric_variogram_score']
        + 0.10 * metrics['metric_nll']
    )
    return metrics


def _resume_argument_mismatches(saved: dict, current: dict) -> dict:
    ignored = {'checkpoint_dir','name','pretrained_weight',
               'resume','save_training_state',
               'eval_after_train','device','config'}
    if current['train_epochs'] >= saved['train_epochs']:
        ignored.add('train_epochs')
    return {k:(saved.get(k),current.get(k)) for k in sorted(current)
            if k not in ignored and saved.get(k)!=current.get(k)}


def _inspect_resume_file(path: str) -> tuple[str, dict]:
    """识别 --resume 目标是完整训练状态（state）还是模型权重（checkpoint）。"""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f'续训文件不存在：{p}')
    raw = torch.load(p, map_location='cpu', weights_only=False)
    if isinstance(raw, dict) and 'plain' in raw and 'optimizer_layout' in raw:
        return 'state', read_training_state_metadata(p)
    return 'checkpoint', read_checkpoint(p)


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument('--mode', choices=['pretrain', 'finetune'], default='pretrain')
    pre.add_argument('--config', default='')
    known, _ = pre.parse_known_args(argv)
    cfg = load_model_config(known.config or None)
    training_defaults = {**cfg['training'],
                         **cfg.get('training_by_mode', {}).get(known.mode, {})}
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', choices=['pretrain','finetune'], default='pretrain')
    parser.add_argument('--config', default='', help='训练配置 JSON；默认基础概率基线（configs/neurotwin.json），局域复振子与共享阻尼校准版使用 configs/experiments/local_osc_calibrated.json')
    for section in ('architecture','loss','probabilistic','training','data_and_split'):
        items = training_defaults if section == 'training' else cfg.get(section, {})
        for key, val in items.items():
            if key in ('conditioning', 'forecast_offsets'):
                continue
            kind = str2bool if isinstance(val,bool) else int if val is None else type(val)
            parser.add_argument('--'+key, type=kind, default=val)
    condition = cfg['data_and_split']['conditioning']
    for key,val in condition.items():
        if key not in ('pretrain','finetune'):
            kind = str2bool if isinstance(val,bool) else type(val)
            parser.add_argument('--'+key, type=kind, default=val)
    parser.add_argument('--condition_group', default='')
    parser.add_argument('--condition_arm', choices=['demo','cat'], default='')
    parser.add_argument('--condition_file', default='')
    parser.add_argument('--split_file', default='')
    parser.add_argument('--name', default='')
    parser.add_argument('--device', default='')
    parser.add_argument('--pretrained_weight', default='')
    parser.add_argument('--resume', default='',
                        help='断点续训：指定已有训练状态（*_state.pt）或权重文件（*_last.pt/*_best.pt），继续训练至最大 epoch 或早停')
    parser.add_argument('--save_training_state', dest='save_training_state', action='store_true',
                        help='每轮保存原子完整训练状态供断点续训（默认开启）')
    parser.add_argument('--no_save_training_state', dest='save_training_state', action='store_false',
                        help='关闭每轮完整训练状态保存')
    parser.add_argument('--no_eval_after_train', dest='eval_after_train', action='store_false')
    parser.set_defaults(eval_after_train=cfg['training'].get('eval_after_train', True),
                        save_training_state=True)
    args = parser.parse_args(argv)
    args.name = args.name or ('HC' if args.mode == 'pretrain' else 'MDD')
    args.condition_group = args.condition_group or condition[args.mode]['condition_group']
    args.condition_arm = args.condition_arm or condition[args.mode]['condition_arm']
    args.split_file = args.split_file or str(Path(args.data_root)/f'subject_split_{args.mode}.json')
    args.pretrained_weight = (args.pretrained_weight
                              or str(Path(args.checkpoint_dir)/'HC'/'pretrain_best.pt'))
    args.model_arch, args.task_mode, args.bold_source, args.graph_source = 'tfm','next_timepoint','raw','history_fc'
    args.forecast_offsets = '1'
    return args


def main(args):
    cfg = load_model_config(getattr(args, 'config', '') or None)
    check_seed_separation(args)
    if getattr(args, 'use_lcr', False) or getattr(args, 'lambda_pls', 0.) > 0 or getattr(args, 'use_local_osc', False):
        cohort = 'HC' if args.mode == 'pretrain' else 'MDD'
        if not (Path(args.data_root) / 'AAL116_data' / 'Data' / cohort).is_dir():
            raise FileNotFoundError('跨时距依赖/局域复振子联合训练需要指定包含 AAL116_data/Data 的外部数据根目录')
        if not Path(args.split_file).is_file():
            raise FileNotFoundError(f'跨时距依赖/局域复振子联合训练需要已有固定划分: {args.split_file}')
    if args.mode == 'pretrain':
        args.freeze_backbone_epochs = 0
        args.unfreeze_last_layers = args.tfm_layers
    if args.cpm_horizon != 32 or args.context_min != 64 or args.context_max != 64 or args.random_context:
        raise ValueError('当前正式概率模型使用固定 K64 / H32')
    if args.sample_fidelity_count < 1:
        raise ValueError(f'sample_fidelity_count 必须 >= 1，收到 {args.sample_fidelity_count}')
    if not 0.0 <= args.delta_far_floor <= 1.0:
        raise ValueError(f'delta_far_floor 必须位于 [0, 1]，收到 {args.delta_far_floor}')
    torch.set_num_threads(args.num_threads)
    torch.multiprocessing.set_sharing_strategy('file_system')
    set_seed(args.seed)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    amp = device.type == 'cuda' and args.amp
    if device.type == 'cuda' and args.tf32:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    stage_key = 'pretrain' if args.mode == 'pretrain' else 'finetune'
    resume_kind, resume_payload = _inspect_resume_file(args.resume) if args.resume else (None, None)
    resume_meta = resume_payload if resume_kind == 'state' else None
    progress = resume_meta['progress'] if resume_meta else None
    ckpt_cfg = resume_payload['config'] if resume_kind == 'checkpoint' else None
    if progress:
        mismatch = _resume_argument_mismatches(progress['study']['args'], vars(args))
        if mismatch:
            raise ValueError(f'续训配置不匹配: {mismatch}')
        base = ConditionStats.from_dict(schema_for(args.condition_group), progress['study']['condition_stats'])
    elif ckpt_cfg is not None:
        if ckpt_cfg['args']['mode'] != args.mode:
            raise ValueError(
                f'续训权重阶段为 {ckpt_cfg["args"]["mode"]}，与当前 --mode {args.mode} 不一致；'
                'HC→MDD 迁移请使用 --pretrained_weight')
        for key, default in (('use_lcr', False), ('lambda_pls', 0.0), ('use_local_osc', False)):
            if ckpt_cfg['args'].get(key, default) != getattr(args, key, default):
                raise ValueError(f'续训权重的 {key} 与当前训练配置不一致')
        base = ConditionStats.from_dict(schema_for(args.condition_group), ckpt_cfg['condition']['stats'])
    elif args.mode == 'pretrain':
        base = None
    else:
        payload = read_checkpoint(args.pretrained_weight)['config']['condition']['stats']
        base = load_inherited_stats(payload, schema_for(args.condition_group), DEMO_GROUP)
    loader = build_data_loader(args, base, inherit_all=bool(resume_kind))
    train_data, val_data = loader.get_train(), loader.get_val()
    stats = loader.get_condition_stats().to_dict()
    bundle = dict(config=ConditioningConfig(
        group=args.condition_group, arm=args.condition_arm, d_demo=args.cond_d_demo,
        d_new=args.cond_d_new, cond_dim=args.cond_dim, h_delta=args.cond_h_delta,
        delta_style=args.cond_delta_style, dropout_p=args.cond_dropout_p,
        dropout_seed=args.cond_dropout_seed).to_dict(),
        stats=stats, meta=loader.get_condition_meta(), split_hash=split_hash(loader,args))
    if progress and (progress['study']['condition_stats'] != stats or
                     progress['study']['split_hash'] != bundle['split_hash']):
        raise ValueError('续训条件统计量或被试划分不一致')
    if ckpt_cfg is not None and (ckpt_cfg['condition']['stats'] != stats or
                                 ckpt_cfg['condition']['split_hash'] != bundle['split_hash']):
        raise ValueError('续训权重的条件统计量或被试划分不一致')
    model = build_model_from_args(args, device, bundle)
    if progress:
        migration = progress['study']['initialization']
    elif ckpt_cfg is not None:
        model.load_state_dict(resume_payload['state_dict'], strict=True)
        migration = ckpt_cfg.get('initialization', {'source': str(args.resume)})
    elif args.mode == 'pretrain':
        migration = {'source': 'random_initialization'}
    else:
        migration = load_initial_weights(model, args.pretrained_weight, args)
    criterion = ProbabilisticForecastLoss(
        fidelity_loss_kwargs={k: getattr(args, k) for k in cfg['loss']},
        tr_seconds=args.tr_seconds,
        lambda_fidelity=args.lambda_fidelity,
        lambda_nll=args.lambda_nll,
        lambda_pls=getattr(args, 'lambda_pls', 0.0),
        lambda_es=args.lambda_es,
        lambda_vs=args.lambda_vs,
        vs_order=args.vs_order,
        lambda_loop_ds=args.lambda_loop_ds,
        sample_fidelity_count=args.sample_fidelity_count,
    ).to(device)
    if ckpt_cfg is not None and isinstance(ckpt_cfg.get('loss_weights'), dict):
        with torch.no_grad():
            for name, weight in ckpt_cfg['loss_weights'].items():
                if name in criterion.fidelity_loss.log_variances and weight > 0:
                    criterion.fidelity_loss.log_variances[name].fill_(-math.log(2.0 * float(weight)))
    unfrozen = args.freeze_backbone_epochs == 0
    last_layers = args.unfreeze_last_layers
    set_trainability(model,args.mode,unfrozen,last_layers)
    if args.mode == 'pretrain':
        for p in model.parameters():
            p.requires_grad_(True)
    optimizer = build_optimizer(model,criterion,args)
    steps_per_epoch = max(1, len(train_data))
    unfreeze_warmup_epochs = max(0.0, float(getattr(args, 'unfreeze_warmup_epochs', 0)))
    unfreeze_warmup_steps = int(round(unfreeze_warmup_epochs * steps_per_epoch))
    scheduler = build_scheduler(
        optimizer, args, steps_per_epoch=steps_per_epoch,
        unfreeze_warmup_steps=unfreeze_warmup_steps,
    )
    resume_unfrozen = ((progress and progress['backbone_unfrozen'])
                       or (ckpt_cfg is not None and bool(ckpt_cfg.get('backbone_unfrozen', False))))
    if resume_unfrozen and not unfrozen:
        set_trainability(model,args.mode,True,last_layers)
        unfreeze_while_preserving_state(model,optimizer,args)
        scheduler.sync_param_groups()
        unfrozen = True
    scaler = torch.amp.GradScaler('cuda',enabled=amp)
    ema = ModelEMA(model,args.ema_decay)
    if args.compile and device.type=='cuda':
        model = torch.compile(model,dynamic=True)
    selector = CheckpointSelector('metric_selection_prob',patience=args.patience)
    if progress:
        run_dir = Path(args.resume).resolve().parent
        restored = load_training_state(args.resume,model=model,criterion=criterion,
            optimizer=optimizer,scheduler=scheduler,scaler=scaler,ema=ema,
            loader_generator=loader.loader_generator,restore_rng=False)
        start, global_step = restored.epoch, restored.global_step
        selector.best,selector.counter = restored.best_metric,restored.patience_counter
    elif ckpt_cfg is not None:
        run_dir = Path(args.resume).resolve().parent
        start = int(ckpt_cfg.get('epoch_1based', int(ckpt_cfg.get('epoch', -1)) + 1))
        global_step = start * steps_per_epoch
        if math.isfinite(float(ckpt_cfg.get('val_metric', float('inf')))):
            selector.best = float(ckpt_cfg['val_metric'])
        ema.num_updates = global_step
        scheduler.last_epoch = global_step
        for group, base_lr, fn in zip(optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas):
            group['lr'] = base_lr * fn(global_step)
    else:
        run_dir = Path(args.checkpoint_dir)/args.name
        if run_dir.exists():
            index=2
            while Path(f'{run_dir}{index}').exists():index+=1
            run_dir=Path(f'{run_dir}{index}')
        run_dir.mkdir(parents=True)
        start,global_step=0,0
    best_name = f'{stage_key}_best.pt'
    tb_dir = run_dir / 'tensorboard'
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(tb_dir), purge_step=start if resume_kind else None)
    except ImportError:
        writer = None
    if resume_meta and not selector.should_stop:
        restore_rng_state(resume_meta['rng'])
    label = cfg['_meta']['display_name']
    tb_status = str(tb_dir) if writer is not None else 'disabled(未安装tensorboard)'
    print(f'[{label}] {args.mode} | run={run_dir} | batch={args.batch_size} | epochs={args.train_epochs} | tb={tb_status}',flush=True)
    if resume_kind:
        print(f'[resume:{resume_kind}] from={args.resume} | epoch={start}->{args.train_epochs} '
              f'| best={selector.best:.4f} | pat={selector.counter}/{selector.patience}', flush=True)
    epoch_limit = start if progress and progress['early_stopped'] else args.train_epochs
    trainable_params = [p for p in list(model.parameters()) + list(criterion.parameters()) if p.requires_grad]
    for epoch in range(start,epoch_limit):
        epoch_start = monotonic()
        if not unfrozen and epoch>=args.freeze_backbone_epochs:
            set_trainability(model,args.mode,True,last_layers)
            added,names=unfreeze_while_preserving_state(model,optimizer,args)
            scheduler.sync_param_groups()
            trainable_params = [p for p in list(model.parameters()) + list(criterion.parameters()) if p.requires_grad]
            unfrozen=True;selector.counter=0
            print(f'[unfreeze] epoch={epoch+1} added={added} groups={names}',flush=True)
        set_training_mode(model,unfrozen,last_layers)
        if args.mode == 'pretrain':
            model.train()
        train_data.batch_sampler.set_epoch(epoch)
        train_gen = torch.Generator(device=device).manual_seed(int(args.sample_seed) + epoch * 10007)
        train_sums = {}
        n_train_batches = 0
        for batch in tqdm(train_data,desc=f'Epoch {epoch+1}/{args.train_epochs}',leave=False):
            optimizer.zero_grad(set_to_none=True)
            x,target,mask,anchor,cond=forecast_batch(batch,device)
            with torch.amp.autocast(device_type=device.type,enabled=amp):
                pred,aux=model(
                    x, condition=cond, condition_epoch=epoch,
                    num_samples=int(args.num_samples),
                    generator=train_gen,
                    fidelity_detached_samples=int(args.sample_fidelity_count),
                )
                loss,terms=criterion(
                    pred, aux['L'], aux['sigma'], target, mask, anchor, x[:, :, 0, -32:],
                    samples=aux.get('samples'),
                    samples_fidelity=aux.get('samples_fidelity'),
                    loop_preds=aux.get('loop_preds'),
                    rho_z=aux['rho_z'], rho_u=aux['rho_u'], omega_z=aux['omega_z'],
                    omega_u=aux.get('omega_u'),
                    subject_index=cond.get('subject_index') if cond is not None else None,
                )
            scaler.scale(loss).backward()
            if args.grad_clip>0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params,args.grad_clip)
            scale_before = scaler.get_scale() if amp else None
            scaler.step(optimizer);scaler.update()
            if not amp or scaler.get_scale() >= scale_before:
                scheduler.step()
            ema.update(model)
            global_step+=1
            n_train_batches+=1
            for k,v in terms.items():
                vf=v.float()
                train_sums[k]=vf if k not in train_sums else train_sums[k]+vf
        eval_model=ema.ema
        metrics=evaluate_tfm(eval_model,val_data,criterion,device,args)
        raw_metrics = evaluate_tfm(model,val_data,criterion,device,args)
        is_best,score=selector.step(metrics)
        if not unfrozen or epoch < args.warmup_epochs:selector.counter=0
        train_metrics={k:float((v/max(n_train_batches,1)).cpu()) for k,v in train_sums.items()}
        meta=dict(args=vars(args),epoch=epoch,epoch_1based=epoch+1,
                  val_metrics=metrics,val_metric=score,condition=bundle,
                  initialization=migration,backbone_unfrozen=unfrozen,
                  loss_weights=criterion.get_loss_weights())
        meta['val_metrics_raw'] = raw_metrics
        if is_best:save_checkpoint(run_dir/best_name,eval_model,meta)
        stopped=selector.should_stop
        if stopped or epoch==args.train_epochs-1:
            save_checkpoint(run_dir/f'{stage_key}_last.pt',eval_model,meta)
        with (run_dir/'验证训练记录.jsonl').open('a',encoding='utf-8') as f:
            record = dict(epoch=epoch+1,train=train_metrics,val=metrics,
                          loss_weights=criterion.get_loss_weights())
            record.update(val_raw=raw_metrics, val_ema=metrics)
            f.write(json.dumps(record,ensure_ascii=False)+'\n')
        if writer:
            for k,v in metrics.items():writer.add_scalar('Val/'+k,v,epoch)
            for k,v in raw_metrics.items():writer.add_scalar('ValRaw/'+k,v,epoch)
            for k,v in train_metrics.items():writer.add_scalar('Train/'+k,v,epoch)
            for g in optimizer.param_groups:writer.add_scalar('LR/'+g['name'],g['lr'],epoch)
            for k,v in meta['loss_weights'].items():writer.add_scalar('LossWeight/'+k,v,epoch)
            writer.add_scalar('Training/best_score',selector.best,epoch)
            writer.add_scalar('Training/patience_counter',selector.counter,epoch)
            writer.add_scalar('Training/epoch_seconds',monotonic()-epoch_start,epoch)
            writer.flush()
        mark = '*' if is_best else ''
        train_loss = train_metrics.get('loss_total', float('nan'))
        pls_log = (f'| PLS_fit={metrics["metric_pls_fit"]:.4f} '
                   f'| PLS_heldout={metrics["metric_pls_heldout"]:.4f} ' if 'metric_pls_heldout' in metrics else '')
        print(f'[Epoch {epoch+1}/{args.train_epochs}] train={train_loss:.4f} '
              f'| score={score:.4f} (best={selector.best:.4f}{mark}) '
              f'| NLL={metrics["metric_nll"]:.4f} '
              f'| ES={metrics["metric_energy_score"]:.4f} '
              f'| VS={metrics["metric_variogram_score"]:.4f} '
              f'{pls_log}'
              f'| Cov90={metrics["metric_coverage_90"]:.3f} '
              f'| MAE={metrics["metric_mae_h1_32"]:.4f} '
              f'| pat={selector.counter}/{selector.patience}', flush=True)
        if args.save_training_state or progress:
            state=TrainingState(epoch=epoch+1,global_step=global_step,best_metric=selector.best,
                best_metric_name=selector.metric_key,patience_counter=selector.counter,
                backbone_unfrozen=unfrozen,early_stopped=stopped,
                study=dict(args=vars(args),mode=args.mode,condition_stats=stats,
                           split_hash=bundle['split_hash'],initialization=migration))
            save_training_state(run_dir/f'{stage_key}_state.pt',model=model,criterion=criterion,
                optimizer=optimizer,scheduler=scheduler,scaler=scaler,ema=ema,
                loader_generator=loader.loader_generator,progress=state)
        if stopped:break
    if writer:writer.close()
    print(f'[done] best={run_dir/best_name}',flush=True)
    if args.mode=='finetune' and args.eval_after_train and start<epoch_limit:
        from analysis.evaluate import evaluate
        evaluate(run_dir/best_name,run_dir/'评估',device=device)
    return run_dir


if __name__=='__main__':
    main(parse_args())
