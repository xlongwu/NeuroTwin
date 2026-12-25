"""两阶段局部解冻、参数分组、AdamW、相对余弦调度与 EMA。"""
from copy import deepcopy
import hashlib
import math
from pathlib import Path
from typing import List

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from models import ARCH_VERSION

class ModelEMA:
    """参数滑动平均（EMA），含早期步数 warmup，用于验证与最终权重保存。"""

    def __init__(self, model, decay=0.995):
        self.ema = deepcopy(model).eval()
        self.decay = float(decay)
        self.num_updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self._cached_inner_id = None
        self._float_dst = []
        self._float_src = []
        self._other_dst = []
        self._other_src = []

    def _bind(self, inner):
        msd = inner.state_dict()
        ema_sd = self.ema.state_dict()
        float_dst, float_src, other_dst, other_src = [], [], [], []
        for k, v in ema_sd.items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                float_dst.append(v)
                float_src.append(src)
            else:
                other_dst.append(v)
                other_src.append(src)
        self._cached_inner_id = id(inner)
        self._float_dst, self._float_src = float_dst, float_src
        self._other_dst, self._other_src = other_dst, other_src

    @torch.no_grad()
    def update(self, model):
        # torch.compile 包装后 state_dict 键带 '_orig_mod.' 前缀，取内层原模型对齐 EMA 键
        inner = getattr(model, '_orig_mod', model)
        if self._cached_inner_id != id(inner):
            self._bind(inner)
        self.num_updates += 1
        decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        # _foreach_ 批量融合：避免逐键 mul_/add_ 产生数百次小 kernel launch
        if self._float_dst:
            torch._foreach_mul_(self._float_dst, decay)
            torch._foreach_add_(self._float_dst, self._float_src, alpha=1.0 - decay)
        if self._other_dst:
            torch._foreach_copy_(self._other_dst, self._other_src)


def conditioning_module_prefixes(model) -> set:
    """按完整模块路径识别 conditioner 和 CPM FiLM，供冻结及参数分组使用。"""
    out = set()
    for mod_name, module in model.named_modules():
        if getattr(module, 'is_conditioning_adapter', False) and mod_name:
            out.add(mod_name + '.')
    return out


def conditioning_param_names(model) -> List[str]:
    """列出所有条件适配器参数名（顶层模块携带 ``is_conditioning_adapter``）。

    逐名校验（验收 L）依赖这份清单：冻结期可训练集合、optimizer 参数组、去重和
    numel 都必须与之对应；新增顶层条件模块若忘记打标，会在此处暴露为「未登记」。
    """
    prefixes = conditioning_module_prefixes(model)
    names = []
    for pname, _ in model.named_parameters():
        parts = pname.split('.')
        for i in range(len(parts) - 1, 0, -1):
            if '.'.join(parts[:i]) + '.' in prefixes:
                names.append(pname)
                break
    return sorted(names)


def prediction_adapter_prefixes(model) -> tuple:
    return tuple(name + '.' for name, module in model.named_modules()
                 if name and getattr(module, 'is_prediction_adapter', False))


def prediction_adapter_param_names(model) -> List[str]:
    prefixes = prediction_adapter_prefixes(model)
    return sorted(name for name, _ in model.named_parameters() if name.startswith(prefixes))


def probabilistic_head_prefixes(model) -> tuple:
    return tuple(name + '.' for name, module in model.named_modules()
                 if name and getattr(module, 'is_probabilistic_head', False))


def probabilistic_head_param_names(model) -> List[str]:
    prefixes = probabilistic_head_prefixes(model)
    return sorted(name for name, _ in model.named_parameters() if name.startswith(prefixes))


class _RelativeCosineLR(LambdaLR):
    """相对余弦调度；支持步级推进与解冻新增参数组的局部 warmup。

    finetune 的 backbone 组在冻结期结束后才加入 optimizer，构造 scheduler 时
    还不存在。只按 ``base_lrs`` 调度的实现会漏掉它，使其学习率保持恒定；
    若配置了 ``unfreeze_warmup_steps > 0``，新增组会按局部线性因子平滑接入
    主余弦曲线，避免刚解冻时无一/二阶矩的权重受到高学习率冲击。
    """

    def __init__(self, optimizer, lr_lambda, last_epoch=-1, *, unfreeze_warmup_steps: int = 0):
        self._base_lambda = lr_lambda
        self._unfreeze_warmup_steps = max(0, int(unfreeze_warmup_steps))
        self._unfreeze_starts: dict[int, int] = {}
        super().__init__(optimizer, lr_lambda=lr_lambda, last_epoch=last_epoch)

    def _group_lambda(self, group_index: int):
        if group_index not in self._unfreeze_starts or self._unfreeze_warmup_steps <= 0:
            return self._base_lambda
        start_step = self._unfreeze_starts[group_index]
        warmup = self._unfreeze_warmup_steps
        base_fn = self._base_lambda

        def wrapped(step: int) -> float:
            local = min(1.0, max(0.0, (step - start_step + 1) / warmup))
            return base_fn(step) * local

        return wrapped

    def sync_param_groups(self) -> None:
        """把新增 optimizer 组纳入当前进度，并立即按当前因子设置学习率。"""
        while len(self.base_lrs) < len(self.optimizer.param_groups):
            idx = len(self.base_lrs)
            group = self.optimizer.param_groups[idx]
            base_lr = float(group['lr'])
            self.base_lrs.append(base_lr)
            if self._unfreeze_warmup_steps > 0:
                self._unfreeze_starts[idx] = int(self.last_epoch)
            fn = self._group_lambda(idx)
            self.lr_lambdas.append(fn)
            group['lr'] = base_lr * fn(self.last_epoch)

    def state_dict(self):
        state = {k: v for k, v in super().state_dict().items() if k != '_base_lambda'}
        state['unfreeze_warmup_steps'] = self._unfreeze_warmup_steps
        state['unfreeze_starts'] = {str(k): int(v) for k, v in self._unfreeze_starts.items()}
        return state

    def load_state_dict(self, state_dict):
        data = dict(state_dict)
        data.pop('_base_lambda', None)
        if 'unfreeze_warmup_steps' in data:
            self._unfreeze_warmup_steps = max(0, int(data.pop('unfreeze_warmup_steps')))
        starts = data.pop('unfreeze_starts', {})
        self._unfreeze_starts = {int(k): int(v) for k, v in starts.items()}
        super().load_state_dict(data)
        self.lr_lambdas = [self._group_lambda(i) for i in range(len(self.base_lrs))]
        for idx in self._unfreeze_starts:
            if idx < len(self.optimizer.param_groups):
                self.optimizer.param_groups[idx]['lr'] = (
                    self.base_lrs[idx] * self.lr_lambdas[idx](self.last_epoch)
                )

    def step(self, epoch=None):
        self.sync_param_groups()
        return super().step(epoch)


def build_scheduler(optimizer, args, *, steps_per_epoch: int = 1,
                    unfreeze_warmup_steps: int = 0):
    """Linear warmup + cosine decay with a per-group relative final LR.

    ``CosineAnnealingLR`` applies one absolute ``eta_min`` to every group.  A
    group whose base LR is below ``eta_min`` (e.g. the backbone at
    ``lr_peak * backbone_lr_scale``) would then be pushed *up* during decay.
    Using a relative factor keeps every group on its own peak-to-final path.
    Passing ``steps_per_epoch > 1`` switches the schedule from epoch-level to
    per-batch stepping while preserving the same epoch-based arguments.
    """
    if args.lr_peak <= 0:
        raise ValueError(f'lr_peak 必须 > 0，收到 {args.lr_peak}')
    if not 0 <= args.lr_final <= args.lr_peak:
        raise ValueError(
            f'lr_final 必须位于 [0, lr_peak]（lr_peak={args.lr_peak}，'
            f'lr_final={args.lr_final}）')

    spe = max(1, int(steps_per_epoch))
    total_steps = max(1, int(args.train_epochs) * spe)
    warmup_steps = max(0, int(round(float(args.warmup_epochs) * spe)))
    start_factor = max(1e-4, args.lr_init / args.lr_peak)
    final_factor = args.lr_final / args.lr_peak

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return start_factor + (1.0 - start_factor) * (step / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return final_factor + (1.0 - final_factor) * cosine

    return _RelativeCosineLR(
        optimizer, lr_lambda=lr_lambda,
        unfreeze_warmup_steps=max(0, int(unfreeze_warmup_steps)),
    )


def save_checkpoint(path, model, meta: dict) -> str:
    inner = getattr(model, '_orig_mod', model)
    cpu_sd = {k: v.detach().cpu() for k, v in inner.state_dict().items()}
    torch.save({'state_dict': cpu_sd,
                'arch_version': ARCH_VERSION, 'config': meta}, path)
    return str(path)


def read_checkpoint(path) -> dict:
    raw = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(raw, dict) or raw.get('arch_version') != ARCH_VERSION:
        raise ValueError(f'仅支持当前架构版本权重格式 (ARCH_VERSION={ARCH_VERSION})')
    if not isinstance(raw.get('state_dict'), dict) or not isinstance(raw.get('config'), dict):
        raise ValueError(f'权重缺少 state_dict/config: {path}')
    required = {
        'phase_forecast.window_embed',
        'phase_forecast.freq_logits',
        'phase_forecast.log_scale_sec',
        'cpm_head.loop_core.attn_temporal.qkv.weight',
        'cpm_head.loop_core.attn_roi.qkv.weight',
        'cpm_head.loop_core.beta_steps',
        'cpm_head.loop_core.anchor_proj.weight',
        'cpm_head.dynamic_adapter.query_scales',
        'multiscale_encoder.out_proj.weight',
        'cov_head.factor_proj.weight',
        'cov_head.freq_z_logits',
        'cov_head.temporal_cond_net.2.weight',
        'cpm_head.loop_core.beta_sign_steps',
        'cpm_head.loop_core.graph_horizon_logits',
        'blocks.0.attn_roi.beta_sign',
    }
    if not required.issubset(raw['state_dict']):
        raise ValueError('仅支持完整正式概率结构权重，不支持旧方案')
    use_lcr = bool(raw['config'].get('args', {}).get('use_lcr', False))
    lcr = raw['state_dict'].get('temporal_calibrator.coefficients')
    if use_lcr and (not isinstance(lcr, torch.Tensor) or lcr.shape != (3,)):
        raise ValueError('启用 LCR 的权重缺少有效的三维 LCR 系数')
    if not use_lcr and lcr is not None:
        raise ValueError('权重 LCR 参数与配置 use_lcr 不一致')
    use_local_osc = bool(raw['config'].get('args', {}).get('use_local_osc', False))
    freq_u = raw['state_dict'].get('cov_head.freq_u_logits')
    num_rois = int(raw['config'].get('args', {}).get('num_rois', 0))
    if use_local_osc and (not isinstance(freq_u, torch.Tensor) or freq_u.ndim != 1
                          or (num_rois > 0 and freq_u.shape != (num_rois,))):
        raise ValueError('启用局域复振子的权重缺少有效的 ROI 级局域频率参数 cov_head.freq_u_logits')
    if not use_local_osc and freq_u is not None:
        raise ValueError('权重局域频率参数与配置 use_local_osc 不一致')
    return raw


def load_initial_weights(model, path, args) -> dict:
    """HC→MDD 显式复制相同键；仅初始化 MDD 新增临床条件编码参数。"""
    if args.mode != 'finetune':
        raise ValueError('load_initial_weights 仅用于 HC→MDD 微调迁移')
    raw = read_checkpoint(path)
    saved, source = raw['config']['args'], raw['state_dict']
    if saved['mode'] != 'pretrain':
        raise ValueError('MDD 微调起点必须为 HC 预训练权重')
    keys = ('num_rois', 'context_max', 'tfm_dim', 'tfm_layers', 'tfm_heads',
            'tfm_ff_ratio', 'tfm_patch_len', 'cpm_horizon', 'cpm_layers',
            'cpm_loop_steps', 'cpm_loop_ff_ratio',
            'norm', 'dropout', 'sc_prior_rank', 'sc_delta_a', 'sc_delta_rank',
            'sc_lambda_mode', 'sc_lambda_init', 'sc_sinkhorn_iters',
            'multiscale_channels', 'phase_modes', 'tr_seconds',
            'cov_rank', 'temporal_freq_max_hz')
    mismatch = {k: (saved.get(k), getattr(args, k)) for k in keys if saved.get(k) != getattr(args, k)}
    if bool(saved.get('use_lcr', False)) != bool(getattr(args, 'use_lcr', False)):
        mismatch['use_lcr'] = (saved.get('use_lcr', False), getattr(args, 'use_lcr', False))
    if bool(saved.get('use_local_osc', False)) != bool(getattr(args, 'use_local_osc', False)):
        mismatch['use_local_osc'] = (
            saved.get('use_local_osc', False), getattr(args, 'use_local_osc', False)
        )
    if mismatch:
        raise ValueError(f'初始化结构不匹配: {mismatch}')
    condition = raw['config']['condition']
    layout = model.conditioner.layout()
    source_layout = condition['meta']['layout_hash']
    if source_layout != layout['demo_layout_hash']:
        raise ValueError('HC→MDD 共享三字段布局不匹配')
    target = model.state_dict()
    extra = sorted(set(source) - set(target))
    new = sorted(set(target) - set(source))
    condition_prefixes = ('conditioner.delta.',) + tuple(
        f'conditioner.features.{kind}.{name}.'
        for name in model.conditioner.new_group for kind in ('continuous', 'categorical'))
    expected_new = {key for key in target if key.startswith(condition_prefixes)}
    if extra or set(new) != expected_new:
        raise ValueError(f'初始化存在未登记参数: extra={extra}, new={new}')
    conflicts = [key for key in source if source[key].shape != target[key].shape]
    if conflicts:
        raise ValueError(f'HC→MDD 参数形状冲突: {conflicts}')
    target.update(source)
    model.load_state_dict(target, strict=True)
    return {'source': str(path), 'source_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'key_mapping': {key: key for key in sorted(source)},
            'copied': sorted(source), 'new_initialized': new}


def set_trainability(model, mode: str, encoder_unfrozen: bool,
                     unfreeze_last_layers: int = 2) -> None:
    """微调阶段仅解冻末尾 TFM 层及输出模块；条件、预测适配器与概率协方差头始终训练。"""
    inner = getattr(model, '_orig_mod', model)
    if not 0 <= unfreeze_last_layers <= len(inner.blocks):
        raise ValueError('unfreeze_last_layers 必须为有效的末尾层数')
    for p in inner.parameters():
        p.requires_grad_(False)
    cond_names = set(conditioning_param_names(inner))
    dynamics = set(prediction_adapter_param_names(inner))
    prob_names = set(probabilistic_head_param_names(inner))
    tail = tuple(f'blocks.{i}.' for i in range(len(inner.blocks)-unfreeze_last_layers, len(inner.blocks)))
    output = ('cpm_head.', 'final_norm.', 'rev_norm.')
    for name, p in inner.named_parameters():
        if (name in cond_names or name in dynamics or name in prob_names
                or (mode == 'pretrain' and name.startswith('cpm_head.'))
                or (encoder_unfrozen and name.startswith(tail + output))):
            p.requires_grad_(True)
    if encoder_unfrozen and getattr(model, '_orig_mod', None) is not None:
        torch.compiler.reset()


def set_training_mode(model, encoder_unfrozen: bool, unfreeze_last_layers: int = 2) -> None:
    inner = getattr(model, '_orig_mod', model)
    inner.eval()
    inner.cpm_head.train()
    if inner.conditioner is not None:
        inner.conditioner.train()
    if encoder_unfrozen:
        for block in list(inner.blocks)[len(inner.blocks)-unfreeze_last_layers:]:
            block.train()
        inner.final_norm.train()
        if inner.rev_norm is not None:
            inner.rev_norm.train()
    for _, module in inner.named_modules():
        if getattr(module, 'is_prediction_adapter', False) or getattr(module, 'is_probabilistic_head', False):
            module.train()


def is_no_weight_decay_param(name: str, param: torch.Tensor) -> bool:
    """1D 标量/偏置/归一化权重以及循环步门控、缩放与嵌入参数免除 weight decay。"""
    return (
        param.ndim < 2
        or name.endswith('.bias')
        or 'norm' in name.lower()
        or name.endswith((
            '.beta_steps', '.beta_sign', '.beta_sign_steps', '.graph_horizon_logits',
            '.gamma_temporal', '.gamma_roi', '.gamma_ffn',
            '.anchor_gates', '.loop_embed', '.loop_cond_scale',
        ))
    )


def get_param_groups(model, args) -> list:
    inner = getattr(model, '_orig_mod', model)
    adapters = set(conditioning_param_names(inner))
    dynamics = set(prediction_adapter_param_names(inner))
    prob_names = set(probabilistic_head_param_names(inner))
    bucket_names = ('encoder', 'cpm', 'condition', 'prediction', 'probabilistic')
    decay_buckets = {name: [] for name in bucket_names}
    no_decay_buckets = {name: [] for name in bucket_names}
    for name, p in inner.named_parameters():
        if p.requires_grad:
            group = ('condition' if name in adapters else
                     'prediction' if name in dynamics else
                     'probabilistic' if name in prob_names else
                     'cpm' if name.startswith('cpm_head.') else 'encoder')
            if is_no_weight_decay_param(name, p):
                no_decay_buckets[group].append(p)
            else:
                decay_buckets[group].append(p)
    scales = dict(encoder=args.backbone_lr_scale, cpm=args.cpm_lr_scale,
                  condition=1.0, prediction=1.0, probabilistic=1.0)
    wd = float(getattr(args, 'weight_decay', 0.01))
    groups = []
    for name in bucket_names:
        lr = args.lr_peak * scales[name]
        decay_params = decay_buckets[name]
        no_decay_params = no_decay_buckets[name]
        if decay_params:
            groups.append({'params': decay_params, 'lr': lr, 'name': name, 'weight_decay': wd})
        if no_decay_params:
            nd_name = f'{name}_no_decay' if decay_params else name
            groups.append({'params': no_decay_params, 'lr': lr, 'name': nd_name, 'weight_decay': 0.0})
    return groups


def build_optimizer(model, criterion, args):
    groups = get_param_groups(model, args)
    uncertainty = [] if criterion is None else [p for p in criterion.parameters() if p.requires_grad]
    if uncertainty:
        groups.append({'params': uncertainty, 'lr': args.lr_peak,
                       'name': 'loss_uncertainty', 'weight_decay': 0.0})
    all_params = [p for g in groups for p in g['params']]
    use_fused = (bool(all_params)
                 and all(p.is_cuda and p.is_floating_point() for p in all_params))
    return AdamW(groups, weight_decay=args.weight_decay, betas=(0.9, 0.95),
                 fused=use_fused)


def unfreeze_while_preserving_state(model, optimizer, args) -> tuple:
    existing = {id(p) for g in optimizer.param_groups for p in g['params']}
    added = 0
    for group in get_param_groups(model, args):
        fresh = [p for p in group['params'] if id(p) not in existing]
        if not fresh:
            continue
        target = next((g for g in optimizer.param_groups if g['name'] == group['name']), None)
        if target is None:
            optimizer.add_param_group({**group, 'params': fresh})
        else:
            target['params'].extend(fresh)
        added += sum(p.numel() for p in fresh)
    return added, [g['name'] for g in optimizer.param_groups]
