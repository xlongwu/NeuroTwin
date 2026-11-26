"""训练循环、EMA 与 checkpoint 优化的确定性和同步边界回归。"""
import math
from types import SimpleNamespace

import pytest
import torch

import main as training
import train.optim as optim
from model import load_model_config
from models.tfm import NeuroTwinTFM
from train.losses import ForecastFidelityLoss
from train.forecast_metrics import H32_STAGE_LABELS, h32_stage_metrics, horizon_metrics


class _Stateful(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0]))
        self.register_buffer('running', torch.tensor([2.0]))
        self.register_buffer('counter', torch.tensor(3, dtype=torch.long))
        self.register_buffer('_constant', torch.tensor([4.0]), persistent=False)


def test_ema_caches_tensors_and_preserves_buffer_semantics(monkeypatch):
    model = _Stateful()
    ema = optim.ModelEMA(model, decay=0.5)
    constant = ema.ema._constant.clone()
    monkeypatch.setattr(model, 'state_dict', lambda: pytest.fail('EMA 不得逐步读取源 state_dict'))
    monkeypatch.setattr(ema.ema, 'state_dict', lambda: pytest.fail('EMA 不得逐步读取目标 state_dict'))
    with torch.no_grad():
        model.weight.fill_(3.0)
        model.running.fill_(6.0)
        model.counter.fill_(9)
        model._constant.fill_(12.0)
    ema.update(model)
    torch.testing.assert_close(ema.ema.weight, torch.tensor([2.0]))
    torch.testing.assert_close(ema.ema.running, torch.tensor([4.0]))
    assert ema.ema.counter.item() == 9
    torch.testing.assert_close(ema.ema._constant, constant)
    with torch.no_grad():
        model.weight.fill_(5.0)
    ema.update(model)
    torch.testing.assert_close(ema.ema.weight, torch.tensor([3.5]))


def test_checkpoint_copies_to_cpu_without_deepcopy(tmp_path, monkeypatch):
    model = torch.nn.Linear(3, 2)
    path = tmp_path / 'model.pt'
    monkeypatch.setattr(optim, 'deepcopy', lambda *args, **kwargs: pytest.fail('禁止 GPU deepcopy'))
    optim.save_checkpoint(path, model, {'name': 'snapshot'})
    payload = torch.load(path, map_location='cpu', weights_only=True)
    assert all(tensor.device.type == 'cpu' for tensor in payload['state_dict'].values())
    with torch.no_grad():
        model.weight.zero_()
    restored = torch.nn.Linear(3, 2)
    restored.load_state_dict(payload['state_dict'], strict=True)
    assert not torch.equal(restored.weight, model.weight)


def _optimizer_args():
    return SimpleNamespace(lr_peak=1e-3, backbone_lr_scale=.1, cpm_lr_scale=.1,
                           weight_decay=.01)


def test_adamw_uses_fused_only_for_all_cuda_parameters():
    cpu = torch.nn.Linear(2, 2)
    assert optim.build_optimizer(cpu, None, _optimizer_args()).defaults['fused'] is False
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    cuda = torch.nn.Linear(2, 2, device='cuda')
    assert optim.build_optimizer(cuda, None, _optimizer_args()).defaults['fused'] is True


def _tiny_model():
    return NeuroTwinTFM(features=3, dim=16, num_layers=1, num_heads=2,
                        cpm_layers=1, dropout=0., multiscale_channels=8)


def _criterion():
    return ForecastFidelityLoss(**load_model_config()['loss'])


def _batches():
    generator = torch.Generator().manual_seed(17)
    batches = []
    for size, ids in ((1, ['s0']), (3, ['s0', 's1', 's2'])):
        x = torch.randn(size, 3, 1, 64, generator=generator)
        future = torch.randn(size, 3, 32, generator=generator)
        mask = torch.ones(size, 32)
        if size > 1:
            mask[-1, 16:] = 0
        batches.append(dict(x=x, future=future, future_mask=mask,
                            x_last=x[:, :, 0, -1], subj_id=ids))
    return batches


def _legacy_evaluate(model, batches, criterion, device, args):
    values, losses = {}, {}
    for batch in batches:
        x, target, mask, anchor, cond = training.forecast_batch(batch, device)
        pred, _ = model(x, condition=cond)
        loss, stats = criterion(pred, target, mask, anchor)
        for name, value in {**stats, 'metric_total': loss.detach()}.items():
            losses.setdefault(name, []).append(float(value))
        point = pred[..., 1] if pred.ndim == 4 else pred
        stages = h32_stage_metrics(point, target, mask, anchor, include_local=True)
        steps = horizon_metrics(point, target, mask, anchor)
        for i, sid in enumerate(batch['subj_id']):
            for metric, rows in stages.items():
                for j, label in enumerate(H32_STAGE_LABELS):
                    if label != 'H1':
                        values.setdefault(f'metric_{metric}_{label.lower()}', {}).setdefault(
                            str(sid), []).append(float(rows[i, j]))
            for metric, rows in steps.items():
                for j, value in enumerate(rows[i]):
                    values.setdefault(f'metric_{metric}_h{j+1}', {}).setdefault(
                        str(sid), []).append(float(value))
    metrics = {key: sum(rows) / len(rows) for key, rows in losses.items()}
    for name, subjects in values.items():
        means = []
        for rows in subjects.values():
            finite = [value for value in rows if math.isfinite(value)]
            if finite:
                means.append(sum(finite) / len(finite))
        if means:
            metrics[name] = sum(means) / len(means)
            metrics[f'{name}_n_subjects'] = len(means)
    metrics['metric_selection_h32'] = (
        metrics['metric_mae_h1_32'] + args.selection_corr_weight *
        (1 - metrics['metric_temporal_pcc_h1_32']))
    return metrics


def test_evaluate_matches_legacy_aggregation_with_one_host_transfer(monkeypatch):
    torch.manual_seed(17)
    model, criterion, batches = _tiny_model().eval(), _criterion(), _batches()
    device = torch.device('cpu')
    args = SimpleNamespace(amp=False, selection_protocol='original', selection_corr_weight=.15)
    expected = _legacy_evaluate(model, batches, criterion, device, args)
    original_cpu, original_tolist = torch.Tensor.cpu, torch.Tensor.tolist
    cpu_calls, tolist_calls = [], []

    def counted_cpu(self, *args, **kwargs):
        cpu_calls.append(self.shape)
        return original_cpu(self, *args, **kwargs)

    def counted_tolist(self, *args, **kwargs):
        tolist_calls.append(self.shape)
        return original_tolist(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, 'cpu', counted_cpu)
    monkeypatch.setattr(torch.Tensor, 'tolist', counted_tolist)
    actual = training.evaluate_tfm(model, batches, criterion, device, args)
    assert len(cpu_calls) == 1 and len(tolist_calls) == 1
    assert actual.keys() == expected.keys()
    for key in actual:
        assert actual[key] == pytest.approx(expected[key], rel=2e-5, abs=2e-6), key


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_evaluate_enables_cuda_autocast_when_requested():
    model, criterion = _tiny_model().cuda().eval(), _criterion().cuda()
    batches = [{key: value.cuda() if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()} for batch in _batches()[:1]]
    seen = []
    hook = model.register_forward_pre_hook(
        lambda _module, _args: seen.append(torch.is_autocast_enabled('cuda')))
    try:
        training.evaluate_tfm(model, batches, criterion, torch.device('cuda'),
                              SimpleNamespace(amp=True, selection_protocol='original',
                                              selection_corr_weight=.15))
    finally:
        hook.remove()
    assert seen and all(seen)
