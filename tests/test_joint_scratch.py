from types import SimpleNamespace

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from models.joint_forecast import NeuroTwinJoint
from models.tfm import NeuroTwinTFM
from train import joint_scratch
from train.training_state import read_training_state_metadata


def test_end_to_end_updates_and_logs_until_patience(tmp_path, monkeypatch):
    torch.manual_seed(14)
    backbone = NeuroTwinTFM(features=4, dim=16, num_layers=1, cpm_layers=1,
                            sc_sinkhorn_iters=2, multiscale_channels=8, phase_modes=3,
                            long_phase_primary=True)
    model = NeuroTwinJoint(backbone, torch.eye(16, 4), torch.eye(4, 2), train_backbone=True)
    patch = model.backbone.patch_embed.patch_proj.weight.detach().clone()
    basis = model.dynamics.basis.detach().clone()
    batches = [{'x': torch.randn(4, 1, 64), 'future': torch.randn(4, 32),
                'future_mask': torch.ones(32)} for _ in range(2)]
    owner = SimpleNamespace(train_dataset=batches * 2)
    saved = SimpleNamespace(amp=False, sampling_seed=73, lr_peak=5e-5, lr_final=1e-5,
                            lr_init=2e-5, warmup_epochs=1, weight_decay=.01,
                            grad_clip=1., train_epochs=3, ema_decay=.995)
    args = SimpleNamespace(device='cpu', batch_size=2, epochs=3, patience=1, out=tmp_path)
    validation = dict.fromkeys(joint_scratch.LOSS_NAMES, 1.)
    monkeypatch.setattr(joint_scratch, 'validate', lambda *_: validation)
    criterion = joint_scratch.JointLoss()
    protocol = {'initialization': 'random'}
    result = joint_scratch.train_model(model, criterion, saved, {}, owner, args, protocol)
    assert result.is_file()
    assert not torch.equal(patch, model.backbone.patch_embed.patch_proj.weight)
    assert not torch.equal(basis, model.dynamics.basis)
    progress = read_training_state_metadata(tmp_path / 'training_state.pt')['progress']
    assert progress['epoch'] == 2 and progress['early_stopped']
    assert progress['study']['best_epoch'] == 1
    step = EventAccumulator(str(tmp_path / 'tensorboard/step')).Reload()
    epoch = EventAccumulator(str(tmp_path / 'tensorboard/epoch')).Reload()
    assert [event.step for event in step.Scalars('Train/joint_nll')] == [1, 2, 3, 4]
    assert [event.step for event in epoch.Scalars('Val/total')] == [1, 2]
    assert joint_scratch.train_model(model, criterion, saved, {}, owner, args, protocol) == result
    assert len((tmp_path / '逐轮损失.csv').read_text(encoding='utf-8-sig').splitlines()) == 3
