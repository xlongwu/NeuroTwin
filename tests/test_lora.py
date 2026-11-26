import pytest
import torch

from main import parse_args
from models.tfm import NeuroTwinTFM
from train.optim import set_trainability


def tiny_model(rank=0):
    return NeuroTwinTFM(
        features=4, context_max=64, patch_len=8, dim=8, num_layers=1,
        num_heads=2, cpm_horizon=32, cpm_layers=1, dropout=0.0,
        lora_rank=rank, lora_alpha=16.0, lora_dropout=0.0,
    )


def test_zero_initialized_lora_preserves_base_model_outputs():
    base = tiny_model().eval()
    adapted = tiny_model(rank=8).eval()
    result = adapted.load_state_dict(base.state_dict(), strict=False)

    assert result.unexpected_keys == []
    assert result.missing_keys
    assert all('lora_' in key for key in result.missing_keys)
    assert all(torch.count_nonzero(parameter) == 0
               for name, parameter in adapted.named_parameters()
               if 'lora_' in name and name.endswith('.B'))

    x = torch.randn(2, 4, 1, 64)
    with torch.no_grad():
        expected = base(x)[0]
        actual = adapted(x)[0]
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)


def test_lora_parameters_remain_trainable_while_backbone_is_frozen():
    model = tiny_model(rank=8)
    set_trainability(model, 'finetune', encoder_unfrozen=False, unfreeze_last_layers=1)

    assert not model.blocks[0].attn_temporal.qkv.weight.requires_grad
    assert not model.blocks[0].attn_roi.out_proj.weight.requires_grad
    lora_parameters = [(name, parameter) for name, parameter in model.named_parameters()
                       if 'lora_' in name]
    assert lora_parameters
    assert all(parameter.requires_grad for _, parameter in lora_parameters)

    prediction = model(torch.randn(2, 4, 1, 64))[0]
    prediction.square().mean().backward()
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               and torch.count_nonzero(parameter.grad) > 0
               for name, parameter in lora_parameters if name.endswith('.B'))


def test_lora_cli_flags_and_rank_validation():
    args = parse_args(['--mode', 'finetune', '--lora_rank', '8',
                       '--lora_alpha', '16', '--lora_dropout', '0.05'])
    assert args.lora_rank == 8
    assert args.lora_alpha == 16.0
    assert args.lora_dropout == 0.05
    with pytest.raises(ValueError, match='LoRA rank'):
        tiny_model(rank=-1)
