# coding=utf-8
"""时间 Token 化变体单元测试（时间Token化方案对比与选型 A/B/C）。

重点验证：
- 默认参数下与原版逐位一致（键集/形状/参数量/前向）；
- A 重叠 patch 的窗口内容与因果性；
- B 多尺度划分的远端/近端独立性与变长 K 语义；
- C 卷积编码的非线性、梯度流与 AMP 安全；
- 变体权重的保存-严格加载回环（评估路径）与旧 args 兼容。
"""
import math
from types import SimpleNamespace

import pytest
import torch

from models.tfm import NeuroTwinTFM
from models.tfm_backbone import TemporalPatchEmbed


def _ref_forward(embed, x):
    """原版参考实现：开头补零 + reshape + Linear + RMSNorm + 嵌入（eval）。"""
    b, f, k = x.shape
    p = embed.patch_len
    n_patch = math.ceil(k / p)
    if k % p != 0:
        x = torch.nn.functional.pad(x, (n_patch * p - k, 0))
    tokens = x.reshape(b, f, n_patch, p)
    h = embed.norm(embed.patch_proj(tokens))
    h = h + embed.roi_embed.view(1, f, 1, embed.dim)
    h = h + embed.pos_embed[:n_patch].view(1, 1, n_patch, embed.dim)
    return h


# ------------------------------------------------------ 默认行为逐位一致
def test_default_state_dict_unchanged():
    torch.manual_seed(0)
    embed = TemporalPatchEmbed(features=116, context_max=64, patch_len=8, dim=256)
    shapes = {k: tuple(v.shape) for k, v in embed.state_dict().items()}
    assert shapes == {
        'patch_proj.weight': (256, 8), 'patch_proj.bias': (256,),
        'roi_embed': (116, 256), 'pos_embed': (8, 256), 'norm.weight': (256,)}
    assert sum(p.numel() for p in embed.parameters()) == 34304


@pytest.mark.parametrize('k', [64, 10, 5, 3])
def test_default_forward_matches_reference(k):
    torch.manual_seed(0)
    embed = TemporalPatchEmbed(features=6, context_max=64, patch_len=8, dim=16)
    embed.eval()
    x = torch.randn(2, 6, k)
    assert torch.equal(embed(x), _ref_forward(embed, x))


def test_explicit_stride_equals_default():
    torch.manual_seed(0)
    a = TemporalPatchEmbed(features=6, context_max=64, patch_len=8, dim=16)
    torch.manual_seed(0)
    b = TemporalPatchEmbed(features=6, context_max=64, patch_len=8, dim=16, stride=8)
    a.eval(); b.eval()
    x = torch.randn(2, 6, 64)
    assert torch.equal(a(x), b(x))
    assert {k: tuple(v.shape) for k, v in a.state_dict().items()} == \
           {k: tuple(v.shape) for k, v in b.state_dict().items()}


# ------------------------------------------------------ 方案 A：重叠 patch
def test_overlap_num_patches_table():
    embed = TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8, stride=4)
    for k, expect in [(64, 15), (12, 2), (10, 2), (8, 1), (3, 1)]:
        assert embed.num_patches(k) == expect, f'K={k}'
    assert embed.pos_embed.shape[0] == 15


def test_overlap_window_content_and_coverage():
    torch.manual_seed(0)
    embed = TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8, stride=4)
    embed.eval()
    embed.pos_embed.data.zero_()
    embed.roi_embed.data.zero_()
    x = torch.randn(2, 4, 64)
    h = embed(x)                                   # [2,4,15,8]
    windows = x.unfold(-1, 8, 4)                   # [2,4,15,8]
    expect = embed.norm(embed.patch_proj(windows))
    assert torch.allclose(h, expect, atol=1e-6)
    # 每个 TR 至少被一个窗口覆盖
    covered = torch.zeros(64, dtype=torch.bool)
    for i in range(15):
        covered[i * 4:i * 4 + 8] = True
    assert covered.all()


def test_overlap_causality():
    torch.manual_seed(0)
    embed = TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8, stride=4)
    embed.eval()
    x = torch.randn(2, 4, 64)
    h1 = embed(x)
    x2 = x.clone()
    x2[..., 58] += 1.0                             # TR58 属于窗口 13/14
    h2 = embed(x2)
    assert torch.equal(h1[:, :, :13], h2[:, :, :13])
    assert not torch.allclose(h1[:, :, 13:], h2[:, :, 13:])
    x3 = x.clone()
    x3[..., -1] += 1.0                             # 末尾 TR 只属于最后一个窗口
    h3 = embed(x3)
    assert torch.equal(h1[:, :, :-1], h3[:, :, :-1])


def test_overlap_invalid_stride():
    with pytest.raises(ValueError):
        TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8, stride=0)
    with pytest.raises(ValueError):
        TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8, stride=9)


# ------------------------------------------------------ 方案 B：多尺度
def test_multiscale_shapes_and_independence():
    torch.manual_seed(0)
    embed = TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8,
                               scheme='multiscale')
    embed.eval()
    assert embed.num_patches(64) == 10 and embed.pos_embed.shape[0] == 10
    x = torch.randn(2, 4, 64)
    h1 = embed(x)
    assert h1.shape == (2, 4, 10, 8)
    x2 = x.clone()
    x2[..., -16:] = torch.randn_like(x2[..., -16:])   # 只改近端
    h2 = embed(x2)
    assert torch.equal(h1[:, :, :6], h2[:, :, :6])    # 远端 token 不受影响
    assert not torch.allclose(h1[:, :, 6:], h2[:, :, 6:])
    x3 = x.clone()
    x3[..., :48] = torch.randn_like(x3[..., :48])     # 只改远端
    h3 = embed(x3)
    assert torch.equal(h1[:, :, 6:], h3[:, :, 6:])    # 近端 token 不受影响


def test_multiscale_recent_content():
    torch.manual_seed(0)
    embed = TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8,
                               scheme='multiscale')
    embed.eval()
    embed.pos_embed.data.zero_()
    embed.roi_embed.data.zero_()
    x = torch.randn(2, 4, 64)
    h = embed(x)
    recent = x[..., -16:].reshape(2, 4, 4, 4)
    expect = embed.norm(embed.recent_proj(recent))
    assert torch.allclose(h[:, :, 6:], expect, atol=1e-6)


def test_multiscale_variable_k():
    embed = TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8,
                               scheme='multiscale')
    assert embed.num_patches(56) == 9               # 远端 40/8=5 + 近端 4
    assert embed.num_patches(60) == 10              # 远端 44 补零到 48 → 6 + 4
    assert embed.num_patches(16) == 4               # 远端为空
    embed.eval()
    for k in (56, 60, 16):
        h = embed(torch.randn(2, 4, k))
        assert h.shape[2] == embed.num_patches(k) and torch.isfinite(h).all()
    with pytest.raises(ValueError):
        embed.num_patches(15)


def test_multiscale_invalid_configs():
    with pytest.raises(ValueError):                 # 远端 48 不整除 patch_len=7
        TemporalPatchEmbed(features=4, context_max=64, patch_len=7, dim=8,
                           scheme='multiscale')
    with pytest.raises(ValueError):                 # 近端 16 不整除 recent_patch=3
        TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8,
                           scheme='multiscale', recent_patch=3)
    with pytest.raises(ValueError):                 # B 不与重叠组合
        TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8,
                           scheme='multiscale', stride=4)
    with pytest.raises(ValueError):
        TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8,
                           scheme='multiscale', recent_length=64)


# ------------------------------------------------------ 方案 C：卷积编码
def test_conv_nonlinear_and_grad():
    torch.manual_seed(0)
    embed = TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8,
                               encoder='conv')
    embed.eval()
    assert embed.num_patches(64) == 8
    x = torch.randn(2, 4, 64)
    h = embed(x)
    assert h.shape == (2, 4, 8, 8)
    assert not torch.allclose(embed(2 * x), 2 * h, atol=1e-4)   # 非线性
    embed.train()
    embed(x).sum().backward()
    for name, p in embed.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_conv_amp_safe():
    torch.manual_seed(0)
    embed = TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8,
                               encoder='conv')
    x = torch.randn(2, 4, 64)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        h = embed(x)
        assert torch.isfinite(h.float()).all()
    h.float().sum().backward()
    for name, p in embed.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_multiscale_conv_two_stacks():
    torch.manual_seed(0)
    embed = TemporalPatchEmbed(features=4, context_max=64, patch_len=8, dim=8,
                               scheme='multiscale', encoder='conv')
    assert isinstance(embed.distant_proj, torch.nn.Sequential)
    assert isinstance(embed.recent_proj, torch.nn.Sequential)
    assert embed.num_patches(64) == 10
    n_conv = sum(p.numel() for p in embed.distant_proj.parameters())
    assert n_conv == sum(p.numel() for p in embed.recent_proj.parameters())
    assert n_conv == 256 + 24704 + 128 * 8 + 8     # 两层Conv1d + Linear(128→dim=8)
    embed.eval()
    h = embed(torch.randn(2, 4, 64))
    assert h.shape == (2, 4, 10, 8) and torch.isfinite(h).all()


# ------------------------------------------------------ 全模型冒烟
@pytest.mark.parametrize('kwargs,expect_p', [
    ({}, 8),
    ({'patch_stride': 4}, 15),
    ({'patch_scheme': 'multiscale'}, 10),
    ({'patch_encoder': 'conv'}, 8),
    ({'patch_scheme': 'multiscale', 'patch_encoder': 'conv'}, 10),
])
def test_full_model_variants(kwargs, expect_p):
    torch.manual_seed(0)
    model = NeuroTwinTFM(features=4, context_max=64, patch_len=8, dim=16,
                         num_layers=1, num_heads=2, cpm_horizon=32, **kwargs)
    model.eval()
    pred, aux = model(torch.randn(2, 4, 1, 64), return_tokens=True)
    assert pred.shape == (2, 4, 32) and torch.isfinite(pred).all()
    assert aux['history_tokens'].shape == (2, 4, expect_p, 16)


# ------------------------------------------------------ 保存-加载回环
def _small_args(extra=()):
    from main import parse_args
    args = parse_args(['--num_rois', '4', '--tfm_dim', '16', '--tfm_layers', '1',
                       '--tfm_heads', '2', *extra])
    args.condition_arm = 'none'        # 回环只验证结构键，不带条件编码器
    return args


def test_variant_checkpoint_roundtrip(tmp_path):
    from model import load_model_checkpoint
    from train.optim import save_checkpoint
    args = _small_args(['--patch_scheme', 'multiscale', '--patch_encoder', 'conv'])
    torch.manual_seed(0)
    model = NeuroTwinTFM(features=4, context_max=64, patch_len=8, dim=16,
                         num_layers=1, num_heads=2,
                         patch_scheme=args.patch_scheme, patch_encoder=args.patch_encoder,
                         long_phase_primary=args.long_phase_primary)
    model.eval()
    x = torch.randn(2, 4, 1, 64)
    with torch.no_grad():
        ref, _ = model(x)
    path = tmp_path / 'variant.pt'
    save_checkpoint(path, model, meta=dict(args=vars(args), condition=None))
    loaded, saved_args, _ = load_model_checkpoint(str(path), device='cpu')
    with torch.no_grad():
        out, _ = loaded(x)
    assert torch.equal(out, ref)
    assert saved_args.patch_scheme == 'multiscale' and saved_args.patch_encoder == 'conv'


def test_old_args_without_variant_keys_rebuild_default():
    from model import build_model_from_args
    args = _small_args()
    for key in ('patch_stride', 'patch_scheme', 'recent_length', 'recent_patch', 'patch_encoder'):
        delattr(args, key)
    model = build_model_from_args(args, torch.device('cpu'), None)
    assert model.patch_embed.scheme == 'uniform'
    assert model.patch_embed.encoder_kind == 'linear'
    assert model.patch_embed.pos_embed.shape[0] == 8
    assert hasattr(model.patch_embed, 'patch_proj')