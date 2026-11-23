import torch

from models.joint_forecast import CenterReadout, JointDistribution, ResidualDynamics


def test_late_readout_preserves_first_eight_points():
    torch.manual_seed(31)
    module = CenterReadout(5, 4)
    old = torch.randn(2, 5, 32)
    cpm = torch.randn_like(old)
    features = torch.randn(2, 5, 32, 4)
    history_mean = torch.randn(2, 5)
    pred = module(old, cpm, features, history_mean)
    assert torch.equal(pred[..., :8], old[..., :8])
    assert torch.equal(pred[..., 16:], cpm[..., 16:])
    pred[..., 8:].square().mean().backward()
    assert module.readout.weight.grad.abs().sum() > 0


def test_innovation_likelihood_matches_dense_gaussian():
    torch.manual_seed(34)
    layer = ResidualDynamics(torch.linalg.qr(torch.randn(4, 2, dtype=torch.float64)).Q).double()
    dist = layer(torch.randn(1, 4, 32, dtype=torch.float64))
    a = dist.transition()[0]
    loading = dist.loading[0]
    q = torch.diag((1 - dist.radius[0].square()).repeat_interleave(2))
    p = torch.diag(dist.initial_variance.repeat_interleave(2))
    blocks = {}
    for h in range(32):
        p = a @ p @ a.T + q
        blocks[h, h] = p
        for earlier in range(h):
            blocks[h, earlier] = a @ blocks[h-1, earlier]
            blocks[earlier, h] = blocks[h, earlier].T
    covariance = torch.cat([
        torch.cat([(loading @ blocks[h, k] @ loading.T
                    + (torch.diag(dist.noise_variance) if h == k else 0))
                   * dist.horizon_scale[h] * dist.horizon_scale[k]
                   for k in range(32)], -1) for h in range(32)], -2)
    truth = torch.randn_like(dist.center)
    dense = torch.distributions.MultivariateNormal(dist.center[0].T.flatten(), covariance)
    assert torch.allclose(dist.nll(truth).sum() * 4, -dense.log_prob(truth[0].T.flatten()),
                          atol=1e-9, rtol=1e-9)
    assert torch.allclose(dist.variance()[0].T.flatten(), covariance.diag(), atol=1e-9)
    dist.nll(truth).mean().backward()
    assert all(p.grad.isfinite().all() for p in layer.parameters() if p.grad is not None)


def test_samples_and_marginals_share_variance_with_distinct_joint_dependence():
    g = torch.Generator().manual_seed(231)
    dist = JointDistribution(center=torch.zeros(1, 2, 32),
                             loading=torch.tensor([[[1., 0.], [-1., 0.]]]),
                             radius=torch.tensor([[.9]]), angle=torch.tensor([.15]),
                             noise_variance=torch.tensor([.08, .08]),
                             horizon_scale=torch.linspace(.5, 1., 32),
                             initial_variance=torch.tensor([.1]))
    joint = dist.sample(4500, g)
    independent = dist.sample(4500, g, independent=True)
    for paths in (joint, independent):
        assert torch.allclose(paths.var(0), dist.variance(), atol=.08, rtol=.08)
    assert torch.corrcoef(joint[:, 0, :, -1].T)[0, 1] < -.8
    assert torch.corrcoef(independent[:, 0, :, -1].T)[0, 1].abs() < .08
    q = dist.quantiles()
    assert torch.equal(q[..., 1], dist.center)
    assert torch.all(q.diff(dim=-1) > 0)


def test_zero_personal_adaptation_matches_population():
    module = ResidualDynamics(torch.linalg.qr(torch.randn(7, 3)).Q)
    center = torch.randn(4, 7, 32)
    history = torch.randn(4, 7, 64)
    profile = module.profile(history)
    assert profile.shape == (4, 2, 3)
    assert torch.equal(module(center, profile).variance(), module(center).variance())
