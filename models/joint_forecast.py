"""Conditional BOLD center and low-rank Gaussian trajectory model."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


class CenterReadout(nn.Module):
    """A small late-horizon readout over CPM features."""

    def __init__(self, rois: int, width: int):
        super().__init__()
        self.readout = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.readout.weight)
        self.cpm_weight = nn.Parameter(torch.ones(32))
        self.history_weight = nn.Parameter(torch.zeros(32))
        self.roi_bias = nn.Parameter(torch.zeros(rois))
        position = (torch.arange(32) - 7).div(8).clamp(0, 1)
        self.register_buffer('blend', position.square() * (3 - 2 * position))

    def forward(self, point, cpm, features, history_mean):
        late = (cpm * self.cpm_weight + history_mean.unsqueeze(-1) * self.history_weight
                + self.roi_bias[:, None] + self.readout(features.float()).squeeze(-1))
        return torch.where(self.blend == 0, point, torch.lerp(point, late, self.blend))


@dataclass
class JointDistribution:
    """Gaussian trajectory in the fixed scan calibration scale, [B,F,H]."""
    center: torch.Tensor
    loading: torch.Tensor
    radius: torch.Tensor
    angle: torch.Tensor
    noise_variance: torch.Tensor
    horizon_scale: torch.Tensor
    initial_variance: torch.Tensor

    def transition(self) -> torch.Tensor:
        """Block-diagonal damped rotations, with one block per shared factor."""
        c, s = self.angle.cos(), self.angle.sin()
        rotation = torch.stack((c, -s, s, c), -1).reshape(-1, 2, 2)
        ident = torch.eye(len(c), device=c.device, dtype=c.dtype)
        blocks = self.radius[..., None, None] * rotation
        return torch.einsum('bijl,ik->bijkl', blocks, ident).reshape(
            self.center.shape[0], 2 * len(c), 2 * len(c))

    def variance(self) -> torch.Tensor:
        steps = torch.arange(1, 33, device=self.center.device, dtype=self.radius.dtype)
        factor_var = 1 - (1 - self.initial_variance[:, None]) * self.radius[..., None].pow(2 * steps)
        weights = self.loading.square().reshape(*self.center.shape[:2], -1, 2).sum(-1)
        return (weights @ factor_var + self.noise_variance[:, None]) * self.horizon_scale.square()

    def quantiles(self) -> torch.Tensor:
        levels = self.center.new_tensor([-1.2815515655, 0.0, 1.2815515655])
        return self.center[..., None] + self.variance().sqrt()[..., None] * levels

    def nll(self, target: torch.Tensor) -> torch.Tensor:
        """Kalman innovation NLL per frame per ROI, [B,H].

        The update uses the latent precision to avoid factoring an ROI-by-ROI
        matrix at each step. All training windows have 32 observed targets.
        """
        transition = self.transition()
        transpose = transition.transpose(-1, -2)
        innovation = torch.diag_embed((1 - self.radius.square()).repeat_interleave(2, -1))
        covariance = torch.diag_embed(self.initial_variance.repeat_interleave(2))
        mean = transition.new_zeros(transition.shape[0], transition.shape[1], 1)
        loading = self.loading
        scaled_loading = loading.transpose(-1, -2) / self.noise_variance
        gram = scaled_loading @ loading
        residual = (target - self.center) / self.horizon_scale
        projected_residual = scaled_loading @ residual
        diag_log_det = self.noise_variance.log().sum()
        posterior_means, whitened_terms, log_dets = [], [], []
        for h in range(residual.shape[-1]):
            prior = transition @ covariance @ transpose + innovation
            mean = transition @ mean
            chol_prior = torch.linalg.cholesky_ex(prior).L
            chol_post = torch.linalg.cholesky_ex(torch.cholesky_inverse(chol_prior) + gram).L
            covariance = torch.cholesky_inverse(chol_post)
            coefficient = projected_residual[..., h, None] - gram @ mean
            change = covariance @ coefficient
            whitened = torch.linalg.solve_triangular(chol_prior, change, upper=False)
            whitened_terms.append(whitened.square().sum((-2, -1)))
            log_dets.append(diag_log_det + 2 * (
                chol_prior.diagonal(dim1=-2, dim2=-1).log().sum(-1)
                + chol_post.diagonal(dim1=-2, dim2=-1).log().sum(-1)))
            mean = mean + change
            posterior_means.append(mean)
        corrected = residual - torch.bmm(loading, torch.cat(posterior_means, -1))
        mahalanobis = ((corrected.square() / self.noise_variance[..., None]).sum(-2)
                       + torch.stack(whitened_terms, -1))
        return .5 * ((mahalanobis + torch.stack(log_dets, -1)) / target.shape[1]
                     + 2 * self.horizon_scale.log() + math.log(2 * math.pi))

    def sample(self, count: int, generator=None, *, independent=False) -> torch.Tensor:
        """[S,B,F,H]. The independent comparison preserves every marginal."""
        def noise(*shape):
            return torch.randn(shape, device=self.center.device, dtype=self.center.dtype,
                               generator=generator)

        if independent:
            return self.center + self.variance().sqrt() * noise(count, *self.center.shape)
        transposed = self.transition().transpose(-1, -2)
        batch, _, state_dim = self.loading.shape
        std = (1 - self.radius.square()).sqrt().repeat_interleave(2, -1)
        state = noise(count, batch, 1, state_dim) * self.initial_variance.sqrt().repeat_interleave(2)
        trajectory = []
        for h in range(self.center.shape[-1]):
            state = state @ transposed + noise(count, batch, 1, state_dim) * std[:, None, :]
            predicted = (state @ self.loading.transpose(-1, -2)).squeeze(-2)
            error = noise(count, *predicted.shape[1:]) * self.noise_variance.sqrt()
            trajectory.append(self.center[..., h] + self.horizon_scale[h] * (predicted + error))
        return torch.stack(trajectory, -1)


class ResidualDynamics(nn.Module):
    """Train-only spatial basis with bounded changes to scale and damping."""

    def __init__(self, basis: torch.Tensor, *, train_basis: bool = False):
        super().__init__()
        rois, rank = basis.shape
        if train_basis:
            self.basis = nn.Parameter(basis)
        else:
            self.register_buffer('basis', basis)
        self.register_buffer('profile_mean', torch.zeros(2, rank))
        self.register_buffer('profile_std', torch.ones(2, rank))
        self.register_buffer('reliability', torch.ones(2, rank))
        self.register_buffer('knots', torch.tensor([0, 1, 3, 7, 15, 23, 31]))
        self.log_loading = nn.Parameter(torch.zeros(rank))
        self.log_noise = nn.Parameter(torch.full((rois,), -.7))
        self.log_scale = nn.Parameter(torch.zeros(len(self.knots)))
        self.damping = nn.Parameter(torch.full((rank,), 1.9))
        self.frequency = nn.Parameter(torch.linspace(-2.4, -1.1, rank))
        self.initial = nn.Parameter(torch.full((rank,), -3.))
        self.load_adjust = nn.Parameter(torch.zeros(rank))
        self.damp_adjust = nn.Parameter(torch.zeros(rank))

    def profile(self, history):
        projected = self.basis.T @ history
        projected = projected - projected.mean(-1, keepdim=True)
        energy = projected.square().sum(-1).clamp_min(1e-6)
        return torch.stack((.5 * (energy / history.shape[-1]).log(),
                            (projected[..., 1:] * projected[..., :-1]).sum(-1) / energy), -2)

    def adjustments(self, profile):
        profile = (profile - self.profile_mean) / self.profile_std
        amplitude, damping = (profile.clamp(-4, 4) * self.reliability).unbind(-2)
        return torch.stack((.45 * torch.tanh(self.load_adjust * amplitude),
                            .8 * torch.tanh(self.damp_adjust * damping)), -2)

    def forward(self, center, profile=None):
        if profile is None:
            profile = self.profile_mean.expand(center.shape[0], -1, -1)
        amplitude, damping = self.adjustments(profile).unbind(-2)
        radius = .05 + .93 * (self.damping + damping).sigmoid()
        active = self.basis * (self.log_loading + amplitude).clamp(-5, 4).exp()[:, None, :]
        loading = torch.stack((active, torch.zeros_like(active)), -1).flatten(-2)
        index = torch.arange(32, device=center.device)
        right = torch.searchsorted(self.knots, index.contiguous()).clamp(1, len(self.knots) - 1)
        left = right - 1
        fraction = (index - self.knots[left]) / (self.knots[right] - self.knots[left])
        log_scale = torch.lerp(self.log_scale[left], self.log_scale[right], fraction.to(self.log_scale))
        return JointDistribution(center, loading, radius, math.pi * self.frequency.sigmoid(),
                                 self.log_noise.clamp(-6, 3).mul(2).exp() + 1e-5,
                                 log_scale.clamp(-6, 3).exp(), .4 * self.initial.sigmoid() + .005)


class NeuroTwinJoint(nn.Module):
    """Joint forecaster with a P0-style point path and a residual distribution."""

    def __init__(self, backbone, sketch: torch.Tensor, basis: torch.Tensor, *,
                 train_backbone: bool = False):
        super().__init__()
        self.backbone = backbone
        if not train_backbone:
            self.backbone.eval().requires_grad_(False)
        self.register_buffer('sketch', sketch)
        self.center = CenterReadout(basis.shape[0], sketch.shape[1])
        self.dynamics = ResidualDynamics(basis, train_basis=train_backbone)

    def _encode(self, history, condition):
        point, aux = self.backbone(history.unsqueeze(2), condition=condition,
                                   return_future_features=True)
        cpm = aux['cpm_prediction']
        if self.backbone.rev_norm is not None:
            cpm = self.backbone.rev_norm(cpm.unsqueeze(-1), 'denorm',
                                        stats=aux['norm_stats']).squeeze(-1)
        features = (aux['future_features'].float() @ self.sketch).tanh()
        return point.float(), cpm.float(), features, history.mean(-1)

    @torch.no_grad()
    def encode(self, history, condition=None):
        return self._encode(history, condition)

    def forward(self, history: torch.Tensor, condition=None, *,
                personalized: bool = True) -> JointDistribution:
        """[B,F,K] calibrated history in, differentiable trajectory distribution out."""
        center = self.center(*self._encode(history, condition))
        # The Kalman update relies on positive-definite float32 factorizations
        # even when the large encoder is run under AMP.
        with torch.autocast(device_type=history.device.type, enabled=False):
            profile = self.dynamics.profile(history.float()) if personalized else None
            return self.dynamics(center.float(), profile)

    @torch.no_grad()
    def forecast_distribution(self, history, condition=None, *, personalized=True):
        """Input [B,64,116], returns a distribution with [B,116,32] center."""
        return self(history.transpose(1, 2), condition, personalized=personalized)

    def forecast_horizon(self, history, condition=None):
        return self.forecast_distribution(history, condition).center.transpose(1, 2)
