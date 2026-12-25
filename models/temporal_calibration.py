"""Temporal coupling and shared damping calibration modules (scalar, LCR, kernel-free, and fixed training-reference)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Optional

import torch
from torch import nn

from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample

FIT_LAGS = (1, 2, 4)
HELD_OUT_LAGS = (3, 5, 8)


def lag_kernel(rho: torch.Tensor, omega: torch.Tensor, lag: int) -> torch.Tensor:
    return rho.pow(lag) * (omega * lag).cos()


def standardized_loadings(L: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return L / (L.square().sum(-1) + sigma.square()).sqrt().unsqueeze(-1)


def loading_directions(L: torch.Tensor, sigma: torch.Tensor, rho_z: torch.Tensor,
                       omega_z: torch.Tensor, *, use_kernel: bool = True) -> torch.Tensor:
    """Return S_hd [B,H,3,r,r], the two-sided skew tangent at Q_h=I."""
    with torch.autocast(device_type=L.device.type, enabled=False):
        if L.dtype in (torch.float16, torch.bfloat16):
            L, sigma, rho_z, omega_z = (x.float() for x in (L, sigma, rho_z, omega_z))
        M = standardized_loadings(L, sigma)
        b, h, f, r = M.shape
        directions = []
        for d in FIT_LAGS:
            if d < h:
                C = M[:, d:].mT @ M[:, :-d] / f
                k = lag_kernel(rho_z, omega_z, d)[..., None, None, :] if use_kernel else 1.0
                zeros = M.new_zeros(b, d, r, r)
                G = torch.cat((zeros, C * k), dim=1) + torch.cat((C.mT * k, zeros), dim=1)
            else:
                G = M.new_zeros(b, h, r, r)
            directions.append((G - G.mT) * 0.5)
        return torch.stack(directions, dim=2)


def rotate_loadings(L: torch.Tensor, directions: torch.Tensor,
                    coefficients: torch.Tensor) -> torch.Tensor:
    """Cayley map with a shared signed weight for each lag; preserves L_h L_h^T."""
    with torch.autocast(device_type=L.device.type, enabled=False):
        A = (directions * coefficients.to(directions)[None, None, :, None, None]).sum(dim=2)
        I = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
        Q = torch.linalg.solve(I - A * 0.5, I + A * 0.5)
        return L.to(Q.dtype) @ Q


class TemporalCalibrator(nn.Module):
    """Three coefficients, usable standalone on a frozen probabilistic backbone or inside a joint model."""

    is_probabilistic_head = True

    def __init__(self, kind: str, *, max_rho: float, freq_max_hz: float, tr_seconds: float):
        super().__init__()
        if kind not in ('scalar', 'lcr', 'kernel_free'):
            raise ValueError(f'未知校准类型: {kind}')
        self.kind = kind
        self.max_rho = max_rho
        self.freq_max_hz = freq_max_hz
        self.tr_seconds = tr_seconds
        self.coefficients = nn.Parameter(torch.zeros(3))

    @classmethod
    def from_model(cls, model, kind: str) -> TemporalCalibrator:
        head = model.cov_head
        return cls(kind, max_rho=head.max_rho, freq_max_hz=head.freq_max_hz,
                   tr_seconds=head.tr_seconds)

    def forward(self, aux: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.kind == 'scalar':
            with torch.autocast(device_type=aux['L'].device.type, enabled=False):
                a_z, a_u, a_f = self.coefficients.unbind()
                rz_logits = aux['rho_z_logits'] + a_z
                ru_logits = aux['rho_u_logits'] + a_u
                f_logits = aux['freq_z_logits'] + a_f
                rho_z = self.max_rho * rz_logits.sigmoid()
                rho_u = self.max_rho * ru_logits.sigmoid()
                freq = self.freq_max_hz * f_logits.sigmoid()
                return {**aux, 'rho_z': rho_z, 'rho_u': rho_u, 'freq_z_hz': freq,
                        'omega_z': (2.0 * math.pi * self.tr_seconds) * freq,
                        'rho_z_logits': rz_logits, 'rho_u_logits': ru_logits, 'freq_z_logits': f_logits}
        directions = loading_directions(aux['L'], aux['sigma'], aux['rho_z'], aux['omega_z'],
                                        use_kernel=self.kind == 'lcr')
        return {**aux, 'L': rotate_loadings(aux['L'], directions, self.coefficients)}


def sample_distribution(mu: torch.Tensor, aux: dict, num_samples: int, *,
                        seed: Optional[int] = None,
                        generator: Optional[torch.Generator] = None) -> torch.Tensor:
    return reparameterized_complex_ar1_sample(
        mu, aux['L'], aux['sigma'], aux['rho_z'], aux['rho_u'], aux['omega_z'],
        num_samples=num_samples, seed=seed, generator=generator)


def shuffle_sample_time(samples: torch.Tensor, *, generator: torch.Generator) -> torch.Tensor:
    """Independently permute sample identities per horizon, keeping ROI vectors intact."""
    b, s, f, h = samples.shape
    order = torch.rand((b, s, h), device=samples.device, generator=generator).argsort(dim=1)
    return samples.gather(1, order.unsqueeze(2).expand(b, s, f, h))


class CalibratedForecast(nn.Module):
    """History-only full-horizon prediction; strict checkpoint loading precedes calibration."""

    def __init__(self, base: nn.Module, calibrator: TemporalCalibrator):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.calibrator = calibrator
        self.default_sample_seed = getattr(base, 'default_sample_seed', DEFAULT_SAMPLE_SEED)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, x: torch.Tensor, condition: Optional[dict] = None, *,
                num_samples: int = 0, generator: Optional[torch.Generator] = None,
                sample_seed: Optional[int] = None, return_temporal_logits: bool = False,
                return_tokens: bool = False, return_future_features: bool = False,
                return_loop_preds: bool = False):
        with torch.no_grad():
            mu, aux = self.base(x, condition=condition, num_samples=0,
                                return_temporal_logits=return_temporal_logits or self.calibrator.kind == 'scalar',
                                return_tokens=return_tokens, return_future_features=return_future_features,
                                return_loop_preds=return_loop_preds)
        aux = self.calibrator(aux)
        if num_samples > 0:
            aux['samples'] = sample_distribution(mu, aux, num_samples, seed=sample_seed,
                                                 generator=generator)
        return mu, aux

    def sample(self, x: torch.Tensor, condition: Optional[dict] = None, num_samples: int = 24,
               *, seed: Optional[int] = None, generator: Optional[torch.Generator] = None,
               return_dist: bool = False):
        if seed is None and generator is None and not self.training:
            seed = self.default_sample_seed
        mu, aux = self(x, condition, num_samples=num_samples, sample_seed=seed, generator=generator)
        return (aux['samples'], mu, aux) if return_dist else aux['samples']

    def forecast_horizon(self, history: torch.Tensor,
                         condition: Optional[dict] = None) -> torch.Tensor:
        """[B,K,F] → [B,H,F], computed from the complete calibrated horizon."""
        if history.ndim != 3:
            raise ValueError('history 期望 [B,K,F]')
        prediction, _ = self(history.transpose(1, 2).unsqueeze(2), condition=condition)
        return prediction.transpose(1, 2)

    def predict_next_state(self, history: torch.Tensor,
                           condition: Optional[dict] = None) -> dict:
        """Select H1 after all horizons are calibrated; aux contains the full distribution."""
        if history.ndim != 3:
            raise ValueError('history 期望 [B,K,F]')
        prediction, aux = self(history.transpose(1, 2).unsqueeze(2), condition=condition)
        first = prediction[:, :, :1]
        return {'pred_next': first, 'pred_delta': first - history[:, -1, :, None],
                'pred': first.unsqueeze(-1), 'aux_info': aux}


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


class SharedDampingCalibrator(nn.Module):
    """Fixed training-reference shared damping calibration (`remove_mean_neg`).

    Given base shared damping logits a_z and conditional shift Delta a_z, the fixed
    training reference is m_z = min(E_train[Delta a_z], 0). At inference:
        Delta a_z^cal = Delta a_z - (1 - alpha) * m_z
        rho_z^cal = max_rho * sigmoid(a_z + Delta a_z^cal)
    At alpha=0.0 (formal calibrated setting), Delta a_z^cal = Delta a_z - m_z.
    Single-frame mu, L, sigma, analytic covariance, NLL, omega_z, rho_u, and omega_u
    are strictly unchanged; between-subject differences in Delta a_z are preserved.
    """

    def __init__(
        self,
        mu_neg: torch.Tensor,
        base_rho_z_logits: torch.Tensor,
        *,
        max_rho: float,
        alpha: float = 0.0,
        enabled: bool = True,
        ref_key: str = '',
        weight_sha256: Optional[str] = None,
        split_hash: Optional[str] = None,
        source_path: Optional[str] = None,
    ):
        super().__init__()
        mu_neg_t = torch.as_tensor(mu_neg, dtype=torch.float32).clone().detach()
        base_t = torch.as_tensor(base_rho_z_logits, dtype=torch.float32).clone().detach()
        if mu_neg_t.ndim != 1 or base_t.shape != mu_neg_t.shape:
            raise ValueError(
                f'mu_neg 与 base_rho_z_logits 期望同形一维向量，收到 {tuple(mu_neg_t.shape)} vs {tuple(base_t.shape)}'
            )
        if not torch.isfinite(mu_neg_t).all() or not torch.isfinite(base_t).all():
            raise ValueError('mu_neg 与 base_rho_z_logits 必须为有限值')
        if not 0.0 < float(max_rho) < 1.0:
            raise ValueError(f'max_rho 必须位于 (0, 1)，收到 {max_rho}')
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f'alpha 必须位于 [0, 1]，收到 {alpha}')
        self.register_buffer('mu_neg', mu_neg_t)
        self.register_buffer('base_rho_z_logits', base_t)
        self.max_rho = float(max_rho)
        self.alpha = float(alpha)
        self.enabled = bool(enabled)
        self.ref_key = str(ref_key)
        self.weight_sha256 = weight_sha256
        self.split_hash = split_hash
        self.source_path = source_path

    def calibrate_rho_z(
        self,
        rho_z: torch.Tensor,
        rho_z_logits: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (rho_z_cal, rho_z_logits_cal) without mutating inputs."""
        with torch.autocast(device_type=rho_z.device.type, enabled=False):
            rz_f = rho_z.float()
            a_z = self.base_rho_z_logits.to(device=rz_f.device, dtype=torch.float32)
            m_z = self.mu_neg.to(device=rz_f.device, dtype=torch.float32)
            if rho_z_logits is not None:
                logits_orig = rho_z_logits.float()
            else:
                logits_orig = torch.logit((rz_f / self.max_rho).clamp(1e-5, 1.0 - 1e-5))
            if logits_orig.shape[-1] != m_z.shape[0]:
                raise ValueError(
                    f'rho_z 模态维度 {logits_orig.shape[-1]} 与校准参考维度 {m_z.shape[0]} 不匹配'
                )
            if not self.enabled or self.alpha == 1.0:
                return rz_f, logits_orig
            delta_a = logits_orig - a_z
            delta_cal = delta_a - (1.0 - self.alpha) * m_z
            logits_cal = a_z + delta_cal
            rho_cal = self.max_rho * torch.sigmoid(logits_cal)
            return rho_cal, logits_cal

    def forward(self, aux: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not self.enabled or self.alpha == 1.0:
            return aux
        rz_cal, logits_cal = self.calibrate_rho_z(aux['rho_z'], aux.get('rho_z_logits'))
        out = {**aux, 'rho_z': rz_cal, 'rho_z_orig': aux['rho_z']}
        if 'rho_z_logits' in aux:
            out['rho_z_logits'] = logits_cal
            out['rho_z_logits_orig'] = aux['rho_z_logits']
        return out


def validate_shared_damping_binding(
    calibrator: SharedDampingCalibrator,
    model: nn.Module,
    *,
    ckpt_path: Optional[str | Path] = None,
    expected_sha256: Optional[str] = None,
    expected_split_hash: Optional[str] = None,
    base_logit_atol: float = 1e-5,
) -> None:
    """Strictly verify that a SharedDampingCalibrator matches the loaded model weight."""
    head = getattr(model, 'cov_head', None)
    if head is None:
        raise ValueError('目标模型缺少 cov_head，无法绑定共享阻尼校准参考')
    if abs(float(head.max_rho) - calibrator.max_rho) > 1e-6:
        raise ValueError(
            f'校准参考 max_rho={calibrator.max_rho} 与模型 max_rho={head.max_rho} 不一致'
        )
    model_a_z = head.rho_z_logits.detach().float().cpu()
    ref_a_z = calibrator.base_rho_z_logits.detach().float().cpu()
    if model_a_z.shape != ref_a_z.shape:
        raise ValueError(
            f'校准参考模态数 {tuple(ref_a_z.shape)} 与模型 rho_z_logits {tuple(model_a_z.shape)} 不一致'
        )
    max_diff = float((model_a_z - ref_a_z).abs().max().item())
    if max_diff > base_logit_atol:
        raise ValueError(
            f'校准参考 base_rho_z_logits 与当前权重不匹配（max_abs_diff={max_diff:.3e} > {base_logit_atol:.1e}），'
            '禁止跨权重或跨随机种子复用参考'
        )
    sha = expected_sha256
    if sha is None and ckpt_path is not None:
        sha = _file_sha256(ckpt_path)
    if sha is not None and calibrator.weight_sha256 and sha != calibrator.weight_sha256:
        raise ValueError(
            f'校准参考绑定权重 SHA256={calibrator.weight_sha256} 与实际权重 SHA256={sha} 不匹配'
        )
    if expected_split_hash is not None and calibrator.split_hash and expected_split_hash != calibrator.split_hash:
        raise ValueError(
            f'校准参考绑定 split_hash={calibrator.split_hash} 与实际 split_hash={expected_split_hash} 不匹配'
        )


def load_shared_damping_reference(
    ref_json_path: str | Path,
    *,
    ref_key: str,
    alpha: float = 0.0,
    enabled: bool = True,
    model: Optional[nn.Module] = None,
    ckpt_path: Optional[str | Path] = None,
    expected_sha256: Optional[str] = None,
    expected_split_hash: Optional[str] = None,
) -> SharedDampingCalibrator:
    """Load and optionally validate a fixed training-reference JSON for shared damping calibration."""
    path = Path(ref_json_path)
    payload = json.loads(path.read_text(encoding='utf-8'))
    ref_map = payload.get('参考向量', {})
    if ref_key not in ref_map:
        raise ValueError(f'校准参考文件 {path} 中缺少参考键 {ref_key!r}，可选: {sorted(ref_map.keys())}')
    entry = ref_map[ref_key]
    weight_ident = payload.get('权重身份', {})
    cohort_key = 'HC' if ref_key.startswith('HC') else ('MDD' if ref_key.startswith('MDD') else '')
    ident = weight_ident.get(cohort_key, {}) if cohort_key else {}
    cal = SharedDampingCalibrator(
        mu_neg=torch.tensor(entry['mu_neg'], dtype=torch.float32),
        base_rho_z_logits=torch.tensor(entry['base_rho_z_logits'], dtype=torch.float32),
        max_rho=float(entry['max_rho']),
        alpha=alpha,
        enabled=enabled,
        ref_key=ref_key,
        weight_sha256=ident.get('sha256'),
        split_hash=ident.get('split_hash'),
        source_path=str(path),
    )
    if model is not None:
        validate_shared_damping_binding(
            cal, model,
            ckpt_path=ckpt_path,
            expected_sha256=expected_sha256,
            expected_split_hash=expected_split_hash,
        )
    elif expected_sha256 or ckpt_path:
        sha = expected_sha256 or _file_sha256(ckpt_path)
        if cal.weight_sha256 and sha != cal.weight_sha256:
            raise ValueError(
                f'校准参考绑定权重 SHA256={cal.weight_sha256} 与实际权重 SHA256={sha} 不匹配'
            )
    if expected_split_hash is not None and cal.split_hash and expected_split_hash != cal.split_hash:
        raise ValueError(
            f'校准参考绑定 split_hash={cal.split_hash} 与实际 split_hash={expected_split_hash} 不匹配'
        )
    return cal


class SharedDampingForecast(nn.Module):
    """Read-only inference wrapper applying fixed training-reference shared damping calibration.

    Preserves the underlying model weights and exposes its metadata attributes
    (`features`, `cpm_horizon`, `cov_rank`, `cov_head`, `temporal_kernel`, `rev_norm`).
    Setting `calibrator.enabled = False` recovers bit-for-bit identical original outputs.
    """

    def __init__(self, base: nn.Module, calibrator: SharedDampingCalibrator, *,
                 verify_binding: bool = True, ckpt_path: Optional[str | Path] = None,
                 expected_sha256: Optional[str] = None,
                 expected_split_hash: Optional[str] = None):
        super().__init__()
        if verify_binding:
            validate_shared_damping_binding(
                calibrator, base,
                ckpt_path=ckpt_path,
                expected_sha256=expected_sha256,
                expected_split_hash=expected_split_hash,
            )
        self.base = base.eval()
        self.calibrator = calibrator
        self.default_sample_seed = getattr(base, 'default_sample_seed', DEFAULT_SAMPLE_SEED)

    @property
    def features(self):
        return self.base.features

    @property
    def cpm_horizon(self):
        return self.base.cpm_horizon

    @property
    def cov_rank(self):
        return self.base.cov_rank

    @property
    def cov_head(self):
        return self.base.cov_head

    @property
    def temporal_kernel(self):
        return getattr(self.base, 'temporal_kernel', 'ar1')

    @property
    def rev_norm(self):
        return getattr(self.base, 'rev_norm', None)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, x: torch.Tensor, condition: Optional[dict] = None, *,
                num_samples: int = 0, generator: Optional[torch.Generator] = None,
                sample_seed: Optional[int] = None, return_temporal_logits: bool = False,
                return_tokens: bool = False, return_future_features: bool = False,
                return_loop_preds: bool = False):
        if not self.calibrator.enabled or self.calibrator.alpha == 1.0:
            return self.base(
                x, condition=condition, num_samples=num_samples,
                generator=generator, sample_seed=sample_seed,
                return_temporal_logits=return_temporal_logits,
                return_tokens=return_tokens,
                return_future_features=return_future_features,
                return_loop_preds=return_loop_preds,
            )
        mu, aux = self.base(
            x, condition=condition, num_samples=0,
            return_temporal_logits=True,
            return_tokens=return_tokens,
            return_future_features=return_future_features,
            return_loop_preds=return_loop_preds,
        )
        aux = self.calibrator(aux)
        if not return_temporal_logits:
            for key in ('rho_z_logits', 'rho_u_logits', 'freq_z_logits', 'freq_u_logits', 'rho_z_logits_orig'):
                aux.pop(key, None)
        if int(num_samples) > 0:
            aux['samples'] = reparameterized_complex_ar1_sample(
                mu, aux['L'], aux['sigma'], aux['rho_z'], aux['rho_u'],
                aux['omega_z'], num_samples=int(num_samples),
                omega_u=aux.get('omega_u'),
                generator=generator, seed=sample_seed,
            )
        return mu, aux

    def sample(self, x: torch.Tensor, condition: Optional[dict] = None, num_samples: int = 24,
               *, seed: Optional[int] = None, generator: Optional[torch.Generator] = None,
               return_dist: bool = False):
        if seed is None and generator is None and not self.training:
            seed = self.default_sample_seed
        mu, aux = self(x, condition=condition, num_samples=num_samples, sample_seed=seed, generator=generator)
        return (aux['samples'], mu, aux) if return_dist else aux['samples']

    def forecast_horizon(self, history: torch.Tensor,
                         condition: Optional[dict] = None) -> torch.Tensor:
        if history.ndim != 3:
            raise ValueError('history 期望 [B,K,F]')
        prediction, _ = self(history.transpose(1, 2).unsqueeze(2), condition=condition)
        return prediction.transpose(1, 2)

    def predict_next_state(self, history: torch.Tensor,
                           condition: Optional[dict] = None) -> dict:
        if history.ndim != 3:
            raise ValueError('history 期望 [B,K,F]')
        prediction, aux = self(history.transpose(1, 2).unsqueeze(2), condition=condition)
        first = prediction[:, :, :1]
        return {'pred_next': first, 'pred_delta': first - history[:, -1, :, None],
                'pred': first.unsqueeze(-1), 'aux_info': aux}


def cross_lag_covariance(
    L: torch.Tensor,
    sigma: torch.Tensor,
    rho_z: torch.Tensor,
    rho_u: torch.Tensor,
    omega_z: Optional[torch.Tensor],
    lag: int,
    *,
    omega_u: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact cross-lag covariance E[(e_h)(e_{h+d})^T] averaged over valid pairs [B, F, F]."""
    if lag < 1 or lag >= L.shape[1]:
        raise ValueError(f'lag 必须位于 [1, {L.shape[1] - 1}]，收到 {lag}')
    b, h, f, r = L.shape
    with torch.autocast(device_type=L.device.type, enabled=False):
        Lf = L.float()
        sf = sigma.float()
        rz = rho_z.float()
        if rz.ndim == 1:
            rz = rz.unsqueeze(0).expand(b, -1)
        ru = rho_u.float()
        if ru.ndim == 1:
            ru = ru.unsqueeze(0).expand(b, -1)
        wz = torch.zeros_like(rz) if omega_z is None else (
            omega_z.float().unsqueeze(0).expand(b, -1) if omega_z.ndim == 1 else omega_z.float()
        )
        kz = lag_kernel(rz, wz, lag)
        if omega_u is None:
            ku = ru.pow(lag)
        else:
            wu = omega_u.float().unsqueeze(0).expand(b, -1) if omega_u.ndim == 1 else omega_u.float()
            ku = lag_kernel(ru, wu, lag)
        n_pairs = float(h - lag)
        shared = torch.einsum('bhfr,br,bhgr->bfg', Lf[:, :-lag], kz, Lf[:, lag:]) / n_pairs
        local = (sf[:, :-lag] * sf[:, lag:]).mean(dim=1) * ku
        return shared + torch.diag_embed(local)
