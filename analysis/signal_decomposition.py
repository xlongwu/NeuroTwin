"""Additive signal decompositions for offline, descriptive BOLD analysis.

Arrays use (components, time) and (time, channels). Optional packages are
imported only for the selected method. Residuals are never hidden in modes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pywt
from scipy import signal
from scipy.linalg import svd


BAND_EDGES = (0., .01, .027, .073, .1)
METHODS = ("FFT", "STFT", "DWT", "WPT", "EMD", "CEEMDAN", "VMD", "MVMD", "EWT", "SSA", "SST", "DAMD", "STVMD")


@dataclass
class Decomposition:
    modes: np.ndarray
    labels: list[str]
    metadata: dict = field(default_factory=dict)


def frequency_masks(freq: np.ndarray, fs: float) -> list[np.ndarray]:
    edges = [e for e in BAND_EDGES if e < fs / 2] + [fs / 2]
    return [(freq >= lo) & ((freq < hi) if i < len(edges)-2 else (freq <= hi))
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]


def frequency_labels(fs: float) -> list[str]:
    edges = [e for e in BAND_EDGES if e < fs / 2] + [fs / 2]
    return [f"{lo:g}–{hi:g}Hz" for lo, hi in zip(edges[:-1], edges[1:])]


def fourier(x: np.ndarray, fs: float, window: int | None = None) -> Decomposition:
    if window is None:
        freq = np.fft.rfftfreq(len(x), 1 / fs)
        coeff = np.fft.rfft(x)
        modes = [np.fft.irfft(coeff * m, n=len(x)) for m in frequency_masks(freq, fs)]
        meta = {"frequency_resolution_hz": fs / len(x), "boundary": "periodic"}
    else:
        window = min(window, len(x))
        freq, _, coeff = signal.stft(x, fs=fs, nperseg=window,
                                     noverlap=window // 2, boundary="zeros", padded=True)
        modes = [signal.istft(coeff * m[:, None], fs=fs, nperseg=window,
                             noverlap=window // 2, boundary=True)[1][:len(x)]
                 for m in frequency_masks(freq, fs)]
        meta = {"window": window, "window_type": "hann", "overlap": window // 2,
                "frequency_resolution_hz": fs / window, "boundary": "zeros"}
    return Decomposition(np.stack(modes), frequency_labels(fs), meta)


def discrete_wavelet(x: np.ndarray, wavelet: str, level: int, packet: bool) -> Decomposition:
    max_level = pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len)
    if level > max_level:
        raise ValueError(f"wavelet level={level} exceeds useful maximum {max_level}")
    if packet:
        wp = pywt.WaveletPacket(x, wavelet, mode="symmetric", maxlevel=level)
        nodes = wp.get_level(level, order="freq")
        modes = []
        for node in nodes:
            selected = pywt.WaveletPacket(None, wavelet, mode="symmetric", maxlevel=level)
            selected[node.path] = node.data
            modes.append(selected.reconstruct(update=False)[:len(x)])
        labels = [node.path for node in nodes]
    else:
        coeff = pywt.wavedec(x, wavelet, level=level, mode="symmetric")
        modes = [pywt.waverec([c if i == j else np.zeros_like(c)
                               for j, c in enumerate(coeff)], wavelet,
                              mode="symmetric")[:len(x)] for i in range(len(coeff))]
        labels = [f"A{level}"] + [f"D{k}" for k in range(level, 0, -1)]
    return Decomposition(np.stack(modes), labels,
                         {"wavelet": wavelet, "level": level, "boundary": "symmetric"})


def ssa(x: np.ndarray, window: int, pairs: int) -> Decomposition:
    """Elementary Hankel-SVD reconstructions; adjacent pairs are a heuristic.

    The retained elementary pairs form SSA groups. All discarded elementary
    reconstructions remain in the explicit residual reported by the caller.
    """
    if not 2 <= window <= len(x) // 2 or not 1 <= pairs <= window // 2:
        raise ValueError("SSA needs 2 <= window <= T/2 and 1 <= pairs <= window/2")
    hankel = np.lib.stride_tricks.sliding_window_view(x, window).T
    u, values, vh = svd(hankel, full_matrices=False)
    counts = np.convolve(np.ones(window), np.ones(hankel.shape[1]))
    elementary = [np.convolve(u[:, k] * values[k], vh[k]) / counts
                  for k in range(2 * pairs)]
    modes = np.stack([elementary[2*k] + elementary[2*k+1] for k in range(pairs)])
    return Decomposition(modes, [f"奇异分量{2*k+1}+{2*k+2}" for k in range(pairs)],
                         {"window": window, "grouping": "adjacent singular pairs; not proven oscillatory pairs",
                          "singular_values": values.tolist()})


def mvmd(x: np.ndarray, k: int, alpha: float, tol: float, max_iter: int) -> Decomposition:
    """Shared-centre MVMD, positive-frequency ADMM, tau=0 (noise slack).

    Follows Rehman & Aftab (2019), https://arxiv.org/abs/1907.04509.
    Channel spectra are updated separately; centres pool power across channels.
    Frequencies use cycles/sample. Output is (K,T,C), sorted by shared centre.
    """
    n, channels = x.shape
    pad = n // 2
    extended = np.concatenate((x[:pad][::-1], x, x[-pad:][::-1]))
    # fftshift convention matches the original VMD implementation. Even padding
    # guarantees a zero-frequency bin and symmetric real-signal reconstruction.
    if len(extended) % 2:
        extended = np.concatenate((extended, extended[-1:]))
    length = len(extended)
    freq = np.arange(length) / length - .5
    target = np.fft.fftshift(np.fft.fft(extended, axis=0), axes=0)
    target[:length // 2] = 0
    modes = np.zeros((k, length, channels), dtype=complex)
    centres = np.arange(k, dtype=float) * .5 / k
    change = np.inf
    for iteration in range(1, max_iter + 1):
        previous = modes.copy()
        total = modes.sum(0)
        for j in range(k):
            other = total - modes[j]
            modes[j] = (target - other) / (1 + alpha * (freq - centres[j])[:, None]**2)
            total = other + modes[j]
            power = np.sum(np.abs(modes[j, length // 2:])**2, axis=1)
            if power.sum() > 0:
                centres[j] = freq[length // 2:] @ power / power.sum()
        change = float(np.sum(np.abs(modes - previous)**2) / (length * channels))
        if change < tol:
            break
    order = np.argsort(centres)
    # Hermitian completion, including a real Nyquist endpoint.
    full = modes[order].copy()
    full[:, 1:length // 2] = np.conj(full[:, :length // 2:-1])
    full[:, 0] = np.real(full[:, -1])
    restored = np.fft.ifft(np.fft.ifftshift(full, axes=1), axis=1).real
    return Decomposition(restored[:, pad:pad+n], [f"模态{j+1}" for j in range(k)],
                         {"k": k, "alpha": alpha, "tau": 0., "tol": tol,
                          "iterations": iteration, "converged": change < tol,
                          "update_difference": change,
                          "centres_cycles_per_sample": centres[order].tolist(),
                          "boundary": "half-length reflection"})


def decompose(x: np.ndarray, method: str, fs: float, *, k: int = 4,
              wavelet: str = "db4", level: int = 3, window: int = 64,
              alpha: float = 2000., tol: float = 1e-7, max_iter: int = 500,
              trials: int = 20, seed: int = 2024) -> Decomposition:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) < 32 or not np.isfinite(x).all() or x.std() < 1e-12:
        raise ValueError("expected a finite, nonconstant 1D signal of at least 32 samples")
    if method in ("FFT", "STFT"):
        return fourier(x, fs, window if method == "STFT" else None)
    if method in ("DWT", "WPT"):
        return discrete_wavelet(x, wavelet, level, method == "WPT")
    if method == "SSA":
        return ssa(x, min(window, len(x)//2), k)
    if method in ("EMD", "CEEMDAN"):
        from PyEMD import EMD, CEEMDAN
        if method == "EMD":
            estimator = EMD()
            estimator.emd(x, max_imf=k)
            modes, trend = estimator.get_imfs_and_residue()
            meta = {"max_imf": k, "implementation": "PyEMD.EMD"}
        else:
            estimator = CEEMDAN(trials=trials, epsilon=.005, parallel=False)
            estimator.noise_seed(seed)
            result = estimator(x, max_imf=k)
            # PyEMD's CEEMDAN appends its trend to C_IMF; never label it IMF.
            modes, trend = result[:-1], result[-1]
            meta = {"max_imf": k, "trials": trials, "epsilon": .005,
                    "seed": seed, "parallel": False, "implementation": "PyEMD.CEEMDAN"}
        return Decomposition(np.concatenate((modes, trend[None])),
                             [f"IMF{j+1}" for j in range(len(modes))] + ["算法趋势余项"], meta)
    if method == "VMD":
        # The bundled ADMM supports odd lengths without truncating a sample.
        result = mvmd(x[:, None], k, alpha, tol, max_iter)
        result.modes = result.modes[:, :, 0]
        result.metadata["implementation"] = "single-channel MVMD ADMM"
        return result
    if method == "EWT":
        from ewtpy import EWT1D
        _, bank, bounds = EWT1D(x, N=k, log=0, detect="locmax", completion=0,
                               reg="average", lengthFilter=10, sigmaFilter=5)
        # EWT1D returns analysis coefficients. Apply the matching synthesis
        # filters before comparing additive reconstructions with other methods.
        half = int(np.ceil(len(x)/2))
        extended = np.concatenate((x[:half-1][::-1], x, x[-half-1:-1][::-1]))
        spectrum = np.fft.fft(extended)
        modes = np.fft.ifft(spectrum[:, None] * np.abs(bank)**2, axis=0).real[half-1:-half]
        return Decomposition(modes.T, [f"自适应频带{j+1}" for j in range(modes.shape[1])],
                             {"max_bands": k, "detect": "locmax", "reg": "average",
                              "lengthFilter": 10, "sigmaFilter": 5, "completion": 0,
                              "reconstruction": "Meyer analysis followed by matching synthesis filters",
                              "boundaries_hz": (bounds * fs / (2*np.pi)).tolist()})
    if method == "SST":
        from ssqueezepy import ssq_cwt, issq_cwt, extract_ridges
        tx, _, freq, _ = ssq_cwt(x, wavelet="morlet", fs=fs, nv=16)
        radius = 2
        ridges = extract_ridges(tx, freq, penalty=2., n_ridges=k, bw=radius+1,
                                transform="cwt", parallel=False)
        distance = np.abs(np.arange(len(freq))[:, None, None] - ridges[None])
        owner = np.argmin(distance, axis=2)
        covered = np.min(distance, axis=2) <= radius
        masks = [(owner == j) & covered for j in range(k)]
        masks.append(~covered)
        modes = [issq_cwt(tx * mask, wavelet="morlet") for mask in masks]
        return Decomposition(np.stack(modes).astype(float),
                             [f"脊线模态{j+1}" for j in range(k)] + ["时频余项"],
                             {"wavelet": "morlet", "voices": 16,
                              "extraction": "forward-backward ridge tracking; disjoint nearest-ridge masks",
                              "ridge_penalty": 2., "ridge_half_width_bins": radius,
                              "ridge_frequencies_hz": freq[ridges].T.tolist(),
                              "remainder": "inverse SST of TF coefficients outside ridge masks"})
    raise ValueError(f"unknown method: {method}")


def metrics(x: np.ndarray, result: Decomposition, fs: float) -> tuple[dict, list[dict]]:
    modes = np.asarray(result.modes)
    if modes.ndim != 2 or modes.shape[1] != len(x) or not np.isfinite(modes).all():
        raise ValueError(f"invalid decomposition shape/values: {modes.shape}")
    reconstructed = modes.sum(0)
    residual = x - reconstructed
    norm = np.linalg.norm(x)
    energy = np.sum(x**2)
    centred = modes - modes.mean(axis=1, keepdims=True)
    gram = centred @ centred.T
    diag = np.diag(gram)
    norms = np.sqrt(diag[:, None] * diag[None])
    corr = np.divide(gram, norms, out=np.zeros_like(gram), where=norms > energy * 1e-12)
    np.fill_diagonal(corr, 0)
    summary = {"原生成分数": len(modes), "原生相对重构误差": float(np.linalg.norm(residual) / norm),
               "原生最大绝对误差": float(np.abs(residual).max()),
               "残差能量比": float(np.sum(residual**2) / energy),
               "成分方差比之和": float(diag.sum() / np.sum((x-x.mean())**2)),
               "交叉协方差比": float((gram.sum()-diag.sum()) / np.sum((x-x.mean())**2)),
               "最大绝对成分相关": float(np.abs(corr).max()),
               "补余项后最大误差": float(np.abs(x-(reconstructed+residual)).max())}
    rows = []
    freq = np.fft.rfftfreq(len(x), 1/fs)
    for name, mode in zip(result.labels + ["显式重构残差"], list(modes) + [residual]):
        # Parseval weights count conjugate partners, preserving DC and Nyquist.
        power = np.abs(np.fft.rfft(mode))**2
        weights = np.full(len(power), 2.)
        weights[0] = 1
        if len(x) % 2 == 0:
            weights[-1] = 1
        power *= weights
        total = power.sum()
        active = np.sum(mode**2) > energy * 1e-12
        centre = float(freq @ power / total) if active else np.nan
        bandwidth = float(np.sqrt((freq-centre)**2 @ power / total)) if active else np.nan
        den = np.linalg.norm(mode[:-1]-mode[:-1].mean()) * np.linalg.norm(mode[1:]-mode[1:].mean())
        row = {"成分": name, "方差比": float(np.var(mode) / np.var(x)),
               "能量比": float(np.sum(mode**2) / energy), "频谱质心Hz": centre,
               "频谱均方根带宽Hz": bandwidth,
               "峰值频率Hz": float(freq[np.argmax(power)]) if active else np.nan,
               "一阶自相关": float(np.corrcoef(mode[:-1], mode[1:])[0, 1]) if active and den > 0 else np.nan}
        for label, mask in zip(frequency_labels(fs), frequency_masks(freq, fs)):
            row[f"带内能量比_{label}"] = float(power[mask].sum()/total) if active else np.nan
        rows.append(row)
    return summary, rows
