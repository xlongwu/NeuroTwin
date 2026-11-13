"""Low-cost checks of additive reconstruction, frequency units and shared modes."""
import numpy as np
import pytest
import os
from pathlib import Path

from analysis.signal_decomposition import Decomposition, decompose, metrics, mvmd, ssa


@pytest.mark.parametrize("length", [150, 151, 232])
@pytest.mark.parametrize("method", ["FFT", "STFT", "DWT", "WPT"])
def test_native_additive_reconstruction(length, method):
    t = np.arange(length) * 2.
    x = np.sin(2*np.pi*.02*t) + .7*np.cos(2*np.pi*.06*t)
    result = decompose(x, method, .5)
    assert result.modes.shape[1] == length
    np.testing.assert_allclose(result.modes.sum(0), x, atol=1e-12)


def test_fft_frequency_and_parseval_energy():
    t = np.arange(256)*2.
    x = np.sin(2*np.pi*.01953125*t) + .5*np.cos(2*np.pi*.0625*t)
    result = decompose(x, "FFT", .5)
    summary, rows = metrics(x, result, .5)
    assert summary["原生相对重构误差"] < 1e-12
    assert rows[1]["频谱质心Hz"] == pytest.approx(.01953125)
    assert rows[2]["频谱质心Hz"] == pytest.approx(.0625)
    assert rows[1]["能量比"] == pytest.approx(.8)
    assert rows[2]["能量比"] == pytest.approx(.2)
    assert np.isnan(rows[-1]["峰值频率Hz"])


@pytest.mark.parametrize("length", [255, 256])
def test_mvmd_shared_two_tone_centres(length):
    t = np.arange(length)
    x = np.stack([np.sin(2*np.pi*.04*t)+.6*np.sin(2*np.pi*.13*t),
                  .5*np.sin(2*np.pi*.04*t)+np.sin(2*np.pi*.13*t)], 1)
    result = mvmd(x, 2, 2000., 1e-7, 500)
    assert result.modes.shape == (2, length, 2)
    np.testing.assert_allclose(result.metadata["centres_cycles_per_sample"], [.04, .13], atol=.003)
    assert result.metadata["converged"]
    assert np.linalg.norm(x-result.modes.sum(0))/np.linalg.norm(x) < .15


def test_ssa_diagonal_average_reconstructs_all_elementary_components():
    x = np.sin(np.arange(60)) + np.arange(60)*.01
    result = ssa(x, window=10, pairs=5)
    np.testing.assert_allclose(result.modes.sum(0), x, atol=1e-12)


def test_residual_is_not_hidden_by_metrics():
    x = np.sin(np.arange(64))
    summary, rows = metrics(x, Decomposition(np.array([x*.8]), ["mode"]), .5)
    assert summary["原生相对重构误差"] == pytest.approx(.2)
    assert summary["残差能量比"] == pytest.approx(.04)
    assert rows[-1]["成分"] == "显式重构残差"
    assert summary["补余项后最大误差"] < 1e-15


@pytest.mark.parametrize("x", [np.ones(64), np.full(64, np.nan), np.zeros((64, 2)), np.arange(16)])
def test_decomposition_rejects_invalid_signal(x):
    with pytest.raises(ValueError, match="finite, nonconstant"):
        decompose(x, "FFT", .5)


@pytest.mark.parametrize("method", ["EMD", "CEEMDAN"])
def test_empirical_methods_reconstruct_with_labeled_trend(method):
    pytest.importorskip("PyEMD")
    t = np.arange(128)
    x = np.sin(.2*t)+.3*np.cos(.7*t)
    result = decompose(x, method, .5, trials=4)
    assert result.labels[-1] == "算法趋势余项"
    np.testing.assert_allclose(result.modes.sum(0), x, atol=1e-12)
    if method == "CEEMDAN":
        repeat = decompose(x, method, .5, trials=4)
        np.testing.assert_array_equal(result.modes, repeat.modes)


@pytest.mark.parametrize("length", [150, 151, 232])
def test_ewt_synthesis_preserves_length_and_small_native_error(length):
    pytest.importorskip("ewtpy")
    t = np.arange(length)
    x = np.sin(.2*t)+.6*np.sin(.7*t)
    result = decompose(x, "EWT", .5)
    assert result.modes.shape == (4, length)
    assert np.isfinite(result.modes).all()
    assert metrics(x, result, .5)[0]["原生相对重构误差"] < .03


def test_sst_disjoint_ridge_components_sum_to_full_inverse():
    ssq = pytest.importorskip("ssqueezepy")
    x = np.sin(np.arange(128)*.2)+.6*np.sin(np.arange(128)*.7)
    result = decompose(x, "SST", .5)
    tx, *_ = ssq.ssq_cwt(x, wavelet="morlet", fs=.5, nv=16)
    np.testing.assert_allclose(result.modes.sum(0), ssq.issq_cwt(tx, wavelet="morlet"), atol=1e-6)
    assert len(result.metadata["ridge_frequencies_hz"]) == 4
    assert result.labels[-1] == "时频余项"


def test_stvmd_vectorized_matches_author_multichannel_updates():
    root = os.environ.get("NEUROTWIN_STVMD_ROOT")
    if not root:
        pytest.skip("author STVMD source path not supplied")
    pytest.importorskip("numba")
    from scipy.signal.windows import hamming
    from analysis.author_decomposition import load_stvmd, stvmd_dynamic_numpy
    t = np.arange(65)
    x = np.stack([np.sin(.2*t)+.3*np.sin(.7*t), np.cos(.2*t)+.4*np.cos(.7*t)])
    cls = load_stvmd(Path(root))
    estimator = cls(2, n_fft=32, alpha=50., K=3, tol=1e-7, tau=1e-5,
                    maxiters=30, window_func=hamming(32))
    coeff, _ = estimator.prepare_offline(x)
    native, centres = estimator.apply(coeff, dynamic=True)
    vector, vector_centres, iterations, difference = stvmd_dynamic_numpy(coeff, 3, 50., 1e-7, 1e-5, 30)
    np.testing.assert_allclose(vector, native, atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(vector_centres, centres, atol=1e-10, rtol=1e-9)
    assert iterations == estimator.last_iterations
    assert difference == pytest.approx(estimator.last_update_difference)


def test_damd_assigns_all_tf_points_before_rank_synthesis():
    root = os.environ.get("NEUROTWIN_DAMD_ROOT")
    if not root:
        pytest.skip("author DAMD source path not supplied")
    pytest.importorskip("damd")
    from analysis.author_decomposition import damd
    x = np.sin(np.arange(65)*.2)+.3*np.sin(np.arange(65)*.7)
    result = damd(x, Path(root), window=32)
    assert result.modes.shape[1] == len(x)
    assert len(result.metadata["frame_mode_counts"]) == len(x)
    assert result.metadata["tf_relative_reconstruction_error"] < 1e-12
    assert metrics(x, result, .5)[0]["原生相对重构误差"] < 1e-5
