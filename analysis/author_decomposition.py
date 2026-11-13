"""Adapters for explicitly supplied, locally downloaded author implementations.

STVMD's upstream distributes definitions in a notebook. Only the import,
buffer helpers, and STVMD definition cells are exported; experiment cells are
never executed. The exported module remains beside the supplied source.
"""
from __future__ import annotations

import ast
from functools import lru_cache, partial
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
import subprocess

import numpy as np
from tqdm import tqdm

from analysis.signal_decomposition import Decomposition


@lru_cache(maxsize=4)
def source_identity(root: Path, entry: str) -> dict:
    revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                              check=True, capture_output=True, text=True).stdout.strip()
    return {"author_commit": revision,
            "author_entry": entry,
            "author_entry_sha256": hashlib.sha256((root/entry).read_bytes()).hexdigest()}


@lru_cache(maxsize=2)
def load_stvmd(root: Path):
    notebook = root / "main_STVMD.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    trees = [ast.parse("".join(cells[i]["source"])) for i in (0, 1, 3)]
    body = [node for tree in trees for node in tree.body]
    cls = next(node for node in body if isinstance(node, ast.ClassDef) and node.name == "STVMD")
    # Add diagnostics only; leave every update equation and return unchanged.
    for method in cls.body:
        if isinstance(method, ast.FunctionDef) and method.name in ("apply_dynamic", "apply_nodynamic"):
            position = next(i for i, node in enumerate(method.body) if isinstance(node, ast.Return))
            diagnostics = ast.parse("self.last_iterations = int(iter + 1)\n"
                                    "self.last_update_difference = float(uDiff)\n"
                                    "self.last_converged = bool(uDiff < self.tol)").body
            method.body[position:position] = diagnostics
    generated = root / "neurotwin_stvmd_export.py"
    content = ("# MIT licensed author definitions; see LICENSE.\n"
               "# Importable module for numba cache reuse across worker processes.\n"
               + ast.unparse(ast.Module(body=body, type_ignores=[])) + "\n")
    if not generated.exists() or generated.read_text() != content:
        temporary = generated.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(content)
        temporary.replace(generated)
    spec = importlib.util.spec_from_file_location("neurotwin_stvmd_export", generated)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.tqdm = partial(tqdm, disable=True)
    return module.STVMD


def stvmd_dynamic_numpy(coeff: np.ndarray, k: int, alpha: float,
                        tol: float, tau: float, max_iter: int) -> tuple:
    """Vectorize the author's dynamic updates across channels and frames.

    Preserve the author's fixed first centre, stop rule, previous-buffer return,
    and within-frame sorting. Only Python channel/time loops are eliminated.
    """
    channels, bins, frames = coeff.shape
    freq = np.arange(1, bins+1)/bins
    centres = np.zeros((2, k, frames))
    centres[0] = (np.arange(k)/k)[:, None]
    modes = np.zeros((2, channels, bins, k, frames), dtype=complex)
    dual = np.zeros((2, channels, bins, frames), dtype=complex)
    accumulator = np.zeros_like(coeff, dtype=complex)
    for iteration in range(max_iter-1):
        old, new = iteration % 2, (iteration+1) % 2
        accumulator += modes[old, :, :, -1] - modes[old, :, :, 0]
        modes[new, :, :, 0] = (coeff-accumulator-dual[old]/2) / (
            1+alpha*(freq[:, None]-centres[old, 0])**2)
        for j in range(1, k):
            accumulator += modes[new, :, :, j-1] - modes[old, :, :, j]
            modes[new, :, :, j] = (coeff-accumulator-dual[old]/2) / (
                1+alpha*(freq[:, None]-centres[old, j])**2)
            power = np.abs(modes[new, :, :, j])**2
            centres[new, j] = (power*freq[None, :, None]).sum(axis=(0, 1)) / power.sum(axis=(0, 1))
        dual[new] = dual[old] + tau*(modes[new].sum(axis=2)-coeff)
        difference = modes[0]-modes[1]
        change = float((np.sum(np.abs(difference)**2, axis=1)/bins).mean(axis=1).max())
        if change < tol and iteration > 2:
            break
    order = np.argsort(centres[old], axis=0)
    output = np.take_along_axis(modes[old], order[None, None], axis=2)
    omega = np.take_along_axis(centres[old], order, axis=0)
    return output, omega, iteration+1, change


def stvmd(x: np.ndarray, root: Path, *, k: int, window: int,
           tol: float, max_iter: int) -> Decomposition:
    """Dynamic STVMD, independent ROI, Hamming window, author alpha=50."""
    import scipy.signal
    cls = load_stvmd(root)
    estimator = cls(num_channel=1, n_fft=window, alpha=50., K=k,
                    window_func=scipy.signal.windows.hamming(window),
                    tol=tol, tau=1e-5, maxiters=max_iter)
    coeff, _ = estimator.prepare_offline(x)
    spectra, centres, iterations, difference = stvmd_dynamic_numpy(
        coeff, k, 50., tol, 1e-5, max_iter)
    modes = estimator.postprocess(spectra)[:, 0]
    return Decomposition(modes, [f"时变模态{j+1}" for j in range(k)],
                         {**source_identity(root, "main_STVMD.ipynb"),
                          "dynamic": True, "window": window, "window_type": "hamming",
                          "alpha": 50., "tau": 1e-5, "tol": tol, "max_iter": max_iter,
                          "iterations": iterations,
                          "update_difference": difference,
                          "converged": difference < tol,
                          "internal_centres": centres.tolist(),
                          "internal_frequency_grid": "(arange(F)+1)/F; not Hz",
                          "channel_scope": "independent ROI; mode order sorted within each frame",
                          "source_adaptation": "author dynamic equations vectorized across frames/channels; previous-buffer return preserved"})


def damd(x: np.ndarray, root: Path, *, window: int) -> Decomposition:
    """Author DME clusters each STFT frame, then synthesize frequency ranks.

    Rank grouping uses linearity of inverse STFT and preserves all original
    time-frequency atoms. Ranks need not denote continuous physical sources.
    """
    import contextlib
    import io
    from damd.core.config import DAMDConfig, BandwidthConfig
    from damd.core.decomposition import DAMD

    estimator = DAMD(DAMDConfig(num_channels=1, n_fft=window, method="dme", keep_residual=False),
                     BandwidthConfig(method="silverman", base_method="silverman", seed_spacing=5))
    coeff, _ = estimator.transformer.transform(x[None], transform_type="stft")
    # Capture the author's progress output; retain any diagnostic text.
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        result = estimator.decompose(coeff)
    grouped = [[] for _ in range(coeff.shape[-1])]
    for atom, t, centre in zip(result.mode_functions, result.time_indices, result.center_frequencies):
        grouped[t].append((centre, atom))
    counts = [len(frame) for frame in grouped]
    max_k = max(counts)
    modes, centre_rows = [], []
    for rank in range(max_k):
        frame_coeff = np.zeros_like(coeff)
        centres = np.full(coeff.shape[-1], np.nan)
        for t, frame in enumerate(grouped):
            ordered = sorted(frame, key=lambda item: item[0])
            if rank < len(ordered):
                centres[t], frame_coeff[:, :, t] = ordered[rank]
        modes.append(estimator.transformer.inverse_transform(frame_coeff[0], transform_type="stft"))
        centre_rows.append([None if not np.isfinite(v) else float(v) for v in centres])
    # DME must allocate every TF point exactly once with keep_residual=False.
    summed = np.zeros_like(coeff)
    for atom, t in zip(result.mode_functions, result.time_indices):
        summed[:, :, t] += atom
    tf_error = float(np.linalg.norm(summed-coeff)/np.linalg.norm(coeff))
    return Decomposition(np.stack(modes), [f"瞬时频率秩{j+1}" for j in range(max_k)],
                         {**source_identity(root, "V1/damd/core/decomposition.py"),
                          "method": "DME", "window": window, "window_type": "hann",
                          "bandwidth_method": "silverman", "base_method": "silverman",
                          "seed_spacing": 5, "keep_residual": False,
                          "frame_mode_counts": counts, "internal_centres": centre_rows,
                          "internal_frequency_grid": "(arange(F)+1)/F; not Hz",
                          "tf_relative_reconstruction_error": tf_error,
                          "synthesis_grouping": "within-frame sorted frequency rank; not trajectory matching",
                          "author_messages": stream.getvalue().split("\r")[0].strip()})
