"""Exact Hermitian-symmetric 2D Fourier phase randomization for CAMELS maps."""
from __future__ import annotations

import numpy as np


def randomize_phases_2d(field: np.ndarray, seed: int, map_id: int) -> np.ndarray:
    """Randomize 2D Fourier phases while preserving exact amplitudes and DC mode.

    Uses the phase of real Gaussian white noise in rfft2 space so all Hermitian
    symmetries (columns 0, N//2, and Nyquist corners) hold exactly.
    """
    arr = np.asarray(field, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")

    F = np.fft.rfft2(arr)

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(map_id)]))
    white = rng.standard_normal(size=arr.shape)
    W = np.fft.rfft2(white)
    mag = np.abs(W)
    unit_phase = np.where(mag > 0.0, W / np.where(mag > 0.0, mag, 1.0), 1.0 + 0.0j)

    F_rand = np.abs(F) * unit_phase
    F_rand[0, 0] = F[0, 0]  # preserve exact DC mode (map mean, including sign)

    out = np.fft.irfft2(F_rand, s=arr.shape)
    return out.astype(np.float32)


def prepare_map(raw_map: np.ndarray, mode: str, seed: int, map_id: int) -> np.ndarray:
    """Transform a single raw density map according to the experiment mode."""
    arr = np.asarray(raw_map, dtype=np.float64)

    if mode == "original":
        return np.log10(np.maximum(arr, 1e-5)).astype(np.float32)

    if mode == "log_field":
        log_map = np.log10(np.maximum(arr, 1e-5))
        return randomize_phases_2d(log_map, seed=seed, map_id=map_id)

    if mode == "delta_linear_orig":
        mean = float(arr.mean())
        if mean <= 0.0:
            raise ValueError(f"Non-positive map mean for map_id={map_id}")
        return (arr / mean - 1.0).astype(np.float32)

    if mode == "delta_linear":
        mean = float(arr.mean())
        if mean <= 0.0:
            raise ValueError(f"Non-positive map mean for map_id={map_id}")
        delta = arr / mean - 1.0
        return randomize_phases_2d(delta, seed=seed, map_id=map_id)

    raise ValueError(f"Unknown mode: {mode}")


def prepare_batch(
    raw_maps: np.ndarray, map_ids: np.ndarray, mode: str, seed: int
) -> np.ndarray:
    """Transform a batch of [M, H, W] maps into [M, 1, H, W] float32 arrays."""
    out = np.empty((len(raw_maps), 1, raw_maps.shape[1], raw_maps.shape[2]), dtype=np.float32)
    for i in range(len(raw_maps)):
        out[i, 0] = prepare_map(raw_maps[i], mode=mode, seed=seed, map_id=int(map_ids[i]))
    return out
