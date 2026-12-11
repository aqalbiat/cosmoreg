import numpy as np
from camels_pipeline.spectrum import make_geometry, modal_power_from_delta
from phase_randomization.transform import prepare_map, randomize_phases_2d


def _radial_spectrum_from_delta(delta: np.ndarray, box_size: float = 25.0, n_bins: int = 50):
    geom = make_geometry(delta.shape[0], box_size, n_bins)
    mp = modal_power_from_delta(delta.astype(np.float64), box_size).ravel()
    sel = geom.bin_index >= 0
    sums = np.bincount(geom.bin_index[sel], weights=mp[sel], minlength=len(geom.mode_counts))
    return sums / geom.mode_counts


def test_exact_amplitude_mean_and_power_spectrum():
    rng = np.random.default_rng(0)
    raw = np.exp(rng.normal(0.0, 1.5, size=(64, 64))).astype(np.float32)

    delta_orig = prepare_map(raw, mode="delta_linear_orig", seed=42, map_id=7)
    delta_rand = prepare_map(raw, mode="delta_linear", seed=42, map_id=7)

    # 1. Exact mean & variance preservation
    np.testing.assert_allclose(delta_rand.mean(), delta_orig.mean(), atol=1e-5)
    np.testing.assert_allclose(delta_rand.var(), delta_orig.var(), rtol=1e-5)

    # 2. Exact 2D Fourier amplitude preservation at every (kx, ky)
    amp_orig = np.abs(np.fft.rfft2(delta_orig.astype(np.float64)))
    amp_rand = np.abs(np.fft.rfft2(delta_rand.astype(np.float64)))
    np.testing.assert_allclose(amp_rand, amp_orig, rtol=1e-5, atol=1e-5)

    # 3. Exact 1D radial power spectrum preservation (project convention)
    p_orig = _radial_spectrum_from_delta(delta_orig, n_bins=15)
    p_rand = _radial_spectrum_from_delta(delta_rand, n_bins=15)
    np.testing.assert_allclose(p_rand, p_orig, rtol=1e-5)

    # 4. Non-Gaussianity destroyed
    skew_orig = float(np.mean(((delta_orig - delta_orig.mean()) / delta_orig.std()) ** 3))
    skew_rand = float(np.mean(((delta_rand - delta_rand.mean()) / delta_rand.std()) ** 3))
    assert abs(skew_rand) < 0.25 * abs(skew_orig)


def test_log_field_preserves_amplitudes_and_mean():
    rng = np.random.default_rng(1)
    raw = np.exp(rng.normal(5.0, 2.0, size=(64, 64))).astype(np.float32)
    x_orig = prepare_map(raw, mode="original", seed=42, map_id=12)
    x_rand = prepare_map(raw, mode="log_field", seed=42, map_id=12)

    np.testing.assert_allclose(x_rand.mean(), x_orig.mean(), atol=1e-5)
    np.testing.assert_allclose(
        np.abs(np.fft.rfft2(x_rand.astype(np.float64))),
        np.abs(np.fft.rfft2(x_orig.astype(np.float64))),
        rtol=1e-5,
        atol=1e-5,
    )


def test_reproducibility_and_distinct_map_ids():
    rng = np.random.default_rng(2)
    field = rng.normal(size=(32, 32)).astype(np.float32)
    a1 = randomize_phases_2d(field, seed=42, map_id=100)
    a2 = randomize_phases_2d(field, seed=42, map_id=100)
    b = randomize_phases_2d(field, seed=42, map_id=101)

    np.testing.assert_array_equal(a1, a2)
    assert not np.allclose(a1, b)
