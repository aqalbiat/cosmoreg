"""Recompute the central phase-randomization claims from saved predictions."""
from pathlib import Path
import json
import numpy as np

here = Path(__file__).resolve().parent
root = here / 'evidence/cosmoreg_phase_randomization/runs/level3/model_16_5'
summary = json.loads((root / 'summary.json').read_text())
checks = []
for mode, expected in summary['modes'].items():
    directory = root / mode
    predictions = np.load(directory / 'test_predictions.npy', allow_pickle=False).astype('float64')
    labels = np.load(directory / 'test_labels.npy', allow_pickle=False).astype('float64')
    ids = np.load(directory / 'test_simulation_ids.npy', allow_pickle=False)
    assert predictions.shape == labels.shape == (1800, 2)
    unique = np.unique(ids)
    assert len(unique) == 120
    assert all(np.sum(ids == sim) == 15 for sim in unique)
    for unit in ('per_map', 'per_simulation'):
        p, y = predictions, labels
        if unit == 'per_simulation':
            assert all(np.all(labels[ids == sim] == labels[ids == sim][0]) for sim in unique)
            p = np.stack([predictions[ids == sim].mean(axis=0) for sim in unique])
            y = np.stack([labels[ids == sim][0] for sim in unique])
        for column, target in enumerate(('Omega_m', 'sigma_8')):
            errors = p[:, column] - y[:, column]
            for metric, value in (('rmse', np.sqrt(np.mean(errors**2))), ('mae', np.mean(np.abs(errors)))):
                saved = expected[unit][target][metric]
                assert np.isclose(value, saved, rtol=2e-6, atol=2e-8), (mode, unit, target, metric, value, saved)
                checks.append(dict(mode=mode, unit=unit, target=target, metric=metric, recomputed=float(value), saved=saved))
result = dict(passed=True, comparisons=len(checks), checks=checks)
(here / 'evidence_verification.json').write_text(json.dumps(result, indent=2) + '\n')
print(f'Passed {len(checks)} saved phase-metric comparisons; 15 maps in each of 120 simulations.')
