# CAMELS reference comparison

Primary comparison completed on IllustrisTNG LH Mtot z=0, level 3.

Both pipelines score the same 1,800 original maps from 120 simulations. Metrics are per map in original parameter units.

| Pipeline / difference | Target | MAE (95% CI) | RMSE (95% CI) |
|---|---|---|---|
| local | Omega_m | 0.014682 [0.013701, 0.015704] | 0.019226 [0.018000, 0.020457] |
| local | sigma_8 | 0.025463 [0.023649, 0.027383] | 0.032487 [0.030261, 0.034782] |
| reference | Omega_m | 0.023063 [0.021135, 0.025021] | 0.029998 [0.027733, 0.032216] |
| reference | sigma_8 | 0.039704 [0.036285, 0.043175] | 0.050252 [0.046494, 0.053979] |
| reference_minus_local | Omega_m | 0.008381 [0.007033, 0.009781] | 0.010772 [0.009048, 0.012503] |
| reference_minus_local | sigma_8 | 0.014241 [0.010779, 0.017728] | 0.017764 [0.014112, 0.021308] |

Differences are reference minus local; negative values favor the reference. Intervals use 10,000 paired simulation-cluster bootstrap draws, retaining all 15 maps per sampled simulation.

This compares two pipelines. Input scaling, target scaling, augmentation, objectives, optimizer schedules, and training budgets differ. It does not isolate an architecture effect or reproduce the published 50-trial/200-epoch benchmark.

The local model was selected only from the established tagged development searches and its saved final checkpoint was verified against the current development identities, labels and normalization. The historical shared leaderboard is excluded consistently with the existing final workflow. These test simulations had been evaluated in earlier repository work; this comparison holds them out from all new fitting and selection.

One training seed (42) was used. The confidence intervals quantify test-sample uncertainty, not variation across training seeds. Saved reference predictive standard deviations are separate model outputs and have not been calibrated here. The other four parameter heads were not supervised and must not be used as estimates.

No published checkpoint was scored because independent held-out provenance was unavailable. Optional SIMBA transfer was not run: matching maps, labels and matched-realization provenance are absent locally. See README.md for the exact command after supplying those inputs.

See REFERENCE.md for verified release details and departures, config.json for the declared budget, settings_lock.json for the pre-test lock, split_audit.json for all IDs/hashes, checkpoint_audit.json for reuse evidence, predictions.csv / aligned_predictions.npz for paired predictions, paired_bootstrap.npz for the common sampled IDs, and training/ for epoch histories and resumable checkpoints.
