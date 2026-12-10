# CAMELS reference comparison

All new code, source snapshots, checks, models and scientific outputs are in this directory. Existing data, experiment results, AGENTS.md and ARCHITECTURE.md remain unchanged. Run commands from the repository root.

```powershell
python -u -m compare_with_reference.experiment prepare
python -u -m compare_with_reference.experiment smoke
python -u -m compare_with_reference.experiment run
```

`prepare` selects the tagged development winner, checks all 15,000 original maps against the raw source, audits IDs/labels/splits, verifies the existing local checkpoint and computes training-only input statistics. Run it once before training; its audit timestamps are part of the protocol fingerprint. `smoke` checks output ordering, tensor shapes, finite backward gradients, checkpoint roundtrip and the paired-cluster bootstrap using an analytic fixture. Smoke outputs are not scientific scores.

`run` trains the official architecture for 25 development epochs and 25 full-development refit epochs, locks final settings, then evaluates both pipelines on the same 1,800 maps. Its one-candidate budget is deliberately smaller than the published benchmark. See [REFERENCE.md](REFERENCE.md) for every departure and the pipeline comparison limits. Full-precision, per-epoch resumable checkpoints include optimizer, scheduler and random-number states. Repeating `run` resumes at the last completed epoch; completed results are displayed without training again. Never run two writers simultaneously.

For an unattended run using an existing Python executable:

```powershell
$referencePython = (Get-Command python).Source
$referenceJob = Start-Process -FilePath $referencePython -ArgumentList @('-u','-m','compare_with_reference.experiment','run') -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -RedirectStandardOutput compare_with_reference/run.stdout.log -RedirectStandardError compare_with_reference/run.stderr.log -PassThru
$referenceJob.Id
```

`process.json`, when present, records the launched PID. Inspect `status.json`, the stdout/stderr logs, and `training/*/history.json`. If a machine interruption leaves `run.lock`, first verify that its PID has exited, then remove only that stale lock before resuming. Do not rerun `prepare`, change code or configuration, or reuse completed artifacts after changing the locked protocol. Use a separate experiment directory for changed settings.

After completion:

```powershell
python -m compare_with_reference.experiment report
python -m compare_with_reference.verify
python -m compare_with_reference.plot_results
```

Read `RESULTS.md` for the concise scientific result. `metrics.json` and `metrics.csv` contain per-target original-unit MAE/RMSE and 95% paired simulation-bootstrap intervals for each pipeline and reference-minus-local differences. `predictions.csv` and `aligned_predictions.npz` preserve aligned IDs, labels, predictive means, reference uncertainty outputs and run configuration. `paired_bootstrap.npz` records every sampled simulation ID. `selection.json`, `split_audit.json`, `checkpoint_audit.json`, `normalization.json`, `upstream_provenance.json` and the protocol/settings locks preserve provenance.

The optional SIMBA transfer is blocked by absent matching maps, labels and realization provenance. After supplying those files, the exact next command is:

```powershell
python -u -m compare_with_reference.transfer --maps compare_with_reference/transfer_inputs/Maps_Mtot_SIMBA_LH_z=0.00.npy --params compare_with_reference/transfer_inputs/params_LH_SIMBA.txt --provenance compare_with_reference/transfer_inputs/provenance.json
```

See `transfer_provenance.example.json` for metadata. Use `--exclude-matched` only with a verified SIMBA-to-IllustrisTNG realization mapping. Default transfer reports explicitly disclose unchecked/shared initial conditions and make no claim of independent simulations. No multi-gigabyte SIMBA download is initiated by the primary run.
