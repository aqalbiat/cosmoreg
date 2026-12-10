# Verified reference and comparison protocol

The starting point was the [official CMD parameter-inference documentation](https://camels-multifield-dataset.readthedocs.io/en/latest/inference.html). Its `benchmark/` folder name is historical. Following the [data-access page](https://camels-multifield-dataset.readthedocs.io/en/latest/access.html) to the actual release locates [`2D_maps/inference/scripts/`](https://users.flatironinstitute.org/~fvillaescusa/priv/DEPnzxoWlaTQ6CjrXqsm0vYi8L7Jy/CMD/2D_maps/inference/scripts/).

Exact upstream bytes are retained in `upstream/`. `upstream_provenance.json` records direct URLs, byte sizes and SHA-256 hashes; this HTTP release has no exposed Git revision. Nothing in that folder was edited. `utils.py` is retained to check the normalization-file and model-selection helpers as well.

## Architecture and output interpretation

[`architecture.py`](upstream/architecture.py) dispatches `get_architecture('o3_err', hidden, dr, channels)` to `model_o3_err` (line 2330 in these downloaded bytes). It uses circular 3x3 convolution padding, six downsampling blocks, a final 4x4 convolution, batch normalization, LeakyReLU, dropout and two dense layers. Its output width is 12. The last six outputs are squared internally to enforce positivity.

The six means are ordered `Omega_m, sigma_8, A_SN1, A_AGN1, A_SN2, A_AGN2`, followed by six standard-deviation outputs in the same order. `train.py` selects mean indices `[0,1]` and uncertainty indices `[6,7]` for two-parameter training. Although one comment calls the latter variances, both training and testing square these outputs inside the objective, and `test.py` rescales them linearly as standard deviations. The comparison uses means only for MAE/RMSE, preserves all 12 raw outputs, and exports the two relevant standard deviations separately. The remaining four pairs of heads are unsupervised here.

## Input and target transformations

[`data.py`](upstream/data.py), `make_dataset_multifield` and `make_dataset_multifield2`, transform Mtot by `log10(rho)` without clipping. Mstar has a different transform, which is irrelevant here. With the monopole retained, maps are standardized by a single scalar pixel mean and standard deviation. There is no per-map density-contrast conversion. `utils.fname_maps` normally supplies `None` as the LH normalization file; the released loader then computes statistics on the full map file before selecting the split. That behavior is deliberately replaced by training-only fitting here.

The released minimum/maximum target vectors are `[0.1,0.6,0.25,0.25,0.5,0.5]` and `[0.5,1.0,4,4,2,2]`. Targets use `(y-min)/(max-min)`. These are fixed prior bounds, not learned from any split. The means are restored to original units as `0.4*mu+[0.1,0.6]`; standard deviations as `0.4*sigma`. Means are not clipped to the prior range.

The local CNN uses `log10(max(rho,1e-5))`, global training-only mean/std and original-unit targets. Its saved float32 normalization is reused exactly. The source audit and checkpoint audit separately record actual-data alignment and the precision tolerance for recomputed statistics.

## Training objective and optimization

For each trained parameter, the released [`train.py`](upstream/train.py) minimizes

```text
loss1 = mean_batch((mu - y)^2)
loss2 = mean_batch(((mu - y)^2 - sigma^2)^2)
loss = mean_parameters(log(loss1) + log(loss2))
```

The implementation uses that objective with no added epsilon and fails on nonfinite values. Validation aggregates both components over every validation map before taking their logarithms, matching the released evaluation formula. The reference uses AdamW with betas `(0.5,0.999)` and a batch-stepped cyclic learning rate with 500 steps up and 500 down, minimum `1e-9`. It has no added gradient clipping or mixed precision.

The release suggests learning rate in `[1e-5,5e-3]`, weight decay `[1e-8,1e-1]`, dropout `[0,0.9]` and hidden multiplier `[6,12]` through Optuna. Its default budget is 50 trials, 200 epochs and batch size 128. The downloaded example INPUT block specifies the Nbody field and smoothing width 2; these example paths/settings are not a canonical Mtot configuration. This comparison explicitly uses unsmoothed Mtot, monopole retained, hidden 6, dropout 0.2, peak learning rate `3e-4`, weight decay `1e-4`, batch 32, seed 42, one predeclared trial and 25 epochs.

The repository's selected local pipeline used AdamW `(0.9,0.999)`, learning rate `3e-4`, weight decay `1e-4`, cosine scheduling toward `1e-5`, batch 32, norm-1 gradient clipping, no geometric augmentation and seed 42. The saved tagged search spans 20 shallow and 20 deeper candidates at level 1, then shortlists at levels 2 and 3. Its actual per-level candidate counts and scores remain in the original JSONs and selection snapshots; this is a larger historical selection budget than the new one-trial reference budget.

## Validation, refit and departures

Use level 3, the level recorded in the existing final CNN workflow. It contains 7,200 development maps from 480 simulations and 1,800 test maps from 120 simulations. Levels are disjoint rather than nested. Development training uses folds 1–4 (5,760 maps, 384 simulations), validation uses fold 5 (1,440 maps, 96 simulations). All 15 views stay together. No new split is generated.

The local selection rule is fixed before new evaluation: select the smallest fold-5 MSE across `results_level3_alen.json` and `results_level3_danial.json`, breaking ties lexically. This selects `model_16_5`. The shared historical leaderboard is a separate run with different scores, explicitly excluded by the existing final workflow and report. It is not merged into this search. No test result enters the rule.

The reference trains its sole candidate for 25 development epochs, saves the best validation-objective checkpoint for inspection, then locks the candidate. Following `final_train_cnn.py`, it refits from fresh seed-42 initialization on all five development folds for the predeclared 25 epochs and retains the last epoch. The development best epoch does not change the refit duration. After both final models and input transformations are frozen, `settings_lock.json` is written before test inference.

Explicit departures from the released full benchmark:

- Existing grouped development/test splits replace the released 90/5/5 split and seed 1.
- Input normalization fits training folds only; the released default fits the full LH file. No test loop runs during training.
- One trial and 25 epochs replace 50 trials and 200 epochs. No published database or weights guide hyperparameter selection because their selection data can overlap this test set.
- Batch 32 replaces 128 to fit the available 4 GiB GPU. Hidden 6 is within the released search space.
- Training samples one of the eight D4 transforms uniformly per map per epoch, rather than materializing all eight. Every map is seen once per epoch, with no 18,000-map cap. The released in-memory augmented loader can show roughly 18,000 augmented maps per epoch because of its break condition. The released on-demand loader also contains `randint(0,1)`, which never produces a flip; the new sampler implements both reflections as intended.
- Validation and testing score original maps without augmentation or test-time averaging; the released default evaluates all eight transformed views. Both compared pipelines use the same original-map metric convention here.
- The final full-development refit is the repository's established protocol; the released script saves a validation-selected model without that refit.
- Float64 accumulations compute normalization reliably in bounded batches; model inputs and training stay float32.
- The reused local model and freshly trained reference have different objectives, target scales, augmentations, schedules and tuning budgets. Any accuracy difference is between pipelines.

The test set was already scored by historical repository experiments. It is held out from all current fitting and decisions; it is not a newly collected test sample. Historical development searches at levels 1 and 2 use simulations disjoint from the level-3 test group.

## Statistical interpretation and optional transfer

MAE and RMSE use individual original maps. A paired percentile bootstrap samples 120 simulation IDs with replacement and includes all 15 maps from every sampled ID, preserving repeat multiplicities. Both pipelines and their differences use the exact same draws. Ten thousand draws, seed 20261210, produce 95% intervals. Saved draws make pairing reviewable. These intervals describe test-sample uncertainty conditional on the fitted models; a single training seed does not estimate seed variability. Predictive standard deviations are a third, distinct kind of uncertainty.

No published checkpoint is included in the head-to-head table because its non-overlap with the current held-out simulations and trial selection could not be verified. No published numerical scores are substituted for new evaluation.

Matching SIMBA LH Mtot z=0 files are absent from the local data directories. Transfer is optional and is omitted in the primary comparison. `transfer.py` accepts matching files and a provenance JSON describing matched initial conditions. It uses both frozen IllustrisTNG transformations, makes no SIMBA fitting/selection decisions, reports parameter ranges, and discloses or excludes matched realizations using supplied metadata. A suite label alone is not evidence that realizations are independent.
