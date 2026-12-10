"""Optional frozen SIMBA transfer. No SIMBA transformation fitting or selection."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .experiment import (OUT, LOW, SPAN, config, read, write, sha, require, now, source_hashes,
                         local_model, reference_model, inference, point_metrics, paired_bootstrap)


class TransferMaps(Dataset):
    def __init__(self, maps, params, indices, stats, reference):
        self.maps, self.params, self.indices = maps, params, indices
        self.stats, self.reference = stats, reference

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        mid = self.indices[i]
        rho = np.array(self.maps[mid], dtype=np.float32)
        require(np.isfinite(rho).all() and (rho > 0).all(), "Nonpositive/nonfinite SIMBA Mtot input")
        if not self.reference:
            rho = np.maximum(rho, 1e-5)
        x = (np.log10(rho)-np.float32(self.stats["mean"]))/np.float32(self.stats["std"])
        y = self.params[mid//15, :2].astype(np.float32)
        if self.reference:
            y = (y-LOW)/SPAN
        return torch.from_numpy(x[None].copy()), torch.from_numpy(y.copy())


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--params", type=Path, required=True)
    p.add_argument("--provenance", type=Path, required=True)
    p.add_argument("--exclude-matched", action="store_true")
    args = p.parse_args()
    cfg = config()
    require(read(OUT / "status.json")["state"] == "complete", "Complete primary frozen models first")
    lock = read(OUT / "settings_lock.json")
    require(lock["source_hashes"] == source_hashes(), "Primary frozen configuration changed")
    require(lock["reference_final_sha256"] == sha(OUT / "training/refit/last.pt"), "Frozen reference changed")
    provenance = read(args.provenance)
    for key, value in [("suite", "SIMBA"), ("simulation_set", "LH"), ("field", "Mtot"), ("redshift", "0.00"), ("maps_per_simulation", 15)]:
        require(provenance[key] == value, f"Wrong transfer {key}")
    hashes = {"maps_sha256": sha(args.maps), "params_sha256": sha(args.params)}
    require(all(provenance[k] == v for k, v in hashes.items()), "SIMBA input hashes differ from provenance")
    require(provenance.get("source_maps_url") and provenance.get("source_params_url"), "Missing SIMBA source identity")
    maps = np.load(args.maps, mmap_mode="r", allow_pickle=False)
    params = np.loadtxt(args.params)
    require(params.ndim == 2 and params.shape[1] == 6 and np.isfinite(params).all(), "Expected six finite LH parameters")
    require(maps.dtype == np.float32 and maps.shape == (len(params)*15, 256, 256), "Wrong transfer map geometry")
    tng_development = set()
    for name, entry in read(OUT / "split_audit.json")["groups"].items():
        if "/fold" in name:
            tng_development.update(entry["simulation_ids"])
    mapping = provenance.get("simba_to_tng_realizations", {})
    for sid, matches in mapping.items():
        require(str(int(sid)) == sid and 0 <= int(sid) < len(params), "Invalid SIMBA realization ID")
        require(isinstance(matches, list) and all(type(s) is int and 0 <= s < 1000 for s in matches),
                "Matched IllustrisTNG realization IDs must be integers in [0,999]")
        require(len(matches) == len(set(matches)), "Duplicate matched realization IDs")
    status = provenance.get("initial_conditions_status", "unknown")
    require(status in ["unknown", "matched", "disjoint"], "Invalid initial_conditions_status")
    require(bool(provenance.get("initial_conditions_evidence")), "Provide realization evidence or explicit unknown disclosure")
    if args.exclude_matched:
        require(provenance.get("matching_complete") is True and
                set(mapping) == set(str(i) for i in range(len(params))),
                "Exclusion requires complete mapping for every SIMBA simulation; use empty lists for verified nonmatches")
    matched = sorted(int(s) for s, matches in mapping.items() if tng_development.intersection(matches))
    require(status != "disjoint" or not matched, "Disjoint-realization claim contradicts supplied matches")
    kept = np.array([i for i in range(len(params)) if not (args.exclude_matched and i in matched)], dtype=np.int64)
    require(len(kept) > 1, "Insufficient unmatched transfer simulations")
    mids = np.concatenate([np.arange(i*15, i*15+15) for i in kept])
    sims = mids//15
    y = params[sims, :2].astype(np.float32)
    destination = OUT / ("transfer_SIMBA_excluding_matched" if args.exclude_matched else "transfer_SIMBA")
    require(not destination.exists(), "Transfer output exists; refusing overwrite")
    destination.mkdir()
    write(destination / "provenance.json", provenance)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local = torch.load(OUT / "checkpoints/local_final.pt", map_location="cpu", weights_only=False)
    lm = local_model(read(OUT / "selection.json"))
    lm.load_state_dict(local["state_dict"])
    lds = TransferMaps(maps, params, mids, {"mean": local["input_mean"], "std": local["input_std"]}, False)
    lp, _, _ = inference(lm, lds, 32, device, False)
    del lm
    refit = torch.load(OUT / "training/refit/last.pt", map_location="cpu", weights_only=False)
    rm = reference_model(cfg)
    rm.load_state_dict(refit["model"])
    rds = TransferMaps(maps, params, mids, refit["stats"], True)
    rp, ru, raw = inference(rm, rds, cfg["reference"]["batch_size"], device, True)
    require(np.isfinite(lp).all() and np.isfinite(rp).all() and np.isfinite(ru).all(), "Nonfinite transfer outputs")
    intervals, samples = paired_bootstrap(y, lp, rp, sims, cfg["bootstrap"]["replicates"], cfg["bootstrap"]["seed"])
    np.savez_compressed(destination / "aligned_predictions.npz", map_id=mids, simulation_id=sims, true=y,
                        local_prediction=lp, reference_prediction=rp, reference_predictive_std=ru,
                        reference_all_12_outputs_normalized=raw, configuration_json=np.array(json.dumps(cfg)))
    np.savez_compressed(destination / "paired_bootstrap.npz", **samples)
    with (destination / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "suite", "field", "redshift", "map_id", "simulation_id", "true_Omega_m", "true_sigma_8",
                    "predicted_Omega_m", "predicted_sigma_8", "predictive_std_Omega_m", "predictive_std_sigma_8", "primary_settings_lock_sha256"])
        for name, pred, std in [(local["model_name"], lp, None), ("CMD_o3_err", rp, ru)]:
            for i in range(len(mids)):
                w.writerow([name, "SIMBA", "Mtot", "0.00", int(mids[i]), int(sims[i]), *y[i].tolist(),
                            *pred[i].tolist(), *(std[i].tolist() if std is not None else ["", ""]), sha(OUT / "settings_lock.json")])
    points = {"local": point_metrics(y, lp), "reference": point_metrics(y, rp)}
    points["reference_minus_local"] = {k: (np.array(points["reference"][k])-points["local"][k]).tolist() for k in ["MAE", "RMSE"]}
    result = {"evaluated_utc": now(), "suite": "SIMBA", "field": "Mtot", "simulation_set": "LH", "redshift": "0.00",
        "maps": len(mids), "simulations": len(kept), "retained_simulation_ids": kept.tolist(),
        "parameter_names": ["Omega_m", "sigma_8", "A_SN1", "A_AGN1", "A_SN2", "A_AGN2"],
        "parameter_ranges_all": np.stack([params.min(0), params.max(0)], axis=1).tolist(),
        "parameter_ranges_retained": np.stack([params[kept].min(0), params[kept].max(0)], axis=1).tolist(),
        "point_estimates": points, "paired_bootstrap_95_ci": intervals, "bootstrap": cfg["bootstrap"],
        "metric_unit": cfg["metric_unit"], "frozen_preprocessing": True, "SIMBA_fitting_tuning_or_selection": False,
        "input_hashes": hashes, "primary_settings_lock_sha256": sha(OUT / "settings_lock.json"),
        "initial_conditions_status": status, "initial_conditions_evidence": provenance["initial_conditions_evidence"],
        "known_matches_to_any_TNG_development": matched, "matched_simulations_excluded": args.exclude_matched,
        "independence_claim": "none; shared or unchecked initial conditions disclosed" if not args.exclude_matched and status != "disjoint" else "conditional on supplied realization provenance",
        "warning": "Cross-suite transfer under frozen IllustrisTNG preprocessing; not independent-realization generalization unless supplied metadata establishes independence"}
    write(destination / "metrics.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
