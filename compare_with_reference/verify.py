"""Independently check completed comparison artifacts without fitting models."""
import json
from pathlib import Path

import numpy as np

from .experiment import OUT, ROOT, config, point_metrics, read, require, sha, source_hashes, write, now


def main():
    cfg = config()
    metrics = read(OUT / "metrics.json")
    lock = read(OUT / "settings_lock.json")
    require(read(OUT / "status.json")["state"] == "complete", "Run is incomplete")
    require(lock["source_hashes"] == source_hashes(), "Locked input hashes differ")
    require(lock["reference_final_sha256"] == sha(OUT / "training/refit/last.pt"), "Refit hash differs")
    require(metrics["settings_lock_sha256"] == sha(OUT / "settings_lock.json"), "Evaluation lock hash differs")
    require(metrics["evaluated_utc"] >= lock["locked_utc"], "Test evaluation predates settings lock")
    audit = read(OUT / "split_audit.json")
    for group, evidence in audit["groups"].items():
        for file, value in evidence["hashes"].items():
            require(sha(ROOT / "maps2d" / group / file) == value, f"Split source changed: {group}/{file}")
    for name, evidence in read(OUT / "upstream_provenance.json")["files"].items():
        require(sha(OUT / "upstream" / name) == evidence["sha256"], "Released source changed")
    p = np.load(OUT / "aligned_predictions.npz", allow_pickle=False)
    leaf = ROOT / "maps2d/level3/test"
    for key, file in [("simulation_id", "simulation_ids.npy"), ("map_id", "map_ids.npy"), ("true", "labels.npy")]:
        require(np.array_equal(p[key], np.load(leaf / file, allow_pickle=False)), f"Prediction pairing mismatch: {key}")
    require(json.loads(p["configuration_json"].item()) == cfg, "Prediction configuration mismatch")
    require(len(p["true"]) == 1800 and len(np.unique(p["simulation_id"])) == 120, "Wrong evaluation population")
    raw = p["reference_all_12_outputs_normalized"]
    require(np.array_equal(p["reference_prediction"], raw[:, :2]*np.float32(0.4)+np.array([0.1, 0.6], dtype=np.float32)), "Reference means decoded incorrectly")
    require(np.array_equal(p["reference_predictive_std"], raw[:, 6:8]*np.float32(0.4)), "Reference std decoded incorrectly")
    require(np.all(p["reference_predictive_std"] >= 0), "Negative uncertainty head")
    for model, key in [("local", "local_prediction"), ("reference", "reference_prediction")]:
        computed = point_metrics(p["true"], p[key])
        for metric, values in computed.items():
            require(np.allclose(values, metrics["point_estimates"][model][metric], rtol=0, atol=1e-14), "Metric mismatch")
    bootstrap = np.load(OUT / "paired_bootstrap.npz", allow_pickle=False)
    ids = np.unique(p["simulation_id"])
    draws = bootstrap["sampled_simulation_ids"]
    require(draws.shape == (cfg["bootstrap"]["replicates"], 120), "Wrong bootstrap geometry")
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    require(np.array_equal(draws, ids[rng.integers(0, 120, size=draws.shape)]), "Bootstrap seed/draw mismatch")
    # Independent row-expansion calculation checks repeat multiplicities and both metrics.
    for i in range(64):
        ix = np.concatenate([np.flatnonzero(p["simulation_id"] == sid) for sid in draws[i]])
        for model, key in [("local", "local_prediction"), ("reference", "reference_prediction")]:
            computed = point_metrics(p["true"][ix], p[key][ix])
            require(np.allclose(bootstrap[model][i], [computed["MAE"], computed["RMSE"]], rtol=0, atol=1e-13), "Cluster resample mismatch")
    require(np.array_equal(bootstrap["reference_minus_local"], bootstrap["reference"]-bootstrap["local"]), "Paired differences mismatch")
    for model in ["local", "reference", "reference_minus_local"]:
        q = np.quantile(bootstrap[model], [0.025, 0.975], axis=0)
        for j, metric in enumerate(["MAE", "RMSE"]):
            require(np.allclose(q[:, j, :].T, metrics["paired_bootstrap_95_ci"][model][metric], rtol=0, atol=1e-14), "Confidence interval mismatch")
    result = {"passed": True, "verified_utc": now(), "checks": [
        "protocol and final checkpoint hashes", "test evaluation after settings lock",
        "all split metadata and release hashes", "exact prediction IDs/labels/configuration",
        "reference mean/std output decoding", "independently recomputed point metrics",
        "all 10000 bootstrap draws reproduced from recorded seed", "64 cluster resamples independently expanded to rows",
        "paired differences and all 95% confidence intervals"],
        "metrics_sha256": sha(OUT / "metrics.json"), "predictions_sha256": sha(OUT / "aligned_predictions.npz")}
    write(OUT / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
