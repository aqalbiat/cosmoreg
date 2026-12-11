"""Compare original CNN, phase-randomized CNNs, and power-spectrum baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from camels_pipeline.spectrum import make_geometry, modal_power_from_delta
from phase_randomization.experiment import FOLDS, TARGETS, compute_metrics
from phase_randomization.transform import prepare_map


def fit_ps_ridge_baseline(spectra_root: Path, level: int) -> dict:
    """Fit 5-fold CV Ridge on log_power_spectra.npy and evaluate on held-out test."""
    alphas = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
    folds_X, folds_y = [], []
    for f in FOLDS:
        leaf = spectra_root / f"level{level}" / f"fold{f}"
        folds_X.append(np.load(leaf / "log_power_spectra.npy", allow_pickle=False))
        folds_y.append(np.load(leaf / "labels.npy", allow_pickle=False).astype(np.float64))

    best_alpha, best_mse = None, float("inf")
    for alpha in alphas:
        mses = []
        for val_i in range(5):
            X_tr = np.concatenate([folds_X[j] for j in range(5) if j != val_i])
            y_tr = np.concatenate([folds_y[j] for j in range(5) if j != val_i])
            scaler = StandardScaler().fit(X_tr)
            reg = Ridge(alpha=alpha).fit(scaler.transform(X_tr), y_tr)
            pred = reg.predict(scaler.transform(folds_X[val_i]))
            mses.append(float(np.mean((pred - folds_y[val_i]) ** 2)))
        mean_mse = float(np.mean(mses))
        if mean_mse < best_mse:
            best_mse, best_alpha = mean_mse, alpha

    X_dev = np.concatenate(folds_X)
    y_dev = np.concatenate(folds_y)
    test_leaf = spectra_root / f"level{level}" / "test"
    X_test = np.load(test_leaf / "log_power_spectra.npy", allow_pickle=False)
    y_test = np.load(test_leaf / "labels.npy", allow_pickle=False).astype(np.float64)
    sim_ids = np.load(test_leaf / "simulation_ids.npy", allow_pickle=False)

    scaler = StandardScaler().fit(X_dev)
    reg = Ridge(alpha=best_alpha).fit(scaler.transform(X_dev), y_dev)
    y_pred = reg.predict(scaler.transform(X_test))

    return {
        "best_alpha": best_alpha,
        "metrics": compute_metrics(y_test, y_pred, sim_ids),
    }


def retained_advantage(err_baseline: float, err_orig: float, err_rand: float) -> float:
    denom = err_baseline - err_orig
    if abs(denom) < 1e-12:
        return float("nan")
    return 100.0 * (err_baseline - err_rand) / denom


def plot_visual_and_spectrum(maps_root: Path, level: int, out_path: Path, seed: int = 42):
    leaf = maps_root / f"level{level}" / "test"
    raw = np.load(leaf / "maps.npy", mmap_mode="r", allow_pickle=False)[0]
    map_id = int(np.load(leaf / "map_ids.npy", allow_pickle=False)[0])

    log_orig = prepare_map(raw, "original", seed, map_id)
    log_rand = prepare_map(raw, "log_field", seed, map_id)
    d_orig = prepare_map(raw, "delta_linear_orig", seed, map_id)
    d_rand = prepare_map(raw, "delta_linear", seed, map_id)

    geom = make_geometry(raw.shape[0], box_size=25.0, n_bins=50)
    sel = geom.bin_index >= 0

    def spec(arr):
        mp = modal_power_from_delta(arr.astype(np.float64), 25.0).ravel()
        return np.bincount(geom.bin_index[sel], weights=mp[sel], minlength=50) / geom.mode_counts

    p_orig, p_rand = spec(d_orig), spec(d_rand)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    vmin, vmax = np.percentile(log_orig, [1, 99.5])
    axes[0].imshow(log_orig, origin="lower", cmap="magma", vmin=vmin, vmax=vmax, extent=(0, 25, 0, 25))
    axes[0].set(title="Original map ($\\log_{10} \\rho$)", xlabel="x [Mpc/h]", ylabel="y [Mpc/h]")

    axes[1].imshow(log_rand, origin="lower", cmap="magma", vmin=vmin, vmax=vmax, extent=(0, 25, 0, 25))
    axes[1].set(title="Phase-randomized ($\\log_{10} \\rho$)", xlabel="x [Mpc/h]", ylabel="y [Mpc/h]")

    axes[2].loglog(geom.k, p_orig, lw=2.5, label="Original $\\delta$")
    axes[2].loglog(geom.k, p_rand, "--", lw=1.8, label="Phase-randomized $\\delta$")
    axes[2].set(title="2D Power Spectrum $P_\\delta(k)$", xlabel="$k$ [h/Mpc]", ylabel="$P(k)$ [(Mpc/h)$^2$]")
    axes[2].grid(alpha=0.25)
    axes[2].legend()

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_bars(rows: list[dict], out_path: Path):
    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    for ax, target, title in zip(axes, TARGETS, (r"$\Omega_m$ Test RMSE", r"$\sigma_8$ Test RMSE")):
        vals = [r[f"{target}_rmse"] for r in rows]
        bars = ax.bar(x, vals, color=["#666666", "#D55E00", "#E69F00", "#56B4E9", "#0072B2"][: len(rows)])
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
        ax.set(xticks=x, xticklabels=labels, ylabel="Test RMSE (lower is better)", title=title)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylim(0, max(vals) * 1.25)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model_16_5")
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--runs-root", default="phase_randomization/runs")
    parser.add_argument("--maps-root", default="maps2d")
    parser.add_argument("--spectra-root", default="powerspectrum")
    parser.add_argument("--mlp-omega-rmse", type=float, default=None, help="Optional locked MLP test RMSE for Omega_m")
    parser.add_argument("--mlp-sigma-rmse", type=float, default=None, help="Optional locked MLP test RMSE for sigma_8")
    args = parser.parse_args()

    model_dir = Path(args.runs_root) / f"level{args.level}" / args.model
    fig_dir = model_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ps_ridge = fit_ps_ridge_baseline(Path(args.spectra_root), args.level)
    ps_pm = ps_ridge["metrics"]["per_map"]

    modes = ["original", "delta_linear_orig", "log_field", "delta_linear"]
    loaded = {}
    for m in modes:
        p = model_dir / m / "metrics.json"
        if p.exists():
            loaded[m] = json.loads(p.read_text(encoding="utf-8"))

    if "original" not in loaded:
        raise FileNotFoundError(f"Run --mode original first (missing {model_dir / 'original' / 'metrics.json'})")

    orig_pm = loaded["original"]["metrics"]["per_map"]
    ref_name = "PS MLP (locked)" if (args.mlp_omega_rmse and args.mlp_sigma_rmse) else f"PS Ridge (alpha={ps_ridge['best_alpha']:g})"
    ref_omega = args.mlp_omega_rmse if args.mlp_omega_rmse is not None else ps_pm["Omega_m"]["rmse"]
    ref_sigma = args.mlp_sigma_rmse if args.mlp_sigma_rmse is not None else ps_pm["sigma_8"]["rmse"]

    print(f"\n=== Level {args.level} Test Comparison ({args.model}) ===")
    print(f"{'Model / Mode':<28} {'Omega_m RMSE':>13} {'sigma_8 RMSE':>13} {'Retained Ωm':>13} {'Retained σ8':>13}")
    print("-" * 84)
    print(f"{ref_name:<28} {ref_omega:>13.5f} {ref_sigma:>13.5f} {'0.0%':>13} {'0.0%':>13}")

    rows = [{"label": ref_name, "Omega_m_rmse": ref_omega, "sigma_8_rmse": ref_sigma}]
    summary = {"baseline": {"name": ref_name, "Omega_m_rmse": ref_omega, "sigma_8_rmse": ref_sigma}, "modes": {}}

    for m in ("delta_linear", "log_field", "delta_linear_orig", "original"):
        if m not in loaded:
            continue
        pm = loaded[m]["metrics"]["per_map"]
        om, s8 = pm["Omega_m"]["rmse"], pm["sigma_8"]["rmse"]
        ret_om = retained_advantage(ref_omega, orig_pm["Omega_m"]["rmse"], om)
        ret_s8 = retained_advantage(ref_sigma, orig_pm["sigma_8"]["rmse"], s8)
        print(f"{f'CNN ({m})':<28} {om:>13.5f} {s8:>13.5f} {ret_om:>12.1f}% {ret_s8:>12.1f}%")
        rows.append({"label": f"CNN\n({m})", "Omega_m_rmse": om, "sigma_8_rmse": s8})
        summary["modes"][m] = {
            "per_map": pm,
            "per_simulation": loaded[m]["metrics"]["per_simulation"],
            "retained_advantage_pct": {"Omega_m": ret_om, "sigma_8": ret_s8},
        }

    (model_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_visual_and_spectrum(Path(args.maps_root), args.level, fig_dir / "01_visual_and_spectrum_check.png")
    plot_bars(rows, fig_dir / "02_advantage_comparison.png")
    print(f"\nSaved summary & figures to {model_dir}")


if __name__ == "__main__":
    main()
