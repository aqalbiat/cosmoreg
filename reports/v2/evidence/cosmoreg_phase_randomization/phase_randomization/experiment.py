"""Train and evaluate CNNs on original vs. phase-randomized CAMELS maps."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from camels_pipeline.spectrum import make_geometry, modal_power_from_delta
from phase_randomization.transform import prepare_batch
from train_single import get_device, get_model_class, set_seed

TARGETS = ("Omega_m", "sigma_8")
FOLDS = (1, 2, 3, 4, 5)
SETTINGS = {
    "epochs": 25,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "max_grad_norm": 1.0,
    "seed": 42,
}


def load_leaves(data_root: Path, level: int, groups: list[str], mode: str, seed: int):
    """Load and transform specified leaves into RAM with bounded peak memory."""
    X_parts, y_parts, sim_parts, map_parts = [], [], [], []
    for group in groups:
        leaf = data_root / f"level{level}" / group
        raw = np.load(leaf / "maps.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(leaf / "labels.npy", allow_pickle=False).astype(np.float32)
        sim_ids = np.load(leaf / "simulation_ids.npy", allow_pickle=False)
        map_ids = np.load(leaf / "map_ids.npy", allow_pickle=False)

        X_parts.append(prepare_batch(raw, map_ids, mode=mode, seed=seed))
        y_parts.append(labels)
        sim_parts.append(sim_ids)
        map_parts.append(map_ids)

    return (
        np.concatenate(X_parts, axis=0),
        np.concatenate(y_parts, axis=0),
        np.concatenate(sim_parts, axis=0),
        np.concatenate(map_parts, axis=0),
    )


def verify_spectrum_preservation(
    data_root: Path, level: int, mode: str, seed: int, n_check: int = 16
) -> dict:
    """Confirm that phase-randomized maps match original 1D power spectra."""
    if mode not in ("delta_linear", "log_field"):
        return {"checked": False, "mode": mode}

    leaf = data_root / f"level{level}" / "test"
    raw = np.load(leaf / "maps.npy", mmap_mode="r", allow_pickle=False)[:n_check]
    map_ids = np.load(leaf / "map_ids.npy", allow_pickle=False)[:n_check]
    orig_mode = "delta_linear_orig" if mode == "delta_linear" else "original"

    X_orig = prepare_batch(raw, map_ids, mode=orig_mode, seed=seed)[:, 0]
    X_rand = prepare_batch(raw, map_ids, mode=mode, seed=seed)[:, 0]

    geom = make_geometry(X_orig.shape[1], box_size=25.0, n_bins=50)
    sel = geom.bin_index >= 0
    max_rel_err = 0.0
    for i in range(n_check):
        mp_o = modal_power_from_delta(X_orig[i].astype(np.float64), 25.0).ravel()
        mp_r = modal_power_from_delta(X_rand[i].astype(np.float64), 25.0).ravel()
        p_o = np.bincount(geom.bin_index[sel], weights=mp_o[sel], minlength=50) / geom.mode_counts
        p_r = np.bincount(geom.bin_index[sel], weights=mp_r[sel], minlength=50) / geom.mode_counts
        rel = float(np.max(np.abs(p_r - p_o) / np.maximum(np.abs(p_o), 1e-30)))
        max_rel_err = max(max_rel_err, rel)

    return {
        "checked": True,
        "maps_checked": n_check,
        "max_relative_power_spectrum_error": max_rel_err,
        "passed": max_rel_err < 1e-4,
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, sim_ids: np.ndarray) -> dict:
    """Compute per-map and per-simulation MSE, RMSE, MAE, and R^2."""
    def _block(yt: np.ndarray, yp: np.ndarray) -> dict:
        yt = np.asarray(yt, dtype=np.float64)
        yp = np.asarray(yp, dtype=np.float64)
        resid = yp - yt
        overall_mse = float(np.mean(resid ** 2))
        out = {
            "n": int(len(yt)),
            "overall_mse": overall_mse,
            "overall_rmse": float(np.sqrt(overall_mse)),
        }
        for i, name in enumerate(TARGETS):
            r = resid[:, i]
            mse = float(np.mean(r ** 2))
            ss_res = float(np.sum(r ** 2))
            ss_tot = float(np.sum((yt[:, i] - yt[:, i].mean()) ** 2))
            out[name] = {
                "mse": mse,
                "rmse": float(np.sqrt(mse)),
                "mae": float(np.mean(np.abs(r))),
                "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
            }
        return out

    unique_sims = np.unique(sim_ids)
    sim_true = np.stack([y_true[sim_ids == s][0] for s in unique_sims])
    sim_pred = np.stack([y_pred[sim_ids == s].mean(axis=0) for s in unique_sims])

    return {
        "per_map": _block(y_true, y_pred),
        "per_simulation": _block(sim_true, sim_pred),
    }


@torch.inference_mode()
def predict(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X)),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )
    preds = []
    for (bx,) in loader:
        preds.append(model(bx.to(device, non_blocking=True)).cpu().numpy())
    return np.concatenate(preds, axis=0)


def run_experiment(args):
    data_root = Path(args.data_root)
    out_dir = Path(args.output_root) / f"level{args.level}" / args.model / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    settings = dict(SETTINGS, epochs=args.epochs, seed=args.seed)
    print(f"=== Phase-Randomization Experiment ===")
    print(f"Model: {args.model} | Level: {args.level} | Mode: {args.mode} | Device: {device}")

    spec_check = verify_spectrum_preservation(data_root, args.level, args.mode, args.seed)
    print("Power spectrum check:", spec_check)
    if spec_check.get("checked") and not spec_check["passed"]:
        raise RuntimeError(f"Power spectrum preservation failed: {spec_check}")

    model = get_model_class(args.model)().to(device)
    train_history = []
    train_minutes = 0.0

    if args.eval_checkpoint:
        ckpt = torch.load(args.eval_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        mean = float(ckpt["input_mean"])
        std = float(ckpt["input_std"])
        print(f"Loaded existing checkpoint: {args.eval_checkpoint} (mean={mean:.5f}, std={std:.5f})")
    else:
        print("Loading & transforming training folds...")
        t0 = time.time()
        X_train, y_train, train_sims, _ = load_leaves(
            data_root, args.level, [f"fold{f}" for f in FOLDS], args.mode, args.seed
        )
        mean = float(np.mean(X_train))
        std = float(np.std(X_train))
        X_train -= mean
        X_train /= std
        print(
            f"Loaded {len(y_train)} training maps from {len(np.unique(train_sims))} simulations "
            f"in {time.time() - t0:.1f}s (mean={mean:.5f}, std={std:.5f})"
        )

        set_seed(settings["seed"])
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
            batch_size=settings["batch_size"],
            shuffle=True,
            pin_memory=(device.type == "cuda"),
        )
        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=settings["epochs"], eta_min=1e-5
        )

        train_start = time.time()
        for epoch in range(1, settings["epochs"] + 1):
            model.train()
            running = 0.0
            for bx, by in train_loader:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=settings["max_grad_norm"])
                optimizer.step()
                running += loss.item() * bx.size(0)
            scheduler.step()
            epoch_loss = running / len(y_train)
            train_history.append({"epoch": epoch, "train_mse": epoch_loss})
            if epoch % 5 == 0 or epoch == settings["epochs"]:
                print(f"Epoch {epoch:02d}/{settings['epochs']} - Train MSE: {epoch_loss:.6f}", flush=True)

        train_minutes = (time.time() - train_start) / 60.0
        torch.save(
            {
                "model_name": args.model,
                "level": args.level,
                "mode": args.mode,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "input_mean": mean,
                "input_std": std,
                "training_simulation_ids": np.unique(train_sims).tolist(),
                "training_maps": int(len(y_train)),
                "settings": settings,
                "target_names": list(TARGETS),
            },
            out_dir / "checkpoint.pt",
        )
        del X_train, y_train, train_loader

    print("Loading & evaluating held-out test split...")
    X_test, y_test, test_sims, test_map_ids = load_leaves(
        data_root, args.level, ["test"], args.mode, args.seed
    )
    X_test -= mean
    X_test /= std

    y_pred = predict(model, X_test, device)
    metrics = compute_metrics(y_test, y_pred, test_sims)

    np.save(out_dir / "test_predictions.npy", y_pred)
    np.save(out_dir / "test_labels.npy", y_test)
    np.save(out_dir / "test_simulation_ids.npy", test_sims)
    np.save(out_dir / "test_map_ids.npy", test_map_ids)

    payload = {
        "model": args.model,
        "level": args.level,
        "mode": args.mode,
        "seed": args.seed,
        "settings": settings,
        "eval_checkpoint": args.eval_checkpoint,
        "input_mean": mean,
        "input_std": std,
        "train_minutes": round(train_minutes, 2),
        "spectrum_check": spec_check,
        "train_history": train_history,
        "metrics": metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    pm = metrics["per_map"]
    print(f"\n--- Held-out Test Results ({args.model} | {args.mode}) ---")
    print(f"Overall RMSE: {pm['overall_rmse']:.5f} (MSE: {pm['overall_mse']:.6f})")
    print(f"Omega_m -> RMSE: {pm['Omega_m']['rmse']:.5f} | MAE: {pm['Omega_m']['mae']:.5f} | R2: {pm['Omega_m']['r2']:.4f}")
    print(f"sigma_8 -> RMSE: {pm['sigma_8']['rmse']:.5f} | MAE: {pm['sigma_8']['mae']:.5f} | R2: {pm['sigma_8']['r2']:.4f}")
    print(f"Saved outputs to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model_16_5", help="CNN registry name (e.g., model_16_5, model_10_5)")
    parser.add_argument("--level", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument(
        "--mode",
        required=True,
        choices=("original", "log_field", "delta_linear", "delta_linear_orig"),
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", default="maps2d")
    parser.add_argument("--output-root", default="phase_randomization/runs")
    parser.add_argument(
        "--eval-checkpoint",
        default=None,
        help="Optional existing .pt checkpoint to evaluate without retraining",
    )
    run_experiment(parser.parse_args())


if __name__ == "__main__":
    main()
