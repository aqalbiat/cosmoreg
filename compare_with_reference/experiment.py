"""Run from the repository root: python -u -m compare_with_reference.experiment run.

All writes are confined to this experiment directory. The released architecture
is imported unchanged; its training script is inspected, never executed (it
constructs different splits and reads test data during training).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
TARGETS = ["Omega_m", "sigma_8"]
LOW = np.array([0.1, 0.6], dtype=np.float32)
SPAN = np.array([0.4, 0.4], dtype=np.float32)
BASE_URL = "https://users.flatironinstitute.org/~fvillaescusa/priv/DEPnzxoWlaTQ6CjrXqsm0vYi8L7Jy/CMD/2D_maps/inference/scripts/"


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config():
    return read(OUT / "config.json")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def groups(level=3):
    return [ROOT / "maps2d" / f"level{level}" / f"fold{i}" for i in range(1, 6)]


def log_transform(x, reference):
    x = np.asarray(x, dtype=np.float32)
    if reference:
        require(np.all(np.isfinite(x)) and np.all(x > 0), "Official Mtot log10 requires finite positive densities")
        return np.log10(x)
    return np.log10(np.maximum(x, 1e-5))


def fit_stats(leaves, reference):
    total, sums, squares = 0, 0.0, 0.0
    for leaf in leaves:
        maps = np.load(leaf / "maps.npy", mmap_mode="r", allow_pickle=False)
        for start in range(0, len(maps), 32):
            v = log_transform(maps[start:start+32], reference).astype(np.float64)
            total += v.size
            sums += float(v.sum())
            squares += float(np.square(v).sum())
    mean = sums / total
    std = float(np.sqrt(max(squares / total - mean**2, 0)))
    require(std > 0, "Input normalization has zero variance")
    return {"mean": mean, "std": std, "pixels": total,
            "fit_groups": [str(p.relative_to(ROOT)) for p in leaves],
            "accumulation_dtype": "float64"}


class Maps(Dataset):
    def __init__(self, leaves, stats, reference, augment=False):
        self.maps = [np.load(p / "maps.npy", mmap_mode="r", allow_pickle=False) for p in leaves]
        self.labels = np.concatenate([np.load(p / "labels.npy", allow_pickle=False) for p in leaves])
        self.sim = np.concatenate([np.load(p / "simulation_ids.npy", allow_pickle=False) for p in leaves])
        self.map = np.concatenate([np.load(p / "map_ids.npy", allow_pickle=False) for p in leaves])
        self.ends = np.cumsum([len(x) for x in self.maps])
        self.stats, self.reference, self.augment = stats, reference, augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        j = int(np.searchsorted(self.ends, i, side="right"))
        offset = int(self.ends[j-1]) if j else 0
        x = log_transform(self.maps[j][i-offset], self.reference)
        x = (x - np.float32(self.stats["mean"])) / np.float32(self.stats["std"])
        if self.augment:
            x = np.rot90(x, random.randrange(4))
            if random.randrange(2):
                x = np.flip(x, axis=0)
        y = self.labels[i].copy()
        if self.reference:
            y = (y - LOW) / SPAN
        return torch.from_numpy(np.array(x[None], copy=True)), torch.from_numpy(y)


def loader(dataset, batch, training=False, generator=None):
    require(not training or len(dataset) % batch != 1, "BatchNorm singleton training batch")
    return DataLoader(dataset, batch_size=batch, shuffle=training, num_workers=0,
                      pin_memory=torch.cuda.is_available(), generator=generator)


def reference_model(cfg):
    arch = load_module("cmd_released_architecture", OUT / "upstream/architecture.py")
    r = cfg["reference"]
    return arch.get_architecture("o3_err", r["hidden"], r["dropout"], channels=1)


def local_model(selection):
    module = load_module("selected_local_architecture", OUT / "sources/local_architecture.py")
    depth, variant = selection["model"].split("_")[1:]
    return getattr(module, f"CNN{depth}Steps_Model{variant}")()


def components(p, y):
    """Exact released objective for params=[0,1]; p[:,6:8] is the std head."""
    error2 = (p[:, :2] - y).square()
    return error2.mean(0), (error2 - p[:, 6:8].square()).square().mean(0)


def objective(p, y):
    a, b = components(p, y)
    # No stabilizing epsilon: preserve the release. Fail on nonfinite losses.
    return (a.log() + b.log()).mean()


def decode(p):
    return p[:, :2] * SPAN + LOW, p[:, 6:8] * SPAN


def prepare():
    cfg = config()
    sources = OUT / "sources"
    sources.mkdir(exist_ok=True)
    selection_files = cfg["local_selection"]["sources"]
    records = [{"source": p, "model": name, "validation_mse": score}
               for p in selection_files for name, score in read(ROOT / p).items()]
    selected = dict(min(records, key=lambda r: (r["validation_mse"], r["model"])))
    selected.update({"rule": cfg["local_selection"]["rule"], "created_utc": now(),
                     "excluded": cfg["local_selection"]["excluded"], "candidates": records,
                     "level": cfg["level"], "test_metrics_consulted_for_selection": False})
    depth = selected["model"].split("_")[1]
    snapshot_paths = selection_files + ["final_train_cnn.py", "train_single.py", "loaddata.py", "config.yaml",
                                      "preferences/PROMPT_CAMELS_REFERENCE.md", "metadata/root_manifest.json"]
    for p in snapshot_paths:
        target = sources / Path(p).name
        if target.exists():
            require(sha(target) == sha(ROOT / p), f"Input changed: {p}; use a separate experiment")
        else:
            shutil.copyfile(ROOT / p, target)
    arch_path = ROOT / f"models/cnn{depth}layer1.py"
    shutil.copyfile(arch_path, sources / "local_architecture.py")
    write(OUT / "selection.json", selected)

    raw_manifest = read(ROOT / "metadata/root_manifest.json")
    require(not raw_manifest["source_identity"].get("synthetic", True), "Synthetic source forbidden")
    params_path = ROOT / raw_manifest["source_identity"]["params"]["path"]
    maps_path = ROOT / raw_manifest["source_identity"]["maps"]["path"]
    params = np.loadtxt(params_path).astype(np.float32)
    raw = np.load(maps_path, mmap_mode="r", allow_pickle=False)
    require(raw.shape == (15000, 256, 256), "Unexpected source map geometry")
    seen_sim, seen_map, audit = set(), set(), {}
    for level in (1, 2, 3):
        for group in [f"fold{i}" for i in range(1, 6)] + ["test"]:
            leaf = ROOT / "maps2d" / f"level{level}" / group
            man = read(leaf / "manifest.json")
            require(man["source_identity"] == raw_manifest["source_identity"], "Source provenance differs")
            for key in ("suite", "simulation_set", "field", "redshift"):
                require(str(man["config"][key]) == str(cfg[key]), f"Wrong {key} in {leaf}")
            y = np.load(leaf / "labels.npy", allow_pickle=False)
            sim = np.load(leaf / "simulation_ids.npy", allow_pickle=False)
            mid = np.load(leaf / "map_ids.npy", allow_pickle=False)
            maps = np.load(leaf / "maps.npy", mmap_mode="r", allow_pickle=False)
            unique, counts = np.unique(sim, return_counts=True)
            require(len(y) == len(sim) == len(mid) == len(maps), "Unaligned row counts")
            require(maps.dtype == np.float32 and maps.shape[1:] == (256, 256), "Wrong exported maps")
            require(np.all(counts == 15) and len(np.unique(mid)) == len(mid), "Missing or duplicate views")
            require(np.array_equal(mid // 15, sim), "Map-to-simulation mapping mismatch")
            require(np.array_equal(y, params[sim, :2]), "Parameter row alignment mismatch")
            require(not seen_sim.intersection(unique.tolist()), "Simulation leakage between groups/levels")
            require(not seen_map.intersection(mid.tolist()), "Map leakage between groups/levels")
            for sid in unique:
                require(np.array_equal(np.sort(mid[sim == sid]), np.arange(sid*15, sid*15+15)), "Incomplete simulation")
            # Verify actual maps, not merely their ID sidecars, against the raw source.
            for start in range(0, len(maps), 32):
                require(np.array_equal(maps[start:start+32], raw[mid[start:start+32]]), "Exported map/raw mismatch")
            seen_sim.update(unique.tolist())
            seen_map.update(mid.tolist())
            hashes = {f: sha(leaf / f) for f in ["labels.npy", "simulation_ids.npy", "map_ids.npy", "manifest.json"]}
            audit[f"level{level}/{group}"] = {"maps": len(mid), "simulations": len(unique),
                "simulation_ids": unique.tolist(), "map_ids": mid.tolist(), "hashes": hashes,
                "label_and_raw_map_alignment": "exact", "source_identity": man["source_identity"]}
    require(len(seen_sim) == 1000 and len(seen_map) == 15000, "Incomplete source partition")
    raw_hashes = {k: sha(ROOT / raw_manifest["source_identity"][k]["path"]) for k in ("maps", "params")}
    for k, value in raw_hashes.items():
        require(value == raw_manifest["source_identity"][k]["sha256_computed"], "Raw source hash mismatch")
    write(OUT / "split_audit.json", {"created_utc": now(), "passed": True, "groups": audit,
          "raw_hashes": raw_hashes, "all_maps_exactly_match_raw": True, "target_names": TARGETS,
          "selected_level": 3, "global_simulations": 1000, "global_maps": 15000})
    print("Split audit passed: all 15,000 maps and labels align exactly; levels/groups disjoint", flush=True)

    upstream = {}
    for p in sorted((OUT / "upstream").glob("*.py")):
        upstream[p.name] = {"url": BASE_URL + p.name, "sha256": sha(p), "size_bytes": p.stat().st_size}
    require(all(n in upstream for n in ("architecture.py", "data.py", "train.py", "test.py")), "Missing release")
    write(OUT / "upstream_provenance.json", {"recorded_utc": now(),
        "documentation": "https://camels-multifield-dataset.readthedocs.io/en/latest/inference.html",
        "revision": "Unversioned released HTTP files; SHA-256 identifies exact downloaded bytes", "files": upstream})

    stats = {"development_train": fit_stats(groups()[:4], True), "development_all": fit_stats(groups(), True)}
    write(OUT / "normalization.json", stats)
    cp = ROOT / cfg["local_selection"]["checkpoint"]
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    allsim = sorted(s for i in range(1, 6) for s in audit[f"level3/fold{i}"]["simulation_ids"])
    require(ck["model_name"] == selected["model"] and ck["level"] == 3, "Checkpoint selection mismatch")
    require(ck["target_names"] == TARGETS and ck["training_maps"] == 7200, "Checkpoint target/map mismatch")
    require(ck["training_simulation_ids"] == allsim, "Checkpoint simulation provenance mismatch")
    require(ck["settings"]["training_folds"] == [1, 2, 3, 4, 5] and ck["settings"]["epochs"] == 25, "Checkpoint protocol mismatch")
    local_stats = fit_stats(groups(), False)
    require(abs(ck["input_mean"] - local_stats["mean"]) < 1e-4 and abs(ck["input_std"] - local_stats["std"]) < 1e-5,
            "Checkpoint input transform provenance mismatch")
    ydev = np.concatenate([np.load(p / "labels.npy", allow_pickle=False) for p in groups()])
    require(np.allclose(ck["target_mean"], ydev.mean(0), rtol=0, atol=1e-6), "Checkpoint label provenance mismatch")
    model = local_model(selected)
    model.load_state_dict(ck["state_dict"], strict=True)
    dest = OUT / "checkpoints/local_final.pt"
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        require(sha(dest) == sha(cp), "Local checkpoint copy changed")
    else:
        shutil.copyfile(cp, dest)
    write(OUT / "checkpoint_audit.json", {"passed": True, "created_utc": now(), "reused": True,
        "source": str(cp.relative_to(ROOT)), "sha256": sha(cp), "selected_model": selected["model"],
        "training_simulation_ids_match": True, "training_map_ids": [m for i in range(1, 6) for m in audit[f"level3/fold{i}"]["map_ids"]],
        "training_normalization_recomputed": local_stats, "stored_mean": ck["input_mean"], "stored_std": ck["input_std"],
        "precision_note": "Stored float32 reductions differ slightly from float64 audit; original checkpoint stats used for inference",
        "selection_provenance": "Tagged development results and final_train_cnn.py agree; original training logs and per-map hashes absent",
        "historical_test_use": "These test simulations were evaluated previously in cnn_test; no current test scores used for selection/tuning"})
    write(OUT / "environment.json", {"created_utc": now(), "python": sys.version, "torch": torch.__version__,
        "numpy": np.__version__, "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_runtime": torch.version.cuda, "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None})
    print(f"Selected and verified checkpoint: {selected['model']} (development MSE {selected['validation_mse']:.8g})", flush=True)


def smoke():
    cfg = config()
    require(read(OUT / "split_audit.json")["passed"], "Run prepare first")
    seed_all(cfg["seed"])
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = read(OUT / "normalization.json")["development_train"]
    ds = Maps(groups()[:4], stats, True, augment=True)
    batch = cfg["reference"]["batch_size"]
    bx, by = next(iter(loader(ds, batch)))
    model = reference_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["reference"]["lr"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    durations = []
    for i in range(3):
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        p = model(bx.to(device))
        require(p.shape == (batch, 12), "Reference tensor shape mismatch")
        require(torch.all(p[:, 6:] >= 0).item(), "Uncertainty positivity mismatch")
        loss = objective(p, by.to(device))
        require(torch.isfinite(loss).item(), "Nonfinite smoke loss")
        loss.backward()
        require(all(torch.isfinite(v.grad).all().item() for v in model.parameters() if v.grad is not None), "Nonfinite gradients")
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        durations.append(time.perf_counter()-start)
    sentinel = np.arange(24, dtype=np.float32).reshape(2, 12)
    means, stds = decode(sentinel)
    require(np.array_equal(means, sentinel[:, :2] * SPAN + LOW), "Mean ordering failure")
    require(np.array_equal(stds, sentinel[:, 6:8] * SPAN), "Std ordering failure")
    model.eval()
    probe = bx[:2].to(device)
    with torch.no_grad():
        before = model(probe).cpu()
    checkpoint = OUT / "smoke_checkpoint.pt"
    torch.save(model.state_dict(), checkpoint)
    fresh = reference_model(cfg).to(device).eval()
    fresh.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    with torch.no_grad():
        after = fresh(probe).cpu()
    require(torch.equal(before, after), "Checkpoint roundtrip failed")
    # Validate paired cluster resampling using deterministic synthetic errors.
    yy = np.zeros((6, 2))
    aa = np.tile([[1., 2.]], (6, 1))
    bb = np.tile([[2., 4.]], (6, 1))
    boot, _ = paired_bootstrap(yy, aa, bb, np.repeat([4, 9, 12], 2), 50, 7)
    require(boot["local"]["MAE"][0][0] == 1 and boot["reference_minus_local"]["MAE"][1][1] == 2,
            "Cluster bootstrap analytic fixture failed")
    result = {"passed": True, "created_utc": now(), "scientific_results": False,
        "input_shape": list(bx.shape), "output_shape": [batch, 12],
        "mean_columns": [0, 1], "std_columns": [6, 7], "target_order": TARGETS,
        "target_scale_roundtrip": True, "checkpoint_roundtrip": "bit exact", "backward_steps": 3,
        "finite_gradients": True, "paired_cluster_bootstrap_fixture": True,
        "step_seconds": durations, "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "note": "Development maps used only for software/resource checks; no smoke metrics are scientific scores"}
    write(OUT / "smoke_test.json", result)
    print(json.dumps(result, indent=2), flush=True)


def source_hashes():
    paths = [OUT / "config.json", Path(__file__), OUT / "normalization.json", OUT / "split_audit.json",
             OUT / "selection.json", OUT / "upstream_provenance.json", OUT / "checkpoints/local_final.pt",
             OUT / "sources/local_architecture.py", OUT / "upstream/architecture.py"]
    return {str(p.relative_to(OUT)): sha(p) for p in paths}


def atomic_torch(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def train_reference(stage, cfg):
    seed_all(cfg["seed"])
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage_dir = OUT / "training" / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    complete = stage_dir / "completed.json"
    hashes = source_hashes()
    if complete.exists():
        done = read(complete)
        require(done["source_hashes"] == hashes, "Sources changed after completed training")
        require(done["checkpoint_sha256"] == sha(stage_dir / "last.pt"), "Training checkpoint hash mismatch")
        return done
    stats_key = "development_train" if stage == "development" else "development_all"
    stats = read(OUT / "normalization.json")[stats_key]
    ds = Maps(groups()[:4] if stage == "development" else groups(), stats, True, augment=True)
    val = Maps(groups()[4:], stats, True) if stage == "development" else None
    generator = torch.Generator().manual_seed(cfg["seed"])
    batch = cfg["reference"]["batch_size"]
    dl = loader(ds, batch, True, generator)
    vl = loader(val, batch) if val is not None else None
    r = cfg["reference"]
    model = reference_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=r["lr"], weight_decay=r["weight_decay"], betas=tuple(r["betas"]))
    scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=r["min_lr"], max_lr=r["lr"],
        cycle_momentum=False, step_size_up=r["cycle_steps_up"], step_size_down=r["cycle_steps_down"])
    start_epoch, history, best = 1, [], float("inf")
    last_path = stage_dir / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        require(state["source_hashes"] == hashes, "Sources changed: refusing incompatible resume")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["loader_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start_epoch, history = state["epoch"]+1, state["history"]
        best = state["best_validation"] if state["best_validation"] is not None else float("inf")
        print(f"Resuming {stage} at epoch {start_epoch}", flush=True)
    for epoch in range(start_epoch, cfg["epochs"]+1):
        epoch_start = time.perf_counter()
        sums = np.zeros((2, 2), dtype=np.float64)
        points = 0
        model.train()
        for step, (bx, by) in enumerate(dl, 1):
            optimizer.zero_grad(set_to_none=True)
            p = model(bx.to(device, non_blocking=True))
            y = by.to(device, non_blocking=True)
            loss = objective(p, y)
            require(torch.isfinite(loss).item(), f"Nonfinite {stage} loss epoch {epoch}, step {step}")
            loss.backward()
            optimizer.step()
            scheduler.step()
            a, b = components(p.detach(), y)
            sums += np.stack([a.cpu().numpy(), b.cpu().numpy()]) * len(bx)
            points += len(bx)
            if step % 50 == 0:
                print(f"{stage} epoch {epoch}/{cfg['epochs']} batch {step}/{len(dl)}", flush=True)
        train_loss = float(np.log(sums / points).sum(0).mean())
        row = {"epoch": epoch, "train_objective": train_loss, "maps_seen": points}
        if vl is not None:
            model.eval()
            sums[:] = 0
            points = 0
            mse = np.zeros(2)
            with torch.no_grad():
                for bx, by in vl:
                    y = by.to(device, non_blocking=True)
                    p = model(bx.to(device, non_blocking=True))
                    a, b = components(p, y)
                    sums += np.stack([a.cpu().numpy(), b.cpu().numpy()]) * len(bx)
                    mse += a.cpu().numpy() * len(bx) * SPAN.astype(float)**2
                    points += len(bx)
            val_loss = float(np.log(sums / points).sum(0).mean())
            require(np.isfinite(val_loss), "Nonfinite validation objective")
            row.update(validation_objective=val_loss, validation_mse_original=(mse/points).tolist())
            if val_loss < best:
                best = val_loss
                atomic_torch(stage_dir / "best_validation.pt", {"model": model.state_dict(), "epoch": epoch,
                    "validation_objective": best, "source_hashes": hashes})
        row["seconds"] = time.perf_counter()-epoch_start
        history.append(row)
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "history": history, "best_validation": best if np.isfinite(best) else None,
            "loader_rng": generator.get_state(), "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "stats": stats, "source_hashes": hashes, "configuration": cfg, "stage": stage,
            "training_simulation_ids": np.unique(ds.sim).tolist(), "training_map_ids": ds.map.tolist()}
        atomic_torch(last_path, state)
        write(stage_dir / "history.json", history)
        write(OUT / "status.json", {"state": "training", "stage": stage, "epoch": epoch, "total_epochs": cfg["epochs"],
            "updated_utc": now(), "last_epoch_seconds": row["seconds"], "test_evaluated": False, "pid": os.getpid()})
        print(json.dumps({"stage": stage, **row}), flush=True)
    done = {"created_utc": now(), "stage": stage, "epochs": cfg["epochs"], "history": history,
            "source_hashes": hashes, "checkpoint_sha256": sha(last_path), "configuration": cfg}
    write(complete, done)
    return done


def point_metrics(y, p):
    e = np.asarray(p, dtype=float) - np.asarray(y, dtype=float)
    return {"MAE": np.abs(e).mean(0).tolist(), "RMSE": np.sqrt(np.square(e).mean(0)).tolist()}


def paired_bootstrap(y, a, b, sims, n, seed):
    ids = np.unique(sims)
    counts = np.array([np.sum(sims == s) for s in ids])
    errors = [np.asarray(p, dtype=float) - np.asarray(y, dtype=float) for p in (a, b)]
    abs_sums = [np.stack([np.abs(e[sims == s]).sum(0) for s in ids]) for e in errors]
    sq_sums = [np.stack([np.square(e[sims == s]).sum(0) for s in ids]) for e in errors]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n, len(ids)))
    denom = counts[draws].sum(1)[:, None]
    values = []
    for i in range(2):
        values.append(np.stack([abs_sums[i][draws].sum(1)/denom,
                               np.sqrt(sq_sums[i][draws].sum(1)/denom)], axis=1))
    result = {}
    for name, v in zip(["local", "reference", "reference_minus_local"], [values[0], values[1], values[1]-values[0]]):
        q = np.quantile(v, [0.025, 0.975], axis=0)
        result[name] = {m: q[:, j, :].T.tolist() for j, m in enumerate(["MAE", "RMSE"])}
    return result, {"sampled_simulation_ids": ids[draws], "local": values[0], "reference": values[1],
                    "reference_minus_local": values[1]-values[0]}


def inference(model, ds, batch, device, reference):
    model.to(device).eval()
    pred, uncert, outputs = [], [], []
    with torch.no_grad():
        for bx, _ in loader(ds, batch):
            p = model(bx.to(device, non_blocking=True)).cpu().numpy()
            outputs.append(p)
            if reference:
                mu, sigma = decode(p)
                pred.append(mu)
                uncert.append(sigma)
            else:
                pred.append(p)
    return np.concatenate(pred), np.concatenate(uncert) if uncert else None, np.concatenate(outputs)


def evaluate():
    cfg = config()
    lock = read(OUT / "settings_lock.json")
    require(lock["source_hashes"] == source_hashes(), "Settings changed since lock")
    require(lock["reference_final_sha256"] == sha(OUT / "training/refit/last.pt"), "Refit checkpoint changed since lock")
    require(not (OUT / "metrics.json").exists(), "Evaluation already completed; use report to inspect")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    leaf = ROOT / "maps2d/level3/test"
    selected = read(OUT / "selection.json")
    local_ck = torch.load(OUT / "checkpoints/local_final.pt", map_location="cpu", weights_only=False)
    lm = local_model(selected)
    lm.load_state_dict(local_ck["state_dict"])
    lds = Maps([leaf], {"mean": local_ck["input_mean"], "std": local_ck["input_std"]}, False)
    lp, _, local_output = inference(lm, lds, 32, device, False)
    del lm
    reference = reference_model(cfg)
    rck = torch.load(OUT / "training/refit/last.pt", map_location="cpu", weights_only=False)
    reference.load_state_dict(rck["model"])
    rds = Maps([leaf], rck["stats"], True)
    require(np.array_equal(lds.map, rds.map) and np.array_equal(lds.labels, rds.labels), "Prediction alignment failure")
    rp, ru, raw = inference(reference, rds, cfg["reference"]["batch_size"], device, True)
    require(np.all(np.isfinite(lp)) and np.all(np.isfinite(rp)) and np.all(np.isfinite(ru)), "Nonfinite test predictions")
    np.savez_compressed(OUT / "aligned_predictions.npz", simulation_id=lds.sim, map_id=lds.map,
        true=lds.labels, local_prediction=lp, reference_prediction=rp, reference_predictive_std=ru,
        reference_all_12_outputs_normalized=raw, local_outputs=local_output,
        configuration_json=np.array(json.dumps(cfg)), settings_lock_sha256=np.array(sha(OUT / "settings_lock.json")))
    with (OUT / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "suite", "field", "redshift", "map_id", "simulation_id", "true_Omega_m", "true_sigma_8",
                         "predicted_Omega_m", "predicted_sigma_8", "predictive_std_Omega_m", "predictive_std_sigma_8", "run_config_sha256"])
        for name, preds, stds in [(selected["model"], lp, None), ("CMD_o3_err", rp, ru)]:
            for i in range(len(lds)):
                writer.writerow([name, "IllustrisTNG", "Mtot", "0.00", int(lds.map[i]), int(lds.sim[i]),
                                 *lds.labels[i].tolist(), *preds[i].tolist(), *(stds[i].tolist() if stds is not None else ["", ""]), sha(OUT / "config.json")])
    bc = cfg["bootstrap"]
    intervals, samples = paired_bootstrap(lds.labels, lp, rp, lds.sim, bc["replicates"], bc["seed"])
    np.savez_compressed(OUT / "paired_bootstrap.npz", **samples)
    points = {"local": point_metrics(lds.labels, lp), "reference": point_metrics(lds.labels, rp)}
    points["reference_minus_local"] = {m: (np.array(points["reference"][m])-points["local"][m]).tolist() for m in ["MAE", "RMSE"]}
    result = {"evaluated_utc": now(), "settings_locked_utc": lock["locked_utc"], "scientific_results": True,
        "suite": "IllustrisTNG", "field": "Mtot", "level": 3, "redshift": "0.00", "targets": TARGETS,
        "maps": len(lds), "simulations": len(np.unique(lds.sim)), "metric_unit": cfg["metric_unit"],
        "point_estimates": points, "paired_bootstrap_95_ci": intervals, "bootstrap": bc,
        "local_model": selected["model"], "reference": "released o3_err, new local training, reduced budget",
        "uncertainty_note": "CIs describe held-out simulation sampling conditional on fixed fitted models. One training seed; no seed-variance estimate. Predictive std heads are separate per-input quantities, not CIs.",
        "settings_lock_sha256": sha(OUT / "settings_lock.json")}
    write(OUT / "metrics.json", result)
    write(OUT / "status.json", {"state": "complete", "updated_utc": now(), "test_evaluated": True,
                               "maps": len(lds), "simulations": len(np.unique(lds.sim))})
    report()


def report():
    m = read(OUT / "metrics.json")
    lines = ["# CAMELS reference comparison", "", "Primary comparison completed on IllustrisTNG LH Mtot z=0, level 3.", "",
             f"Both pipelines score the same {m['maps']:,} original maps from {m['simulations']} simulations. Metrics are per map in original parameter units.", "",
             "| Pipeline / difference | Target | MAE (95% CI) | RMSE (95% CI) |", "|---|---|---|---|"]
    for name in ["local", "reference", "reference_minus_local"]:
        for t, target in enumerate(TARGETS):
            vals = []
            for metric in ["MAE", "RMSE"]:
                v = m["point_estimates"][name][metric][t]
                lo, hi = m["paired_bootstrap_95_ci"][name][metric][t]
                vals.append(f"{v:.6f} [{lo:.6f}, {hi:.6f}]")
            lines.append(f"| {name} | {target} | {' | '.join(vals)} |")
    lines += ["", "Differences are reference minus local; negative values favor the reference. Intervals use 10,000 paired simulation-cluster bootstrap draws, retaining all 15 maps per sampled simulation.", "",
              "This compares two pipelines. Input scaling, target scaling, augmentation, objectives, optimizer schedules, and training budgets differ. It does not isolate an architecture effect or reproduce the published 50-trial/200-epoch benchmark.", "",
              "The local model was selected only from the established tagged development searches and its saved final checkpoint was verified against the current development identities, labels and normalization. The historical shared leaderboard is excluded consistently with the existing final workflow. These test simulations had been evaluated in earlier repository work; this comparison holds them out from all new fitting and selection.", "",
              "One training seed (42) was used. The confidence intervals quantify test-sample uncertainty, not variation across training seeds. Saved reference predictive standard deviations are separate model outputs and have not been calibrated here. The other four parameter heads were not supervised and must not be used as estimates.", "",
              "No published checkpoint was scored because independent held-out provenance was unavailable. Optional SIMBA transfer was not run: matching maps, labels and matched-realization provenance are absent locally. See README.md for the exact command after supplying those inputs.", "",
              "See REFERENCE.md for verified release details and departures, config.json for the declared budget, settings_lock.json for the pre-test lock, split_audit.json for all IDs/hashes, checkpoint_audit.json for reuse evidence, predictions.csv / aligned_predictions.npz for paired predictions, paired_bootstrap.npz for the common sampled IDs, and training/ for epoch histories and resumable checkpoints."]
    (OUT / "RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "target", "metric", "estimate", "ci95_low", "ci95_high", "maps", "simulations"])
        for name, metrics in m["point_estimates"].items():
            for metric, values in metrics.items():
                for t, target in enumerate(TARGETS):
                    w.writerow([name, target, metric, values[t], *m["paired_bootstrap_95_ci"][name][metric][t], m["maps"], m["simulations"]])
    print((OUT / "RESULTS.md").read_text(encoding="utf-8"), flush=True)


def run():
    require(read(OUT / "smoke_test.json")["passed"], "Prepare and smoke-test before full training")
    cfg = config()
    if (OUT / "metrics.json").exists():
        report()
        return
    # Prevent simultaneous writers; stale locks are removed only after verifying PID exit.
    with (OUT / "run.lock").open("x", encoding="utf-8") as lockfile:
        lockfile.write(str(os.getpid()))
    try:
        if not (OUT / "protocol_lock.json").exists():
            write(OUT / "protocol_lock.json", {"locked_utc": now(), "configuration": cfg, "source_hashes": source_hashes()})
        require(read(OUT / "protocol_lock.json")["source_hashes"] == source_hashes(), "Protocol inputs changed")
        train_reference("development", cfg)
        if not (OUT / "development_lock.json").exists():
            write(OUT / "development_lock.json", {"locked_utc": now(), "trial_count": 1,
                "decision": "Retain sole predeclared hyperparameter candidate and fixed 25-epoch refit; no test access",
                "development_history_sha256": sha(OUT / "training/development/history.json"),
                "configuration": cfg, "source_hashes": source_hashes()})
        train_reference("refit", cfg)
        if not (OUT / "settings_lock.json").exists():
            write(OUT / "settings_lock.json", {"locked_utc": now(), "configuration": cfg, "source_hashes": source_hashes(),
                "reference_final_sha256": sha(OUT / "training/refit/last.pt"), "test_predictions_read": False})
        evaluate()
    finally:
        (OUT / "run.lock").unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("command", choices=["prepare", "smoke", "run", "report"])
    args = p.parse_args()
    try:
        {"prepare": prepare, "smoke": smoke, "run": run, "report": report}[args.command]()
    except Exception as exc:
        write(OUT / f"{args.command}_failure.json", {"utc": now(), "error": str(exc), "traceback": traceback.format_exc(), "pid": os.getpid()})
        raise


if __name__ == "__main__":
    main()
