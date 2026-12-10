"""Generate exportable figures from completed, aligned predictions only."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .experiment import OUT, TARGETS, read, require


def main():
    m = read(OUT / "metrics.json")
    require(m["scientific_results"] and read(OUT / "verification.json")["passed"], "Verify completed results first")
    p = np.load(OUT / "aligned_predictions.npz", allow_pickle=False)
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True)
    colors = ["#3773a5", "#c56730"]
    names = ["Local CNN", "CMD o3_err"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for j, metric in enumerate(["MAE", "RMSE"]):
        for i, model in enumerate(["local", "reference"]):
            values = np.array(m["point_estimates"][model][metric])
            ci = np.array(m["paired_bootstrap_95_ci"][model][metric])
            x = np.arange(2)+(i-0.5)*0.25
            axes[j].errorbar(x, values, yerr=np.maximum(0, np.stack([values-ci[:, 0], ci[:, 1]-values])),
                            fmt="o", capsize=4, label=names[i], color=colors[i])
        axes[j].set(xticks=[0, 1], xticklabels=[r"$\Omega_m$", r"$\sigma_8$"], ylabel=f"{metric} (original units)", xlim=(-0.5, 1.5))
        axes[j].grid(axis="y", alpha=0.25)
        axes[j].legend(frameon=False)
    fig.suptitle("IllustrisTNG LH Mtot z=0: 1,800 maps, 120 simulations\n95% paired simulation-bootstrap intervals")
    fig.tight_layout()
    fig.savefig(dest / "test_errors.png", dpi=200)
    fig.savefig(dest / "test_errors.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), sharex="col", sharey="col")
    for i, key in enumerate(["local_prediction", "reference_prediction"]):
        for t, target in enumerate(TARGETS):
            ax = axes[i, t]
            ax.scatter(p["true"][:, t], p[key][:, t], s=5, alpha=0.18, color=colors[i], rasterized=True)
            bounds = [min(p["true"][:, t].min(), p[key][:, t].min()), max(p["true"][:, t].max(), p[key][:, t].max())]
            ax.plot(bounds, bounds, color="0.35", lw=1)
            ax.set(title=f"{names[i]} — {target}", ylabel="Predicted", xlabel="True")
    fig.suptitle("Original map predictions; shared simulations produce correlated points")
    fig.tight_layout()
    fig.savefig(dest / "test_predictions.png", dpi=200)
    fig.savefig(dest / "test_predictions.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, stage in zip(axes, ["development", "refit"]):
        history = read(OUT / "training" / stage / "history.json")
        epochs = [r["epoch"] for r in history]
        ax.plot(epochs, [r["train_objective"] for r in history], label="Training")
        if stage == "development":
            ax.plot(epochs, [r["validation_objective"] for r in history], label="Validation")
        ax.set(title=f"Reference {stage}", xlabel="Epoch", ylabel="Moment objective (log scale formula)")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(dest / "reference_training.png", dpi=200)
    fig.savefig(dest / "reference_training.pdf")
    plt.close(fig)
    print(f"Saved six PNG/PDF figure files to {dest}")


if __name__ == "__main__":
    main()
