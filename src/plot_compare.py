import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Compare RL/MPC/Classic logs in one report-ready plot.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input npz log paths.")
    parser.add_argument("--labels", nargs="+", required=True, help="Labels for each input log.")
    parser.add_argument("--save", required=True, help="Output png path.")
    parser.add_argument("--title", default="", help="Figure title.")
    return parser.parse_args()


def _style_axis(ax):
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _load_series(path: str):
    data = np.load(path)
    t = data["t"]
    vx = data["vx"]
    v_ref = data["v_ref"]
    pitch_deg = np.rad2deg(data["theta"])
    body_height = data["z"] - data["ground_z"]
    height_error = body_height - data["body_height_ref"]
    metrics = {
        "velocity_rmse": float(np.sqrt(np.mean((vx - v_ref) ** 2))),
        "mean_abs_pitch_deg": float(np.mean(np.abs(pitch_deg))),
        "max_abs_height_error": float(np.max(np.abs(height_error))),
    }
    return {
        "path": path,
        "t": t,
        "vx": vx,
        "v_ref": v_ref,
        "pitch_deg": pitch_deg,
        "height_error": height_error,
        "metrics": metrics,
    }


def plot_compare(input_paths, labels, save_path: str, title: str = ""):
    if len(input_paths) != len(labels):
        raise ValueError("--inputs and --labels must have the same length.")
    if len(input_paths) < 2:
        raise ValueError("Provide at least two input logs for comparison.")

    runs = [_load_series(path) for path in input_paths]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.2), sharex=False)

    first = runs[0]
    axes[0].plot(
        first["t"],
        first["v_ref"],
        label="v_ref",
        linewidth=1.8,
        color="black",
        alpha=0.85,
    )

    for run, label in zip(runs, labels):
        axes[0].plot(run["t"], run["vx"], label=f"{label} vx", linewidth=1.5)
        axes[1].plot(run["t"], run["pitch_deg"], label=label, linewidth=1.5)
        axes[2].plot(run["t"], run["height_error"], label=label, linewidth=1.5)

    axes[0].set_ylabel("Velocity (m/s)")
    axes[1].set_ylabel("Pitch (deg)")
    axes[2].set_ylabel("Height error (m)")
    axes[2].set_xlabel("Time (s)")
    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
    axes[2].axhline(0.0, color="black", linewidth=0.8, alpha=0.35)

    axes[0].legend(loc="best", frameon=False, ncol=2)
    axes[1].legend(loc="best", frameon=False, ncol=min(3, len(labels)))
    axes[2].legend(loc="best", frameon=False, ncol=min(3, len(labels)))

    for ax in axes:
        _style_axis(ax)

    fig.suptitle(title.strip() or "Controller comparison", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison plot to {save_path}")
    print("Comparison metrics:")
    for run, label in zip(runs, labels):
        metrics = run["metrics"]
        print(
            f"  {label}: velocity RMSE={metrics['velocity_rmse']:.3f} m/s, "
            f"mean |pitch|={metrics['mean_abs_pitch_deg']:.2f} deg, "
            f"max |height error|={metrics['max_abs_height_error']:.3f} m"
        )


def main():
    args = parse_args()
    plot_compare(args.inputs, args.labels, args.save, args.title)


if __name__ == "__main__":
    main()
