import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Create a compact report-ready plot from one npz log.")
    parser.add_argument("--input", required=True, help="Input npz log path.")
    parser.add_argument("--save", required=True, help="Output png path.")
    parser.add_argument("--title", default="", help="Figure title.")
    parser.add_argument(
        "--terrain-view",
        action="store_true",
        help="Use a 4-row layout with ground_z for terrain/combined logs.",
    )
    return parser.parse_args()


def _metric_text(rmse_v: float, mean_abs_pitch: float, max_abs_height_error: float) -> str:
    return (
        f"velocity RMSE={rmse_v:.3f} m/s, "
        f"mean |pitch|={mean_abs_pitch:.2f} deg, "
        f"max |height error|={max_abs_height_error:.3f} m"
    )


def _style_axis(ax):
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _load_series(input_path: str):
    data = np.load(input_path)
    t = data["t"]
    vx = data["vx"]
    v_ref = data["v_ref"]
    pitch_deg = np.rad2deg(data["theta"])
    ground_z = data["ground_z"]
    body_height = data["z"] - ground_z
    height_error = body_height - data["body_height_ref"]
    return data, t, vx, v_ref, pitch_deg, ground_z, height_error


def plot_report(input_path: str, save_path: str, title: str = "", terrain_view: bool = False):
    data, t, vx, v_ref, pitch_deg, ground_z, height_error = _load_series(input_path)
    rmse_v = float(np.sqrt(np.mean((vx - v_ref) ** 2)))
    mean_abs_pitch = float(np.mean(np.abs(pitch_deg)))
    max_abs_height_error = float(np.max(np.abs(height_error)))

    n_rows = 4 if terrain_view else 3
    fig_height = 7.2 if terrain_view else 6.2
    fig, axes = plt.subplots(n_rows, 1, figsize=(7.2, fig_height), sharex=True)
    axes = np.atleast_1d(axes)

    axes[0].plot(t, v_ref, label="v_ref", linewidth=1.8, color="black", alpha=0.85)
    axes[0].plot(t, vx, label="vx", linewidth=1.6)
    axes[0].set_ylabel("Velocity (m/s)")
    axes[0].legend(loc="best", frameon=False, ncol=2)

    axes[1].plot(t, pitch_deg, linewidth=1.5, color="tab:orange")
    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
    axes[1].set_ylabel("Pitch (deg)")

    if terrain_view:
        axes[2].plot(t, ground_z, linewidth=1.5, color="tab:green")
        axes[2].set_ylabel("Ground z (m)")
        error_ax = axes[3]
    else:
        error_ax = axes[2]

    error_ax.plot(t, height_error, linewidth=1.5, color="tab:red")
    error_ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
    error_ax.set_ylabel("Height error (m)")
    error_ax.set_xlabel("Time (s)")

    for ax in axes:
        _style_axis(ax)
        ax.set_xlim(t[0], t[-1])

    title_text = title.strip() or "Report plot"
    fig.suptitle(f"{title_text}\n{_metric_text(rmse_v, mean_abs_pitch, max_abs_height_error)}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved report plot to {save_path}")

    scenario = str(data["scenario"].item()) if "scenario" in data and data["scenario"].shape == () else ""
    if terrain_view and scenario not in {"terrain", "combined", ""}:
        print(f"Note: --terrain-view was used for scenario='{scenario}'.")


def main():
    args = parse_args()
    plot_report(args.input, args.save, args.title, args.terrain_view)


if __name__ == "__main__":
    main()
