import argparse
from pathlib import Path
from textwrap import shorten

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Plot wheel-leg simulation results.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--save", required=True)
    return parser.parse_args()


def _scalar_str(data, key: str, default: str = "") -> str:
    if key not in data:
        return default
    value = data[key]
    if getattr(value, "shape", None) == ():
        return str(value.item())
    return str(value)


def plot_results(input_path: str, save_path: str):
    data = np.load(input_path)

    t = data["t"]
    vx = data["vx"]
    v_ref = data["v_ref"]
    theta_deg = np.rad2deg(data["theta"])
    body_height = data["z"] - data["ground_z"]
    height_error = body_height - data["body_height_ref"]
    speed_error = vx - v_ref
    rmse_v = np.sqrt(np.mean(speed_error**2))
    mae_theta = np.mean(np.abs(theta_deg))
    max_height_error = np.max(np.abs(height_error))

    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    axes = axes.ravel()

    axes[0].plot(t, v_ref, label="v_ref", linewidth=2)
    axes[0].plot(t, vx, label="vx")
    axes[0].set_ylabel("Velocity (m/s)")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(t, theta_deg)
    axes[1].set_ylabel("Pitch (deg)")
    axes[1].grid(True)

    axes[2].plot(t, body_height, label="body height")
    axes[2].plot(t, data["ground_z"], label="ground z")
    axes[2].set_ylabel("Height (m)")
    axes[2].legend()
    axes[2].grid(True)

    axes[3].plot(t, height_error)
    axes[3].set_ylabel("Height error (m)")
    axes[3].grid(True)

    axes[4].plot(t, data["tau_wheel"], label="tau_wheel")
    axes[4].plot(t, data["tau_knee"], label="tau_knee")
    axes[4].plot(t, data["tau_hip"], label="tau_hip")
    axes[4].set_ylabel("Torque (N m)")
    axes[4].legend()
    axes[4].grid(True)

    axes[5].plot(t, data["disturbance_force_x"])
    axes[5].set_ylabel("Disturbance (N)")
    axes[5].grid(True)

    axes[6].plot(t, np.abs(speed_error), label="|vx - v_ref|")
    axes[6].plot(t, np.abs(height_error), label="|height error|")
    axes[6].set_ylabel("Tracking errors")
    axes[6].set_xlabel("Time (s)")
    axes[6].legend()
    axes[6].grid(True)

    axes[7].axis("off")
    scenario = _scalar_str(data, "scenario")
    controller_type = _scalar_str(data, "controller_type")
    checkpoint_path = shorten(_scalar_str(data, "checkpoint_path"), width=52, placeholder="...")
    config_path = shorten(_scalar_str(data, "config_path"), width=52, placeholder="...")
    eval_timestamp = _scalar_str(data, "eval_timestamp")
    metadata_lines = []
    if checkpoint_path:
        metadata_lines.append(f"checkpoint: {checkpoint_path}")
    if config_path:
        metadata_lines.append(f"config: {config_path}")
    if eval_timestamp:
        metadata_lines.append(f"time: {eval_timestamp}")

    axes[7].text(
        0.05,
        0.80,
        f"controller: {controller_type}\n"
        f"scenario: {scenario}\n"
        f"velocity RMSE: {rmse_v:.3f} m/s\n"
        f"mean |pitch|: {mae_theta:.2f} deg\n"
        f"max |height error|: {max_height_error:.3f} m"
        + ("\n" + "\n".join(metadata_lines) if metadata_lines else ""),
        transform=axes[7].transAxes,
        fontsize=10,
        va="top",
    )

    for ax in axes[:7]:
        ax.set_xlim(t[0], t[-1])
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    print(f"Saved plot to {save_path}")


def main():
    args = parse_args()
    plot_results(args.input, args.save)


if __name__ == "__main__":
    main()
