import argparse
import csv
from pathlib import Path

import numpy as np


BASE_FIELDS = [
    "file",
    "controller_type",
    "scenario",
    "velocity_rmse",
    "mean_abs_pitch_deg",
    "max_abs_pitch_deg",
    "max_abs_height_error",
    "mean_abs_height_error",
    "mean_abs_tau_wheel",
    "mean_abs_tau_knee",
    "mean_abs_tau_hip",
    "max_abs_tau_wheel",
    "max_abs_tau_knee",
    "max_abs_tau_hip",
    "duration",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize representative npz logs into CSV/Markdown.")
    parser.add_argument("inputs", nargs="+", help="Input npz logs, e.g. outputs/logs/*.npz")
    parser.add_argument("--save", required=True, help="Output CSV path.")
    parser.add_argument("--markdown", default=None, help="Optional Markdown table path.")
    return parser.parse_args()


def _scalar_str(data, key: str, default: str = "") -> str:
    if key not in data:
        return default
    value = data[key]
    if getattr(value, "shape", None) == ():
        return str(value.item())
    return str(value)


def _duration(t: np.ndarray) -> float:
    if len(t) == 0:
        return 0.0
    if len(t) == 1:
        return float(t[0])
    return float(t[-1] - t[0])


def summarize_one(path: str) -> dict:
    data = np.load(path)
    pitch_deg = np.rad2deg(data["theta"])
    body_height = data["z"] - data["ground_z"]
    height_error = body_height - data["body_height_ref"]
    vx = data["vx"]
    v_ref = data["v_ref"]

    row = {
        "file": path,
        "controller_type": _scalar_str(data, "controller_type"),
        "scenario": _scalar_str(data, "scenario"),
        "velocity_rmse": float(np.sqrt(np.mean((vx - v_ref) ** 2))),
        "mean_abs_pitch_deg": float(np.mean(np.abs(pitch_deg))),
        "max_abs_pitch_deg": float(np.max(np.abs(pitch_deg))),
        "max_abs_height_error": float(np.max(np.abs(height_error))),
        "mean_abs_height_error": float(np.mean(np.abs(height_error))),
        "mean_abs_tau_wheel": float(np.mean(np.abs(data["tau_wheel"]))),
        "mean_abs_tau_knee": float(np.mean(np.abs(data["tau_knee"]))),
        "mean_abs_tau_hip": float(np.mean(np.abs(data["tau_hip"]))),
        "max_abs_tau_wheel": float(np.max(np.abs(data["tau_wheel"]))),
        "max_abs_tau_knee": float(np.max(np.abs(data["tau_knee"]))),
        "max_abs_tau_hip": float(np.max(np.abs(data["tau_hip"]))),
        "duration": _duration(data["t"]),
    }

    if "disturbance_force_x" in data and np.any(np.abs(data["disturbance_force_x"]) > 0.0):
        row["max_abs_disturbance"] = float(np.max(np.abs(data["disturbance_force_x"])))
    return row


def _format_value(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def write_csv(rows, save_path: str):
    fields = list(BASE_FIELDS)
    if any("max_abs_disturbance" in row for row in rows):
        fields.append("max_abs_disturbance")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(rows, markdown_path: str):
    fields = list(BASE_FIELDS)
    if any("max_abs_disturbance" in row for row in rows):
        fields.append("max_abs_disturbance")
    Path(markdown_path).parent.mkdir(parents=True, exist_ok=True)
    with open(markdown_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(fields) + " |\n")
        f.write("| " + " | ".join(["---"] * len(fields)) + " |\n")
        for row in rows:
            f.write("| " + " | ".join(_format_value(row.get(field, "")) for field in fields) + " |\n")


def main():
    args = parse_args()
    rows = [summarize_one(path) for path in args.inputs]
    write_csv(rows, args.save)
    print(f"Saved CSV summary to {args.save}")
    if args.markdown:
        write_markdown(rows, args.markdown)
        print(f"Saved Markdown summary to {args.markdown}")


if __name__ == "__main__":
    main()
