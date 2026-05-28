import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from .controller_rl import RLController
from .disturbance import get_disturbance_force
from .env import WheelLegEnv
from .logger import DataLogger
from .plot_results import plot_results
from .state import Command


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained RL policy.")
    parser.add_argument("--config", default="configs/rl.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scenario", choices=["flat", "push", "terrain", "combined", "all"], default="flat")
    parser.add_argument("--model", default="models/wheel_leg.xml")
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--v-ref", type=float, default=None)
    parser.add_argument("--command-ramp", type=float, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--plot-output",
        default=None,
        help="Optional plot path. Defaults to the same path as --output with .png suffix.",
    )
    parser.add_argument("--no-plot", action="store_true", help="Do not create a plot after saving the npz log.")
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--render-speed",
        type=float,
        default=1.0,
        help="Viewer playback speed multiplier. 1.0 means real time.",
    )
    parser.add_argument(
        "--no-realtime",
        action="store_true",
        help="Do not slow the evaluation loop down to real time while rendering.",
    )
    parser.add_argument(
        "--keep-viewer-open",
        action="store_true",
        help="Keep the MuJoCo viewer open after evaluation finishes.",
    )
    return parser.parse_args()


def _plot_path_for(
    plot_output: str = None,
    controller_type: str = "rl",
    scenario: str = "flat",
    output_stamp: str = None,
) -> str:
    if plot_output:
        return plot_output
    stamp = output_stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(Path("outputs") / f"{controller_type}_{scenario}_{stamp}.png")


def run_one(
    config: dict,
    args,
    scenario: str,
    output_path: str,
    eval_timestamp: str,
    output_stamp: str,
):
    config = dict(config)
    controller_config = dict(config.get("controller", {}))
    controller_config["checkpoint_path"] = args.checkpoint
    config["controller"] = controller_config

    env = WheelLegEnv(
        model_path=args.model,
        scenario=scenario,
        render=args.render,
        dt=args.dt,
        duration=args.duration,
    )
    controller = RLController(config)
    logger = DataLogger(controller_type="rl", scenario=scenario)
    close_env = True
    try:
        state = env.reset()
        controller.reset()
        body_height_ref = controller_config.get("body_height_ref", 0.86)
        command = Command(v_ref=0.0, x_ref=state.x, body_height_ref=body_height_ref)
        env.command = command
        target_v_ref = float(args.v_ref if args.v_ref is not None else config.get("task", {}).get("v_ref", 2.0))
        command_ramp = float(
            args.command_ramp
            if args.command_ramp is not None
            else config.get("task", {}).get("command_ramp", 4.0)
        )
        task_config = config.get("task", {})
        max_abs_pitch = float(task_config.get("max_abs_pitch", 0.9))
        min_body_height = float(task_config.get("min_body_height", 0.40))

        n_steps = int(np.ceil(args.duration / args.dt))
        wall_start = time.perf_counter()
        for _ in tqdm(range(n_steps), desc=f"eval:{scenario}"):
            state = env.get_state()
            if command_ramp > 0.0:
                command.v_ref = target_v_ref * min(1.0, state.t / command_ramp)
            else:
                command.v_ref = target_v_ref
            force_x = get_disturbance_force(state.t, scenario)
            env.apply_disturbance(force_x)
            env_info = env.get_env_info()

            controller.update_command(command, args.dt)
            control = controller.compute_control(state, command, env_info, args.dt)
            logger.log(state, command, env_info, control)
            env.step(control)

            if args.render and not args.no_realtime and args.render_speed > 0.0:
                sim_elapsed = state.t / args.render_speed
                sleep_time = wall_start + sim_elapsed - time.perf_counter()
                if sleep_time > 0.0:
                    time.sleep(sleep_time)

            if not np.isfinite([state.x, state.z, state.theta]).all():
                break
            if abs(state.theta) > max_abs_pitch or state.body_height < min_body_height:
                print(
                    "Evaluation stopped because the robot fell "
                    f"(theta={state.theta:.3f}, body_height={state.body_height:.3f})."
                )
                break

        if args.render and args.keep_viewer_open:
            print("Evaluation finished. Close the MuJoCo viewer window to exit.")
            close_env = False
            while env.viewer_is_running():
                env.render()
                time.sleep(0.02)
    finally:
        if close_env:
            env.close()

    logger.save(
        output_path,
        metadata={
            "checkpoint_path": args.checkpoint,
            "config_path": args.config,
            "eval_timestamp": eval_timestamp,
            "plot_controller": "rl",
        },
    )
    print(f"Saved evaluation log to {output_path}")
    if not args.no_plot:
        plot_path = _plot_path_for(
            args.plot_output,
            controller_type="rl",
            scenario=scenario,
            output_stamp=output_stamp,
        )
        plot_results(output_path, plot_path)


def main():
    args = parse_args()
    config = load_config(args.config)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    output_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or f"outputs/logs/rl_{args.scenario}_{output_stamp}.npz"
    if args.scenario == "all":
        plot_base = Path(args.plot_output) if args.plot_output else None
        for scenario in ["flat", "push", "terrain", "combined"]:
            if args.output:
                base = Path(output)
                output_path = str(base.with_name(f"{base.stem}_{scenario}{base.suffix}"))
            else:
                output_path = f"outputs/logs/rl_{scenario}_{output_stamp}.npz"
            if plot_base is not None:
                args.plot_output = str(plot_base.with_name(f"{plot_base.stem}_{scenario}{plot_base.suffix}"))
            run_one(config, args, scenario, output_path, timestamp, output_stamp)
    else:
        run_one(config, args, args.scenario, output, timestamp, output_stamp)

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
