import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from .controller_factory import make_controller
from .disturbance import get_disturbance_force
from .env import WheelLegEnv
from .logger import DataLogger
from .plot_results import plot_results
from .state import Command


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Run wheel-leg MuJoCo simulation.")
    parser.add_argument("--controller", choices=["classic", "mpc", "rl"], default="classic")
    parser.add_argument("--config", default="configs/classic.yaml")
    parser.add_argument("--scenario", choices=["flat", "push", "terrain", "combined"], default="flat")
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--dt", type=float, default=0.002)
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
        help="Do not slow the simulation loop down to real time while rendering.",
    )
    parser.add_argument(
        "--keep-viewer-open",
        action="store_true",
        help="Keep the MuJoCo viewer open after the simulation finishes.",
    )
    parser.add_argument("--record", default=None, help="Optional video output path.")
    parser.add_argument(
        "--output",
        default=None,
        help="NPZ output path. Defaults to outputs/logs/<controller>_<scenario>_<timestamp>.npz.",
    )
    parser.add_argument(
        "--plot-output",
        default=None,
        help="Optional plot path. Defaults to outputs/<controller>_<scenario>_<timestamp>.png.",
    )
    parser.add_argument("--no-plot", action="store_true", help="Do not create a plot after saving the npz log.")
    parser.add_argument("--model", default="models/wheel_leg.xml")
    parser.add_argument("--v-ref", type=float, default=2.0)
    parser.add_argument(
        "--settle-time",
        type=float,
        default=0.2,
        help="Run a zero-speed hidden settling phase before logging/rendering.",
    )
    parser.add_argument(
        "--command-ramp",
        type=float,
        default=4.0,
        help="Ramp velocity command from 0 to --v-ref over this many seconds.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    output_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = args.output or str(
        Path("outputs") / "logs" / f"{args.controller}_{args.scenario}_{output_stamp}.npz"
    )
    config = load_config(args.config)
    config_controller_type = config.get("controller", {}).get("type", args.controller)
    if config_controller_type != args.controller:
        print(
            f"Warning: CLI controller '{args.controller}' differs from config type "
            f"'{config_controller_type}'. Using CLI selection."
        )

    env = WheelLegEnv(
        model_path=args.model,
        scenario=args.scenario,
        render=args.render,
        record_path=args.record,
        dt=args.dt,
        duration=args.duration,
    )
    controller = make_controller(args.controller, config)
    logger = DataLogger(controller_type=args.controller, scenario=args.scenario)

    close_env = True
    try:
        state = env.reset()
        controller.reset()
        body_height_ref = config.get("controller", {}).get("body_height_ref", 0.75)
        command = Command(v_ref=0.0, x_ref=state.x, body_height_ref=body_height_ref)
        env.command = command

        settle_steps = int(np.ceil(max(args.settle_time, 0.0) / args.dt))
        for _ in range(settle_steps):
            state = env.get_state()
            env.apply_disturbance(0.0)
            env_info = env.get_env_info()
            controller.update_command(command, args.dt)
            control = controller.compute_control(state, command, env_info, args.dt)
            env.step(control)

        state = env.get_state()
        command.v_ref = 0.0
        command.x_ref = state.x
        env.data.time = 0.0
        env.frames = []

        n_steps = int(np.ceil(args.duration / args.dt))
        wall_start = time.perf_counter()
        for _ in tqdm(range(n_steps), desc=f"{args.controller}:{args.scenario}"):
            state = env.get_state()
            if args.command_ramp > 0.0:
                command.v_ref = args.v_ref * min(1.0, state.t / args.command_ramp)
            else:
                command.v_ref = args.v_ref
            force_x = get_disturbance_force(state.t, args.scenario)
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
                print("Simulation stopped because a non-finite state was detected.")
                break

        if args.render and args.keep_viewer_open:
            print("Simulation finished. Close the MuJoCo viewer window to exit.")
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
            "config_path": args.config,
            "eval_timestamp": timestamp,
            "plot_controller": args.controller,
        },
    )
    print(f"Saved log to {Path(output_path)}")
    if not args.no_plot:
        plot_output = args.plot_output or str(
            Path("outputs") / f"{args.controller}_{args.scenario}_{output_stamp}.png"
        )
        plot_results(output_path, plot_output)
    os.sys.stdout.flush()
    os.sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
