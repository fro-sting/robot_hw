import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

from .disturbance import get_disturbance_force
from .ppo import PPOTrainer
from .rl_task import ACTION_DIM, OBS_DIM, WheelLegRLTask, build_observation
from .state import ControlOutput
from .vec_env import SubprocVecTask


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO policy for wheel-leg control.")
    parser.add_argument("--config", default="configs/rl.yaml")
    parser.add_argument("--scenario", choices=["flat", "push", "terrain", "combined"], default=None)
    parser.add_argument("--model", default="models/wheel_leg.xml")
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--log", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    return parser.parse_args()


def append_log(path: str, row: dict):
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    file_exists = Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def collect_teacher_dataset(task: WheelLegRLTask, trainer: PPOTrainer, steps: int):
    obs_list = []
    action_list = []
    obs = task.reset()
    for _ in tqdm(range(int(steps)), desc="bc:teacher"):
        state = task.env.get_state()
        force_x = get_disturbance_force(state.t, task.scenario)
        task.env.apply_disturbance(force_x)
        task._update_command(state.t)
        env_info = task.env.get_env_info()
        teacher = task.stabilizer.compute_control(
            state,
            task.command,
            env_info,
            task.dt,
        )
        action = np.clip(
            np.array(
                [teacher.tau_wheel, teacher.tau_knee, teacher.tau_hip],
                dtype=np.float32,
            )
            / task.torque_limits,
            -1.0,
            1.0,
        )
        trainer.obs_rms.update(obs)
        obs_list.append(trainer.obs_rms.normalize(obs))
        action_list.append(action)
        control = ControlOutput(
            tau_wheel=float(teacher.tau_wheel),
            tau_knee=float(teacher.tau_knee),
            tau_hip=float(teacher.tau_hip),
        )
        state = task.env.step(control)
        obs = build_observation(state, task.command, task.env.get_env_info())
        task.step_count += 1
        if task._terminated(state) or task.step_count >= task.max_steps:
            obs = task.reset()
    return np.asarray(obs_list, dtype=np.float32), np.asarray(action_list, dtype=np.float32)


def main():
    args = parse_args()
    config = load_config(args.config)
    ppo_cfg = config.get("ppo", {})
    task_cfg = config.get("task", {})
    scenario = args.scenario or task_cfg.get("scenario", "flat")
    dt = float(args.dt or task_cfg.get("dt", 0.002))
    duration = float(args.duration or task_cfg.get("duration", 8.0))
    total_steps = int(args.total_steps or ppo_cfg.get("total_steps", 100000))
    rollout_steps = int(ppo_cfg.get("rollout_steps", 2048))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or f"outputs/checkpoints/rl_{scenario}_{timestamp}.pt"
    log_path = args.log or f"outputs/logs/rl_train_{scenario}_{timestamp}.csv"
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    num_envs = int(args.num_envs or ppo_cfg.get("num_envs", 1))
    if num_envs < 1:
        raise ValueError("--num-envs must be >= 1")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    task = None
    vec_task = None
    if num_envs == 1:
        task = WheelLegRLTask(
            config=config,
            model_path=args.model,
            scenario=scenario,
            dt=dt,
            duration=duration,
            seed=args.seed,
        )
    else:
        vec_task = SubprocVecTask(
            num_envs=num_envs,
            config=config,
            model_path=args.model,
            scenario=scenario,
            dt=dt,
            duration=duration,
            seed=args.seed,
        )
    trainer = PPOTrainer(OBS_DIM, ACTION_DIM, config=config, seed=args.seed, device=device)

    bc_steps = int(ppo_cfg.get("bc_pretrain_steps", 0))
    if bc_steps > 0:
        if task is None:
            bc_task = WheelLegRLTask(
                config=config,
                model_path=args.model,
                scenario=scenario,
                dt=dt,
                duration=duration,
                seed=args.seed,
            )
        else:
            bc_task = task
        obs_bc, actions_bc = collect_teacher_dataset(bc_task, trainer, bc_steps)
        bc_losses = trainer.behavior_clone(
            obs_bc,
            actions_bc,
            train_epochs=int(ppo_cfg.get("bc_train_epochs", 8)),
            batch_size=int(ppo_cfg.get("bc_batch_size", 256)),
        )
        print(
            "Behavior cloning pretrain loss: "
            f"{float(np.mean(bc_losses)):.6f}" if bc_losses else "Behavior cloning skipped."
        )
        trainer.save(output, {"steps": 0, "scenario": scenario, "seed": args.seed, "bc_pretrain_steps": bc_steps})
        if task is None:
            bc_task.close()

    steps_done = 0
    best_mean_return = -np.inf
    progress = tqdm(total=total_steps, desc=f"ppo:{scenario}")
    try:
        while steps_done < total_steps:
            steps_this_iter = min(rollout_steps, total_steps - steps_done)
            if vec_task is None:
                buffer, episode_returns, episode_lengths = trainer.collect_rollout(task, steps_this_iter)
                collected_steps = steps_this_iter
            else:
                buffer, episode_returns, episode_lengths, collected_steps = trainer.collect_rollout_vec(
                    vec_task,
                    steps_this_iter,
                )
            losses = trainer.update(buffer)
            steps_done += collected_steps
            progress.update(min(collected_steps, total_steps - progress.n))

            mean_return = float(np.mean(episode_returns)) if episode_returns else float("nan")
            mean_length = float(np.mean(episode_lengths)) if episode_lengths else float("nan")
            mean_loss = float(np.mean([loss["loss"] for loss in losses])) if losses else float("nan")
            row = {
                "steps": steps_done,
                "scenario": scenario,
                "num_envs": num_envs,
                "mean_return": mean_return,
                "mean_length": mean_length,
                "mean_loss": mean_loss,
            }
            append_log(log_path, row)
            progress.set_postfix(
                mean_return=f"{mean_return:.3f}" if np.isfinite(mean_return) else "nan",
                loss=f"{mean_loss:.3f}" if np.isfinite(mean_loss) else "nan",
            )

            save_extra = {
                "steps": steps_done,
                "scenario": scenario,
                "seed": args.seed,
                "num_envs": num_envs,
            }
            trainer.save(output, save_extra)
            if np.isfinite(mean_return) and mean_return > best_mean_return:
                best_mean_return = mean_return
                best_path = str(Path(output).with_name(Path(output).stem + "_best.pt"))
                trainer.save(best_path, save_extra | {"best_mean_return": best_mean_return})
    finally:
        progress.close()
        if task is not None:
            task.close()
        if vec_task is not None:
            vec_task.close()

    print(f"Saved PPO checkpoint to {output}")
    if log_path:
        print(f"Saved training log to {log_path}")


if __name__ == "__main__":
    main()
