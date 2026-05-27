from dataclasses import dataclass
from typing import Optional

import numpy as np

from .disturbance import get_disturbance_force
from .env import WheelLegEnv
from .state import Command, ControlOutput


OBS_DIM = 18
ACTION_DIM = 3


@dataclass
class RLStepResult:
    obs: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: dict


def build_observation(state, command: Command, env_info) -> np.ndarray:
    return np.array(
        [
            state.x,
            state.z,
            state.vx,
            state.vz,
            state.theta,
            state.theta_dot,
            state.q_hip,
            state.q_knee,
            state.q_wheel,
            state.qd_hip,
            state.qd_knee,
            state.qd_wheel,
            command.v_ref,
            command.x_ref,
            command.body_height_ref,
            env_info.ground_z,
            env_info.ground_slope,
            env_info.disturbance_force_x,
        ],
        dtype=np.float32,
    )


class WheelLegRLTask:
    def __init__(
        self,
        config: dict,
        model_path: str,
        scenario: str,
        dt: float = 0.002,
        duration: Optional[float] = None,
        seed: Optional[int] = None,
        render: bool = False,
        record_path: Optional[str] = None,
    ):
        self.config = config
        self.controller_cfg = config.get("controller", {})
        self.task_cfg = config.get("task", {})
        self.reward_cfg = config.get("reward", {})
        self.rng = np.random.default_rng(seed)

        self.dt = float(dt)
        self.duration = float(duration or self.task_cfg.get("duration", 8.0))
        self.max_steps = int(np.ceil(self.duration / self.dt))
        self.scenario = scenario
        self.env = WheelLegEnv(
            model_path=model_path,
            scenario=scenario,
            render=render,
            record_path=record_path,
            dt=self.dt,
            duration=self.duration,
        )
        self.command = Command(
            v_ref=0.0,
            x_ref=0.0,
            body_height_ref=float(self.controller_cfg.get("body_height_ref", 0.86)),
        )
        self.target_v_ref = float(self.task_cfg.get("v_ref", 2.0))
        self.command_ramp = float(self.task_cfg.get("command_ramp", 4.0))
        self.step_count = 0

    @property
    def torque_limits(self) -> np.ndarray:
        return np.array(
            [
                self.controller_cfg.get("tau_wheel_limit", 120.0),
                self.controller_cfg.get("tau_knee_limit", 300.0),
                self.controller_cfg.get("tau_hip_limit", 300.0),
            ],
            dtype=np.float32,
        )

    def reset(self) -> np.ndarray:
        state = self.env.reset()
        self.step_count = 0
        self.command = Command(
            v_ref=0.0,
            x_ref=state.x,
            body_height_ref=float(self.controller_cfg.get("body_height_ref", 0.86)),
        )
        self.env.command = self.command
        return build_observation(state, self.command, self.env.get_env_info())

    def step(self, action) -> RLStepResult:
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        state_before = self.env.get_state()
        self._update_command(state_before.t)
        force_x = get_disturbance_force(state_before.t, self.scenario)
        self.env.apply_disturbance(force_x)

        torques = action * self.torque_limits
        control = ControlOutput(
            tau_wheel=float(torques[0]),
            tau_knee=float(torques[1]),
            tau_hip=float(torques[2]),
            extra_info={"rl_action": action.tolist()},
        )
        state = self.env.step(control)
        env_info = self.env.get_env_info()
        obs = build_observation(state, self.command, env_info)

        reward, reward_terms = self._reward(state, env_info, action)
        self.step_count += 1
        terminated = self._terminated(state)
        truncated = self.step_count >= self.max_steps
        info = {
            "state": state,
            "env_info": env_info,
            "command": self.command,
            "control": control,
            "reward_terms": reward_terms,
            "episode_step": self.step_count,
        }
        return RLStepResult(obs, float(reward), terminated, truncated, info)

    def close(self):
        self.env.close()

    def _update_command(self, t: float):
        if self.command_ramp > 0.0:
            self.command.v_ref = self.target_v_ref * min(1.0, t / self.command_ramp)
        else:
            self.command.v_ref = self.target_v_ref
        self.command.x_ref += self.command.v_ref * self.dt

    def _reward(self, state, env_info, action):
        speed_error = state.vx - self.command.v_ref
        height_error = state.body_height - self.command.body_height_ref
        torque_norm = float(np.linalg.norm(action))

        terms = {
            "alive": self.reward_cfg.get("alive", 0.05),
            "speed": -self.reward_cfg.get("speed_error", 1.0) * abs(speed_error),
            "pitch": -self.reward_cfg.get("pitch", 0.6) * abs(state.theta),
            "pitch_rate": -self.reward_cfg.get("pitch_rate", 0.1) * abs(state.theta_dot),
            "height": -self.reward_cfg.get("height_error", 1.0) * abs(height_error),
            "torque": -self.reward_cfg.get("torque", 0.001) * torque_norm,
        }
        reward = sum(terms.values())
        if self._terminated(state):
            penalty = float(self.reward_cfg.get("fall_penalty", 10.0))
            terms["fall_penalty"] = -penalty
            reward -= penalty
        return reward, terms

    def _terminated(self, state) -> bool:
        if not np.isfinite([state.x, state.z, state.theta, state.vx, state.vz]).all():
            return True
        max_abs_pitch = float(self.task_cfg.get("max_abs_pitch", 0.7))
        min_body_height = float(self.task_cfg.get("min_body_height", 0.35))
        return abs(state.theta) > max_abs_pitch or state.body_height < min_body_height
