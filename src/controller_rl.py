from typing import Optional

import numpy as np
import torch

from .controller_base import BaseController
from .controller_classic import ClassicController
from .ppo import load_policy_checkpoint
from .rl_task import build_observation
from .state import Command, ControlOutput, EnvInfo, RobotState


class RLController(BaseController):
    def __init__(self, config: dict):
        super().__init__(config)
        self.params = config.get("controller", config)
        self.policy = None
        self.obs_rms = None
        self.device = torch.device(self.params.get("device", "cpu"))
        self.fallback_controller = ClassicController(self._fallback_config())
        checkpoint_path = self.params.get("checkpoint_path")
        if checkpoint_path:
            self.load_policy(checkpoint_path)

    def _fallback_config(self) -> dict:
        classic_defaults = {
            "type": "classic",
            "wheel_radius": 0.1,
            "Kx": 15.0,
            "Kv": 60.0,
            "Ktheta": 100.0,
            "Komega": 30.0,
            "Kp_body": 800.0,
            "Kd_body": 150.0,
            "body_height_ref": 0.86,
            "q_hip_ref": 1.1,
            "q_knee_ref": -1.7,
            "body_mass": 51.1,
            "gravity": 9.81,
            "thigh_length": 0.5,
            "shank_length": 0.5,
            "Kp_height": 1800.0,
            "Kd_height": 260.0,
            "Kp_knee": 80.0,
            "Kd_knee": 12.0,
            "Kp_hip": 180.0,
            "Kd_hip": 20.0,
            "min_leg_force_z": 50.0,
            "max_leg_force_z": 900.0,
            "tau_wheel_limit": self.params.get("tau_wheel_limit", 120.0),
            "tau_knee_limit": self.params.get("tau_knee_limit", 300.0),
            "tau_hip_limit": self.params.get("tau_hip_limit", 300.0),
            "wheel_sign": 1.0,
            "knee_sign": 1.0,
            "hip_sign": 1.0,
            "leg_force_sign": -1.0,
        }
        return {"controller": classic_defaults}

    def reset(self):
        self.fallback_controller.reset()

    def update_command(self, command: Command, dt: float):
        self.fallback_controller.update_command(command, dt)

    def build_observation(self, state: RobotState, command: Command, env_info: EnvInfo):
        return build_observation(state, command, env_info)

    def load_policy(self, checkpoint_path: str):
        self.policy, self.obs_rms, _ = load_policy_checkpoint(
            checkpoint_path,
            device=str(self.device),
        )

    def policy_forward(self, obs) -> Optional[np.ndarray]:
        if self.policy is None:
            return None
        obs = np.asarray(obs, dtype=np.float32)
        if self.obs_rms is not None:
            obs = self.obs_rms.normalize(obs)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.policy.act_deterministic(obs_t).squeeze(0).cpu().numpy()
        return np.clip(action, -1.0, 1.0)

    def compute_control(
        self,
        state: RobotState,
        command: Command,
        env_info: EnvInfo,
        dt: float,
    ) -> ControlOutput:
        obs = self.build_observation(state, command, env_info)
        action = self.policy_forward(obs)
        if action is None:
            control = self.fallback_controller.compute_control(state, command, env_info, dt)
            control.extra_info["rl_fallback"] = True
            return control

        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        return ControlOutput(
            tau_wheel=float(action[0] * self.params.get("tau_wheel_limit", 120.0)),
            tau_knee=float(action[1] * self.params.get("tau_knee_limit", 300.0)),
            tau_hip=float(action[2] * self.params.get("tau_hip_limit", 300.0)),
            extra_info={"rl_action": action.tolist(), "rl_fallback": False},
        )
