import numpy as np

from .controller_base import BaseController
from .state import Command, ControlOutput, EnvInfo, RobotState


def _clip(value: float, limit: float) -> float:
    return float(np.clip(value, -abs(limit), abs(limit)))


class ClassicController(BaseController):
    def __init__(self, config: dict):
        super().__init__(config)
        self.params = config.get("controller", config)

    def update_command(self, command: Command, dt: float):
        command.x_ref += command.v_ref * dt

    def compute_control(
        self,
        state: RobotState,
        command: Command,
        env_info: EnvInfo,
        dt: float,
    ) -> ControlOutput:
        p = self.params
        #轮子扭矩
        fx_cmd = (
            -p["Kx"] * (state.x - command.x_ref)
            - p["Kv"] * (state.vx - command.v_ref)
            - p["Ktheta"] * state.theta
            - p["Komega"] * state.theta_dot
        )
        tau_wheel = p.get("wheel_sign", 1.0) * p["wheel_radius"] * fx_cmd
        tau_wheel = _clip(tau_wheel, p["tau_wheel_limit"])
        #躯干姿态稳定，让pitch角往0压
        tau_hip_body = (
            -p["Kp_body"] * state.theta
            - p["Kd_body"] * state.theta_dot
        )
        tau_hip_body = p.get("hip_sign", 1.0) * tau_hip_body

        #计算垂直支撑力
        height_error = state.z - env_info.ground_z - command.body_height_ref
        leg_force_z = (
            p.get("body_mass", 51.1) * p.get("gravity", 9.81)
            - p["Kp_height"] * height_error
            - p["Kd_height"] * state.vz
        )
        leg_force_z = float(
            np.clip(
                leg_force_z,
                p.get("min_leg_force_z", 0.0),
                p.get("max_leg_force_z", 900.0),
            )
        )
        #将竖直力映射到各关节力矩中，计算髋和膝关节各要发多少力
        qh = state.theta + state.q_hip
        qk = state.q_knee
        l1 = p.get("thigh_length", 0.5)
        l2 = p.get("shank_length", 0.5)
        dz_dqh = l1 * np.sin(qh) + l2 * np.sin(qh + qk)
        dz_dqk = l2 * np.sin(qh + qk)

        # The actuator pushes the wheel downward against the ground; the ground
        # reaction then supports the body through the leg.
        foot_force_z = -p.get("leg_force_sign", 1.0) * leg_force_z
        tau_hip_leg = dz_dqh * foot_force_z
        tau_knee_leg = dz_dqk * foot_force_z

        #关节姿态维持，把髋和膝关节拉向参考角度
        q_knee_ref = p["q_knee_ref"]
        q_hip_ref = p.get("q_hip_ref", 1.1)
        tau_hip_posture = (
            -p.get("Kp_hip", 0.0) * (state.q_hip - q_hip_ref)
            - p.get("Kd_hip", 0.0) * state.qd_hip
        )
        tau_knee_posture = (
            -p["Kp_knee"] * (state.q_knee - q_knee_ref)
            - p["Kd_knee"] * state.qd_knee
        )
        tau_knee = tau_knee_leg + p.get("knee_sign", 1.0) * tau_knee_posture
        tau_hip = tau_hip_leg + tau_hip_body + tau_hip_posture

        tau_hip = _clip(tau_hip, p["tau_hip_limit"])
        tau_knee = _clip(tau_knee, p["tau_knee_limit"])

        return ControlOutput(
            tau_wheel=tau_wheel,
            tau_knee=tau_knee,
            tau_hip=tau_hip,
            extra_info={
                "fx_cmd": float(fx_cmd),
                "height_error": float(height_error),
                "leg_force_z": float(leg_force_z),
                "tau_hip_leg": float(tau_hip_leg),
                "tau_knee_leg": float(tau_knee_leg),
                "x_ref": float(command.x_ref),
            },
        )
