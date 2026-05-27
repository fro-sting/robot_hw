from dataclasses import dataclass, field
from typing import Dict


@dataclass
class RobotState:
    t: float
    x: float
    z: float
    vx: float
    vz: float
    theta: float
    theta_dot: float
    q_hip: float
    q_knee: float
    q_wheel: float
    qd_hip: float
    qd_knee: float
    qd_wheel: float
    body_height: float
    wheel_contact: bool


@dataclass
class Command:
    v_ref: float
    x_ref: float
    body_height_ref: float


@dataclass
class EnvInfo:
    ground_z: float
    ground_slope: float
    disturbance_force_x: float
    scenario: str


@dataclass
class ControlOutput:
    tau_wheel: float
    tau_knee: float
    tau_hip: float
    extra_info: Dict = field(default_factory=dict)
