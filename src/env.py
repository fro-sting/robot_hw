import gc
from pathlib import Path
import re
from typing import Optional

import mujoco
import numpy as np

from .state import Command, ControlOutput, EnvInfo, RobotState
from .terrain_hfield import generate_hfield_xml, ground_height, ground_slope


class WheelLegEnv:
    def __init__(
        self,
        model_path,
        scenario,
        render: bool = False,
        record_path: Optional[str] = None,
        dt: Optional[float] = None,
        duration: Optional[float] = None,
    ):
        self.model_path = str(model_path)
        self.scenario = scenario
        self.render_enabled = render
        self.record_path = record_path
        self.duration = duration
        self.use_hfield_terrain = scenario in ["terrain", "combined"]

        if self.use_hfield_terrain:
            self.model = mujoco.MjModel.from_xml_string(
                self._build_hfield_model_xml(self.model_path)
            )
        else:
            self.model = mujoco.MjModel.from_xml_path(self.model_path)
        if dt is not None:
            self.model.opt.timestep = dt
        self.data = mujoco.MjData(self.model)

        self._init_ids()
        self.viewer = None
        self.renderer = None
        self.frames = []
        self.last_control = ControlOutput(0.0, 0.0, 0.0)
        self.command = Command(v_ref=0.0, x_ref=0.0, body_height_ref=0.75)
        self.disturbance_force_x = 0.0
        self._terrain_marker_count = 0
        self._markers_initialized = False

        if self.render_enabled:
            import mujoco.viewer as mj_viewer

            self.viewer = mj_viewer.launch_passive(self.model, self.data)
            self._setup_camera()
            self._update_visual_markers()
        if self.record_path is not None:
            self.renderer = mujoco.Renderer(self.model, height=720, width=1280)

    def _build_hfield_model_xml(self, model_path: str) -> str:
        xml = Path(model_path).read_text()
        asset_xml, geom_xml, self.terrain_info = generate_hfield_xml(
            length=30.0,
            width=1.0,
            nx=801,
            ny=5,
            base_depth=0.08,
        )
        xml = xml.replace("</asset>", f"    {asset_xml}\n  </asset>", 1)
        xml = re.sub(
            r'\s*<geom name="ground" type="plane"[^>]*/>',
            f"\n    {geom_xml}",
            xml,
            count=1,
            flags=re.DOTALL,
        )
        return xml

    def _init_ids(self):
        self.joint_qpos = {
            name: int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)])
            for name in ["root_x", "root_z", "root_pitch", "hip", "knee", "wheel"]
        }
        self.joint_qvel = {
            name: int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)])
            for name in ["root_x", "root_z", "root_pitch", "hip", "knee", "wheel"]
        }
        self.actuator_ids = {
            name: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))
            for name in ["wheel_motor", "knee_motor", "hip_motor"]
        }
        self.body_ids = {
            "torso": int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")),
            "wheel": int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "wheel_body")),
        }
        self.geom_ids = {
            "ground": int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground")),
            "terrain": int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "terrain_geom")),
            "wheel": int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_geom")),
        }

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.joint_qpos["root_x"]] = 2.0 if self.use_hfield_terrain else 0.0
        # The torso body already has pos z=0.86 in the XML. A tiny negative
        # root_z offset starts the wheel in contact instead of free-falling
        # into contact during the hidden settling phase.
        self.data.qpos[self.joint_qpos["root_z"]] = -0.001
        self.data.qpos[self.joint_qpos["root_pitch"]] = 0.0
        self.data.qpos[self.joint_qpos["hip"]] = 1.30
        self.data.qpos[self.joint_qpos["knee"]] = -2.00
        self.data.qpos[self.joint_qpos["wheel"]] = 0.0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self.disturbance_force_x = 0.0
        self.frames = []
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def get_state(self) -> RobotState:
        x = float(self.data.xpos[self.body_ids["torso"], 0])
        z = float(self.data.xpos[self.body_ids["torso"], 2])
        ground_z = self._ground_height(x)
        return RobotState(
            t=float(self.data.time),
            x=x,
            z=z,
            vx=float(self.data.qvel[self.joint_qvel["root_x"]]),
            vz=float(self.data.qvel[self.joint_qvel["root_z"]]),
            theta=float(self.data.qpos[self.joint_qpos["root_pitch"]]),
            theta_dot=float(self.data.qvel[self.joint_qvel["root_pitch"]]),
            q_hip=float(self.data.qpos[self.joint_qpos["hip"]]),
            q_knee=float(self.data.qpos[self.joint_qpos["knee"]]),
            q_wheel=float(self.data.qpos[self.joint_qpos["wheel"]]),
            qd_hip=float(self.data.qvel[self.joint_qvel["hip"]]),
            qd_knee=float(self.data.qvel[self.joint_qvel["knee"]]),
            qd_wheel=float(self.data.qvel[self.joint_qvel["wheel"]]),
            body_height=float(z - ground_z),
            wheel_contact=self._wheel_contact(),
        )

    def _wheel_contact(self) -> bool:
        ground_id = self.geom_ids["ground"]
        terrain_id = self.geom_ids["terrain"]
        wheel_id = self.geom_ids["wheel"]
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if {contact.geom1, contact.geom2} == {ground_id, wheel_id}:
                return True
            if terrain_id >= 0 and {contact.geom1, contact.geom2} == {terrain_id, wheel_id}:
                return True
        return False

    def get_env_info(self) -> EnvInfo:
        state_x = float(self.data.xpos[self.body_ids["torso"], 0])
        return EnvInfo(
            ground_z=float(self._ground_height(state_x)),
            ground_slope=float(self._ground_slope(state_x)),
            disturbance_force_x=float(self.disturbance_force_x),
            scenario=self.scenario,
        )

    def _ground_height(self, x: float) -> float:
        if self.use_hfield_terrain:
            return ground_height(x)
        return 0.0

    def _ground_slope(self, x: float) -> float:
        if self.use_hfield_terrain:
            return ground_slope(x)
        return 0.0

    def apply_control(self, control: ControlOutput):
        self.last_control = control
        self.data.ctrl[self.actuator_ids["wheel_motor"]] = control.tau_wheel
        self.data.ctrl[self.actuator_ids["knee_motor"]] = control.tau_knee
        self.data.ctrl[self.actuator_ids["hip_motor"]] = control.tau_hip

    def apply_disturbance(self, force_x: float):
        self.disturbance_force_x = float(force_x)
        self.data.xfrc_applied[:] = 0.0
        self.data.xfrc_applied[self.body_ids["torso"], 0] = self.disturbance_force_x

    def step(self, control: ControlOutput):
        self.apply_control(control)
        mujoco.mj_step(self.model, self.data)
        if self.render_enabled or self.record_path is not None:
            self.render()
        return self.get_state()

    def render(self):
        if self.viewer is not None:
            self._update_visual_markers()
            self.viewer.sync()
        if self.renderer is not None:
            self.renderer.update_scene(self.data)
            self.frames.append(self.renderer.render())

    def _setup_camera(self):
        """Configure camera to side-view tracking mode following the robot."""
        cam = self.viewer.cam
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = self.body_ids["torso"]
        cam.lookat[:] = [0.0, 0.0, 0.86]
        cam.distance = 5.0
        cam.azimuth = 90.0
        cam.elevation = -18.0

    def _init_visual_markers(self):
        if self.viewer is None:
            return
        self._terrain_marker_count = 0
        self._markers_initialized = True

    def _update_visual_markers(self):
        if self.viewer is None:
            return
        if not self._markers_initialized:
            self._init_visual_markers()
        scn = self.viewer.user_scn
        scn.ngeom = 0
        if self.scenario in ["push", "combined"]:
            self._draw_disturbance_force_arrow()

    def _draw_disturbance_force_arrow(self):
        force_x = self.disturbance_force_x
        if abs(force_x) < 1e-6:
            return
        torso_pos = self.data.xpos[self.body_ids["torso"]].copy()
        direction = np.sign(force_x)
        force_scale = min(abs(force_x) / 260.0, 1.2)
        arrow_length = 0.55 + 0.25 * force_scale
        contact_offset = np.array([-direction * 0.24, -0.28, 0.18])
        contact_pos = torso_pos + contact_offset
        start_pos = contact_pos - np.array([direction * arrow_length, 0.0, 0.0])

        self._add_arrow_marker(
            start_pos,
            contact_pos,
            rgba=np.array([1.0, 0.02, 0.02, 1.0]),
            width=0.055,
        )
        self._add_box_marker(
            pos=contact_pos,
            size=np.array([0.055, 0.035, 0.055]),
            rgba=np.array([1.0, 0.75, 0.02, 1.0]),
        )

    def _add_box_marker(self, pos, size, rgba):
        scn = self.viewer.user_scn
        if scn.ngeom >= scn.maxgeom:
            return
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_BOX,
            size,
            pos,
            np.eye(3).reshape(-1),
            rgba,
        )
        scn.ngeom += 1

    def _add_arrow_marker(self, p0, p1, rgba, width):
        scn = self.viewer.user_scn
        if scn.ngeom >= scn.maxgeom:
            return
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_ARROW,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).reshape(-1),
            rgba,
        )
        mujoco.mjv_connector(
            geom,
            mujoco.mjtGeom.mjGEOM_ARROW,
            width,
            p0.astype(np.float64),
            p1.astype(np.float64),
        )
        scn.ngeom += 1

    def close(self):
        if self.record_path is not None and self.frames:
            import imageio

            Path(self.record_path).parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(self.record_path, self.frames, fps=int(round(1.0 / self.model.opt.timestep)))
            self.frames = []
        self.viewer = None
        self.renderer = None
        self.model = None
        self.data = None
        gc.collect()

    def viewer_is_running(self) -> bool:
        if self.viewer is None:
            return False
        return bool(self.viewer.is_running())

    def reset_gym(self):
        state = self.reset()
        obs = self._gym_observation(state, self.get_env_info())
        info = {"state": state, "env_info": self.get_env_info()}
        return obs, info

    def step_gym(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        control = ControlOutput(
            tau_wheel=float(action[0] * 120.0),
            tau_knee=float(action[1] * 300.0),
            tau_hip=float(action[2] * 300.0),
            extra_info={"gym_action": action.tolist()},
        )
        state = self.step(control)
        env_info = self.get_env_info()
        obs = self._gym_observation(state, env_info)
        height_error = state.z - env_info.ground_z - self.command.body_height_ref
        torque_norm = np.linalg.norm(
            [control.tau_wheel / 120.0, control.tau_knee / 300.0, control.tau_hip / 300.0]
        )
        reward = (
            -1.0 * abs(state.vx - self.command.v_ref)
            -0.5 * abs(state.theta)
            -0.1 * abs(state.theta_dot)
            -0.1 * abs(height_error)
            -0.001 * torque_norm
        )
        terminated = abs(state.theta) > 0.7 or state.z < 0.3
        truncated = bool(self.duration is not None and state.t >= self.duration)
        info = {"state": state, "env_info": env_info}
        return obs, float(reward), terminated, truncated, info

    def _gym_observation(self, state: RobotState, env_info: EnvInfo):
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
                self.command.v_ref,
                self.command.x_ref,
                self.command.body_height_ref,
                env_info.ground_z,
                env_info.ground_slope,
                env_info.disturbance_force_x,
            ],
            dtype=np.float32,
        )
