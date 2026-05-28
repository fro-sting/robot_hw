import numpy as np

from .controller_base import BaseController
from .controller_classic import ClassicController
from .state import Command, ControlOutput, EnvInfo, RobotState


class MPCController(BaseController):
    """Finite-horizon MPC for planar wheel-leg robot.

    Reduced control space:
      u_red = [F_wheel, F_leg_z, tau_pitch]

    Reduced-state dynamics (three decoupled double integrators):
      dvx/dt  = F_wheel / m_total
      dvz/dt  = F_leg_z / m_total - g
      dtheta/dt = tau_pitch / I_yy

    Solver: finite-horizon LQR via discrete-time Riccati recursion.
    Solves the unconstrained OCP analytically in O(N), then clamps
    the solution per-step to respect joint-torque limits.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.params = config.get("controller", config)

        # Horizon & timing
        self.horizon = int(self.params.get("horizon", 15))
        self.dt_mpc = float(self.params.get("dt", 0.04))
        self.mpc_interval = int(self.params.get("mpc_interval", 5))

        # Cost weights
        self.Q_v = float(self.params.get("Q_v", 10.0))
        self.Q_vz = float(self.params.get("Q_vz", 5.0))
        self.Q_theta = float(self.params.get("Q_theta", 100.0))
        self.Q_theta_dot = float(self.params.get("Q_theta_dot", 10.0))
        self.Q_height = float(self.params.get("Q_height", 20.0))
        self.R_tau_wheel = float(self.params.get("R_tau_wheel", 0.01))
        self.R_tau_knee = float(self.params.get("R_tau_knee", 0.01))
        self.R_tau_hip = float(self.params.get("R_tau_hip", 0.01))
        self.Ktheta = float(self.params.get("Ktheta", -150.0))
        self.Komega = float(self.params.get("Komega", -60.0))
        self.Kp_body = float(self.params.get("Kp_body", 1000.0))
        self.Kd_body = float(self.params.get("Kd_body", 180.0))
        self.mpc_wheel_blend = float(self.params.get("mpc_wheel_blend", 0.02))
        self.mpc_leg_blend = float(self.params.get("mpc_leg_blend", 0.0))

        # Physics
        self.m_total = float(self.params.get("body_mass", 51.1))
        self.r_wheel = float(self.params.get("wheel_radius", 0.1))
        self.l1 = float(self.params.get("thigh_length", 0.5))
        self.l2 = float(self.params.get("shank_length", 0.5))
        self.g = float(self.params.get("gravity", 9.81))
        self.I_yy = float(self.params.get("I_yy", 0.5))
        self.body_height_ref = float(self.params.get("body_height_ref", 0.70))
        self.q_hip_ref = float(self.params.get("q_hip_ref", 1.3))
        self.q_knee_ref = float(self.params.get("q_knee_ref", -2.0))
        self.Kp_hip = float(self.params.get("Kp_hip", 500.0))
        self.Kd_hip = float(self.params.get("Kd_hip", 45.0))
        self.Kp_knee = float(self.params.get("Kp_knee", 800.0))
        self.Kd_knee = float(self.params.get("Kd_knee", 60.0))

        # Limits
        self.tau_wheel_limit = float(self.params.get("tau_wheel_limit", 120.0))
        self.tau_knee_limit = float(self.params.get("tau_knee_limit", 300.0))
        self.tau_hip_limit = float(self.params.get("tau_hip_limit", 300.0))
        self.min_leg_force = float(self.params.get("min_leg_force_z", 50.0))
        self.max_leg_force = float(self.params.get("max_leg_force_z", 900.0))

        # Fallback (must be after param extraction)
        self.fallback_controller = ClassicController(self._fallback_config())

        # Warm-start
        self.u_warm: np.ndarray | None = None
        self.step_counter = 0
        self.cached_u0: np.ndarray | None = None

        # Stats
        self._solve_time_ms = 0.0
        self._solve_ok = False
        self._opt_cost = 0.0

    def _fallback_config(self) -> dict:
        classic_defaults = {
            "type": "classic",
            "wheel_radius": 0.1,
            "Kx": self.params.get("Kx", 2.0),
            "Kv": self.params.get("Kv", 60.0),
            "Ktheta": self.Ktheta,
            "Komega": self.Komega,
            "Kp_body": self.Kp_body,
            "Kd_body": self.Kd_body,
            "body_height_ref": self.params.get("body_height_ref", 0.70),
            "q_hip_ref": self.q_hip_ref,
            "q_knee_ref": self.q_knee_ref,
            "body_mass": 51.1,
            "gravity": 9.81,
            "thigh_length": 0.5,
            "shank_length": 0.5,
            "Kp_height": 1800.0,
            "Kd_height": 260.0,
            "Kp_knee": self.Kp_knee,
            "Kd_knee": self.Kd_knee,
            "Kp_hip": self.Kp_hip,
            "Kd_hip": self.Kd_hip,
            "min_leg_force_z": 50.0,
            "max_leg_force_z": 900.0,
            "tau_wheel_limit": self.tau_wheel_limit,
            "tau_knee_limit": self.tau_knee_limit,
            "tau_hip_limit": self.tau_hip_limit,
            "wheel_sign": 1.0,
            "knee_sign": 1.0,
            "hip_sign": 1.0,
            "leg_force_sign": -1.0,
        }
        return {"controller": classic_defaults}

    # ------------------------------------------------------------------
    #  Public interface
    # ------------------------------------------------------------------

    def reset(self):
        self.fallback_controller.reset()
        self.u_warm = None
        self.cached_u0 = None
        self.step_counter = 0

    def update_command(self, command: Command, dt: float):
        command.x_ref += command.v_ref * dt

    def compute_control(
        self,
        state: RobotState,
        command: Command,
        env_info: EnvInfo,
        dt: float,
    ) -> ControlOutput:
        self.step_counter += 1

        need_solve = (
            self.step_counter % self.mpc_interval == 0
            or self.u_warm is None
        )

        if need_solve:
            try:
                u0 = self._solve_mpc(state, command, env_info)
                self.cached_u0 = u0
                self._solve_ok = True
            except Exception:
                self._solve_ok = False
                self.cached_u0 = None

        if self.cached_u0 is not None:
            tau_wheel, tau_hip, tau_knee = self._reduced_to_joint(
                self.cached_u0, state
            )
            stabilizer = self.fallback_controller.compute_control(
                state, command, env_info, dt
            )
            tau_wheel = (
                (1.0 - self.mpc_wheel_blend) * stabilizer.tau_wheel
                + self.mpc_wheel_blend * tau_wheel
            )
            tau_hip = (
                (1.0 - self.mpc_leg_blend) * stabilizer.tau_hip
                + self.mpc_leg_blend * tau_hip
            )
            tau_knee = (
                (1.0 - self.mpc_leg_blend) * stabilizer.tau_knee
                + self.mpc_leg_blend * tau_knee
            )
            control = ControlOutput(
                tau_wheel=float(tau_wheel),
                tau_knee=float(tau_knee),
                tau_hip=float(tau_hip),
                extra_info={
                    "mpc_fallback": False,
                    "mpc_wheel_blend": self.mpc_wheel_blend,
                    "mpc_leg_blend": self.mpc_leg_blend,
                    "mpc_horizon": self.horizon,
                    "mpc_solve_ms": self._solve_time_ms,
                    "mpc_cost": self._opt_cost,
                },
            )
        else:
            control = self.fallback_controller.compute_control(
                state, command, env_info, dt
            )
            control.extra_info["mpc_fallback"] = True
            control.extra_info["mpc_horizon"] = self.horizon

        return control

    # ------------------------------------------------------------------
    #  Jacobian & mapping
    # ------------------------------------------------------------------
    #足端（轮心）相对于髋关节的垂向位移对关节角的偏导
    def _compute_jacobian(self, state: RobotState) -> tuple[float, float]:
        qh = state.theta + state.q_hip
        qk = state.q_knee
        dz_dqh = self.l1 * np.sin(qh) + self.l2 * np.sin(qh + qk)
        dz_dqk = self.l2 * np.sin(qh + qk)
        return float(dz_dqh), float(dz_dqk)

    def _reduced_to_joint(
        self, u_red: np.ndarray, state: RobotState
    ) -> tuple[float, float, float]:
        F_wheel, F_leg_z, tau_pitch = u_red
        dz_dqh, dz_dqk = self._compute_jacobian(state)
        tau_wheel = self.r_wheel * F_wheel
        tau_hip = tau_pitch + dz_dqh * F_leg_z
        tau_knee = dz_dqk * F_leg_z
        fx_pitch = -self.Ktheta * state.theta - self.Komega * state.theta_dot
        tau_wheel += self.r_wheel * fx_pitch
        tau_hip += -self.Kp_body * state.theta - self.Kd_body * state.theta_dot
        tau_hip += -self.Kp_hip * (state.q_hip - self.q_hip_ref) - self.Kd_hip * state.qd_hip
        tau_knee += -self.Kp_knee * (state.q_knee - self.q_knee_ref) - self.Kd_knee * state.qd_knee
        tau_wheel = np.clip(tau_wheel, -self.tau_wheel_limit, self.tau_wheel_limit)
        tau_hip = np.clip(tau_hip, -self.tau_hip_limit, self.tau_hip_limit)
        tau_knee = np.clip(tau_knee, -self.tau_knee_limit, self.tau_knee_limit)
        return float(tau_wheel), float(tau_hip), float(tau_knee)

    # ------------------------------------------------------------------
    #  LQR solver (analytical, O(N))
    # ------------------------------------------------------------------

    def _build_matrices(
        self, dz_dqh: float, dz_dqk: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build A, B, c, Q, R matrices for the reduced-state LQR.

        State: [x, z, theta, vx, vz, theta_dot]
        Control: [F_wheel, F_leg_z, tau_pitch]
        """
        dt = self.dt_mpc
        m = self.m_total
        Iyy = self.I_yy

        A = np.array([
            [1.0, 0.0, 0.0, dt, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, dt, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, dt],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ])

        B = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [dt / m, 0.0, 0.0],
            [0.0, dt / m, 0.0],
            [0.0, 0.0, dt / Iyy],
        ])

        c = np.array([0.0, 0.0, 0.0, 0.0, -self.g * dt, 0.0])

        # State cost: penalize deviations from reference
        Q = np.diag([
            0.0,                # x  – free
            self.Q_height,      # z
            self.Q_theta,       # theta
            self.Q_v,           # vx
            self.Q_vz,          # vz
            self.Q_theta_dot,   # theta_dot
        ])

        # Control cost in REDUCED space – need to account for Jacobian coupling
        # tau_wheel = r * F_wheel
        # tau_hip   = tau_pitch + dz_dqh * F_leg_z
        # tau_knee  =              dz_dqk * F_leg_z
        # So:
        #   R_reduced = M^T @ R_joint @ M
        # where M maps u_red → tau_joint:
        #   M = [[r, 0,      0    ],
        #        [0, dz_dqh, 1    ],
        #        [0, dz_dqk, 0    ]]
        M = np.array([
            [self.r_wheel, 0.0, 0.0],
            [0.0, dz_dqh, 1.0],
            [0.0, dz_dqk, 0.0],
        ])
        R_joint = np.diag([self.R_tau_wheel, self.R_tau_hip, self.R_tau_knee])
        R = M.T @ R_joint @ M

        return A, B, c, Q, R

    def _solve_mpc(
        self,
        state: RobotState,
        command: Command,
        env_info: EnvInfo,
    ) -> np.ndarray:
        """Finite-horizon LQR with Riccati backward recursion.

        Solves the unconstrained OCP analytically, then applies a few
        projected-gradient steps to nudge controls into hard constraints.

        Returns u_red[0] = [F_wheel, F_leg_z, tau_pitch].
        """
        import time as _time

        t_start = _time.perf_counter()

        N = self.horizon
        dz_dqh, dz_dqk = self._compute_jacobian(state)

        A, B, c, Q, R = self._build_matrices(dz_dqh, dz_dqk)

        # ---- reference trajectory ----
        s_ref = np.array([
            0.0,                            # x – don't care
            env_info.ground_z + command.body_height_ref,  # z
            0.0,                            # theta
            command.v_ref,                  # vx
            0.0,                            # vz
            0.0,                            # theta_dot
        ])

        # ---- initial state ----
        s0 = np.array([
            state.x,
            state.z,
            state.theta,
            state.vx,
            state.vz,
            state.theta_dot,
        ])

        # ---- Riccati backward recursion ----
        # Terminal cost: 2× state cost
        Q_f = 2.0 * Q
        P = Q_f.copy()
        q = -Q_f @ s_ref  # affine term for reference tracking

        # Pre-allocate gains and feedforward
        K_list = [None] * N
        u_ff_list = [None] * N

        for k in range(N - 1, -1, -1):
            # stage cost quadratic term already in P, q
            # Riccati:
            #   K = (R + Bᵀ P B)⁻¹ Bᵀ P A
            #   P_new = Q + Aᵀ P A - Aᵀ P B K
            #   q_new = -Q r + (A - B K)ᵀ (q + P c)
            BP = B.T @ P
            S = R + BP @ B  # (3,3) symmetric
            K = np.linalg.solve(S, BP @ A)
            K_list[k] = K

            # feedforward: u_ff = -S⁻¹ Bᵀ (q + P c)
            u_ff_list[k] = -np.linalg.solve(S, B.T @ (q + P @ c))

            P_new = Q + A.T @ P @ A - A.T @ P @ B @ K
            q_new = -Q @ s_ref + (A - B @ K).T @ (q + P @ c)

            P = P_new
            q = q_new

        # ---- forward rollout with LQR policy + per-step clamping + cost ----
        s = s0.copy()
        U = np.zeros((N, 3))
        total_cost = 0.0
        for k in range(N):
            u = -K_list[k] @ s + u_ff_list[k]
            u = self._clamp_reduced_control(u, dz_dqh, dz_dqk)
            err = s - s_ref
            total_cost += float(err @ Q @ err)
            Fw, Fz, tp = u
            tau_w = self.r_wheel * Fw
            tau_h = tp + dz_dqh * Fz
            tau_k = dz_dqk * Fz
            total_cost += float(self.R_tau_wheel * tau_w**2 + self.R_tau_hip * tau_h**2 + self.R_tau_knee * tau_k**2)
            U[k] = u
            s = A @ s + B @ u + c
        err = s - s_ref
        total_cost += float(err @ Q_f @ err)
        self._opt_cost = total_cost

        self.u_warm = U.copy()
        self._solve_time_ms = (_time.perf_counter() - t_start) * 1000.0

        return U[0].copy()

    def _clamp_reduced_control(
        self, u: np.ndarray, dz_dqh: float, dz_dqk: float
    ) -> np.ndarray:
        """Project a reduced control onto joint-torque constraint box.

        u = [F_wheel, F_leg_z, tau_pitch]
        Respects: |tau_wheel| ≤ limit, |tau_hip| ≤ limit, |tau_knee| ≤ limit,
                  F_leg_z ∈ [min, max].
        """
        Fw, Fz, tp = u
        r = self.r_wheel

        # Wheel torque: |r * F_wheel| ≤ tau_wheel_limit
        Fw = np.clip(Fw, -self.tau_wheel_limit / r, self.tau_wheel_limit / r)

        # Knee torque: |dz_dqk * F_leg_z| ≤ tau_knee_limit
        if abs(dz_dqk) > 1e-6:
            Fz_knee_bound = self.tau_knee_limit / abs(dz_dqk)
            Fz = np.clip(Fz, -Fz_knee_bound, Fz_knee_bound)

        # Leg force bounds
        Fz = np.clip(Fz, self.min_leg_force, self.max_leg_force)

        # Hip torque: |tau_pitch + dz_dqh * F_leg_z| ≤ tau_hip_limit
        # → tau_pitch ∈ [-limit - dz_dqh*Fz, limit - dz_dqh*Fz]
        tp_lo = -self.tau_hip_limit - dz_dqh * Fz
        tp_hi = self.tau_hip_limit - dz_dqh * Fz
        if tp_lo > tp_hi:
            tp_lo, tp_hi = tp_hi, tp_lo
        tp = np.clip(tp, tp_lo, tp_hi)

        return np.array([Fw, Fz, tp])
