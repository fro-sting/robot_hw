# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Language

使用中文回答。

## Project Overview

Planar wheel-leg robot simulation in MuJooco. A torso + two-link leg (thigh/shank) + wheel moves over flat or sinusoidal terrain while maintaining balance and tracking a forward-velocity command. Three controller slots exist (`classic`, `mpc`, `rl`); only `classic` is fully implemented. MPC and RL are runnable placeholders that delegate to the classic controller.

## Commands

```bash
# Activate environment (use this exact pattern — conda needs shell init in non-interactive shells)
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco
pip install -r requirements.txt

# Run simulations (all scenarios)
python -m src.run_sim --controller classic --config configs/classic.yaml --scenario flat --duration 12 --output outputs/classic_flat.npz
python -m src.run_sim --controller classic --config configs/classic.yaml --scenario push --duration 10 --output outputs/classic_push.npz
python -m src.run_sim --controller classic --config configs/classic.yaml --scenario terrain --duration 12 --output outputs/classic_terrain.npz
python -m src.run_sim --controller classic --config configs/classic.yaml --scenario combined --duration 15 --output outputs/classic_combined.npz

# With rendering
python -m src.run_sim --controller classic --config configs/classic.yaml --scenario flat --duration 5 --render

# Recording video
python -m src.run_sim ... --record outputs/video.mp4

# Key CLI flags: --v-ref (target speed), --settle-time, --command-ramp, --render-speed, --keep-viewer-open, --no-realtime

# Plot results
python -m src.plot_results --input outputs/classic_flat.npz --save outputs/classic_flat.png
```

## Architecture

All components communicate through four shared dataclasses defined in `src/state.py`:
- **`RobotState`** — full kinematic state (positions, velocities, body height, wheel contact)
- **`Command`** — desired velocity, position reference, body height reference
- **`EnvInfo`** — ground height/slope at current x, disturbance force, scenario name
- **`ControlOutput`** — three joint torques (wheel, knee, hip) plus optional `extra_info` dict

### Controller hierarchy

```
BaseController (controller_base.py)
├── ClassicController (controller_classic.py)   ← fully implemented
├── MPCController (controller_mpc.py)           ← finite-horizon LQR via Riccati recursion
└── RLController (controller_rl.py)             ← fallback to classic, has gym interface
```

`controller_factory.py` exports `make_controller(type, config)` which returns a `BaseController`.

### Classic controller logic (`controller_classic.py`)

1. **Forward force** from position + velocity PD (`Kx`, `Kv`), plus pitch damping (`Ktheta`, `Komega`)
2. **Wheel torque** = `wheel_radius × Fx_cmd`, clipped
3. **Pitch stabilization** via hip PD (`Kp_body`, `Kd_body`)
4. **Body height support** via leg Jacobian: computes `leg_force_z` from height error PD, maps it to hip/knee torques using `dz/dq_hip`, `dz/dq_knee`
5. **Posture PD** at hip and knee to hold reference joint angles
6. All torque channels have configurable signs and saturation limits

### Main loop (`run_sim.py`)

1. Settle phase: zero-speed simulation for `--settle-time` seconds (no rendering)
2. Main phase: each step reads state, updates command (with optional ramp), applies disturbance, calls `controller.compute_control()`, logs, steps physics
3. Disturbances defined in `disturbance.py`: `push` scenario applies ±100N at t=3s and t=6s; `combined` at t=4s and t=8s

### Environment (`env.py`)

- Wraps MuJooco `MjModel`/`MjData`
- `scenario` selects flat vs. hfield terrain (`"terrain"` or `"combined"` inject terrain XML at model load time)
- `WheelLegEnv.step()` applies control torques then calls `mj_step`
- Gymnasium-compatible `reset_gym()`/`step_gym()` methods for RL training
- `_ground_height(x)` / `_ground_slope(x)` dispatch to `terrain_hfield.py` or return 0

### Terrain (`terrain_hfield.py`)

Generates a MuJooco hfield from `0.03*sin(2πx/1.5) + 0.015*sin(2πx/0.5)`. Exports `ground_height(x)` and `ground_slope(x)` (finite-difference). `generate_hfield_xml()` returns XML snippets injected into the model at runtime.

### Config files

Each controller reads a YAML config (`configs/<type>.yaml`). The controller params are under a `controller:` key. `classic.yaml` contains all gains, limits, and sign flips. `mpc.yaml` and `rl.yaml` contain skeleton params plus `fallback: classic`.

### Model (`models/wheel_leg.xml`)

Planar robot (x-z plane, pitch around y):
- Root: slide-x, slide-z, hinge-pitch (all unactuated; pitch has passive stiffness/damping)
- Hip → knee → wheel chain (all hinge, all actuated)
- Torso mass 50 kg, thigh/shank 0.5 m each, wheel radius 0.1 m
- Actuators: `wheel_motor` (±120 Nm), `knee_motor` (±300 Nm), `hip_motor` (±300 Nm)
- Vertical support comes from leg Jacobian forces, not `root_z` stiffness

### Data pipeline

`logger.py` logs every timestep as dicts of state + command + env_info + control fields, then saves as `.npz` via `np.savez`. `plot_results.py` reads the `.npz`, produces an 8-panel matplotlib figure with velocity, pitch, height, torques, disturbance, tracking errors, and summary metrics.
