# Wheel-Leg Control MuJoCo

平面轮腿机器人 MuJoCo 仿真项目。机器人由 torso、两段腿和轮子组成，需要在平地、推力扰动、起伏地形和组合场景下保持姿态并跟踪前进速度。

控制器入口统一为：

- `classic`：经典反馈控制器
- `mpc`：MPC 控制器接口
- `rl`：手写 PPO + GAE 强化学习训练、评估和 checkpoint 推理

核心数据接口在 `src/state.py`：`RobotState`、`Command`、`EnvInfo`、`ControlOutput`。

## 环境

所有命令建议使用这个 conda 激活格式：

```bash
cd /path/to/wheel_leg_control_mujoco
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco
```

安装依赖：

```bash
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco && pip install -r requirements.txt
```

或重新创建环境：

```bash
conda env create -f environment.yml
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco
```

## 输出规则

默认输出已经按类型分目录和命名：

- 训练 checkpoint：`outputs/checkpoints/rl_<scenario>_<timestamp>.pt`
- 训练日志：`outputs/logs/rl_train_<scenario>_<timestamp>.csv`
- 仿真/评估数据：`outputs/logs/<controller>_<scenario>_<timestamp>.npz`
- 自动生成图片：`outputs/<controller>_<scenario>_<timestamp>.png`

`.npz` 里会保存 controller、scenario、config 路径、时间戳；RL 评估还会保存 checkpoint 路径。`eval_rl.py` 和 `run_sim.py` 保存 `.npz` 后会自动画图，除非加 `--no-plot`。

## 训练 RL

推荐先在 `flat` 场景训练。你的机器有 RTX 4060，可以先用 4 个 MuJoCo worker：

```bash
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco && python -m src.train_rl \
  --config configs/rl.yaml \
  --scenario flat \
  --total-steps 1000000 \
  --device cuda \
  --num-envs 4
```

如果 CPU 和内存压力不大，再试：

```bash
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco && python -m src.train_rl \
  --config configs/rl.yaml \
  --scenario flat \
  --total-steps 1000000 \
  --device cuda \
  --num-envs 8
```

如果你手动指定 `--output`，就会使用你给的文件名，不再自动加时间戳：

```bash
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco && python -m src.train_rl \
  --config configs/rl.yaml \
  --scenario flat \
  --total-steps 2048 \
  --output outputs/checkpoints/rl_test.pt
```

## 评估 RL

把 checkpoint 路径换成你实际训练出来的 `.pt`：

```bash
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco && python -m src.eval_rl \
  --config configs/rl.yaml \
  --checkpoint outputs/checkpoints/rl_flat_YYYYMMDD_HHMMSS.pt \
  --scenario flat \
  --duration 20
```

实时可视化：

```bash
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco && python -m src.eval_rl \
  --config configs/rl.yaml \
  --checkpoint outputs/checkpoints/rl_flat_YYYYMMDD_HHMMSS.pt \
  --scenario flat \
  --duration 20 \
  --render \
  --render-speed 0.5 \
  --keep-viewer-open
```

评估所有场景：

```bash
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco && python -m src.eval_rl \
  --config configs/rl.yaml \
  --checkpoint outputs/checkpoints/rl_flat_YYYYMMDD_HHMMSS.pt \
  --scenario all \
  --duration 20
```

## 跑 Classic / MPC / RL 仿真

`run_sim.py` 适合跑传统控制器，也可以跑 `rl` fallback 或配置里的 RL checkpoint。

Classic：

```bash
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco && python -m src.run_sim \
  --controller classic \
  --config configs/classic.yaml \
  --scenario flat \
  --duration 12
```

MPC：

```bash
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco && python -m src.run_sim \
  --controller mpc \
  --config configs/mpc.yaml \
  --scenario flat \
  --duration 12
```

RL 通过 `run_sim.py` 运行时，需要在 `configs/rl.yaml` 的 `controller.checkpoint_path` 填入 checkpoint；如果是 `null`，会 fallback 到 classic。

```bash
eval "$(conda shell.bash hook)" && conda activate wheel-leg-mujoco && python -m src.run_sim \
  --controller rl \
  --config configs/rl.yaml \
  --scenario flat \
  --duration 12
```

常用参数：

- `--scenario flat|push|terrain|combined`
- `--v-ref 2.0`
- `--duration 12`
- `--render`
- `--render-speed 0.5`
- `--keep-viewer-open`
- `--no-plot`
- `--plot-output outputs/custom_name.png`

## 报告图生成

单次实验的简洁报告图：

```bash
python -m src.plot_report \
  --input outputs/logs/mpc_terrain_YYYYMMDD_HHMMSS.npz \
  --save outputs/report_figures/mpc_terrain.png \
  --title "MPC on terrain" \
  --terrain-view
```

多个控制器横向对比：

```bash
python -m src.plot_compare \
  --inputs outputs/logs/rl_terrain_YYYYMMDD_HHMMSS.npz outputs/logs/mpc_terrain_YYYYMMDD_HHMMSS.npz \
  --labels RL MPC \
  --save outputs/report_figures/compare_terrain.png \
  --title "RL vs MPC on terrain"
```

把代表性 `.npz` 汇总成 CSV 和 Markdown 表：

```bash
python -m src.summarize_results outputs/logs/*.npz \
  --save outputs/summary.csv \
  --markdown outputs/summary.md
```

只跑少量代表性报告实验：

```bash
RL_CKPT=outputs/checkpoints/rl_ppo_best.pt scripts/run_report_experiments.sh
```

## 代码结构

- `models/wheel_leg.xml`：MuJoCo 机器人模型
- `src/env.py`：MuJoCo 环境封装
- `src/controller_classic.py`：经典反馈控制器
- `src/controller_mpc.py`：MPC 控制器
- `src/controller_rl.py`：RL checkpoint 推理和 classic fallback
- `src/rl_task.py`：RL 训练任务封装、observation、reward、termination
- `src/ppo.py`：手写 PPO、Actor-Critic、GAE、checkpoint 保存/加载
- `src/vec_env.py`：多进程 MuJoCo 并行采样
- `src/train_rl.py`：RL 训练入口
- `src/eval_rl.py`：RL 评估入口，自动保存 `.npz` 和 `.png`
- `src/plot_results.py`：从 `.npz` 画结果图

## 报告建议

建议展示这些图：

- `classic_flat`：经典控制的速度跟踪和 pitch
- `mpc_flat`：MPC 结果
- `rl_flat`：RL 训练后结果
- `push`：扰动恢复
- `terrain`：地形高度跟踪
- `combined`：地形加扰动下的扭矩和误差
