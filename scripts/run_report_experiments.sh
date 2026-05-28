#!/usr/bin/env bash
set -euo pipefail

RL_CKPT="${RL_CKPT:-outputs/checkpoints/rl_ppo_best.pt}"
DURATION="${DURATION:-12}"
V_REF="${V_REF:-2.0}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="outputs/logs"
FIG_DIR="outputs/report_figures"

mkdir -p "$LOG_DIR" "$FIG_DIR"

run_sim_log() {
  local controller="$1"
  local scenario="$2"
  local config="$3"
  local output="$LOG_DIR/${controller}_${scenario}_report_${STAMP}.npz"

  python -m src.run_sim \
    --controller "$controller" \
    --config "$config" \
    --scenario "$scenario" \
    --duration "$DURATION" \
    --v-ref "$V_REF" \
    --output "$output" \
    --no-plot >&2
  echo "$output"
}

plot_one() {
  local input="$1"
  local name="$2"
  local title="$3"
  local terrain_flag="${4:-}"

  if [[ "$terrain_flag" == "terrain" ]]; then
    python -m src.plot_report \
      --input "$input" \
      --save "$FIG_DIR/${name}.png" \
      --title "$title" \
      --terrain-view
  else
    python -m src.plot_report \
      --input "$input" \
      --save "$FIG_DIR/${name}.png" \
      --title "$title"
  fi
}

classic_flat="$(run_sim_log classic flat configs/classic.yaml)"
mpc_flat="$(run_sim_log mpc flat configs/mpc.yaml)"
mpc_terrain="$(run_sim_log mpc terrain configs/mpc.yaml)"

plot_one "$classic_flat" "classic_flat" "Classic on flat"
plot_one "$mpc_flat" "mpc_flat" "MPC on flat"
plot_one "$mpc_terrain" "mpc_terrain" "MPC on terrain" terrain

summary_inputs=("$classic_flat" "$mpc_flat" "$mpc_terrain")

if [[ -f "$RL_CKPT" ]]; then
  rl_terrain="$LOG_DIR/rl_terrain_report_${STAMP}.npz"
  python -m src.eval_rl \
    --config configs/rl.yaml \
    --checkpoint "$RL_CKPT" \
    --scenario terrain \
    --duration "$DURATION" \
    --v-ref "$V_REF" \
    --output "$rl_terrain" \
    --no-plot
  plot_one "$rl_terrain" "rl_terrain" "RL on terrain" terrain
  summary_inputs+=("$rl_terrain")

  python -m src.plot_compare \
    --inputs "$rl_terrain" "$mpc_terrain" \
    --labels RL MPC \
    --save "$FIG_DIR/compare_terrain.png" \
    --title "RL vs MPC on terrain"
else
  echo "RL_CKPT not found: $RL_CKPT"
  echo "Skipping RL terrain and RL-vs-MPC terrain comparison."
fi

python -m src.plot_compare \
  --inputs "$classic_flat" "$mpc_flat" \
  --labels Classic MPC \
  --save "$FIG_DIR/compare_flat.png" \
  --title "Classic vs MPC on flat"

python -m src.summarize_results \
  "${summary_inputs[@]}" \
  --save outputs/summary.csv \
  --markdown outputs/summary.md

echo "Report logs: $LOG_DIR"
echo "Report figures: $FIG_DIR"
echo "Summary: outputs/summary.csv and outputs/summary.md"

# Optional extra experiments for the report:
# run_sim_log mpc combined configs/mpc.yaml
# run_sim_log classic push configs/classic.yaml
