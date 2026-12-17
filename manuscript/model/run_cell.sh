#!/usr/bin/env bash
# One (participant-fold, stimulus-fold) cell of the 25-cell crossed design.
# Full corrected model: ADD and DELETE.
set -euo pipefail
p="$1"; s="$2"
data="${DATA:-data/sequences_clean.json}"
base="runs/cells/p${p}s${s}"
mkdir -p "$base"
rm -f "$base/DONE"
common=(--data "$data" --fold "$p" --stim-fold "$s" --split-unit cell)

python train.py "${common[@]}" --stage shared  --out "$base/shared"
python train.py "${common[@]}" --stage stop_f  --checkpoint "$base/shared/best.pt" --out "$base/stop_f"
python fit_stop_bias.py "${common[@]}" --checkpoint "$base/stop_f/best.pt" --out "$base/stop_bias.json"
python train.py "${common[@]}" --stage stop_a  --checkpoint "$base/stop_f/best.pt" --out "$base/stop_a"

python evaluate.py "${common[@]}" --exp exp3 --checkpoint "$base/stop_f/best.pt" --stop-mode shared   --out "$base/eval_exp3"
python evaluate.py "${common[@]}" --exp exp4 --checkpoint "$base/stop_f/best.pt" --stop-mode shared   --out "$base/eval_exp4_frozen"
python evaluate.py "${common[@]}" --exp exp4 --checkpoint "$base/stop_f/best.pt" --stop-mode shared   --stop-bias "$base/stop_bias.json" --out "$base/eval_exp4_bias"
python evaluate.py "${common[@]}" --exp exp4 --checkpoint "$base/stop_a/best.pt" --stop-mode aperture --out "$base/eval_exp4_adapted"

python rollout.py "${common[@]}" --exp exp3 --checkpoint "$base/stop_f/best.pt" --stop-mode shared   --out "$base/roll_exp3"
python rollout.py "${common[@]}" --exp exp4 --checkpoint "$base/stop_f/best.pt" --stop-mode shared   --out "$base/roll_exp4_frozen"
python rollout.py "${common[@]}" --exp exp4 --checkpoint "$base/stop_f/best.pt" --stop-mode shared   --stop-bias "$base/stop_bias.json" --out "$base/roll_exp4_bias"
python rollout.py "${common[@]}" --exp exp4 --checkpoint "$base/stop_a/best.pt" --stop-mode aperture --out "$base/roll_exp4_adapted"

python probe.py "${common[@]}" --exp exp3 --checkpoint "$base/stop_f/best.pt" --out "$base/probe_exp3"
touch "$base/DONE"
