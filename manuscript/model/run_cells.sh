#!/usr/bin/env bash
# Launch all 25 crossed cells for the corrected Anchor-RNN.
# JOBS controls parallelism (default 8; ~1.2 GB per model was fine on the
# server for the parent add+delete run).
set -euo pipefail
jobs="${JOBS:-8}"
mkdir -p runs/cells results
python audit_data.py
python smoke_test.py
for p in 0 1 2 3 4; do
  for s in 0 1 2 3 4; do
    echo "$p $s"
  done
done | xargs -n2 -P"$jobs" bash run_cell.sh
echo "all cells done"
