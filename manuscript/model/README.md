# Anchor-RNN, corrected v2 (ADD and DELETE)

227,254 parameters. Full clean sample of 11,592 trials, 68,494 states and 42,161 eligible states. Source trial IDs are zero-based positions in the training input sequences_clean.json. Keep this ordering unchanged. This independent copy covers training and evaluation of the 25 crossed cells. Historical figures, archived analyses and locked external tasks are kept in the original project. No dependency on the original project at runtime.

Training requires a separately supplied, de-identified `data/sequences_clean.json`. Raw records and trained checkpoints are excluded from this public package. Figure 4 can be rebuilt from the separately supplied plotting tables without training.

## Linux server

Extract to a fresh directory, enter the folder containing this README and use a CUDA-compatible PyTorch installation. No old checkpoints are needed. Use Python 3.10+.

```bash
python -m pip install -r requirements.txt
# Optional end-to-end test on a subset, 25 temporary cells
python integration_test.py
# Runs full input audit and smoke test before fitting
JOBS=8 bash run_cells.sh
python analyze_corrected.py --runs runs/cells --out results
```

JOBS controls concurrent processes on the visible device. Reduce if GPU memory is limited. Use bash run_cell.sh 0 0 to rerun just p0s0. Each rerun writes to that cell. Keep inputs and config fixed for all cells and use separate directories for different runs. Require a successful analysis exit and results/audit.json before using the output.

## Model and evaluation

- Empty sets have zero mean and max. State losses sum within each trial and trial sums are averaged in both training and validation. trial_equal_sensitivity changes both. The 35-epoch minimum counts completed epochs. Default cap is 160 epochs per stage.
- Shared action pretraining uses Exp3 and Exp4. Frozen encoder and GRU for STOP-F (Exp3), scalar calibration (Exp4) and adapted STOP-A (Exp4). Calibration fits all training states. Checkpoints must match version, cell, stage and configuration. Start from scratch. Transfer uses a shared action representation.
- Train and test use the inherited participant and base-array folds. Test is the crossed cell (p,s), validation is ((p+1)%5,(s+1)%5). Training excludes both held-out participant and both held-out array folds. The two STOP heads use the same model architecture as before.
- tf_pooled_metrics.csv reports all states and K>=2 separately. Use eligible states for STOP conclusions. tf_paired_contrasts.csv matches source_trial_index and event_index. Positive log-loss difference means the first arm is worse. Participant and array bootstrap summaries use 4,000 draws separately. Fold-specific intercepts can change pooled ranking.
- intervention_trials.csv and intervention_summary.csv use 500 inverse-CDF draws of first STOP over eligible human states per trial. Remaining mass is assigned to the observed terminal state. terminal_share includes forced stops, forced_share counts only draws surviving even the terminal hazard. This diagnostic cannot produce later stops.
- rollout_pooled.csv, rollout_slope_bootstrap.csv and rollout_K_distribution.csv describe 20 autonomous runs per trial. A STOP at step 30 is allowed, with no 31st action. Occupied ADD cells are masked only during generation. Real continuous clicks can share a discretized cell. STOP eligibility is based on anchor count. Empty cells are diagnosed without changing the generation policy.
- K counts anchors, K_effective counts nonempty groups. The random ARI reference draws distinct grid cells uniformly on the same array at the model anchor count, once per replicate, with independent randomness. It does not match effective K or group sizes. ARI is missing for fewer than two nonempty groups. Paired ARI gains use replicates with both values defined. Silhouette requires 2 <= effective K < N. Mean endpoint metrics first average valid replicates per trial. Report valid coverage. K_mae_rep averages absolute errors before replicate averaging. K_mae_trial_mean uses the average generated K per trial.
- Use participant-equal slope estimates and paired bootstrap intervals. Pooled trial slopes and per-cell metrics are diagnostics. Slopes are computed after averaging replicates per trial, equivalent to averaging replicate slopes on the same design. The trial-level mean differences and CIs are not equivalence tests.
- probe_exp3 samples up to ten unoccupied candidate cells per nonterminal eligible state. Require one more nonempty group, no empty anchors and finite silhouette. probe_metrics.json records rejection and retention counts. probe_state_level.csv uses a separate correlation per source state with at least three candidates and nonconstant Q and STOP. Partial slopes require full rank. probe_state_summary.csv separates descriptive state averages from participant- and array-equal bootstrap intervals. These hypothetical comparisons are exploratory.
- Rollout randomness is keyed to seed, fold pair, source trial and replicate. Evaluation uses the observed reveal map. No claim of bitwise identity across CUDA versions. This corrected analysis does not replace locked Exp5/6 validation.
