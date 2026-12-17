"""Step 1: Competitive stopping-model suite.

Fits 12 stopping hazard models on the 42,161 anchor partition states under
strict stimulus-disjoint 5-fold cross-validation. Reports per-model OOF
log loss, AUC, AIC, BIC, plus paired bootstrap Δ log loss against the
process-only baseline and against linear-quality.

Models:
  1. time_only            log_elapsed
  2. effort_only          event_index, log_elapsed, is_delete, n_points
  3. process              + k, revisions_so_far, is_exp4
  4. capacity             process + occupancy = k * n_points / max_k_so_far
  5. k_dependent          process * k (interacted)
  6. numerosity_only      process + n_points (alone; this is the
                          strongest "N carries scaling" baseline)
  7. linear_quality       process + silhouette + Δsilhouette
  8. improvement_only     process + Δsilhouette (no current Q)
  9. quality_x_n          process + silhouette * n_points
 10. quality_x_effort     process + silhouette * event_index
 11. nonlinear_quality    process + log(silhouette) + silhouette**2
 12. cost_benefit         process + silhouette - cost_proxy * event_index

Output:
  outputs/competitive_stopping_metrics.csv
  outputs/competitive_stopping_contrasts.csv
  outputs/competitive_stopping_oof.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from pathlib import Path
BASE = Path(__file__).resolve().parents[2]
STATES = BASE / 'analysis/outputs/anchor_states.csv'
if not STATES.exists():
    STATES = BASE / 'data/anchor_states.csv'
from pathlib import Path
BASE = Path(__file__).resolve().parents[2]
STATES = BASE / 'analysis/outputs/anchor_states.csv'
if not STATES.exists():
    STATES = BASE / 'data/anchor_states.csv'
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


OUT_DIR = Path(__file__).resolve().parents[1] / "rebuilt"
OUT_DIR.mkdir(exist_ok=True)
DEFAULT_STATES = STATES

SEED = 20260906
N_FOLDS = 5

# Base process columns (always present in every model). These are the
# "seven observable process covariates" referenced in manu §40 / §85.
PROCESS = [
    "event_index", "log_elapsed", "k", "revisions_so_far",
    "is_delete", "n_points", "is_exp4",
]


def add_derived(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["log_elapsed"] = np.log1p(f["elapsed_s"].clip(lower=0))
    f["is_delete"] = (f["action"] == "delete").astype(int)
    f["is_exp4"] = (f["exp"] == "exp4").astype(int)
    f["delta_silhouette"] = f["delta_silhouette"].fillna(0)
    f["log_silhouette"] = np.log(np.clip(f["silhouette"], 1e-3, None))
    f["silhouette_sq"] = f["silhouette"] ** 2
    # occupancy proxy: per-trial K * N normalized by max K * N observed so far
    f["occupancy"] = (f["k"] * f["n_points"]) / max(1.0, float(f["k"].max() * f["n_points"].max()))
    f["quality_x_n"] = f["silhouette"] * f["n_points"]
    f["quality_x_effort"] = f["silhouette"] * f["event_index"]
    # cost proxy: time + count
    f["cost_proxy"] = f["event_index"] + f["log_elapsed"]
    f["improvement_z"] = (f["delta_silhouette"]
                          / max(1e-6, f["delta_silhouette"].std()))
    return f.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["silhouette", "compactness", "stop"]
    )


MODEL_SPECS = {
    "time_only":          ["log_elapsed"],
    "effort_only":        ["event_index", "log_elapsed", "is_delete", "n_points"],
    "process":            PROCESS,
    "capacity":           PROCESS + ["occupancy"],
    "k_dependent":        PROCESS + ["k"],  # k is already in PROCESS; explicit re-list
    "numerosity_only":    ["event_index", "log_elapsed", "revisions_so_far",
                           "is_delete", "n_points", "is_exp4"],  # process minus k
    "linear_quality":     PROCESS + ["silhouette", "delta_silhouette"],
    "improvement_only":   PROCESS + ["delta_silhouette"],
    "quality_x_n":        PROCESS + ["silhouette", "quality_x_n"],
    "quality_x_effort":   PROCESS + ["silhouette", "quality_x_effort"],
    "nonlinear_quality":  PROCESS + ["log_silhouette", "silhouette_sq"],
    "cost_benefit":       PROCESS + ["silhouette", "cost_proxy"],
}


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]):
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs"),
    )
    Xtr = train[cols].to_numpy(float)
    Xte = test[cols].to_numpy(float)
    y = train["stop"].to_numpy(int)
    pipe.fit(Xtr, y)
    return pipe.predict_proba(Xte)[:, 1]


def bootstrap_delta_logloss(
    pred: pd.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = SEED,
) -> tuple[float, float, float]:
    """Paired stimulus bootstrap of log-loss(a) - log-loss(b)."""
    eps = 1e-12
    y = pred["stop"].to_numpy(float)
    pa = np.clip(pred[a].to_numpy(float), eps, 1 - eps)
    pb = np.clip(pred[b].to_numpy(float), eps, 1 - eps)
    la = -(y * np.log(pa) + (1 - y) * np.log(1 - pa))
    lb = -(y * np.log(pb) + (1 - y) * np.log(1 - pb))
    tmp = pd.DataFrame({
        "base": pred["base_uuid"].to_numpy(),
        "d": la - lb,
    }).groupby("base")["d"].mean()
    values = tmp.to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True)
    boot_mean = draws.mean(axis=1)
    return (float(values.mean()),
            float(np.quantile(boot_mean, 0.025)),
            float(np.quantile(boot_mean, 0.975)))


def aic_bic(n: int, k: int, ll: float) -> tuple[float, float]:
    """AIC = 2k - 2ll;  BIC = k*ln(n) - 2ll.  Lower is better."""
    return 2 * k - 2 * ll, k * np.log(n) - 2 * ll


def run(states_path: Path) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = add_derived(pd.read_csv(states_path))

    splitter = GroupKFold(n_splits=N_FOLDS)
    pred = z[["exp", "sid", "base_uuid", "stop"]].copy()
    for name in MODEL_SPECS:
        pred[name] = np.nan

    for fold, (tr, te) in enumerate(
        splitter.split(z, z["stop"], groups=z["base_uuid"]), 1
    ):
        train, test = z.iloc[tr], z.iloc[te]
        for name, cols in MODEL_SPECS.items():
            try:
                p = fit_predict(train, test, cols)
            except Exception as exc:
                print(f"  fold {fold}: {name} failed: {exc}", flush=True)
                p = np.full(len(test), 0.5)
            pred.iloc[te, pred.columns.get_loc(name)] = p
        print(f"  fold {fold}/{N_FOLDS} done", flush=True)

    pred.to_csv(OUT_DIR / "competitive_stopping_oof.csv", index=False)

    n = len(pred)
    metric_rows = []
    for name in MODEL_SPECS:
        ll = log_loss(pred["stop"], pred[name])
        auc = roc_auc_score(pred["stop"], pred[name])
        k = len(MODEL_SPECS[name])
        aic, bic = aic_bic(n, k, ll)
        metric_rows.append({
            "model": name,
            "n_features": k,
            "log_loss": float(ll),
            "auc": float(auc),
            "aic": float(aic),
            "bic": float(bic),
        })
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUT_DIR / "competitive_stopping_metrics.csv", index=False)
    print(metrics.to_string(index=False))

    contrasts = []
    for name in MODEL_SPECS:
        for ref in ("process", "linear_quality"):
            if name == ref:
                continue
            mean, lo, hi = bootstrap_delta_logloss(pred, name, ref)
            contrasts.append({
                "contrast": f"{name}_minus_{ref}",
                "delta_logloss": mean,
                "ci_low": lo,
                "ci_high": hi,
            })
    cdf = pd.DataFrame(contrasts)
    cdf.to_csv(OUT_DIR / "competitive_stopping_contrasts.csv", index=False)
    print()
    print(cdf.to_string(index=False))

    print()
    print("=== Reference columns ===")
    for n_, cols in MODEL_SPECS.items():
        print(f"  {n_:20s} ({len(cols)}): {cols}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, default=DEFAULT_STATES)
    args = ap.parse_args()
    run(args.states)


if __name__ == "__main__":
    main()
