"""Strict crossed holdout audit and participant/array summaries."""

import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

T = "source_trial_index"
E = "event_index"
ARMS = {
    "exp3_stop_f": "exp3",
    "exp4_frozen": "exp4_frozen",
    "exp4_bias": "exp4_bias",
    "exp4_adapted": "exp4_adapted",
}
UNITS = ["person", "base_uuid"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(f):
    return pd.read_csv(
        f,
        dtype={"person": str, "base_uuid": str},
        keep_default_na=False,
        na_values=[""],
    )


def ci(vals):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan, np.nan
    if len(v) == 1:
        return v[0], np.nan, np.nan
    bs = np.random.default_rng(20261101).choice(v, (4000, len(v))).mean(axis=1)
    return float(v.mean()), *np.quantile(bs, [0.025, 0.975])


def slope(d, col):
    if d.n_points.nunique() < 2:
        return np.nan
    return np.polyfit(d.n_points, d[col], 1)[0]


def reference(path, grid):
    from geometry import cell_of

    seq = json.loads(path.read_text(encoding="utf8"))
    rows = []
    for i, z in enumerate(seq):
        tid = z.get(T, i)
        a = []
        for j, st in enumerate(z["states"]):
            stop = int(j == len(z["states"]) - 1)
            check(
                st["anchors"] == a
                and st[E] == j
                and st["stop"] == stop
                and len(z["points"]) == z["n_points"],
                f"bad state {tid}/{j}",
            )
            rows.append(
                [
                    tid,
                    j,
                    z["exp"],
                    str(z["person"]),
                    str(z["base_uuid"]),
                    z["person_fold"],
                    z["stimulus_fold"],
                    z["n_points"],
                    len(a),
                    stop,
                    st["action"],
                ]
            )
            if stop:
                check(
                    st["action"] == "none"
                    and len(a) >= 2
                    and a == z["final_anchors"]
                    and z["terminal_source"] == "explicit_submit",
                    f"terminal {tid}",
                )
            elif st["action"] == "add":
                xy = z["states"][j + 1]["anchors"][-1]
                check(cell_of(xy, *grid) == st["target_cell"], f"target {tid}/{j}")
                a.append(xy)
            elif st["action"] == "delete" and ALLOW_DELETE:
                check(0 <= st["delete_index"] < len(a), "delete index")
                a.pop(st["delete_index"])
            else:
                raise ValueError(f"illegal event {tid}/{j}")
    d = pd.DataFrame(
        rows,
        columns=[
            T,
            E,
            "exp",
            *UNITS,
            "fold",
            "stim_fold",
            "n_points",
            "k",
            "stop",
            "action",
        ],
    )
    check(not d.duplicated([T, E]).any(), "duplicate trial")
    for key, fold in zip(UNITS, ["fold", "stim_fold"]):
        check(
            d.groupby(key)[fold].nunique().max() == 1 and set(d[fold]) == set(range(5)),
            "fold leakage",
        )
    check(d.groupby(["fold", "stim_fold", "exp"]).ngroups == 50, "missing exp/cell")
    return d


ALLOW_DELETE = True


def load_cell(cell, ref, c):
    check((cell / "DONE").is_file(), f"incomplete {cell}")
    tfs = []
    rolls = []
    for arm, sub in ARMS.items():
        truth = ref[ref.exp == sub[:4]].sort_values([T, E]).reset_index(drop=True)
        d = (
            read(cell / ("eval_" + sub) / "teacher_forced_predictions.csv")
            .sort_values([T, E])
            .reset_index(drop=True)
        )
        check(
            all(np.array_equal(d[k], truth[k]) for k in truth.columns),
            f"wrong states {cell}/{arm}",
        )
        check(
            d.p_stop.between(0, 1).all()
            and d.loc[d.stop == 0, ["action_correct", "action_top5"]]
            .isin([0, 1])
            .all()
            .all(),
            "invalid predictions",
        )
        tfs.append(d.assign(arm=arm))
        r = read(cell / ("roll_" + sub) / "rollouts.csv")
        end = truth[truth.stop == 1].set_index(T)
        expected = end.loc[r[T]]
        check(
            len(r) == len(end) * c["n_rollouts"]
            and not r.duplicated([T, "rep"]).any()
            and r.rep.isin(range(c["n_rollouts"])).all(),
            f"bad replicates {cell}/{arm}",
        )
        for k in ["exp", "fold", "stim_fold", *UNITS, "n_points", "human_K"]:
            check(
                np.array_equal(r[k], expected["k" if k == "human_K" else k]),
                f"wrong rollout {k}",
            )
        check(
            (r.K - r.K_effective == r.n_empty).all()
            and (r.n_empty >= 0).all()
            and r.steps.between(0, c["max_rollout_steps"]).all()
            and (r.K <= r.steps).all(),
            "rollout counts",
        )
        check(
            (r.forced_cap == (r.forced_cap.astype(bool))).all()
            and (r.loc[r.forced_cap, "steps"] == c["max_rollout_steps"]).all(),
            "cap",
        )
        check(
            (r.valid_quality == np.isfinite(r.quality)).all()
            and (r.valid_partition == (r.K_effective >= 2)).all(),
            "partition flags",
        )
        if not ALLOW_DELETE:
            check((r.K == r.steps).all(), "pure add steps")
        rolls.append(r.assign(arm=arm))
    f = cell / "probe_exp3"
    q = read(f / "stop_reachable_add_probe.csv")
    audit = json.loads((f / "probe_metrics.json").read_text())
    src = ref[(ref.exp == "exp3") & (ref.k >= 2) & (ref.stop == 0)]
    check(
        audit.get("sources", 0) == len(src)
        and audit["n_candidates"] == len(q)
        and not q.duplicated([T, E, "candidate_cell"]).any(),
        "probe coverage",
    )
    keys = [T, E, *UNITS]
    joined = q.merge(src, on=keys, validate="many_to_one")
    check(
        len(joined) == len(q)
        and (joined.K_next == joined.k + 1).all()
        and (joined.K_next < joined.N).all()
        and np.isfinite(q[["Q_next", "p_stop_next", "size_cv"]]).all().all(),
        "invalid probe",
    )
    check((q.groupby([T, E]).size() <= audit["candidate_limit"]).all(), "probe limit")
    return pd.concat(tfs), pd.concat(rolls), q.assign(cell=cell.name)


def forced(tf, out):
    metrics = []
    pairs = []
    for arm, d in tf.groupby("arm"):
        for label, g in [("all", d), ("eligible_K_ge_2", d[d.k >= 2])]:
            a = g[g.stop == 0]
            y = g.stop
            p = g.p_stop.clip(1e-7, 1 - 1e-7)
            metrics.append(
                dict(
                    arm=arm,
                    subset=label,
                    n_states=len(g),
                    stop_rate=y.mean(),
                    log_loss=log_loss(y, p),
                    AUC=roc_auc_score(y, p),
                    Brier=brier_score_loss(y, p),
                    action_exact=a.action_correct.mean(),
                    action_top5=a.action_top5.mean(),
                )
            )
    v = tf[(tf.exp == "exp4") & (tf.k >= 2)].copy()
    p = v.p_stop.clip(1e-7, 1 - 1e-7)
    v["loss"] = np.where(v.stop == 1, -np.log(p), -np.log1p(-p))
    w = v.pivot(index=[T, E, *UNITS], columns="arm", values="loss").reset_index()
    check(not w.isna().any().any(), "unmatched predictions")
    for a, b in [
        ("exp4_frozen", "exp4_bias"),
        ("exp4_bias", "exp4_adapted"),
        ("exp4_frozen", "exp4_adapted"),
    ]:
        delta = w[a] - w[b]
        for u in UNITS:
            vals = delta.groupby(w[u]).mean()
            m, lo, hi = ci(vals)
            pairs.append(
                dict(
                    contrast=a + "_minus_" + b,
                    metric="logloss",
                    cluster=u,
                    state_equal_diff=delta.mean(),
                    cluster_equal_diff=m,
                    ci_lo=lo,
                    ci_hi=hi,
                    n_clusters=len(vals),
                )
            )
    pd.DataFrame(metrics).to_csv(out / "tf_pooled_metrics.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "tf_paired_contrasts.csv", index=False)


def intervention(tf, c, out):
    """Draw first STOP from the hazard, forcing the last observed eligible state."""
    rows = []
    for (arm, tid), d in tf[tf.k >= 2].sort_values([T, E]).groupby(["arm", T]):
        p = d.p_stop.to_numpy()
        rng = np.random.default_rng([c["seed"], int(tid), 500])
        ix = np.searchsorted(
            1 - np.cumprod(1 - p), rng.random(c["n_interventions"]), side="right"
        )
        forced = ix == len(d)
        ix = ix.clip(max=len(d) - 1)
        last = d.iloc[-1]
        rows.append(
            dict(
                arm=arm,
                source_trial_index=tid,
                person=last.person,
                n_points=last.n_points,
                human_K=last.k,
                K=d.k.to_numpy()[ix].mean(),
                terminal_share=(ix == len(d) - 1).mean(),
                forced_share=forced.mean(),
            )
        )
    a = pd.DataFrame(rows)
    a.to_csv(out / "intervention_trials.csv", index=False)
    table = []
    for arm, g in a.groupby("arm"):
        table.append(
            dict(
                arm=arm,
                mean_K=g.K.mean(),
                mean_human_K=g.human_K.mean(),
                terminal_share=g.terminal_share.mean(),
                forced_share=g.forced_share.mean(),
                **slopes(g, "K", "human_K"),
            )
        )
    pd.DataFrame(table).to_csv(out / "intervention_summary.csv", index=False)


def slopes(d, model, human):
    vals = [
        (slope(g, model), slope(g, human))
        for _, g in d.groupby("person")
        if g.n_points.nunique() > 1
    ]
    a, b = np.asarray(vals).reshape(-1, 2).T
    m, lo, hi = ci(a - b)
    return dict(
        n_people=len(a),
        model_slope_person_equal=a.mean() if len(a) else np.nan,
        human_slope_person_equal=b.mean() if len(b) else np.nan,
        slope_diff_person_equal=m,
        ci_lo=lo,
        ci_hi=hi,
        model_slope_pooled=slope(d, model),
        human_slope_pooled=slope(d, human),
    )


def autonomous(rr, out):
    rows = []
    bs = []
    hist = []
    for arm, d in rr.groupby("arm"):
        d = d.copy()
        d["ari_gain"] = d.ari_human - d.ari_random
        d["abs_err"] = (d.K - d.human_K).abs()
        d["empty"] = d.n_empty > 0
        d["quality_delta"] = d.quality - d.human_quality
        tr = d.groupby([T, "person", "n_points"], as_index=False).mean(
            numeric_only=True
        )
        row = dict(
            arm=arm,
            n_trials=len(tr),
            mean_K=tr.K.mean(),
            mean_human_K=tr.human_K.mean(),
            K_bias=(tr.K - tr.human_K).mean(),
            K_mae_rep=tr.abs_err.mean(),
            K_mae_trial_mean=(tr.K - tr.human_K).abs().mean(),
            mean_ARI=tr.ari_human.mean(),
            mean_random_ARI=tr.ari_random.mean(),
            paired_ARI_gain=tr.ari_gain.mean(),
            paired_ARI_reps=d.ari_gain.count(),
            paired_ARI_trials=tr.ari_gain.count(),
            mean_quality=tr.quality.mean(),
            mean_human_quality=tr.human_quality.mean(),
            paired_quality_delta=tr.quality_delta.mean(),
            valid_quality_rep_rate=tr.valid_quality.mean(),
            valid_quality_trials=tr.quality.count(),
            cap_rep_rate=tr.forced_cap.mean(),
            empty_rep_rate=tr["empty"].mean(),
            mean_empty_count=tr.n_empty.mean(),
            invalid_partition_rate=1 - tr.valid_partition.mean(),
            mean_effective_K=tr.K_effective.mean(),
            mean_human_effective_K=tr.human_K_effective.mean(),
        )
        for k in ["K", "K_effective"]:
            h = "human_" + k
            info = slopes(tr, k, h)
            bs.append(dict(arm=arm, measure=k, **info))
            if k == "K":
                row.update(info)
            for source, values in [("human", tr[h]), ("model", d[k])]:
                for val, n in values.value_counts().sort_index().items():
                    hist.append(
                        dict(
                            arm=arm,
                            measure=k,
                            source=source,
                            K=int(val),
                            count=n,
                            proportion=n / len(values),
                        )
                    )
        rows.append(row)
    for data, name in [
        (rows, "rollout_pooled"),
        (bs, "rollout_slope_bootstrap"),
        (hist, "rollout_K_distribution"),
    ]:
        pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False)


def probe(q, out):
    rows = []
    summary = []
    for (cell, tid, event), d in q.groupby(["cell", T, E]):
        x = d.Q_next.to_numpy()
        y = d.p_stop_next.to_numpy()
        if len(x) < 3 or not np.ptp(x) or not np.ptp(y):
            continue
        X = np.column_stack([np.ones(len(d)), x, d.size_cv])
        b = (
            np.linalg.lstsq(X, y, rcond=None)[0][1]
            if np.linalg.matrix_rank(X) == 3
            else np.nan
        )
        rows.append(
            dict(
                cell=cell,
                source_trial_index=tid,
                event_index=event,
                person=d.person.iloc[0],
                base_uuid=d.base_uuid.iloc[0],
                n=len(d),
                r=np.corrcoef(x, y)[0, 1],
                b_Q_partial_sizecv=b,
            )
        )
    st = pd.DataFrame(
        rows, columns=["cell", T, E, *UNITS, "n", "r", "b_Q_partial_sizecv"]
    )
    st.to_csv(out / "probe_state_level.csv", index=False)
    for k in ["r", "b_Q_partial_sizecv"]:
        v = st.dropna(subset=[k])
        for u in UNITS:
            vals = v.groupby(u)[k].mean()
            m, lo, hi = ci(vals)
            summary.append(
                dict(
                    metric=k,
                    n_states=len(v),
                    state_mean=v[k].mean(),
                    positive_share=(v[k] > 0).mean(),
                    cluster=u,
                    n_clusters=len(vals),
                    cluster_equal_mean=m,
                    ci_lo=lo,
                    ci_hi=hi,
                )
            )
    pd.DataFrame(summary).to_csv(out / "probe_state_summary.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    for key, default in dict(
        runs="runs/cells",
        out="results",
        data="data/sequences_clean.json",
        config="config.yaml",
    ).items():
        ap.add_argument("--" + key, type=Path, default=default)
    a = ap.parse_args()
    c = yaml.safe_load(a.config.read_text())
    (a.out / "audit.json").unlink(missing_ok=True)
    ref = reference(a.data, c["grid"])
    cells = [
        load_cell(a.runs / f"p{p}s{s}", g, c)
        for (p, s), g in ref.groupby(["fold", "stim_fold"])
    ]
    tf, rr, q = [pd.concat(xs, ignore_index=True) for xs in zip(*cells)]
    a.out.mkdir(parents=True, exist_ok=True)
    forced(tf, a.out)
    intervention(tf, c, a.out)
    autonomous(rr, a.out)
    probe(q, a.out)
    audit = dict(
        cells=len(cells),
        trials=ref[T].nunique(),
        states=len(ref),
        eligible=int((ref.k >= 2).sum()),
        tf_rows=len(tf),
        rollouts=len(rr),
        probe_candidates=len(q),
    )
    (a.out / "audit.json").write_text(json.dumps(audit, indent=2))
    print(audit)


if __name__ == "__main__":
    main()
