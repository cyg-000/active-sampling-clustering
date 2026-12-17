from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
from checkpoint import load_weights, read_bias
from model import AnchorRNN
from data import Trials, tensor_state
from geometry import nearest_labels, cell_center, quality, ari, cell_of


def run(m, s, c, dev, mode, rng, bias=0.0):
    """Free-running ADD/DELETE construction with sampled STOP hazard."""
    gx, gy = c["grid"]
    anchors = []
    h = None
    for t in range(c["max_rollout_steps"] + 1):
        st = {"anchors": anchors, "event_index": t}
        o = m.step(tensor_state(s, st, gx, gy, dev), h, mode)
        h = o["h"]
        p = float(torch.sigmoid(o["stop"] + bias)[0])
        if len(anchors) >= 2 and rng.random() < p:
            return anchors, t, False, p
        if t == c["max_rollout_steps"]:
            return anchors, t, True, p

        def draw(logits):
            probs = logits.softmax(-1).detach().cpu().numpy().astype(float)
            return int(rng.choice(len(probs), p=probs / probs.sum()))

        if "type" in o and anchors and draw(o["type"][0]) == 1:
            anchors.pop(draw(o["delete"][0, : len(anchors)]))
            continue
        occupied = {cell_of(x, gx, gy) for x in anchors}
        lg = o["add"][0].clone()
        if occupied:
            lg[list(occupied)] = -1e9
        j = draw(lg)
        anchors.append(cell_center(j, gx, gy).tolist())
    raise RuntimeError("invalid max_rollout_steps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.yaml")
    )
    ap.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).parent / "data" / "sequences_clean.json",
    )
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--exp", choices=["exp3", "exp4"], required=True)
    ap.add_argument("--stop-mode", choices=["shared", "aperture"], default="shared")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--split-unit",
        choices=["joint", "cell", "participant", "stimulus"],
        default="cell",
    )
    ap.add_argument("--stim-fold", type=int, default=None)
    ap.add_argument("--stop-bias", type=Path)
    a = ap.parse_args()
    c = yaml.safe_load(a.config.read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gx, gy = c["grid"]
    m = AnchorRNN(gx, gy, c["state_dim"], c["hidden"], True).to(dev)
    m.load_state_dict(load_weights(a, c, dev))
    m.eval()
    ds = Trials(a.data, a.fold, "test", a.exp, a.split_unit, stim_fold=a.stim_fold)
    sf = a.fold if a.stim_fold is None else a.stim_fold
    rows = []
    bias = read_bias(a)
    with torch.no_grad():
        for s in ds.x:
            P = np.asarray(s["points"])
            human = np.asarray(s["final_anchors"])
            human_q = quality(P, human)
            human_eff = len(np.unique(nearest_labels(P, human)))
            tid = s["source_trial_index"]
            for r in range(c["n_rollouts"]):
                rng = np.random.default_rng([c["seed"], a.fold, sf, tid, r])
                anc, steps, forced, p = run(m, s, c, dev, a.stop_mode, rng, bias)
                q = quality(P, anc)
                ke = len(np.unique(nearest_labels(P, anc))) if anc else 0
                # Independent random grid anchors matched on generated anchor count.
                null_rng = np.random.default_rng([c["seed"], a.fold, sf, tid, r, 91])
                null = [
                    cell_center(int(j), gx, gy)
                    for j in null_rng.choice(gx * gy, len(anc), replace=False)
                ]
                null_eff = len(np.unique(nearest_labels(P, null))) if null else 0
                null_ari = ari(P, null, human) if null_eff >= 2 else np.nan
                rows.append(
                    {
                        "source_trial_index": tid,
                        "ari_random": null_ari,
                        "null_K_effective": null_eff,
                        "K_effective": ke,
                        "n_empty": len(anc) - ke,
                        "human_quality": human_q,
                        "human_K_effective": human_eff,
                        "valid_partition": ke >= 2,
                        "valid_quality": np.isfinite(q),
                        "exp": a.exp,
                        "fold": a.fold,
                        "stim_fold": a.stim_fold,
                        "person": s["person"],
                        "base_uuid": s["base_uuid"],
                        "n_points": s["n_points"],
                        "rep": r,
                        "K": len(anc),
                        "human_K": len(human),
                        "quality": q,
                        "ari_human": ari(P, anc, human) if ke >= 2 else np.nan,
                        "steps": steps,
                        "forced_cap": forced,
                    }
                )
    d = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out / "rollouts.csv", index=False)
    sl = []
    for _, g in d.groupby(["person", "rep"]):
        if g.n_points.nunique() > 2:
            sl.append(np.polyfit(g.n_points.values, g.K.values, 1)[0])
    slopes = np.asarray(sl, float)
    summary = {
        "exp": a.exp,
        "fold": a.fold,
        "stim_fold": a.stim_fold,
        "stop_mode": a.stop_mode,
        "mean_K": d.K.mean(),
        "K_bias": (d.K - d.human_K).mean(),
        "K_slope": float(slopes.mean()) if len(slopes) else float("nan"),
        "mean_ARI": d.ari_human.mean(),
        "mean_quality": d.quality.mean(),
        "forced_cap_rate": d.forced_cap.mean(),
    }
    (a.out / "rollout_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
