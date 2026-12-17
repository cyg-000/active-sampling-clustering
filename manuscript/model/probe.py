"""Frozen STOP probe over reachable one-step ADD states only."""

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
from collections import Counter
from checkpoint import load_weights
from model import AnchorRNN
from data import Trials, tensor_state
from geometry import quality, nearest_labels, cell_center, cell_of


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
    ap.add_argument("--candidates", type=int, default=10)
    ap.add_argument(
        "--split-unit",
        choices=["joint", "cell", "participant", "stimulus"],
        default="cell",
    )
    ap.add_argument("--stim-fold", type=int, default=None)
    a = ap.parse_args()
    c = yaml.safe_load(a.config.read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gx, gy = c["grid"]
    audit = Counter()
    m = AnchorRNN(gx, gy, c["state_dim"], c["hidden"], True).to(dev)
    m.load_state_dict(load_weights(a, c, dev))
    m.eval()
    ds = Trials(a.data, a.fold, "test", a.exp, a.split_unit, stim_fold=a.stim_fold)
    rows = []
    state_id = 0
    with torch.no_grad():
        for s in ds.x:
            tid = s["source_trial_index"]
            h = None
            P = np.asarray(s["points"], float)
            for st in s["states"]:
                o = m.step(tensor_state(s, st, gx, gy, dev), h, a.stop_mode)
                h = o["h"]
                A = np.asarray(st["anchors"], float).reshape(-1, 2)
                if len(A) < 2 or st["stop"]:
                    continue
                audit["sources"] += 1
                rng = np.random.default_rng([c["seed"], tid, st["event_index"]])
                y0 = nearest_labels(P, A)
                occupied = {cell_of(x, gx, gy) for x in A}
                cells = np.array([j for j in range(gx * gy) if j not in occupied])
                rng.shuffle(cells)
                kept = 0
                for cell in cells:
                    xy = cell_center(int(cell), gx, gy)
                    Ap = np.vstack([A, xy])
                    yp = nearest_labels(P, Ap)
                    audit["visited"] += 1
                    k_eff = len(np.unique(yp))
                    if not np.any(yp == len(A)):
                        audit["no_capture"] += 1
                        continue
                    if k_eff != len(Ap) or k_eff != len(np.unique(y0)) + 1:
                        audit["empty_anchor"] += 1
                        continue
                    q = quality(P, Ap)
                    if not np.isfinite(q):
                        audit["undefined_quality"] += 1
                        continue
                    sp = {"anchors": Ap.tolist(), "event_index": st["event_index"] + 1}
                    pn = float(
                        torch.sigmoid(
                            m.step(tensor_state(s, sp, gx, gy, dev), h, a.stop_mode)[
                                "stop"
                            ]
                        )[0]
                    )
                    cnt = np.unique(yp, return_counts=True)[1]
                    rows.append(
                        {
                            "state_id": state_id,
                            "source_trial_index": tid,
                            "event_index": st["event_index"],
                            "person": s["person"],
                            "base_uuid": s["base_uuid"],
                            "candidate_cell": int(cell),
                            "Q_next": q,
                            "p_stop_next": pn,
                            "size_cv": cnt.std() / cnt.mean(),
                            "K_next": len(Ap),
                            "N": len(P),
                        }
                    )
                    kept += 1
                    if kept >= a.candidates:
                        break
                audit[f"kept_{kept}"] += 1
                state_id += 1
    d = pd.DataFrame(
        rows,
        columns="state_id source_trial_index event_index person base_uuid candidate_cell Q_next p_stop_next size_cv K_next N".split(),
    )
    for v in ["Q_next", "p_stop_next", "size_cv"]:
        d[v + "_within"] = d[v] - d.groupby("state_id")[v].transform("mean")
    a.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out / "stop_reachable_add_probe.csv", index=False)
    res = dict(
        audit,
        n_candidates=len(d),
        n_states=int(d.state_id.nunique()),
        candidate_limit=a.candidates,
    )
    (a.out / "probe_metrics.json").write_text(json.dumps(res, indent=2))
    print(res)


if __name__ == "__main__":
    main()
