from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
from checkpoint import load_weights, read_bias
from model import AnchorRNN
from data import Trials, tensor_state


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
    rows = []
    bias = read_bias(a)
    with torch.no_grad():
        for s in ds.x:
            h = None
            for st in s["states"]:
                o = m.step(tensor_state(s, st, gx, gy, dev), h, a.stop_mode)
                h = o["h"]
                ps = float(torch.sigmoid(o["stop"] + bias)[0])
                rec = {
                    "source_trial_index": s["source_trial_index"],
                    "exp": s["exp"],
                    "fold": a.fold,
                    "stim_fold": a.stim_fold,
                    "person": s["person"],
                    "base_uuid": s["base_uuid"],
                    "n_points": s["n_points"],
                    "k": len(st["anchors"]),
                    "event_index": st["event_index"],
                    "stop": st["stop"],
                    "p_stop": ps,
                    "action": st["action"],
                    "action_correct": np.nan,
                    "action_top5": np.nan,
                }
                if not st["stop"]:
                    is_add = st["action"] == "add"
                    match = int(o["type"][0].argmax()) == int(not is_add)
                    logits = (
                        o["add"][0] if is_add else o["delete"][0, : len(st["anchors"])]
                    )
                    rank = torch.argsort(logits, descending=True)
                    target = st["target_cell"] if is_add else st["delete_index"]
                    rec["action_correct"] = float(match and int(rank[0]) == target)
                    rec["action_top5"] = float(
                        match and target in rank[:5].cpu().tolist()
                    )
                rows.append(rec)
    d = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out / "teacher_forced_predictions.csv", index=False)
    y = d.stop.to_numpy()
    p = np.clip(d.p_stop.to_numpy(), 1e-7, 1 - 1e-7)
    act = d[d.stop == 0]
    metrics = {
        "exp": a.exp,
        "fold": a.fold,
        "stim_fold": a.stim_fold,
        "stop_mode": a.stop_mode,
        "n_states": len(d),
        "stop_logloss": log_loss(y, p),
        "stop_auc": roc_auc_score(y, p),
        "stop_brier": brier_score_loss(y, p),
        "action_exact": float(act.action_correct.mean()),
        "action_top5": float(act.action_top5.mean()),
    }
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
