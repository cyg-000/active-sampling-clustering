"""Fit one Exp.4 intercept on top of frozen STOP-F; no network weights change."""

from pathlib import Path
import argparse, json, torch, yaml
import torch.nn.functional as F
from checkpoint import load_weights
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
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split-unit", default="cell")
    ap.add_argument("--stim-fold", type=int, default=None)
    a = ap.parse_args()
    c = yaml.safe_load(a.config.read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gx, gy = c["grid"]
    m = AnchorRNN(gx, gy, c["state_dim"], c["hidden"], True).to(dev)
    m.load_state_dict(load_weights(a, c, dev))
    m.eval()
    ds = Trials(a.data, a.fold, "train", "exp4", a.split_unit, stim_fold=a.stim_fold)
    logits = []
    ys = []
    with torch.no_grad():
        for s in ds.x:
            h = None
            for st in s["states"]:
                o = m.step(tensor_state(s, st, gx, gy, dev), h, "shared")
                h = o["h"]
                logits.append(o["stop"].detach())
                ys.append(float(st["stop"]))
    lg = torch.cat(logits)
    y = torch.tensor(ys, device=dev)
    b = torch.zeros((), device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([b], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lg + b, y)
        loss.backward()
        return loss

    opt.step(closure)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            {
                "bias": float(b.detach()),
                "fold": a.fold,
                "stim_fold": a.stim_fold,
                "n_states": len(y),
            },
            indent=2,
        )
    )
    print(a.out.read_text())


if __name__ == "__main__":
    main()
