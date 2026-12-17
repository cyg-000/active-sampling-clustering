from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np, torch, yaml
import torch.nn.functional as F
from checkpoint import load_weights
from model import AnchorRNN
from data import Trials, tensor_states


def loss_trials(
    model,
    seqs,
    dev,
    gx,
    gy,
    stop_mode="shared",
    trial_equal=False,
    stop_weight=1.0,
    action_weight=1.0,
):
    """ADD/DELETE type and conditional argument losses on continuing states."""
    hs = [None] * len(seqs)
    per = [[] for _ in seqs]
    stats = {"stop": 0.0, "action": 0.0, "n": 0}
    for t in range(max(len(s["states"]) for s in seqs)):
        ids = [i for i, s in enumerate(seqs) if t < len(s["states"])]
        ss = [seqs[i] for i in ids]
        sts = [seqs[i]["states"][t] for i in ids]
        old = [hs[i] for i in ids]
        h = (
            None
            if all(x is None for x in old)
            else torch.stack(
                [
                    (
                        x
                        if x is not None
                        else torch.zeros(model.gru.hidden_size, device=dev)
                    )
                    for x in old
                ]
            )
        )
        o = model.step(tensor_states(ss, sts, gx, gy, dev), h, stop_mode)
        for j, i in enumerate(ids):
            hs[i] = o["h"][j]
        y = torch.tensor([float(st["stop"]) for st in sts], device=dev)
        ls = F.binary_cross_entropy_with_logits(o["stop"], y, reduction="none")
        la = torch.zeros(len(ids), device=dev)
        cont = torch.tensor([not st["stop"] for st in sts], device=dev)
        if cont.any():
            ci = cont.nonzero().squeeze(1)
            types = torch.tensor(
                [0 if sts[j]["action"] == "add" else 1 for j in ci.tolist()], device=dev
            )
            la[ci] = F.cross_entropy(o["type"][ci], types, reduction="none")
            adds = ci[types == 0]
            dels = ci[types == 1]
            if len(adds):
                la[adds] += F.cross_entropy(
                    o["add"][adds],
                    torch.tensor(
                        [sts[j]["target_cell"] for j in adds.tolist()], device=dev
                    ),
                    reduction="none",
                )
            for j in dels.tolist():
                la[j] += F.cross_entropy(
                    o["delete"][j : j + 1, : max(1, len(sts[j]["anchors"]))],
                    torch.tensor([sts[j]["delete_index"]], device=dev),
                    reduction="none",
                )[0]
        for j, i in enumerate(ids):
            per[i].append(stop_weight * ls[j] + action_weight * la[j])
        stats["stop"] += float(ls.detach().sum())
        stats["action"] += float(la.detach().sum())
        stats["n"] += len(ids)
    vals = [torch.stack(x).mean() if trial_equal else torch.stack(x).sum() for x in per]
    return torch.stack(vals).mean(), stats


@torch.no_grad()
def evaluate(
    model, ds, dev, gx, gy, mode, stop_weight, action_weight, trial_equal=False
):
    model.eval()
    total = n = 0
    for i in range(0, len(ds.x), 32):
        ss = ds.x[i : i + 32]
        l, _ = loss_trials(
            model, ss, dev, gx, gy, mode, trial_equal, stop_weight, action_weight
        )
        total += float(l) * len(ss)
        n += len(ss)
    return total / max(n, 1)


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
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--stage", choices=["shared", "stop_f", "stop_a"], default="shared")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument(
        "--split-unit",
        choices=["joint", "cell", "participant", "stimulus"],
        default="cell",
    )
    ap.add_argument("--stim-fold", type=int, default=None)
    a = ap.parse_args()
    c = yaml.safe_load(a.config.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gx, gy = c["grid"]
    model = AnchorRNN(gx, gy, c["state_dim"], c["hidden"], condition_stop=True).to(dev)
    if a.stage != "shared" and not a.checkpoint:
        ap.error("STOP stages require a checkpoint")
    if a.checkpoint:
        model.load_state_dict(load_weights(a, c, dev), strict=True)
    if a.stage == "stop_a":
        model.stop_aperture.load_state_dict(model.stop_shared.state_dict())
    if a.stage in {"stop_f", "stop_a"}:
        for p in model.parameters():
            p.requires_grad = False
        head = model.stop_shared if a.stage == "stop_f" else model.stop_aperture
        for p in head.parameters():
            p.requires_grad = True
    exp = "exp3" if a.stage == "stop_f" else "exp4" if a.stage == "stop_a" else None
    stop_weight, action_weight = (0.0, 1.0) if a.stage == "shared" else (1.0, 0.0)
    tr = Trials(a.data, a.fold, "train", exp, a.split_unit, stim_fold=a.stim_fold)
    va = Trials(a.data, a.fold, "val", exp, a.split_unit, stim_fold=a.stim_fold)
    assert len(tr) > 0 and len(va) > 0, (a.fold, a.stim_fold, a.stage, len(tr), len(va))
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=c["learning_rate"],
        weight_decay=c["weight_decay"],
    )
    best = 1e9
    bad = 0
    log = []
    for ep in range(c["epochs"]):
        model.train()
        order = np.random.permutation(len(tr))
        opt.zero_grad(set_to_none=True)
        for ii in range(0, len(order), c["batch_trials"]):
            ss = [tr.x[j] for j in order[ii : ii + c["batch_trials"]]]
            mode = "aperture" if a.stage == "stop_a" else "shared"
            l, _ = loss_trials(
                model,
                ss,
                dev,
                gx,
                gy,
                mode,
                c["trial_equal_sensitivity"],
                stop_weight,
                action_weight,
            )
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            opt.step()
        v = evaluate(
            model,
            va,
            dev,
            gx,
            gy,
            "aperture" if a.stage == "stop_a" else "shared",
            stop_weight,
            action_weight,
            c["trial_equal_sensitivity"],
        )
        if not np.isfinite(v):
            raise FloatingPointError("nonfinite validation loss")
        log.append({"epoch": ep, "val_nll": v})
        if v < best - 1e-5:
            best = v
            bad = 0
            torch.save(
                {
                    "version": 2,
                    "model": model.state_dict(),
                    "config": c,
                    "fold": a.fold,
                    "stim_fold": a.stim_fold,
                    "stage": a.stage,
                },
                a.out / "best.pt",
            )
        else:
            bad += 1
        if bad >= c["patience"] and ep + 1 >= c["min_epochs"]:
            break
    (a.out / "history.json").write_text(json.dumps(log, indent=2))
    print(
        {
            "best": best,
            "epochs": len(log),
            "device": str(dev),
            "stage": a.stage,
            "fold": a.fold,
            "stim_fold": a.stim_fold,
            "n_train": len(tr),
            "n_val": len(va),
        }
    )


if __name__ == "__main__":
    main()
