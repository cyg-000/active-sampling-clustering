"""Offline smoke test using distinct arrays. No writes to runs/."""

import json, torch, yaml, numpy as np
from pathlib import Path
from model import AnchorRNN
from train import loss_trials, evaluate
from data import tensor_states
from rollout import run
from types import SimpleNamespace


def main():
    c = yaml.safe_load(Path("config.yaml").read_text())
    torch.manual_seed(c["seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = json.loads(Path("data/sequences_clean.json").read_text(encoding="utf8"))
    assert all(t["action"] in ("add", "delete") for z in ds for t in z["states"][:-1])
    seqs = ds[:: max(1, len(ds) // 12)][:12]
    seqs.append(
        next(z for z in ds if any(t["action"] == "delete" for t in z["states"]))
    )
    m = AnchorRNN(*c["grid"], c["state_dim"], c["hidden"], True).to(dev)
    assert sum(p.numel() for p in m.parameters()) == 227254
    b = tensor_states(seqs, [s["states"][0] for s in seqs], *c["grid"], dev)
    assert (m.anchors(b["anchors"], b["anchor_mask"]) == 0).all()
    h = m.step(b)["h"]
    assert torch.isfinite(h).all() and h.unique(dim=0).size(0) > 1
    loss, _ = loss_trials(m, seqs, dev, *c["grid"])
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert (
        grads and torch.isfinite(loss) and all(torch.isfinite(g).all() for g in grads)
    )
    assert torch.isfinite(m.points.phi[0].weight.grad).all()
    assert np.isclose(
        float(loss.detach()),
        evaluate(m, SimpleNamespace(x=seqs), dev, *c["grid"], "shared", 1.0, 1.0),
    )

    class AlwaysAdd:
        def step(self, *_):
            return {
                "h": None,
                "stop": torch.tensor([-1000.0]),
                "add": torch.zeros(1, 384),
            }

    with torch.no_grad():
        capped = run(AlwaysAdd(), seqs[0], c, dev, "shared", np.random.default_rng(1))
        assert len(capped[0]) == capped[1] == c["max_rollout_steps"] and capped[2]

        def sim():
            return run(
                m,
                seqs[0],
                dict(c, max_rollout_steps=4),
                dev,
                "shared",
                np.random.default_rng(4),
                -1000,
            )

        v = sim()
        assert v == sim() and v[1:3] == (4, True) and len(v[0]) <= 4
    print("Smoke OK", dev, "distinct h:", h.unique(dim=0).size(0))


if __name__ == "__main__":
    main()
