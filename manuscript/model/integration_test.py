"""Exercise all 25 cells on small real subsets. Temporary files only."""

from pathlib import Path
import json, sys, yaml, torch, runpy, contextlib, io, tempfile
from collections import defaultdict


def call(script, *args):
    sys.argv = [script + ".py", *map(str, args)]
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(sys.argv[0], run_name="__main__")


def test(tmp):
    torch.set_num_threads(1)
    cfg = tmp / "config.yaml"
    data = tmp / "input.json"
    c = yaml.safe_load(Path("config.yaml").read_text())
    c.update(epochs=1, n_rollouts=2, n_interventions=10, hidden=16, state_dim=16)
    cfg.write_text(yaml.safe_dump(c))
    groups = defaultdict(list)
    for i, z in enumerate(
        json.loads(Path("data/sequences_clean.json").read_text(encoding="utf8"))
    ):
        k = z["person_fold"], z["stimulus_fold"], z["exp"]
        if 4 <= len(z["states"]) <= 7 and len(groups[k]) < 2:
            z.setdefault("source_trial_index", i)
            groups[k].append(z)
    assert len(groups) == 50 and all(len(v) == 2 for v in groups.values())
    data.write_text(json.dumps(sum(groups.values(), [])))
    for p in range(5):
        for s in range(5):
            base = tmp / "cells" / f"p{p}s{s}"
            common = ["--config", cfg, "--data", data, "--fold", p, "--stim-fold", s]

            def ck(stage):
                return base / stage / "best.pt"

            for stage, prev in [
                ("shared", None),
                ("stop_f", "shared"),
                ("stop_a", "stop_f"),
            ]:
                call(
                    "train",
                    *common,
                    "--stage",
                    stage,
                    "--out",
                    base / stage,
                    *(["--checkpoint", ck(prev)] if prev else []),
                )
                if prev:

                    def weights(t):
                        return torch.load(ck(t), map_location="cpu", weights_only=True)[
                            "model"
                        ]

                    a, b = weights(prev), weights(stage)
                    head = "stop_shared" if stage == "stop_f" else "stop_aperture"
                    assert all(
                        torch.equal(a[k], b[k]) for k in a if not k.startswith(head)
                    )
            bias = base / "stop_bias.json"
            call("fit_stop_bias", *common, "--checkpoint", ck("stop_f"), "--out", bias)
            for arm in ("exp3", "exp4_frozen", "exp4_bias", "exp4_adapted"):
                adapted = arm.endswith("adapted")
                args = common + [
                    "--exp",
                    arm[:4],
                    "--checkpoint",
                    ck("stop_a" if adapted else "stop_f"),
                    "--stop-mode",
                    "aperture" if adapted else "shared",
                ]
                if arm.endswith("bias"):
                    args += ["--stop-bias", bias]
                for script, prefix in [("evaluate", "eval_"), ("rollout", "roll_")]:
                    call(script, *args, "--out", base / (prefix + arm))
                if arm == "exp3":
                    call("probe", *args, "--out", base / "probe_exp3")
            (base / "DONE").touch()
        print("Finished participant fold", p, flush=True)
    args = [
        "--runs",
        tmp / "cells",
        "--data",
        data,
        "--config",
        cfg,
        "--out",
        tmp / "results",
    ]
    call("analyze_corrected", *args)
    assert (tmp / "results" / "audit.json").exists()
    import pandas as pd

    f = tmp / "cells/p0s0/eval_exp4_bias/teacher_forced_predictions.csv"
    saved = f.read_bytes()
    preds = pd.read_csv(f)
    preds.loc[0, "event_index"] = 999
    preds.to_csv(f, index=False)
    try:
        call("analyze_corrected", *args)
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched state not detected")
    f.write_bytes(saved)
    (tmp / "cells/p0s0/DONE").unlink()
    try:
        call("analyze_corrected", *args)
    except ValueError:
        pass
    else:
        raise AssertionError("missing DONE not detected")
    print("25-cell integration OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        test(Path(td))
