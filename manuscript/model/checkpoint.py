import json
import torch


def read_bias(a):
    if not a.stop_bias:
        return 0.0
    obj = json.loads(a.stop_bias.read_text())
    if (
        (obj["fold"], obj["stim_fold"]) != (a.fold, a.stim_fold)
        or a.exp != "exp4"
        or a.stop_mode != "shared"
    ):
        raise ValueError("bias must match Exp4 frozen readout and test cell")
    return obj["bias"]


def load_weights(a, c, dev):
    ck = torch.load(a.checkpoint, map_location=dev, weights_only=True)
    stage = getattr(a, "stage", None)
    expected = (
        "shared"
        if stage == "stop_f"
        else "stop_a" if getattr(a, "stop_mode", "shared") == "aperture" else "stop_f"
    )
    if (ck.get("version"), ck["fold"], ck["stim_fold"], ck["stage"], ck["config"]) != (
        2,
        a.fold,
        a.stim_fold,
        expected,
        c,
    ):
        raise ValueError(
            f"Checkpoint mismatch for {a.checkpoint}, expected corrected {expected} in cell {a.fold},{a.stim_fold}"
        )
    return ck["model"]
