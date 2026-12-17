from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from geometry import W, H


class Trials(Dataset):
    """Trial index with explicit participant-fold / stimulus-fold control.

    `split_unit`:
        participant  hold out participants only
        stimulus     hold out base arrays only
        joint        hold out the SAME fold number for participants and arrays
        cell         hold out person fold `fold` AND stimulus fold `stim_fold`
                     independently -- the 25-cell crossed design.  With
                     `fold=p, stim_fold=s`, train excludes person folds
                     {p,pv} and stimulus folds {s,sv}; validation is the
                     inner cell (pv,sv); test is the cell (p,s).

    The 25-cell design is what gives every observation exactly one fully
    jointly held-out prediction.  The `joint` design only ever tests the five
    diagonal cells.
    """

    def __init__(
        self,
        path,
        fold,
        split,
        exp=None,
        split_unit="joint",
        val_fold=None,
        stim_fold=None,
    ):
        all = json.loads(Path(path).read_text(encoding="utf-8"))
        for i, z in enumerate(all):
            z.setdefault("source_trial_index", i)
        p = int(fold)
        s = int(fold if stim_fold is None else stim_fold)
        pv = (p + 1) % 5 if val_fold is None else val_fold
        sv = (s + 1) % 5
        if split_unit == "participant":
            keep = (
                (lambda z: z["person_fold"] not in {p, pv})
                if split == "train"
                else (
                    (lambda z: z["person_fold"] == pv)
                    if split == "val"
                    else (lambda z: z["person_fold"] == p)
                )
            )
        elif split_unit == "stimulus":
            keep = (
                (lambda z: z["stimulus_fold"] not in {s, sv})
                if split == "train"
                else (
                    (lambda z: z["stimulus_fold"] == sv)
                    if split == "val"
                    else (lambda z: z["stimulus_fold"] == s)
                )
            )
        else:  # joint / cell
            keep = (
                (
                    lambda z: z["person_fold"] not in {p, pv}
                    and z["stimulus_fold"] not in {s, sv}
                )
                if split == "train"
                else (
                    (lambda z: z["person_fold"] == pv and z["stimulus_fold"] == sv)
                    if split == "val"
                    else (lambda z: z["person_fold"] == p and z["stimulus_fold"] == s)
                )
            )
        self.x = [z for z in all if keep(z) and (exp is None or z["exp"] == exp)]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def tensor_state(seq, st, gx, gy, device):
    p = np.asarray(seq["points"], np.float32)
    a = np.asarray(st["anchors"], np.float32).reshape(-1, 2)
    p2 = p / np.array([W, H], np.float32)
    a2 = a / np.array([W, H], np.float32) if len(a) else np.zeros((1, 2), np.float32)
    grid = np.array(
        [[((i // gy) + 0.5) / gx, ((i % gy) + 0.5) / gy] for i in range(gx * gy)],
        np.float32,
    )

    def T(x):
        return torch.as_tensor(x, device=device)

    return {
        "points": T(p2[None]),
        "point_mask": T(np.ones((1, len(p)), bool)),
        "anchors": T(a2[None]),
        "anchor_mask": T((np.arange(len(a2)) < len(a))[None]),
        "reveal": T(np.asarray(seq["reveal_map"], np.float32)[None]),
        "grid_xy": T(grid[None]),
        "globals": T(
            np.array(
                [[len(a) / 12, len(p) / 40, st["event_index"] / 30, 1.0]], np.float32
            )
        ),
    }


def tensor_states(seqs, sts, gx, gy, device):
    """Pad one time slice from several trials for a single vectorized forward."""
    B = len(seqs)
    maxp = max(len(s["points"]) for s in seqs)
    maxa = max(1, max(len(st["anchors"]) for st in sts))
    P = np.zeros((B, maxp, 2), np.float32)
    pm = np.zeros((B, maxp), bool)
    A = np.zeros((B, maxa, 2), np.float32)
    am = np.zeros((B, maxa), bool)
    R = np.zeros((B, gx, gy), np.float32)
    G = np.zeros((B, 4), np.float32)
    for i, (s, st) in enumerate(zip(seqs, sts)):
        p = np.asarray(s["points"], np.float32) / np.array([W, H], np.float32)
        a = np.asarray(st["anchors"], np.float32).reshape(-1, 2)
        P[i, : len(p)] = p
        pm[i, : len(p)] = 1
        if len(a):
            A[i, : len(a)] = a / np.array([W, H], np.float32)
            am[i, : len(a)] = 1
        R[i] = np.asarray(s["reveal_map"], np.float32)
        G[i] = [len(a) / 12, len(p) / 40, st["event_index"] / 30, 1.0]
    grid = np.array(
        [[((i // gy) + 0.5) / gx, ((i % gy) + 0.5) / gy] for i in range(gx * gy)],
        np.float32,
    )
    T = lambda x: torch.as_tensor(x, device=device)
    return {
        "points": T(P),
        "point_mask": T(pm),
        "anchors": T(A),
        "anchor_mask": T(am),
        "reveal": T(R),
        "grid_xy": T(np.repeat(grid[None], B, 0)),
        "globals": T(G),
    }
