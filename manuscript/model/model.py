from __future__ import annotations
import torch
from torch import nn


class SetPool(nn.Module):
    def __init__(self, din, d):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(din, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU()
        )

    def forward(self, x, mask):
        h = self.phi(x) * mask[..., None]
        den = mask.sum(1, keepdim=True).clamp_min(1)
        mean = h.sum(1) / den
        mx = h.masked_fill(~mask[..., None].bool(), float("-inf")).amax(1)
        mx = torch.where(mask.any(1, keepdim=True), mx, torch.zeros_like(mx))
        return torch.cat([mean, mx], -1)


class AnchorRNN(nn.Module):
    """Shared implicit-geometry trunk; independent STOP and conditional action heads."""

    def __init__(self, gx=24, gy=16, d=128, hidden=128, condition_stop=False):
        super().__init__()
        self.gx, self.gy = gx, gy
        self.condition_stop = condition_stop
        self.points = SetPool(2, d // 2)
        self.anchors = SetPool(2, d // 2)
        self.map = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        # No condition indicator: shared-rule evidence must arise from observations.
        self.state = nn.Sequential(
            nn.Linear(2 * d + 256 + 4, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU()
        )
        self.gru = nn.GRUCell(d, hidden)
        self.stop_shared = nn.Linear(hidden, 1)
        self.stop_aperture = nn.Linear(hidden, 1) if condition_stop else None
        self.action_type = nn.Linear(hidden, 2)
        self.add = nn.Sequential(
            nn.Linear(hidden + 2, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.delete = nn.Sequential(
            nn.Linear(hidden + 2, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def encode(self, b):
        ep = self.points(b["points"], b["point_mask"])
        ea = self.anchors(b["anchors"], b["anchor_mask"])
        em = self.map(b["reveal"][:, None])
        return self.state(torch.cat([ep, ea, em, b["globals"]], -1))

    def step(self, b, h=None, stop_mode="shared"):
        z = self.encode(b)
        h = self.gru(
            z,
            (
                h
                if h is not None
                else torch.zeros(len(z), self.gru.hidden_size, device=z.device)
            ),
        )
        stop = self.stop_shared(h).squeeze(-1)
        if stop_mode == "aperture" and self.stop_aperture is not None:
            stop = self.stop_aperture(h).squeeze(-1)
        grid = b["grid_xy"]
        add = self.add(
            torch.cat([h[:, None, :].expand(-1, grid.shape[1], -1), grid], -1)
        ).squeeze(-1)
        anc = b["anchors"]
        dele = self.delete(
            torch.cat([h[:, None, :].expand(-1, anc.shape[1], -1), anc], -1)
        ).squeeze(-1)
        return {
            "stop": stop,
            "type": self.action_type(h),
            "add": add,
            "delete": dele,
            "h": h,
        }
