from __future__ import annotations
import numpy as np
from sklearn.metrics import silhouette_score, adjusted_rand_score

W, H = 800.0, 500.0


def nearest_labels(points, anchors):
    x = np.asarray(points, float)
    a = np.asarray(anchors, float)
    if len(a) == 0:
        return np.full(len(x), -1, dtype=np.int64)
    return ((x[:, None, :] - a[None, :, :]) ** 2).sum(2).argmin(1)


def quality(points, anchors):
    y = nearest_labels(points, anchors)
    k = len(np.unique(y))
    if k < 2 or k >= len(points):
        return np.nan
    return float(silhouette_score(np.asarray(points, float), y))


def ari(points, a, b):
    return float(
        adjusted_rand_score(nearest_labels(points, a), nearest_labels(points, b))
    )


def cell_of(xy, gx, gy):
    x, y = np.asarray(xy, float)
    return int(np.clip(x / W * gx, 0, gx - 1)) * gy + int(
        np.clip(y / H * gy, 0, gy - 1)
    )


def cell_center(c, gx, gy):
    return np.array([((c // gy) + 0.5) * W / gx, ((c % gy) + 0.5) * H / gy], np.float32)


def raster(points, gx, gy, weights=None):
    z = np.zeros((gx, gy), np.float32)
    if len(points) == 0:
        return z
    for i, p in enumerate(points):
        c = cell_of(p, gx, gy)
        z[c // gy, c % gy] += 1 if weights is None else weights[i]
    if z.max() > 0:
        z /= z.max()
    return z


def remove_nearest(anchors, xy):
    a = np.asarray(anchors, float)
    j = int(((a - np.asarray(xy, float)) ** 2).sum(1).argmin())
    return np.delete(a, j, axis=0), j
