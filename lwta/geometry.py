"""Line-of-sight utilities.

Obstacles are oriented rectangles given as (center, length, width, heading).
A sight line from an origin to a target is blocked when it passes through any
rectangle before reaching the target. Everything is vectorized over targets and
rectangles.
"""

from __future__ import annotations

import numpy as np

Rect = tuple  # (center: np.ndarray, length: float, width: float, heading: float)


def _pack(rects: list[Rect]):
    centers = np.array([r[0] for r in rects], float).reshape(-1, 2)
    half = np.array([[r[1] / 2, r[2] / 2] for r in rects], float).reshape(-1, 2)
    h = np.array([r[3] for r in rects], float)
    c, s = np.cos(h), np.sin(h)
    rot = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)   # (R, 2, 2) world -> rect
    return centers, half, rot


def visible(origin: np.ndarray, targets: np.ndarray, rects: list[Rect], t_max: float = 0.999) -> np.ndarray:
    """Which targets can be seen from origin, given blocking rectangles.

    A rectangle that contains the target does not block it (the target is on that
    object, so the object itself is what you see).
    """
    targets = np.atleast_2d(np.asarray(targets, float))
    if not rects:
        return np.ones(len(targets), bool)
    centers, half, rot = _pack(rects)
    o = np.einsum("rij,rj->ri", rot, np.asarray(origin, float) - centers)          # (R, 2)
    t = np.einsum("rij,rnj->rni", rot, targets[None] - centers[:, None])           # (R, N, 2)
    d = t - o[:, None]
    t0 = np.zeros(t.shape[:2])
    t1 = np.ones(t.shape[:2])
    ok = np.ones(t.shape[:2], bool)
    for axis in (0, 1):
        hb = half[:, axis][:, None]
        oa = o[:, axis][:, None]
        for p, q in ((-d[..., axis], oa + hb), (d[..., axis], hb - oa)):
            parallel = np.abs(p) < 1e-12
            ok &= ~(parallel & (q < 0))
            r = q / np.where(parallel, 1.0, p)
            t0 = np.where(~parallel & (p < 0), np.maximum(t0, r), t0)
            t1 = np.where(~parallel & (p > 0), np.minimum(t1, r), t1)
    hit = ok & (t0 < t1) & (t0 < t_max) & (t1 > 1e-6)
    inside = (np.abs(t) <= half[:, None, :]).all(-1)
    return ~(hit & ~inside).any(0)


def point_in_rect(points: np.ndarray, rect: Rect) -> np.ndarray:
    center, length, width, heading = rect
    c, s = np.cos(heading), np.sin(heading)
    rot = np.array([[c, s], [-s, c]])
    p = (np.atleast_2d(points) - center) @ rot.T
    return (np.abs(p[:, 0]) <= length / 2) & (np.abs(p[:, 1]) <= width / 2)
