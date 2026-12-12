"""Deterministic block-and-tray fixture. Always labeled. Never opens serial ports."""

import numpy as np
from .policy import HOME, Observation, tool

TIMELINE = [
    (0, HOME),
    (1.8, [30, -25, 50, 60, 0, 72]),
    (2.4, [30, -25, 50, 60, 0, 18]),
    (4, [30, -25, 17, 60, 0, 18]),
    (6, [-34, -25, 17, 60, 0, 18]),
    (7.4, [-34, -25, 46, 60, 0, 18]),
    (8, [-34, -25, 46, 60, 0, 72]),
    (9.5, [-34, -25, 17, 60, 0, 72]),
]
END = TIMELINE[-1][0]
BLOCK = tool(TIMELINE[1][1])[:3, 3]
TRAY = tool(TIMELINE[5][1])[:3, 3]


def pose_at(t):
    for (a, start), (b, end) in zip(TIMELINE, TIMELINE[1:]):
        if t < b:
            u = max(0, (t - a) / (b - a))
            u = u * u * (3 - 2 * u)
            return ((1 - u) * np.array(start) + u * np.array(end)).tolist()
    return TIMELINE[-1][1].copy()


def box(center, size, count):
    rng = np.random.default_rng(214)
    points = rng.uniform(-0.5, 0.5, (count, 3))
    points[np.arange(count), rng.integers(0, 3, count)] = rng.choice([-0.5, 0.5], count)
    return (points * size + center).astype("f")


def block_at(t, pose):
    if t < 2.1:
        return BLOCK
    if t > 7.7:
        return [*TRAY[:2], 0.024]
    return tool(pose)[:3, 3]


def observe(t):
    pose = pose_at(t)
    center = block_at(t, pose)
    pts = [
        box(center, [0.036] * 3, 800),
        box([*TRAY[:2], 0.004], [0.115, 0.10, 0.008], 448),
    ]
    for sign in (-1, 1):
        pts.extend(
            [
                box([TRAY[0] + sign * 0.055, TRAY[1], 0.012], [0.005, 0.1, 0.024], 200),
                box(
                    [TRAY[0], TRAY[1] + sign * 0.048, 0.012], [0.115, 0.005, 0.024], 200
                ),
            ]
        )
    return Observation(pose, np.concatenate(pts), pose[-1] > 38, t)
