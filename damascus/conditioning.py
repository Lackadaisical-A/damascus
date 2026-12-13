"""Select the ten observations for a single physical pick and place."""

import numpy as np


def cycle(samples):
    """A closed starting position may include a single opening before the pick."""
    changes = [
        i for i in range(1, len(samples)) if samples[i].opened != samples[i - 1].opened
    ]
    if not samples or not samples[-1].opened:
        return None
    if samples[0].opened and len(changes) == 2:
        return 0, *changes
    if not samples[0].opened and len(changes) == 3:
        first, close, release = changes
        # Allow the jaws to finish the initial stroke, without waiting for
        # (or clipping away) the actual approach.
        for i in range(first + 1, min(close, first + 8)):
            if abs(samples[i].pose[-1] - samples[i - 1].pose[-1]) < 1:
                return i, close, release
        return first, close, release
    return None


def waypoints(samples, poses):
    """Allocate slots by phase and distance travelled, independent of pauses.

    Keep the full sensor series for replay, validation and aperture estimates.
    Other tasks and very short stages use the upstream sampler unchanged.
    """
    events = cycle(samples)
    if events is None:
        return None
    first, close, release = events
    if close - first < 4 or release - close < 4 or release >= len(samples) - 1:
        return None
    xyz = poses[:, :3, 3]

    def along(start, end, fractions):
        distance = np.linalg.norm(np.diff(xyz[start : end + 1], axis=0), axis=1)
        path = np.cumsum(np.r_[0.0, distance])
        if path[-1] < 0.015:
            return []
        chosen = []
        for j, fraction in enumerate(fractions):
            nearest = int(np.argmin(abs(path - fraction * path[-1]))) + start
            lower = chosen[-1] + 1 if chosen else start + 1
            upper = end - (len(fractions) - j)
            chosen.append(min(max(lower, nearest), upper))
        return chosen

    # Last open pose at the pickup, then close. Keep three *closed*
    # observations on the way to the tray before the first open sample.
    pre = close - 1
    while pre > first + 3 and np.linalg.norm(xyz[pre - 1] - xyz[close]) < 0.002:
        pre -= 1
    approach = along(first, pre, (1 / 3, 0.8))
    carry = along(close, release, (0.27, 0.55, 0.92))
    if not approach or not carry:
        return None
    indices = [first, *approach, pre, close, *carry, release, len(samples) - 1]
    if any(samples[i].estimated for i in indices):
        return None
    return indices
