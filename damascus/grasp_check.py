"""Condition the model from measured jaw travel and audit a pick-and-place example."""

from dataclasses import replace

import numpy as np

from .policy import tool


def hand_states(samples):
    """Recover open and closed labels from measured strokes in either teaching mode.

    Preserve recorded joints, geometry and timestamps. Keep the original states
    when the hand barely moved or the two positions are not distinguishable.
    """
    # Respect existing two-state labels from previous sessions. Only repair
    # a collapsed range, e.g. both ends below the legacy absolute threshold.
    if len(samples) < 10 or any(s.opened != samples[0].opened for s in samples):
        return samples
    jaws = np.array([s.pose[-1] for s in samples])
    low, high = np.percentile(jaws, [10, 90])
    span = high - low
    if span < 6:
        return samples
    # Three-sample median rejects isolated encoder noise. Hysteresis keeps one
    # transition per stroke when the operator pauses near the midpoint.
    smooth = np.median(
        np.lib.stride_tricks.sliding_window_view(np.pad(jaws, 1, mode="edge"), 3),
        axis=1,
    )
    opened = bool(smooth[0] > (low + high) / 2)
    values = []
    for v in smooth:
        if v <= low + 0.4 * span:
            opened = False
        elif v >= low + 0.6 * span:
            opened = True
        values.append(opened)
    if min(values.count(True), values.count(False)) < 3:
        return samples
    return [
        replace(s, opened=v) if s.opened != v else s
        for s, v in zip(samples, values, strict=True)
    ]


def hand_preview(samples):
    """Find a wide grasp after the initial keyboard opening, for 3D preview.

    With a wide part the only crossing of the default threshold may be the
    initial opening. Require a settled jaw before the approach and one
    sustained close and release. Leave the complete recording untouched.
    """
    if len(samples) < 11 or samples[0].opened:
        return samples
    first = next((i for i, s in enumerate(samples) if s.opened), None)
    if first is None or not all(s.opened for s in samples[first:]):
        return samples
    jaws = np.array([s.pose[-1] for s in samples[first:]])
    if len(jaws) < 10:
        return samples
    opened = np.percentile(jaws, 90)
    windows = np.lib.stride_tricks.sliding_window_view(jaws, 3)
    at_rest = np.flatnonzero(
        (np.min(windows, axis=1) >= opened - 2) & (np.ptp(windows, axis=1) <= 2)
    )
    if not len(at_rest):
        return samples
    start = first + int(at_rest[0])
    tail = samples[start:]
    if len(tail) < 10 or tail[0].estimated:
        return samples
    events = hand_states(tail)
    changes = [
        i for i in range(1, len(events)) if events[i].opened != events[i - 1].opened
    ]
    if len(changes) != 2 or not events[0].opened or not events[-1].opened:
        return samples
    close, release = changes
    if close < 3 or release - close < 3 or len(events) - release < 3:
        return samples
    if events[close].estimated or events[release].estimated:
        return samples
    return events


def live_opening(samples, current):
    """Classify a live observation in the same jaw range as its demo."""
    opened = [s.pose[-1] for s in samples if s.opened]
    closed = [s.pose[-1] for s in samples if not s.opened]
    if opened and closed:
        hi, lo = np.median(opened), np.median(closed)
        opened_now = bool(current.pose[-1] > (lo + hi) / 2)
        if hi - lo >= 6 and current.opened != opened_now:
            return replace(current, opened=opened_now)
    return current


def pad_points(points, tcp):
    local = (points - tcp[:3, 3]) @ tcp[:3, :3]
    x, y, z = local.T
    inside = (x >= -0.055) & (x <= 0.005) & (abs(y) < 0.020) & (abs(z) < 0.026)
    return local, inside


def nearest_mm(points, tcp):
    return round(float(np.linalg.norm(points - tcp[:3, 3], axis=1).min()) * 1000)


def gap_line(points, tcp):
    """Exact endpoints in metres, before downsampling points for the UI."""
    pad = tcp[:3, 3]
    closest = points[np.linalg.norm(points - pad, axis=1).argmin()]
    return [*pad.tolist(), *closest.tolist()]


def audit_demo(samples):
    """Report actual measurements, never translate an object to fit a grasp."""
    changes = [
        i for i in range(1, len(samples)) if samples[i].opened != samples[i - 1].opened
    ]
    check = dict(
        transitions=len(changes),
        problem="",
        closeTime=None,
        releaseTime=None,
        nearestMm=None,
    )
    if not samples[0].opened or len(changes) != 2:
        check["problem"] = (
            "Teach one open, close, then release cycle. Start and finish with the jaws open."
        )
        return check
    close, release = changes
    capture = samples[close]
    check.update(
        closeIndex=close,
        releaseIndex=release,
        closeTime=round(capture.stamp - samples[0].stamp, 2),
        releaseTime=round(samples[release].stamp - samples[0].stamp, 2),
    )
    if capture.estimated or samples[release].estimated:
        check["problem"] = (
            "The part was hidden at pickup or release. Keep both events in view."
        )
        return check
    tcp = tool(capture.pose)
    _, inside = pad_points(capture.cloud[:1024], tcp)
    mm = nearest_mm(capture.cloud[:1024], tcp)
    check["nearestMm"] = mm
    if inside.sum() < 12:
        check["gap"] = gap_line(capture.cloud[:1024], tcp)
        check["problem"] = (
            f"Taught pickup · nearest part point {mm} mm from the fixed pad. "
            "In Mask, check the yellow cross against the fixed finger, then check the part outline and pivot."
        )
    return check
