"""No camera, serial port or policy required."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from damascus.bottle import Bottle, pads
from damascus.feedback import Reading, consistent_error
from damascus.library_api import finger_report, outlined_view
from damascus.open_jaws import measure_open
from damascus.pad_detector import project
from damascus.policy import Observation
from tests.test_feedback import FLOOR, wall
from tests.test_pad_scan import render_frame
from tests.test_transfer import station

OPEN = [14.7, 98.7, -8.3, -53.15, 90.8, 52.5]
CLOSED = 18.5
CENTER = pads(OPEN, CLOSED).mean(0)[:2]
BOTTLE = Bottle(CENTER + [0.008, -0.002], 0.017, 0.053)


def measurement(delta):
    frame, _ = render_frame(OPEN, delta, opening=OPEN[5])
    # Pink cap in front of the far pad. Depth holes remain holes.
    cap = np.column_stack([wall(BOTTLE.center)[:, :2], np.full(1056, FLOOR + 0.053)])
    raw, depth = project(frame.projection, cap)
    x, y = np.rint(raw).astype(int).T
    good = frame.images.depth[y, x] > depth
    frame.images.depth[y[good], x[good]] = depth[good]
    frame.color[y[good], x[good]] = [80, 35, 195]
    return frame


def bottle_frame(delta):
    frame = measurement(delta)
    uv, z = project(frame.projection, wall(BOTTLE.center))
    x, y = np.rint(uv).astype(int).T
    seen = frame.images.depth[y, x] > z
    frame.images.depth[y[seen], x[seen]] = z[seen]
    frame.color[y[seen], x[seen]] = [190, 190, 190]
    model = SimpleNamespace(mask=lambda image: image[:, :, 1] > 145)
    x0, x1 = x.min(), x.max()
    y0, y1 = y.min(), y.max()
    polygon = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    frame.picks = (SimpleNamespace(polygon=polygon, model=model), True)
    return frame


def test_open_fingers_recover_displacement_and_require_both_depths():
    delta = np.array([-0.004, 0.001, -0.002])
    frame = measurement(delta)
    actual = measure_open(frame, OPEN, BOTTLE, FLOOR)
    assert actual.delta is not None, actual.detail
    np.testing.assert_allclose(actual.delta, delta, atol=0.0015)
    coords, _ = project(frame.projection, pads(OPEN) + delta)
    y, x = np.ogrid[:720, :1280]
    for u, v in coords:
        depth = frame.images.depth.copy()
        depth[(y - v) ** 2 + (x - u) ** 2 < 34**2] = 0
        missing = SimpleNamespace(
            color=frame.color,
            projection=frame.projection,
            images=SimpleNamespace(depth=depth),
        )
        assert measure_open(missing, OPEN, BOTTLE, FLOOR).delta is None
    frame.images.depth.fill(0)
    assert measure_open(frame, OPEN, BOTTLE, FLOOR).delta is None


def test_finger_diagnostic_reports_reach_without_a_route():
    part = wall(BOTTLE.center)[:1024]
    cloud = np.vstack([part, part + [0, 0.2, 0]])
    views = [Observation(OPEN, cloud, True, i * 0.05) for i in range(9)]
    samples = [
        views[0],
        replace(views[1], pose=[*OPEN[:5], CLOSED], opened=False),
        views[2],
    ]
    frames = [bottle_frame([-0.004, 0.001, -0.002]) for _ in range(3)]
    result = finger_report(samples, views, frames, FLOOR)
    assert result["matches"] == 3 and "transferId" not in result
    assert not result["outOfTolerance"]
    assert result["modelGapMm"] - result["visibleGapMm"] == pytest.approx(2, abs=1.5)
    assert result["forwardMm"] == pytest.approx(12, abs=2)
    assert result["leftMm"] == pytest.approx(-3, abs=2)
    with pytest.raises(ValueError, match="12 mm"):
        consistent_error([np.array([0.014, 0, 0])] * 3)
    high = [bottle_frame([-0.004, -0.009, -0.011]) for _ in range(3)]
    report = finger_report(samples, views, high, FLOOR)
    assert report["outOfTolerance"] and report["mismatchMm"] > 12
    assert "transferId" not in report
    for frame in high:
        frame.images.depth[frame.color[:, :, 1] > 145] = 0
    with pytest.raises(ValueError, match="bottle wall"):
        finger_report(samples, views, high, FLOOR)


def test_snapshot_uses_only_current_pixels_in_the_outline():
    frame = bottle_frame([0, 0, 0])
    # The color tracker picked up another surface. The original data stays intact.
    obs = Observation(OPEN, np.ones((2048, 3)), True, 0)
    view = outlined_view(frame, obs, FLOOR)
    assert np.all(view.cloud[1024:] == 1) and np.all(obs.cloud == 1)
    np.testing.assert_allclose(
        Bottle.fit(view.cloud[:1024], FLOOR).center, BOTTLE.center, atol=0.003
    )
    frame.images.depth.fill(0)
    with pytest.raises(ValueError, match="Trace"):
        outlined_view(frame, obs, FLOOR)


@pytest.mark.parametrize(
    "fault", [None, "too far", "loaded", "moving", "unverified", "second", "low"]
)
def test_short_reach_retraces_only_checked_open_segments(fault):
    s, t = station()
    try:
        raw = t.route.origin
        lower = (raw[0] + 15, *raw[1:])
        align = (raw[0] + 30, *raw[1:])
        t.route = replace(
            t.route,
            goals=(
                ("Set opening", raw),
                ("Lower", lower),
                ("Align", align),
                ("Grip", (*align[:5], align[5] - 200)),
            ),
        )
        t.index = 2
        t.closed = CLOSED
        s.rig.pose = OPEN
        t.decode = Mock(return_value=OPEN)
        t.bottle = BOTTLE
        reading = Reading(
            "table",
            BOTTLE.center,
            SimpleNamespace(opened=True),
            np.array([-0.004, 0.001, -0.002]),
        )
        if fault == "too far":
            reading.center = CENTER + [0.022, 0]
        elif fault == "loaded":
            s.rig.state["loads"]["gripper"] = 209
        elif fault == "moving":
            t.bottle = replace(BOTTLE, center=BOTTLE.center + [0.008, 0])
        elif fault == "unverified":
            reading.pad_delta = None
        elif fault == "second":
            t.realigned = True
        elif fault == "low":
            reading.pad_delta = np.array([0, 0, -0.011])
        if fault:
            with pytest.raises(ValueError):
                t.decide(s, "Align", reading)
            assert t.proposed is None
        else:
            assert t.decide(s, "Align", reading)
            t.proposed.validate(raw, t.route.limits, continuation=True)
            assert t.proposed.goals[:3] == t.route.goals[:3]
            assert [q for _, q in t.proposed.goals[3:]] == [lower, raw, raw]
            assert t.proposed.goals[-1][0] == "Set opening"
            assert t.realigned and t.tries == 1
            assert all(q[-1] == raw[-1] for _, q in t.proposed.goals)
            s.rig.robot.begin_transfer.assert_not_called()
            with pytest.raises(ValueError, match="still"):
                t.decide(s, "Align", reading)
    finally:
        s.close()
