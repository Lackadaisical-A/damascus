"""CPU-only PAUL Stack regressions. No robot, camera or model connection."""

from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from damascus.policy import tool
from damascus.ring_demos import grasp_offset
from damascus.ring_inference import PHASES, Inconclusive, forecast, predict, update
from damascus.stack_cad import contour_fit
from damascus.stack_plan import StackLayout, center_of_grip, decode, moves, plan_stack
from damascus.stack_policy import _RING, virtual_demo
from damascus.stack_run import carried
from damascus.stack_vision import RingDisplay, project
from tests.test_stack import PROJECTION, K, T, picture
from tests.test_transfer import station


def test_reversed_grasp_from_measured_poses_not_assumed_inside_finger():
    layout = StackLayout.example(-0.181)
    poses = dict(moves(layout, [0] * 6))
    rows = []
    for n in range(5):
        pose = poses["Grip"].copy()
        pose[4] += n * 3
        tcp = tool(pose)
        ring = tcp[:3, 3] + tcp[:3, :3] @ [-0.014, 0.001, 0.024]
        rows.append([n * 0.1, *pose, *ring, *layout.peg])
    rows[0][7] += 0.050
    assert np.allclose(
        grasp_offset(np.asarray(rows), 0, 5, layout), [-0.014, 0.001, 0.024]
    )


def test_outline_survives_an_occluded_side_never_fabricates_an_empty_grasp(monkeypatch):
    scene = StackLayout.example(-0.181)
    pose = dict(moves(scene, [0] * 6))["Lift"]
    center = center_of_grip(pose, scene)
    uv = project(_RING + center, K, T)
    image, depth = picture(scene, post=False)
    image[:] = 211
    frame = SimpleNamespace(
        stack={"peg": scene.peg},
        projection=PROJECTION,
        color=image,
        images=SimpleNamespace(depth=depth),
    )
    monkeypatch.setattr("damascus.stack_run.surfaces", lambda: (_RING, None))
    monkeypatch.setattr("damascus.stack_run.fit_ring", lambda *args: None)
    assert not carried(frame, pose, scene)
    cv2.fillConvexPoly(image, cv2.convexHull(np.rint(uv).astype("i")), (18, 18, 18))
    assert contour_fit(image, uv, uv[uv[:, 0] < uv[:, 0].mean() - 8]) is not None
    assert contour_fit(image, uv, uv) is None
    assert carried(frame, pose, scene)
    frame.stack["ring"] = scene.ring
    assert not carried(frame, pose, scene)
    del frame.stack["ring"]
    depth[:] = 0
    assert not carried(frame, pose, scene)


def test_partial_rim_display_does_not_supply_a_start_position(monkeypatch):
    scene = StackLayout.example(-0.181)
    image, depth = picture(scene, post=False)
    display = RingDisplay()
    monkeypatch.setattr("damascus.stack_vision.surfaces", lambda: (_RING, None))
    monkeypatch.setattr("damascus.stack_vision.fit_ring", lambda *args, **kwargs: None)
    display.register(
        {"ring": scene.ring, "peg": scene.peg},
        0,
        depth,
        K,
        T,
        image.copy(),
        None,
        None,
        image,
    )
    report = {"peg": scene.peg}
    display.register(report, 0.1, depth, K, T, image.copy(), None, None, image)
    assert report["rimOutline"]["points"] >= 23 and "trackedRing" in report
    assert "ring" not in report and not report.get("teachingReady")
    display.register(report := {}, 3, depth, K, T, image.copy(), None, None, image)
    assert "trackedRing" not in report


class Model:
    ready = True

    def __init__(self):
        self.requests = []

    def ring_horizons(self, contexts, observations, cancel):
        assert len(contexts) == 4
        self.requests.append(len(observations))
        out = []
        for obs in observations:
            base = tool(obs.pose)
            high = base[2, 3] > -0.075
            target = base.copy()
            if high:
                target[:3, 3] += (
                    [0.001, 0.001, -0.045] if obs.opened else [-0.01, 0.050, 0]
                )
            out.append(
                {"targets": [target.tolist()], "grips": [int(obs.opened == high)]}
            )
        return out


def test_four_real_queries_change_future_motion_and_require_jaw_predictions():
    s, _ = station()
    try:
        scene = StackLayout.example(s.workspace.z)
        contexts = [virtual_demo(scene.floor) for _ in range(4)]
        model = Model()
        cancel = Event()
        guidance, predictions = forecast(model, contexts, scene, cancel)
        assert tuple(p["label"] for p in predictions) == PHASES
        start = dict(moves(scene, [0] * 5 + [18]))["Set opening"]
        route, _ = plan_stack(
            scene, start, s.rig.encoder, s.rig.grip_bounds, guidance=guidance
        )
        assert route.carry_via is not None
        for i, (label, raw) in enumerate(route.goals):
            if label not in PHASES:
                continue
            pose = decode(raw, s.rig.encoder, s.rig.grip_bounds)
            guidance, changed, detail = update(
                model,
                contexts,
                guidance,
                route,
                i,
                scene,
                pose,
                {"ring": scene.ring, "peg": scene.peg},
                cancel,
            )
            if label in ("Thread", "Straddle"):
                assert not changed and detail["jaw"] == (
                    "open" if label == "Thread" else "close"
                )
            else:
                assert changed.goals[: i + 1] == route.goals[: i + 1]
                route = changed
        assert model.requests == [2, 2, 1, 1, 1, 1]
    finally:
        s.close()


def test_no_scripted_fallback_when_model_is_still(monkeypatch):
    model = Model()
    model.ring_horizons = lambda ctx, obs, cancel: [
        {"targets": [tool(o.pose).tolist()], "grips": [int(o.opened)]} for o in obs
    ]
    scene = StackLayout.example(-0.18)
    ctx = [virtual_demo(scene.floor)]
    with pytest.raises(Inconclusive):
        forecast(model, ctx, scene, Event())
    monkeypatch.setattr(
        "damascus.ring_inference.moves", lambda *a: pytest.fail("No scripted rollout")
    )
    assert "stalled" in predict(model, ctx, Event())["reason"]


def test_both_windows_keep_real_grip_transitions_and_order():
    from damascus.policy import Observation
    from damascus.ring_inference import ring_waypoints

    cloud = np.zeros((2048, 3), dtype="f")
    ctx = [Observation([0] * 6, cloud, not 36 <= i < 74, i * 0.1) for i in range(90)]
    matrices = np.tile(np.eye(4), (len(ctx), 1, 1))
    matrices[:36, 0, 3] = np.linspace(0.48, 0.24, 36)
    matrices[36:, 0, 3] = 0.24
    matrices[36:74, 2, 3] = np.sin(np.linspace(0, np.pi, 38)) * 0.1
    matrices[36:74, 1, 3] = np.linspace(0, 0.15, 38)
    pickup = ring_waypoints(ctx, matrices, True)
    placement = ring_waypoints(ctx, matrices, False)
    for ix in [pickup, placement]:
        assert len(ix) == 10 and all(np.diff(ix) > 0) and {35, 36} <= set(ix)
    assert pickup[0] > 0 and pickup[-1] < 74
    assert {74, 78} <= set(placement)


def test_elevated_peg_uses_its_own_reach_and_still_requires_sweep():
    from dataclasses import replace

    from damascus.ring_inference import Guidance
    from damascus.stack_vision import measure_stack

    s, _ = station()
    try:
        z = s.workspace.z
        layout = StackLayout((0.2399, 0.0472, z), (0.2175, 0.1769, z), z, 0.8)
        layout.check()
        image, depth = picture(layout)
        report = measure_stack(image, depth, K, T, z, 0, image.copy())
        assert not report["issues"]
        assert 240 < report["pegRangeMm"] <= 253
        start = dict(moves(layout, [0] * 5 + [18]))["Set opening"]
        plan_stack(
            layout,
            start,
            s.rig.encoder,
            s.rig.grip_bounds,
            guidance=Guidance((0.001, -0.003, -0.076), (0.046, -0.004)),
        )
        with pytest.raises(ValueError, match="guides"):
            replace(layout, peg=(0.225, 0.19, z)).check()
        with pytest.raises(ValueError, match="guides"):
            replace(layout, ring=(0.2175, 0.1769, z), peg=layout.ring).check()
    finally:
        s.close()
