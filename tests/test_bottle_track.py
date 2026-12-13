"""Oblique RGB-D views with cap-colored distractors and measured lifts."""

from types import SimpleNamespace

import numpy as np
import pytest

from damascus.bottle import Bottle
from damascus.camera import base_projection
from damascus.feedback import bottle_surface
from damascus.pad_detector import project
from damascus.targets import Pick, Targets

FLOOR = -0.181
K = np.array([[840, 0, 640], [0, 840, 360], [0, 0, 1]])
BASE = np.array([0.26, 0, FLOOR])
PINK = (88, 18, 195)


def view():
    eye = np.array([0.26, 0.58, 0.40])
    forward = BASE + [0, 0, 0.04] - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    t = np.eye(4)
    t[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    t[:3, 3] = eye
    return t


T = view()
PROJECTION = base_projection(T, K, 1280, 720)


def scene(offset=(0, 0, 0), *, cap=True, wall=True):
    color = np.full((720, 1280, 3), 200, np.uint8)
    depth = np.zeros((720, 1280), np.float32)
    base = BASE + offset

    def paint(points, bgr):
        pixels, z = project(PROJECTION, np.asarray(points).reshape(3, -1).T + base)
        order = z.argsort()[::-1]
        x, y = np.rint(pixels[order]).astype(int).T
        depth[y, x] = z[order]
        color[y, x] = bgr

    if wall:
        a, z = np.meshgrid(np.linspace(0.06, 3.08, 135), np.linspace(0.005, 0.052, 95))
        paint([0.017 * np.cos(a), 0.017 * np.sin(a), z], (195, 195, 190))
    if cap:
        a, z = np.meshgrid(np.linspace(0.06, 3.08, 135), np.linspace(0.052, 0.068, 50))
        paint([0.017 * np.cos(a), 0.017 * np.sin(a), z], PINK)
        x, y = np.mgrid[-0.017:0.017:85j, -0.017:0.017:85j]
        disc = np.hypot(x, y) < 0.017
        paint([x[disc], y[disc], np.full(disc.sum(), 0.068)], PINK)
    # Static dark tray and an unrelated, similarly colored wrist.
    color[330:391, 795:855] = 20
    depth[330:391, 795:855] = 0.76
    color[300:370, 715:754] = PINK
    depth[300:370, 715:754] = 0.71
    return color, depth


def select(image):
    pixel, _ = project(PROJECTION, BASE + [0, 0, 0.068])
    pick = Pick.bottle(image, *(pixel / [1280, 720]).tolist())
    tray = Pick.trace(
        image,
        [
            [x / 1280, y / 720]
            for x, y in [(795, 330), (854, 330), (854, 390), (795, 390)]
        ],
    )
    return Targets((pick, tray))


def observe(targets, scene, grip=None, raw=None):
    _, cloud, _ = targets.segment(*scene, K, T, FLOOR, gripper=grip, raw_depth=raw)
    return cloud


def test_click_captures_wall_and_policy_cloud_without_wrist():
    image, depth = scene()
    targets = select(image)
    cloud = observe(targets, (image, depth))
    assert targets.tracking == "visible"
    assert targets.bottle.report()["wallPixels"] > 250
    # One pixel at this range spans about 1 mm on each edge.
    assert targets.bottle.report()["diameterMm"] == pytest.approx(34, abs=2)
    assert targets.bottle.report()["heightMm"] == pytest.approx(68, abs=2)
    assert cloud.shape == (2048, 3)
    assert np.linalg.norm(cloud[:1024, :2] - BASE[:2], axis=1).max() < 0.020
    bottle = Bottle.fit(cloud[:1024], FLOOR)
    assert np.linalg.norm(bottle.center - BASE[:2]) < 0.001
    frame = SimpleNamespace(picks=targets.picks, projection=PROJECTION, color=image)
    confirmed = bottle_surface(frame, depth, bottle.center, FLOOR, bottle)
    assert confirmed and np.linalg.norm(confirmed[0].center - BASE[:2]) < 0.002


def test_lid_or_wall_alone_cannot_start_or_steal_track():
    image, depth = scene(wall=False)
    targets = select(image)
    with pytest.raises(ValueError, match="colored center"):
        Pick.bottle(image, 0.1, 0.1)
    assert observe(targets, (image, depth)) is None
    assert "wall" in targets.issues["Block"]
    assert observe(targets, scene()) is not None
    reference = targets.bottle.pose.copy()
    assert observe(targets, scene((0.008, 0, 0), wall=False)) is not None
    assert targets.tracking == "partial" and targets.bottle.wall_count == 0
    np.testing.assert_allclose(targets.bottle.pose, reference)
    assert observe(targets, scene(cap=False)) is not None
    assert targets.tracking == "partial" and not targets.bottle.cap_seen
    assert observe(targets, scene(wall=False, cap=False)) is None
    assert targets.tracking == "missing"
    assert observe(targets, scene()) is not None
    assert targets.tracking == "visible"


@pytest.mark.parametrize("hidden_at_close", [False, True])
def test_obstruction_has_no_measured_cloud_and_reacquires_during_lift(hidden_at_close):
    image, depth = scene()
    targets = select(image)
    assert observe(targets, (image, depth)) is not None

    def grip(dz):
        tcp = np.eye(4)
        tcp[:3, 3] = BASE + [0, 0, 0.034 + dz]
        return tcp, True

    hidden = scene(wall=False, cap=False)
    raw = hidden[1].copy()
    raw[170:450, 595:685] = 0.53
    if hidden_at_close:
        assert observe(targets, hidden, grip(0), raw) is None
        assert targets.tracking == "covered"
    else:
        assert observe(targets, (image, depth), grip(0)) is not None
    for shift in (0.035, 0.070, 0.105):
        assert observe(targets, hidden, grip(shift), raw) is None
        assert targets.tracking == "covered"
        assert targets.estimate is not None
    lifted = observe(targets, scene((0, 0, 0.118)), grip(0.118))
    assert targets.tracking == "visible"
    assert lifted[:1024, 2].min() > FLOOR + 0.118


def test_no_grasp_or_jump_from_discontinuous_wrist():
    targets = select(scene()[0])
    tcp = np.eye(4)
    tcp[:3, 3] = BASE + [0, 0, 0.034]
    assert observe(targets, scene(), (tcp, True)) is None
    assert "jaws clear" in targets.issues["Block"]
    assert observe(targets, scene()) is not None
    assert observe(targets, scene(), (tcp, True)) is not None
    tcp[2, 3] += 0.11
    assert observe(targets, scene((0, 0, 0.11)), (tcp, True)) is None
    assert not targets.bottle.wall_count


def test_empty_closed_jaws_cannot_pull_the_search_off_a_stationary_bottle():
    pair = scene()
    targets = select(pair[0])
    assert observe(targets, pair) is not None
    tcp = np.eye(4)
    tcp[:3, 3] = BASE + [0.025, 0, 0.036]
    assert observe(targets, pair, (tcp, True)) is not None
    hidden = scene(cap=False, wall=False)
    raw = hidden[1].copy()
    raw[220:440, 580:750] = 0.48
    for _ in range(3):
        tcp[0, 3] += 0.038
        assert observe(targets, hidden, (tcp, True), raw) is None
    assert np.linalg.norm(targets.bottle.pose[:3, 3] - BASE) > 0.1
    cloud = observe(targets, pair, (tcp, True))
    assert targets.tracking == "visible" and targets.bottle.grip is None
    assert np.linalg.norm(Bottle.fit(cloud[:1024], FLOOR).center - BASE[:2]) < 0.002


def test_recover_tabletop_bump_only_after_two_consistent_depth_matches():
    targets = select(scene()[0])
    assert observe(targets, scene()) is not None
    for offset in (0.033, 0.033, 0.033):
        assert observe(targets, scene((offset, 0, 0), wall=False)) is None
    assert observe(targets, scene((0.032, 0, 0))) is None
    assert observe(targets, scene((0.039, 0, 0))) is None
    point = scene((0.039, 0, 0))
    assert observe(targets, point) is not None
    assert targets.tracking == "visible"
    assert targets.bottle.pose[0, 3] == pytest.approx(BASE[0] + 0.039, abs=0.002)


def test_no_retarget_to_distant_or_arm_adjacent_cap():
    targets = select(scene()[0])
    assert observe(targets, scene()) is not None
    tcp = np.eye(4)
    tcp[:3, 3] = BASE + [0, 0, 0.04]
    for _ in range(3):
        assert observe(targets, scene((0.075, 0, 0))) is None
        assert observe(targets, scene((0.035, 0, 0)), (tcp, False)) is None
    assert targets.tracking == "missing"


def test_reselecting_tray_keeps_bottle_location_but_requires_live_depth():
    targets = select(scene()[0])
    for millimeters in range(0, 51, 5):
        pair = scene((millimeters * 0.001, 0, 0))
        assert observe(targets, pair) is not None
    new_tray = select(scene()[0]).picks[1]
    updated = Targets((targets.picks[0], new_tray), previous=targets)
    assert observe(updated, scene(cap=False, wall=False)) is None
    assert observe(updated, pair) is not None
    assert updated.tracking == "visible"
    replaced = Targets(select(scene()[0]).picks, previous=updated)
    assert replaced.bottle.radius is None
    assert observe(replaced, scene()) is not None


def test_known_wall_must_have_fresh_height_and_curvature(monkeypatch):
    targets = select(scene()[0])
    assert observe(targets, scene()) is not None

    def unstable_fit(*args, **kwargs):
        raise ValueError("Unstable independent fit")

    monkeypatch.setattr(Bottle, "fit", unstable_fit)
    assert observe(targets, scene()) is not None
    assert targets.tracking == "visible" and targets.bottle.wall_count > 250
    color, depth = scene()
    depth[365:, :636] = depth[365:, 644:] = 0
    observe(targets, (color, depth))
    assert targets.tracking == "partial"
    assert observe(targets, scene(wall=False)) is not None
    assert targets.tracking == "partial" and targets.bottle.wall_count == 0
