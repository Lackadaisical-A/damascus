"""Offline tests for PAUL Stack. No serial, camera or policy access."""

import asyncio
import time
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from damascus.camera import Camera, Frame
from damascus.policy import tool
from damascus.stack_plan import (
    StackLayout,
    aligned,
    center_of_grip,
    check_obstacles,
    moves,
    plan_stack,
    recenter_stack,
    retry_stack,
    rim_distances,
)
from damascus.stack_run import (
    StackTransfer,
    carried,
    verify_waypoint,
    wait_for_post_plan_frame,
)
from damascus.stack_vision import (
    MAX_REACH,
    MIN_FORWARD,
    MIN_SPACING,
    TOP,
    circle,
    measure_stack,
    outlines,
    project,
    shadow_window,
    shape,
)
from damascus.targets import Targets
from damascus.workspace import PIVOT_X
from robot_control.joints import BODY, JOINTS
from robot_control.transfer import RingPinch, TransferDrive
from robot_control.wearable import load_config
from tests.test_rim_track import PROJECTION, K, T
from tests.test_transfer import station


def picture(layout, *, post=True, hole=True):
    image = np.full((720, 1280, 3), 230, np.uint8)
    y, x = np.mgrid[:720, :1280]
    rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(K).T @ T[:3, :3].T
    depth = ((layout.floor - T[2, 3]) / rays[:, :, 2]).astype("f")
    for ring, xy in ((True, layout.ring), (False, layout.peg)):
        contour = shape(np.array(xy), K, T, ring)
        cv2.fillConvexPoly(image, np.rint(contour).astype("i"), (28, 28, 28))
    if hole:
        center = project(np.array(layout.ring) + [0, 0, 0.009], K, T)
        cv2.ellipse(
            image,
            tuple(np.rint(center).astype(int)),
            (10, 6),
            0,
            0,
            360,
            (220, 220, 220),
            -1,
        )
    if post:
        for z in np.linspace(0.025, TOP - 0.003, 120):
            p = np.array(layout.peg) + [0, 0, z]
            uv = circle(p, 0.008, K, T)
            v = ((p - T[:3, 3]) @ T[:3, :3])[2]
            cv2.fillConvexPoly(depth, np.rint(uv).astype("i"), float(v))
    return image, depth


def test_ring_pinch_regulates_the_logged_weak_close_without_overtravel():
    grip = RingPinch(1729, 1716, 1527, 500)
    targets = [grip.update(1735, 36, 0.01, i / 100) for i in range(60)]
    assert min(targets) == targets[-1] == 1716
    assert max(abs(np.diff(targets))) <= 0.401
    assert grip.update(1735, 420, 0.01, 0.61) == 1716
    assert grip.update(1735, 460, 0.01, 0.62) > 1716
    assert grip.update(1754, 36, 0.01, 0.63) >= 1754 - 1527 * 0.018
    for i in range(50):
        assert grip.update(1735, 465, 0.01, 0.64 + i / 100) <= 1729


def test_ring_preload_tracks_effort_while_the_body_is_lifting():
    from tests.test_pad_scan import fake_bus

    s, _ = station()
    try:
        layout = StackLayout.example(s.workspace.z)
        start = aligned(layout, layout.ring, layout.floor + 0.158, 38)
        route, _ = plan_stack(layout, start, s.rig.encoder, s.rig.grip_bounds)
    finally:
        s.close()
    robot, arm, bus, timer = fake_bus()
    bus.position.update(dict(zip(JOINTS, route.origin, strict=True)))
    robot.cycle(arm, 0.01)
    robot.begin_transfer("preload", route)
    idx = 0
    samples = []
    for _ in range(3000):
        lifting = route.goals[idx][0] == "Lift"
        if lifting:
            bus.load["gripper"] = 460 if len(samples) < 6 else 28
        prior_writes = len(bus.writes)
        timer.now += 0.01
        robot.cycle(arm, 0.01)
        state = robot.snapshot()
        assert state["scan_index"] == idx, state["message"]
        if lifting:
            assert not state["scan_settled"]
            assert len(bus.writes) == prior_writes + 1
            samples.append(bus.position["gripper"])
            if len(samples) == 30:
                break
        if state["scan_settled"]:
            idx += 1
        robot.refresh_scan("preload", idx)
    assert route.guard.pinch_floor == 1707
    assert max(samples) > samples[0]
    assert min(samples) == samples[-1] == route.guard.pinch_floor


def test_dark_ring_uses_hole_and_light_support_and_real_post_height():
    layout = StackLayout.example(-0.181)
    for hole, post in ((True, True), (True, False), (False, True)):
        rgb, d = picture(layout, post=post, hole=hole)
        result = measure_stack(rgb, d, K, T, layout.floor, 0, rgb.copy())
        assert ("ring" in result) == hole
        assert ("peg" in result) == post
        if hole and post:
            assert not result["issues"]
            np.testing.assert_allclose(result["ring"], layout.ring, atol=0.002)
            np.testing.assert_allclose(result["peg"], layout.peg, atol=0.002)
            assert measure_stack(rgb, d, K, T, layout.floor, 0.03, rgb.copy())["issues"]


@pytest.mark.parametrize("post", [False, True])
def test_bright_peg_cold_start_needs_real_depth(post):
    layout = StackLayout.example(-0.181)
    image, depth = picture(layout, post=post)
    disk = shape(np.array(layout.peg), K, T, False)
    cv2.fillConvexPoly(image, np.rint(disk).astype("i"), (127, 127, 127))
    report = measure_stack(image, depth, K, T, layout.floor, 0, image.copy())
    assert ("peg" in report) == post
    assert "ring" in report
    if post:
        np.testing.assert_allclose(report["peg"], layout.peg, atol=0.002)


def test_oblique_view_corrects_the_center_for_measured_local_height():
    floor = -0.181
    for dz in (0.002, 0.0025, 0.003, 0.0035):
        layout = StackLayout.example(floor + dz)
        rgb, depth = picture(layout)
        view = measure_stack(rgb, depth, K, T, floor, 0, rgb.copy())
        assert view["supportOffsetMm"] == pytest.approx(1000 * dz, abs=0.02)
        if dz > 0.003:
            assert any("support height" in issue for issue in view["issues"])
        else:
            assert not view["issues"]
            np.testing.assert_allclose(view["ring"][:2], layout.ring[:2], atol=0.0005)
            assert view["ring"][2] == floor


@pytest.mark.parametrize("shadow", [65, 35])
def test_shadow_connected_to_ring_requires_a_real_hole(shadow):
    layout = StackLayout.example(-0.181)
    for hole in (True, False):
        rgb, d = picture(layout, hole=hole)
        u, v = np.rint(project(np.array(layout.ring) + [0, 0, 0.009], K, T)).astype(int)
        cv2.rectangle(rgb, (u - 6, v - 65), (u + 6, v - 11), (shadow,) * 3, -1)
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        assert not outlines(rgb, gray, d, K, T, layout.floor, 0, 112)[0]
        measured = measure_stack(rgb, d, K, T, layout.floor, 0, rgb.copy())
        assert ("ring" in measured) == hole
        if hole:
            np.testing.assert_allclose(measured["ring"], layout.ring, atol=0.002)


def hard_shadow(layout, span, *, hole=True):
    """The rim and arm shadow have identical RGB. Only the rim is raised."""
    image, flat = picture(layout, hole=hole)
    center = np.array(layout.ring)
    u, v = np.rint(project(center + [0, 0, 0.009], K, T)).astype(int)
    rim = np.zeros(flat.shape, np.uint8)
    cv2.fillConvexPoly(rim, np.rint(shape(center, K, T, True)).astype("i"), 1)
    wall = (rim > 0) & (image[:, :, 0] < 100)
    cv2.rectangle(image, (u - span, v - 60), (u + span, v - 10), (28,) * 3, -1)
    depth = flat.copy()
    depth[wall] *= (layout.floor + 0.018 - T[2, 3]) / (layout.floor - T[2, 3])
    return image, flat, depth


def test_depth_recovers_edges_in_a_shadow_with_no_rgb_boundary():
    layout = StackLayout.example(-0.181)
    image, flat, depth = hard_shadow(layout, 24)

    def detect(d):
        return measure_stack(image, d, K, T, layout.floor, 0, image.copy())

    # This much of the contour is invisible in RGB alone.
    assert "ring" not in detect(flat)
    report = detect(depth)
    assert report["ringEdges"] and report["ringFit"] >= 80 and not report["issues"]
    np.testing.assert_allclose(report["ring"], layout.ring, atol=0.001)
    assert "ring" not in detect(np.zeros_like(depth))
    # The same shape high above the desk is an obstruction, not a pickup.
    depth[depth != flat] -= 0.060
    assert "ring" not in detect(depth)
    image, _, depth = hard_shadow(layout, 24, hole=False)
    assert "ring" not in detect(depth)


def test_partial_shadow_handles_missing_black_depth_but_requires_real_support():
    layout = StackLayout.example(-0.181)
    image, flat, depth = hard_shadow(layout, 10)
    depth[depth != flat] = 0
    report = measure_stack(image, depth, K, T, layout.floor, 0, image.copy())
    assert report["ringEdges"] and not report["issues"]
    np.testing.assert_allclose(report["ring"], layout.ring, atol=0.001)
    assert "ring" not in measure_stack(
        image, depth, K, T, layout.floor, 0.03, image.copy()
    )


def test_shadowed_second_ring_cannot_be_hidden_by_a_full_outline():
    layout = StackLayout.example(-0.181)
    second = StackLayout((0.226, -0.070, layout.floor), layout.peg, layout.floor)
    clear, _ = picture(layout)
    dark, _, depth = hard_shadow(second, 10)
    image = np.minimum(clear, dark)
    report = measure_stack(image, depth, K, T, layout.floor, 0, image.copy())
    assert "ring" not in report
    assert any("Several possible ring" in issue for issue in report["issues"])


@pytest.mark.parametrize("step", ["Approach", "Set opening"])
def test_shadow_recovery_still_requires_the_checked_pickup(step):
    layout = StackLayout.example(-0.181)
    pose = aligned(layout, layout.ring, layout.floor + 0.158, 38)
    frame = SimpleNamespace(stack={"peg": layout.peg})
    with pytest.raises(ValueError, match="ring opening"):
        verify_waypoint(step, frame, pose, layout)
    moved = StackLayout(
        tuple(np.add(layout.ring, [0.009, 0, 0])), layout.peg, layout.floor
    )
    rgb, _, depth = hard_shadow(moved, 10)
    frame.stack = measure_stack(rgb, depth, K, T, layout.floor, 0, rgb.copy())
    assert frame.stack["ringEdges"]
    with pytest.raises(ValueError, match="mm from the checked pickup"):
        verify_waypoint(step, frame, pose, layout)
    verify_waypoint(step, frame, pose, moved)
    frame.stack["supportPct"] = 50
    with pytest.raises(ValueError, match="surface"):
        verify_waypoint(step, frame, pose, moved)


@pytest.mark.parametrize("rise", [0.0, 0.040])
def test_shadow_search_covers_both_sides_and_the_full_reach(rise):
    gray = np.empty((720, 1280), np.uint8)
    z = -0.181 + rise
    extent = np.sqrt(MAX_REACH**2 - (MIN_FORWARD - PIVOT_X) ** 2)
    for offset in (0, -130):
        k = K.copy()
        k[0, 2] += offset
        x0, y0, x1, y1 = shadow_window(gray, k, T, z)
        assert (x1 - x0) * (y1 - y0) < gray.size // 2
        for x, y in [
            (MIN_FORWARD, -extent),
            (MIN_FORWARD, extent),
            (PIVOT_X + MAX_REACH, 0),
        ]:
            uv = shape(np.array([x, y, z]), k, T, True).reshape(-1, 2)
            assert np.all(uv > [x0, y0]) and np.all(uv < [x1, y1])


def test_two_shadowed_rings_cannot_yield_a_single_target():
    scene = StackLayout.example(-0.181)
    images = []
    for center in [scene.ring, (0.226, -0.070, scene.floor)]:
        ring = StackLayout(center, scene.peg, scene.floor)
        rgb, d = picture(ring)
        u, v = np.rint(project(np.array(center) + [0, 0, 0.009], K, T)).astype(int)
        cv2.rectangle(rgb, (u - 6, v - 65), (u + 6, v - 11), (40, 40, 40), -1)
        images.append(rgb)
    combined = np.minimum(*images)
    report = measure_stack(combined, d, K, T, scene.floor, 0, combined.copy())
    assert "ring" not in report
    assert any("Several possible ring" in problem for problem in report["issues"])


def test_new_guides_preserve_real_spacing_and_reject_a_close_stand():
    scene = StackLayout.example(-0.181)
    assert 0.123 < np.linalg.norm(np.subtract(scene.ring, scene.peg)) < 0.128
    current = StackLayout(scene.ring, (0.233, 0.126, scene.floor), scene.floor)
    with pytest.raises(ValueError, match="Separate"):
        current.check()
    rgb, d = picture(current)
    report = measure_stack(rgb, d, K, T, current.floor, 0, rgb.copy())
    assert any(f"{MIN_SPACING * 1000:.0f} mm" in issue for issue in report["issues"])


def test_stack_never_generates_an_instant_policy_measurement():
    camera = Camera()
    layout = StackLayout.example(-0.181)
    image, d = picture(layout)
    camera.frame = Frame(time.perf_counter(), None, [], {}, image, True)
    camera.pick("stack")
    a = Targets(camera.picks)
    _, cloud, labels = a.segment(image, d, K, T, layout.floor)
    assert cloud is None and labels == ["Ring", "Peg"]
    assert a.tracking == "visible" and not a.stack["issues"]
    camera.frame = Frame(
        time.perf_counter(), None, [], {}, image, True, picks=camera.picks
    )
    with pytest.raises(ValueError):
        camera.pick("stack", height=float("nan"))
    camera.pick("standard")
    assert camera.picks == (None, None)


@pytest.mark.parametrize("rise", [0, 0.030])
def test_quantized_route_pinches_one_wall_and_threads_before_release(rise):
    s, _ = station()
    try:
        layout = StackLayout.example(s.workspace.z, rise)
        high = aligned(layout, layout.ring, layout.floor + 0.158, 38)
        route, preview = plan_stack(layout, high, s.rig.encoder, s.rig.grip_bounds)
        assert preview["clearanceMm"] >= (30 if rise else 4)
        assert all(9.5 < depth < 12 for depth in preview["insertionMm"])
        route.validate(route.origin, route.limits)
        frames = {f["label"]: f for f in preview["frames"]}
        grip = frames["Grip"]["pose"]
        entry = frames["Straddle"]["pose"]
        assert min(rim_distances(entry, layout.ring)) > 5
        assert max(abs(rim_distances(grip, layout.grasped))) < 0.75
        assert entry[:5] == grip[:5]
        assert frames["Straddle"]["ring"] == list(layout.ring)
        assert preview["slideMm"] == pytest.approx(8.65, abs=0.06)
        tcp = tool(entry)
        tip = tcp[:3, 3] + tcp[:3, 0] * (layout.inside - layout.slide)
        np.testing.assert_allclose(tip[:2], layout.ring[:2], atol=0.0006)
        np.testing.assert_allclose(
            center_of_grip(grip, layout), layout.grasped, atol=0.0006
        )
        verify_waypoint("Straddle", SimpleNamespace(stack={}), entry, layout)
        verify_waypoint("Grip", SimpleNamespace(stack={}), grip, layout)
        if not rise:
            with pytest.raises(ValueError, match="clearance"):
                check_obstacles(entry, layout, low=True)
            assert (
                0.0047
                < check_obstacles(entry, layout, low=True, insertion=True)
                < 0.006
            )
            too_low = aligned(layout, layout.grasped, layout.floor - 0.002, entry[5])
            with pytest.raises(ValueError, match="clearance"):
                check_obstacles(too_low, layout, low=True, insertion=True)
            local = StackLayout(layout.ring, layout.peg, layout.floor, surface_mm=2)
            with pytest.raises(ValueError, match="Table clearance .* mm at the ring"):
                check_obstacles(entry, local, low=True, insertion=True)
        else:
            too_low = aligned(
                layout, layout.grasped, layout.pickup[2] - 0.003, entry[5]
            )
            with pytest.raises(ValueError, match="raised ring support"):
                check_obstacles(too_low, layout, low=True, insertion=True)
        assert frames["Thread"]["holding"] and not frames["Release"]["holding"]
        assert frames["Thread"]["ring"][2] < layout.floor + TOP
        np.testing.assert_allclose(
            frames["Thread"]["ring"][:2], layout.peg[:2], atol=0.0006
        )
        assert frames["Withdraw"]["ring"][2] == pytest.approx(layout.floor + 0.006)
        with pytest.raises(ValueError, match="Raise|Start"):
            plan_stack(layout, grip, s.rig.encoder, s.rig.grip_bounds)
    finally:
        s.close()


def test_lift_verification_requires_measured_surfaces():
    layout = StackLayout.example(-0.181)
    pose = dict(moves(layout, [0] * 6))["Lift"]
    rgb, d = picture(layout)
    frame = SimpleNamespace(
        stack={"ring": layout.ring, "peg": layout.peg},
        color=rgb,
        images=SimpleNamespace(depth=d),
        projection=PROJECTION,
    )
    with pytest.raises(ValueError, match="still at pickup"):
        verify_waypoint("Lift", frame, pose, layout)
    frame.stack["ring"] = layout.grasped
    with pytest.raises(ValueError, match="still at pickup"):
        verify_waypoint("Lift", frame, pose, layout)
    del frame.stack["ring"]
    assert not carried(frame, pose, layout)
    with pytest.raises(ValueError, match="verify the ring"):
        verify_waypoint("Lift", frame, pose, layout)
    center = center_of_grip(pose, layout)
    for z in np.linspace(0.001, 0.017, 24):
        angle = np.linspace(0, np.pi * 2, 280)
        pts = center + np.column_stack(
            (0.018 * np.cos(angle), 0.018 * np.sin(angle), np.full(len(angle), z))
        )
        px = project(pts, K, T)
        u, v = np.rint(px).astype(int).T
        d[v, u] = ((pts - T[:3, 3]) @ T[:3, :3])[:, 2]
        rgb[v, u] = 22
    assert carried(frame, pose, layout)
    verify_waypoint("Lift", frame, pose, layout)


def test_planning_waits_for_an_independent_frame_without_reusing_stale_depth():
    async def check():
        rig = SimpleNamespace(frame=SimpleNamespace(stamp=time.perf_counter() - 0.32))
        cancel = Event()

        def publish():
            rig.frame = SimpleNamespace(stamp=time.perf_counter())

        before = rig.frame
        asyncio.get_running_loop().call_later(0.03, publish)
        await wait_for_post_plan_frame(rig, cancel)
        assert rig.frame is not before
        # Even an otherwise recent measurement cannot qualify twice.
        with pytest.raises(ValueError, match="No fresh depth"):
            await wait_for_post_plan_frame(rig, cancel, timeout=0.04)
        cancel.set()
        with pytest.raises(ValueError, match="Session changed"):
            await wait_for_post_plan_frame(rig, cancel)

    asyncio.run(check())


def test_cannot_start_on_a_stale_or_moved_peg():
    s, _ = station()
    rig = s.rig
    layout = StackLayout.example(s.workspace.z)
    pose = aligned(layout, layout.ring, layout.floor + 0.158, 38)
    rig.pose = pose
    rig.frame.stack = {"ring": layout.ring, "peg": layout.peg, "issues": []}
    rig.frame.cloud = None
    raw = rig.encoder.raw_pose(pose, rig.grip_bounds)
    rig.state["positions"] = dict(zip(JOINTS, raw, strict=True))

    def refresh():
        now = rig.frame.stamp = time.perf_counter()
        rig.history = [(now - i / 50, pose, True) for i in range(10)]

    try:
        refresh()
        t = s.transfer = StackTransfer(s)
        t.route, _ = plan_stack(layout, pose, rig.encoder, rig.grip_bounds)
        refresh()
        with pytest.raises(ValueError):
            t.confirm(s, object(), "invalid", True)
        rig.frame.stack["peg"] = np.add(layout.peg, [0.004, 0, 0])
        with pytest.raises(ValueError, match="moved"):
            t.confirm(s, object(), t.ticket, True)
        rig.frame.stack["peg"] = layout.peg
        owner = object()
        s.command("transfer_begin", owner=owner, token=t.ticket, clear=True)
        assert s.phase == "transfer"
        s.command("transfer_end", owner=owner, token=t.ticket)
        assert s.phase == "stopped"
        rig.robot.begin_transfer.assert_not_called()
    finally:
        s.close()


def test_merged_ring_and_peg_still_need_the_disk_and_real_post():
    scene = StackLayout.example(-0.181)
    seed = scene.peg

    def overlap_at(shift, *, post=True):
        peg = np.array(seed) + [shift, 0, 0]
        layout = StackLayout(scene.ring, tuple(peg), scene.floor)
        image, depth = picture(layout, post=post)
        # A raised ring and a finger cross the disk's far edge in projection.
        u, v = np.rint(project(peg, K, T)).astype(int)
        cv2.rectangle(image, (u - 14, v - 86), (u + 14, v - 7), (28, 28, 28), -1)
        return image, depth

    def inspect(pair):
        image, depth = pair
        return measure_stack(
            image, depth, K, T, scene.floor, 0, image.copy(), prior_peg=seed
        )

    view = inspect(overlap_at(0))
    assert view["pegEdges"]
    np.testing.assert_allclose(view["peg"], seed, atol=0.0015)
    moved = inspect(overlap_at(0.006))
    assert "peg" not in moved or np.linalg.norm(np.subtract(moved["peg"], seed)) > 0.003
    assert "peg" not in inspect(overlap_at(0, post=False))
    rgb, d = overlap_at(0)
    assert "peg" not in inspect((rgb * 0, d))


def test_raised_departure_accepts_fitted_wrist_only_on_the_way_in():
    from dataclasses import replace

    from damascus.transfer_plan import decode

    s, _ = station()
    try:
        layout = StackLayout.example(s.workspace.z)
        e, bounds = s.rig.encoder, s.rig.grip_bounds
        # Construct the same nominal and fitted wrist readings as the real start.
        offsets = list(e.offsets)
        offsets[2] = 95.77 - 93.5 * e.scales[3]
        e = replace(e, offsets=tuple(offsets))
        q = [-2.32, -25.19, -12.68, 95.77, 91.09, 28.49]
        route, _ = plan_stack(layout, q, e, bounds)
        assert route.guard.initial_flex is not None
        route.guard("Approach", route.origin)
        wrist = BODY.index("wrist_flex")
        outward = list(route.origin)
        outward[wrist] += int(np.sign(e.affine[wrist][1]))
        with pytest.raises(ValueError, match="wrist_flex"):
            route.guard("Approach", tuple(outward))
        with pytest.raises(ValueError, match="wrist_flex"):
            route.guard("Lower", route.origin)
        with pytest.raises(ValueError, match="wrist_flex"):
            route.guard.check_angles("Approach", decode(route.origin, e, bounds), endpoint=True)
    finally:
        s.close()


def test_lift_uses_fixed_verified_grip_instead_of_adding_entry_error_to_drift():
    layout = StackLayout(
        (0.23780844, 0.04925003, -0.18338),
        (0.21765657, 0.17659272, -0.18338),
        -0.18338,
        1.2,
    )
    grip = [-14.37155, 81.89, -21.295, 29.923, 0.18655, 1.04781]
    verify_waypoint("Grip", SimpleNamespace(stack={}), grip, layout)
    origin = center_of_grip(grip, layout)[:2]
    # Last sample plus one elbow tick. Nominal offset 12.1 mm, actual travel 9.5 mm.
    q = [-14.37155, 77.75848, -15.05316, 29.74715, 0.18655, 1.04781]
    args = {"low": True, "insertion": True, "label": "Lift"}
    assert np.linalg.norm(center_of_grip(q, layout)[:2] - layout.grasped[:2]) > 0.012
    assert check_obstacles(q, layout, **args) > 0.014
    assert check_obstacles(q, layout, lift_origin=origin, **args) > 0.014
    with pytest.raises(ValueError, match="origin"):
        check_obstacles(q, layout, lift_origin=origin - 0.01, **args)
    q[2] += 2.5
    with pytest.raises(ValueError, match="footprint"):
        check_obstacles(q, layout, lift_origin=origin, **args)


def test_straddle_and_grip_with_preload_check_physical_pad_position():
    layout = StackLayout(
        (0.23318184, 0.03633612, -0.18338), (0.21783760, 0.17617981, -0.18338),
        -0.18338, 1.8
    )
    measured = [-10.87466, 76.0903, -12.76753, 26.23067, 0.01073, 18.075]
    command = [-10.691, 76.715, -15.229, 26.23, -0.341, 18.009]
    args = {"low": True, "insertion": True}
    assert check_obstacles(measured, layout, label="Straddle", measured=True, **args) > 0.014
    assert np.linalg.norm(center_of_grip(command, layout)[:2] - layout.grasped[:2]) > 0.012
    assert check_obstacles(command, layout, label="Straddle", **args) > 0.010
    assert check_obstacles(command, layout, label="Grip", **args) > 0.010
    with pytest.raises(ValueError, match="intersects"):
        check_obstacles(command, layout, label="Straddle", measured=True, **args)


def test_lift_command_checks_low_jaw_mesh_on_table_instead_of_entry_radius():
    layout = StackLayout(
        (0.21826516, 0.03732873, -0.18338), (0.21704495, 0.17604833, -0.18338),
        -0.18338, 0.9
    )
    # Reversal after shoulder and elbow correction, before the shoulder responds.
    q = [-11.98, 75.18, -6.70, 19.198, -0.43, 0.79]
    assert np.linalg.norm(center_of_grip(q, layout)[:2] - layout.grasped[:2]) > 0.012
    args = {"low": True, "insertion": True, "label": "Lift"}
    assert check_obstacles(q, layout, **args) > 0.010
    with pytest.raises(ValueError, match="pickup area"):
        check_obstacles([*q[:5], 18], layout, **args)
    too_low = aligned(layout, layout.grasped, layout.floor - 0.005, layout.pinch)
    with pytest.raises(ValueError, match="Table clearance"):
        check_obstacles(too_low, layout, **args)


def test_elbow_follows_loaded_shoulder_without_jumping_to_end_of_lift():
    d = object.__new__(TransferDrive)
    d.delta = {"shoulder_lift": -119, "elbow_flex": 120}
    d.start = {"elbow_flex": 2298}
    d.previous = d.start.copy()
    d.speed, d.lift_start, d.lift_elbow = 12, None, 0
    prior = 0
    for step in range(151):
        d.progress = min(step / 120, 1.0)
        travel = min(119, max(0, step - 23))
        done = d.follow_shoulder({"shoulder_lift": 2989 - travel}, 0.01)
        actual = d.previous["elbow_flex"] - d.start["elbow_flex"]
        assert 0 <= actual - prior <= 1.37
        if travel == 47:
            # Backlash compensation is already tapering past 1/3 of the rise.
            # Stay within one degree of the planned command and at least
            # half a degree behind the 70 ticks that pulled the jaws sideways.
            assert 59 <= actual <= 64
        if done:
            assert actual == 120
            break
        prior = actual
    assert done


def test_ring_run_brakes_at_entry_and_completes_the_entire_motor_route():
    s, _ = station()
    try:
        layout = StackLayout.example(s.workspace.z)
        start = aligned(layout, layout.ring, layout.floor + 0.158, 38)
        route, _ = plan_stack(layout, start, s.rig.encoder, s.rig.grip_bounds)
    finally:
        s.close()
    positions = dict(zip(JOINTS, route.origin, strict=True))
    torque = dict.fromkeys(JOINTS, 1)
    loads = dict.fromkeys(JOINTS, 0)
    drive = TransferDrive(
        SimpleNamespace(route=route, ticket="bench"),
        positions,
        route.limits,
        load_config(),
        0,
    )
    clock = 0
    caps = {}
    for index, (label, _) in enumerate(route.goals):
        for _ in range(1400):
            clock += 0.01
            command = drive.step(index, positions, loads, torque, 0.01, clock)
            positions.update({joint: round(command[joint]) for joint in BODY})
            if drive.grip_command is not None:
                positions["gripper"] = round(drive.grip_command)
            if drive.settled:
                caps[label] = drive.speed
                break
        else:
            pytest.fail(f"{label} did not settle")
    assert caps["Straddle"] == 2
    assert caps["Center"] == caps["Lift"] > 2
    assert caps["Approach"] == caps["Lower"] == caps["Over peg"] == 18
    assert caps["Center"] == caps["Thread"] == 12
    assert "Release" in caps and "Withdraw" in caps


def test_stack_corrects_steady_error_and_stops_on_a_blocked_shoulder():
    s, _ = station()
    try:
        rig = s.rig
        layout = StackLayout.example(s.workspace.z)
        start = aligned(layout, layout.ring, layout.floor + 0.158, 38)
        route, _ = plan_stack(layout, start, rig.encoder, rig.grip_bounds)
    finally:
        s.close()

    def approach(jammed=False, load=90):
        pos = dict(zip(JOINTS, route.origin, strict=True))
        torque = dict.fromkeys(JOINTS, 1)
        loads = dict.fromkeys(JOINTS, 0)
        loads["shoulder_lift"] = load
        drive = TransferDrive(
            SimpleNamespace(route=route, ticket="a"),
            pos,
            route.limits,
            load_config(),
            0,
        )
        assert not any(drive.trim.values())
        goal = route.goals[0][1]
        for i in range(1, 900):
            raw = drive.step(0, pos, loads, torque, 0.01, i / 100)
            assert drive.grip_command is None
            for n, bias in zip(BODY, (-6, 55, -5, 3, 3), strict=True):
                pos[n] = round(raw[n] + bias * min(1, i / 45))
            if jammed and drive.progress >= 1:
                pos["shoulder_lift"] = goal[1] + 40
            if drive.settled:
                np.testing.assert_allclose(list(pos.values()), goal, atol=1)
                assert -60 < drive.trim["shoulder_lift"] < -50
                # Only the outer finger can change during an opening stroke.
                before = drive.trim.copy()
                for j in range(1, 200):
                    drive.step(1, pos, loads, torque, 0.01, (i + j) / 100)
                    pos["gripper"] = round(drive.grip_command)
                    assert drive.trim == before
                    if drive.settled:
                        return
                pytest.fail("Opening never settled")
        pytest.fail("Approach never settled")

    approach()
    with pytest.raises(ValueError, match="shoulder_lift not responding"):
        approach(jammed=True)
    with pytest.raises(ValueError, match="shoulder_lift loaded"):
        approach(load=410)


def test_high_observation_stops_trimming_at_verified_tip_but_entry_stays_precise():
    s, _ = station()
    try:
        layout = StackLayout(
            (0.238, 0.0475, s.workspace.z),
            (0.217, 0.1762, s.workspace.z),
            s.workspace.z,
            1.9,
        )
        start = dict(moves(layout, [0] * 5 + [18.07]))["Approach"]
        route, _ = plan_stack(layout, start, s.rig.encoder, s.rig.grip_bounds)
    finally:
        s.close()
    goal = route.goals[0][1]
    # Measured encoder residuals when a paused robot started over the ring.
    measured = tuple(a + b for a, b in zip(goal, (2, 17, 3, 1, 0, 0), strict=True))
    assert route.guard.within_goal("Approach", measured, goal)
    assert not route.guard.within_goal(
        "Approach", (goal[0], goal[1] + 25, *goal[2:]), goal
    )
    for label in ("Lower", "Center", "Straddle", "Thread", "Recenter"):
        assert not route.guard.within_goal(label, measured, goal)
    pos = dict(zip(JOINTS, route.origin, strict=True))
    drive = TransferDrive(
        SimpleNamespace(ticket="test", route=route), pos, route.limits, load_config(), 0
    )
    torque = dict.fromkeys(JOINTS, 1)
    loads = dict.fromkeys(JOINTS, 0)
    loads["shoulder_lift"] = 132
    for i in range(1, 90):
        pos.update(zip(JOINTS, measured, strict=True))
        drive.step(0, pos, loads, torque, 0.01, i / 100)
        if drive.settled:
            break
    assert drive.settled and not any(drive.trim.values())


def test_center_uses_same_geometry_for_trimming_and_verification():
    from damascus.stack_plan import StackGuard
    from damascus.transfer_plan import decode

    s, _ = station()
    try:
        layout = StackLayout(
            (0.23614, 0.04770, s.workspace.z),
            (0.21676, 0.17615, s.workspace.z),
            s.workspace.z,
            1.1,
        )
        guard = StackGuard(layout, s.rig.encoder, s.rig.grip_bounds)
        pose = dict(moves(layout, [0] * 5 + [18]))["Center"]
        goal = guard.encoder.raw_pose(pose, guard.bounds)
        measured = tuple(a + b for a, b in zip(goal, (3, 0, -3, 0, 0, 0), strict=True))
        actual = decode(measured, guard.encoder, guard.bounds)
        assert np.linalg.norm(tool(actual)[:3, 3] - tool(pose)[:3, 3]) > 0.00125
        verify_waypoint("Center", SimpleNamespace(stack={}), actual, layout)
        assert guard.within_goal("Center", measured, goal)
        off_axis = (goal[0] + 13, *goal[1:])
        with pytest.raises(ValueError, match="center"):
            verify_waypoint(
                "Center",
                SimpleNamespace(stack={}),
                decode(off_axis, guard.encoder, guard.bounds),
                layout,
            )
        assert not guard.within_goal("Center", off_axis, goal)
        assert not guard.within_goal("Straddle", measured, goal)
    finally:
        s.close()


def test_tool_cache_cannot_leak_mutation_or_round_adjacent_poses():
    q = [12, 31, 8, 49, 0, 18]
    fresh = tool(q)
    tool(q)[:] = 0
    np.testing.assert_array_equal(fresh, tool([*q[:5], 0]))
    q[1] += 1e-6
    assert not np.array_equal(fresh, tool(q))


def test_approach_waits_for_lag_and_does_not_chase_a_small_residual():
    s, _ = station()
    try:
        layout = StackLayout.example(s.workspace.z)
        start = aligned(layout, layout.ring, layout.floor + 0.158, 38)
        route, _ = plan_stack(layout, start, s.rig.encoder, s.rig.grip_bounds)
    finally:
        s.close()
    goal = route.goals[0][1]
    # The last SO-101 approach had -1 tick of pan and +9 of lift. That
    # error is usable in free space but too large for insertion.
    observed = (goal[0] - 1, goal[1] + 9, *goal[2:])
    assert route.guard.within_goal("Approach", observed, goal)
    for label in ("Center", "Straddle", "Above tip", "Thread"):
        assert not route.guard.within_goal(label, observed, goal)
    torque = dict.fromkeys(JOINTS, 1)
    loads = dict.fromkeys(JOINTS, 0)
    loads["shoulder_lift"] = 68
    for delayed in (False, True):
        pos = dict(zip(JOINTS, route.origin, strict=True))
        drive = TransferDrive(
            SimpleNamespace(ticket="a", route=route),
            pos,
            route.limits,
            load_config(),
            0,
        )
        frozen = []
        for i in range(1, 800):
            command = drive.step(0, pos, loads, torque, 0.01, i / 100)
            pos.update({n: round(command[n]) for n in BODY})
            if drive.progress == 1:
                pos["shoulder_pan"] = observed[0]
                if delayed and len(frozen) < 13:
                    pos["shoulder_lift"] = goal[1] + 36
                else:
                    pos["shoulder_lift"] = max(
                        observed[1], round(command["shoulder_lift"] + 36)
                    )
                if drive.awaiting:
                    frozen.append(command["shoulder_lift"])
            if drive.settled:
                break
        assert drive.settled
        assert tuple(pos.values()) == observed
        assert -38 < drive.trim["shoulder_lift"] < -25
        if delayed:
            assert len(frozen) >= 20 and len(set(frozen)) == 1


@pytest.mark.parametrize(
    ("adjust", "retry"), [(False, False), (True, False), (True, True)]
)
def test_vertical_stack_worker_completes_all_stops_on_fake_encoders(adjust, retry):
    from tests.test_pad_scan import fake_bus

    s, _ = station()
    try:
        rig = s.rig
        layout = StackLayout.example(s.workspace.z)
        start = aligned(layout, layout.ring, layout.floor + 0.158, 38)
        if retry:
            start = dict(moves(layout, start))["Lift"]
        route, preview = plan_stack(layout, start, rig.encoder, rig.grip_bounds)
        assert preview["riseFirst"] == retry
        robot, arm, bus, timer = fake_bus()
        bus.position.update(dict(zip(JOINTS, route.origin, strict=True)))
        robot.cycle(arm, 0.01)
        robot.begin_transfer("stack", route)
        index = 0
        for _ in range(7000):
            timer.now += 0.01
            robot.cycle(arm, 0.01)
            state = robot.snapshot()
            assert state["scan_index"] == index, state["message"]
            continuation = None
            if state["scan_settled"]:
                name, expected = route.goals[index]
                assert tuple(bus.position[n] for n in BODY) == expected[:5]
                if name in (
                    "Grip",
                    "Lift",
                    "Clear post",
                    "Over peg",
                    "Above tip",
                    "Thread",
                ) or (name == "Approach" and route.guard.retry_of):
                    assert bus.position["gripper"] == route.guard.pinch_floor
                else:
                    assert bus.position["gripper"] == expected[5]
                if adjust and index == 1 + int(retry):
                    _, continuation = recenter_stack(
                        route, layout, tuple(np.add(layout.ring, [0.002, 0, 0]))
                    )
                    route = continuation
                if retry and index == 9:
                    assert route.goals[index][0] == "Clear post"
                    before = route
                    _, continuation = retry_stack(
                        route, index, np.add(layout.ring, [-0.014, -0.008, 0])
                    )
                    assert continuation.goals[:10] == before.goals[:10]
                    assert continuation.goals[-5:] == before.goals[-5:]
                    assert continuation.goals[10][0] == "Approach"
                    assert continuation.goals[10][1][5] == route.goals[index][1][5]
                    assert continuation.goals[11][0] == "Set opening"
                    route = continuation
                    with pytest.raises(ValueError, match="Retry outside"):
                        retry_stack(route, 17, layout.ring)
                index += 1
                if index == len(route.goals):
                    break
            robot.refresh_scan("stack", index, continuation=continuation)
        assert index == (23 if retry else 13 + int(adjust))
    finally:
        s.close()
