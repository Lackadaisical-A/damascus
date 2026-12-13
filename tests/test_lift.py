"""Lift a dark printed part in front of a red gripper, then onto a red case."""

import cv2
import numpy as np
import pytest

from damascus.targets import Pick, Targets
from tests.test_occlusion import gripper
from tests.test_targets import POSE, TABLE, K, box

NAVY = (75, 65, 55)
RED = (119, 86, 239)


def printed_part(
    x=72, y=130, z=0.445, angle=0, color=NAVY, fingers=False, missing=False
):
    image = np.full((240, 320, 3), 191, np.uint8)
    depth = np.full((240, 320), 0.50, np.float32)
    image[94:174, 178:294] = RED
    depth[94:174, 178:294] = 0.48
    # A same-color object elsewhere on the desk must not become the selected part.
    image[20:55, 197:242] = NAVY
    depth[20:55, 197:242] = 0.445
    dims = (44 * 0.445 / z, 26 * 0.445 / z)
    shape = np.zeros_like(depth, np.uint8)
    polygon = cv2.boxPoints(((x, y), dims, angle)).round().astype(np.int32)
    cv2.fillConvexPoly(shape, polygon, 1)
    if not missing:
        image[shape == 1] = color
        depth[shape == 1] = z
    if fingers:
        # The red pad projects onto the left side of the object as it rotates.
        image[y - 48 : y + 24, x - 26 : x - 12] = RED
        depth[y - 48 : y + 24, x - 26 : x - 12] = z - 0.045
    return image, depth


def selected(outline):
    image, depth = printed_part()
    block = (
        Pick.trace(image, box(50, 117, 44, 26))
        if outline
        else Pick.sample(image, 72 / 320, 130 / 240)
    )
    tray = Pick.trace(image, box(178, 94, 115, 79))
    tracker = Targets((block, tray))
    assert tracker.segment(image, depth, K, POSE, TABLE.z)[1] is not None
    return tracker


@pytest.mark.parametrize("outline", [True, False])
def test_lift_with_scale_rotation_red_gripper_and_darkening(outline):
    tracker = selected(outline)
    for i in range(1, 36):
        f = np.sin(np.pi * i / 35)
        x, y = 72 + i * 5, 130 - round(30 * f)
        z = 0.445 - 0.095 * f
        offset = round(22 * f)
        color = tuple(c - offset for c in NAVY)
        image, depth = printed_part(x, y, z, i * 3, color, fingers=i < 35)
        # The bulky part holds the jaws open throughout the lift.
        _, cloud, labels = tracker.segment(
            image, depth, K, POSE, TABLE.z, gripper=gripper(x - 16, False)
        )
        assert cloud is not None and labels == ["Block", "Tray"], (i, tracker.issues)
        np.testing.assert_allclose(cloud[:1024, 2], 0.50 - z, atol=1e-5)
        np.testing.assert_allclose(cloud[1024:, 2], 0.02, atol=1e-5)
        assert abs(np.median(cloud[:1024, 0]) - (x - 160) * z / 500) < 0.009
        assert tracker.estimate is None
    assert tracker.tracking == "visible"


@pytest.mark.parametrize("outline", [True, False])
def test_lift_is_not_itself_an_occluder(outline):
    tracker = selected(outline)
    for z in [0.415, 0.39, 0.36, 0.4, 0.445]:
        _, cloud, _ = tracker.segment(*printed_part(z=z), K, POSE, TABLE.z)
        assert cloud is not None and tracker.tracking == "visible"
        np.testing.assert_allclose(cloud[:1024, 2], 0.5 - z, atol=1e-6)


@pytest.mark.parametrize("outline", [True, False])
def test_red_lookalike_cannot_replace_navy_target(outline):
    tracker = selected(outline)
    for _ in range(6):
        _, cloud, labels = tracker.segment(*printed_part(color=RED), K, POSE, TABLE.z)
        assert cloud is None and labels == ["Tray"]
    assert tracker.segment(*printed_part(x=87), K, POSE, TABLE.z)[1] is not None


def test_visible_part_wins_over_gripper_at_old_position():
    tracker = selected(True)
    image, depth = printed_part(x=107, z=0.405)
    image[108:153, 48:88] = RED
    depth[108:153, 48:88] = 0.38
    _, cloud, _ = tracker.segment(
        image, depth, K, POSE, TABLE.z, gripper=gripper(56, True)
    )
    assert tracker.tracking == "visible"
    np.testing.assert_allclose(cloud[:1024, 2], 0.095, atol=1e-6)
    # Color alone must never turn a depth hole into a measured observation.
    depth[depth == np.float32(0.405)] = 0
    assert tracker.segment(image, depth, K, POSE, TABLE.z)[1] is None


def test_selection_cannot_relearn_red_when_the_tray_is_picked():
    image, _ = printed_part()
    block = Pick.trace(image, box(50, 117, 44, 26))
    image, depth = printed_part(color=RED)
    tray = Pick.trace(image, box(178, 94, 115, 79))
    tracker = Targets((block, tray))
    assert tracker.segment(image, depth, K, POSE, TABLE.z)[1] is None
    assert tracker.segment(*printed_part(), K, POSE, TABLE.z)[1] is not None


def test_no_jump_to_distant_navy_distractor():
    tracker = selected(False)
    for _ in range(8):
        assert tracker.segment(*printed_part(missing=True), K, POSE, TABLE.z)[1] is None
        assert tracker.tracking == "missing"
    assert tracker.segment(*printed_part(x=82), K, POSE, TABLE.z)[1] is not None


@pytest.mark.parametrize("outline", [True, False])
def test_intact_surface_stays_visible_if_the_silhouette_merges(outline):
    tracker = selected(outline)
    image, depth = printed_part()
    # A neighboring dark patch enlarges the connected component beyond the
    # original shape. All measured points on the selected surface still agree.
    image[110:153, :50] = NAVY
    depth[110:153, :50] = 0.416
    depth[117:144, 50:95] = 0.448
    for _ in range(12):
        _, cloud, _ = tracker.segment(image, depth, K, POSE, TABLE.z)
        assert tracker.tracking == "visible" and cloud is not None
        np.testing.assert_allclose(cloud[:1024, 2], 0.052, atol=1e-6)
        assert tracker.estimate is None


def test_narrow_finger_touching_similar_color_cannot_join_the_part():
    tracker = selected(True)
    image, depth = printed_part()
    # A narrow patch below the old area gate, with no sharp depth seam.
    image[125:136, 95:122] = NAVY
    depth[125:136, 95:122] = 0.443
    for _ in range(6):
        _, cloud, _ = tracker.segment(image, depth, K, POSE, TABLE.z)
        assert tracker.tracking == "visible"
        assert cloud[:1024, 0].max() < -0.055
        np.testing.assert_allclose(cloud[:1024, 2], 0.055, atol=1e-6)


def test_depth_holes_do_not_shrink_the_reference_or_hide_real_cover():
    tracker = selected(True)
    image, depth = printed_part()
    # A seam of invalid depth divides the same surface into two components.
    depth[:, 69:76] = 0
    for _ in range(15):
        _, cloud, _ = tracker.segment(image, depth, K, POSE, TABLE.z)
        assert tracker.tracking == "visible"
        assert cloud[:1024, 0].min() < -0.09 and cloud[:1024, 0].max() > -0.065
    # A closer, solid object at that seam is different from missing returns.
    depth[:, 69:76] = 0.28
    image[:, 69:76] = RED
    assert tracker.segment(image, depth, K, POSE, TABLE.z)[1] is not None
    assert tracker.tracking == "partial"
    depth[:, 56:89] = 0
    assert tracker.segment(image, depth, K, POSE, TABLE.z)[1] is not None
    assert tracker.tracking == "partial"
    assert tracker.estimate is None
    depth[:, 48:95] = 0
    assert tracker.segment(image, depth, K, POSE, TABLE.z)[1] is None
    assert tracker.tracking == "missing"


@pytest.mark.parametrize("outline", [True, False])
def test_small_manual_part_keeps_measured_support(outline):
    def tiny(x, hole=False):
        image, depth = printed_part(missing=True)
        image[121:128, x : x + 10] = NAVY
        depth[121:128, x : x + 10] = 0.445
        if hole:
            depth[121:128, x : x + 2] = 0
        return image, depth

    image, depth = tiny(68)
    pick = (
        Pick.trace(image, box(68, 121, 10, 7))
        if outline
        else Pick.sample(image, 72 / 320, 124 / 240)
    )
    tracker = Targets((pick, Pick.trace(image, box(178, 94, 115, 79))))
    assert tracker.segment(image, depth, K, POSE, TABLE.z)[1] is not None
    for x in range(71, 103, 4):
        image, depth = tiny(x, hole=True)
        _, cloud, _ = tracker.segment(image, depth, K, POSE, TABLE.z)
        assert cloud is not None and tracker.tracking == "visible"
        np.testing.assert_allclose(cloud[:1024, 2], 0.055, atol=1e-5)
    depth[121:128, x : x + 10] = 0
    assert tracker.segment(image, depth, K, POSE, TABLE.z)[1] is None


def test_touching_similar_finger_is_excluded_by_depth_step():
    tracker = selected(True)
    image, depth = printed_part()
    # The touching strip is similar in colour and well inside the previous
    # broad depth gate, but belongs to a nearer finger.
    image[110:147, 95:110] = NAVY
    depth[110:147, 95:110] = 0.406
    _, cloud, _ = tracker.segment(image, depth, K, POSE, TABLE.z)
    assert tracker.tracking == "visible"
    np.testing.assert_allclose(cloud[:1024, 2], 0.055, atol=1e-5)


def test_single_frame_jump_cannot_replace_part():
    tracker = selected(True)
    image, depth = printed_part(z=0.375)
    assert tracker.segment(image, depth, K, POSE, TABLE.z)[1] is None
    _, cloud, _ = tracker.segment(*printed_part(), K, POSE, TABLE.z)
    np.testing.assert_allclose(cloud[:1024, 2], 0.055, atol=1e-5)
    assert tracker.segment(image, depth, K, POSE, TABLE.z)[1] is None
    _, cloud, _ = tracker.segment(image, depth, K, POSE, TABLE.z)
    np.testing.assert_allclose(cloud[:1024, 2], 0.125, atol=1e-5)


def test_shadow_needs_nearby_matching_shape_and_depth():
    native = (140, 130, 115)
    darker = (77, 71, 63)
    image, depth = printed_part(color=native)
    block = Pick.trace(image, box(50, 117, 44, 26))
    tracker = Targets((block, Pick.trace(image, box(178, 94, 115, 79))))
    assert tracker.segment(image, depth, K, POSE, TABLE.z)[1] is not None

    # A similarly dark surface 40 mm nearer the camera cannot stand in for it.
    def track(**kw):
        return tracker.segment(*printed_part(color=darker, **kw), K, POSE, TABLE.z)[1]

    assert track(z=0.405) is None
    assert track(z=0.405) is None
    assert track(x=105) is None
    for x in (75, 80, 85):
        cloud = track(x=x)
        assert cloud is not None
        np.testing.assert_allclose(cloud[:1024, 2], 0.055, atol=1e-5)
    assert (
        tracker.segment(*printed_part(x=90, color=native), K, POSE, TABLE.z)[1]
        is not None
    )


def test_return_to_start_requires_two_full_matches_after_loss(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("damascus.targets.monotonic", lambda: clock[0])
    tracker = selected(True)

    def track(**kw):
        return tracker.segment(*printed_part(**kw), K, POSE, TABLE.z)[1]

    for x in range(80, 225, 8):
        assert track(x=x) is not None
    assert track() is None
    clock[0] += 0.7
    assert track(z=0.409) is None
    assert track(z=0.409) is None
    assert track() is None
    assert track(missing=True) is None
    assert track() is None
    assert track() is not None
    assert tracker.tracking == "visible" and tracker.estimate is None
    assert track(x=80) is not None
