"""An open metal lip, the projected pad guides and occlusion during teaching."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from damascus.camera import Camera, Frame, base_projection
from damascus.pad_detector import project
from damascus.rollout import table_points
from damascus.targets import Pick, Targets
from damascus.transfer import Transfer

BASE = np.array([0.32, 0, -0.181])
K = np.array([[690, 0, 640], [0, 690, 360], [0, 0, 1]])
T = np.eye(4)
T[:3, 3] = [BASE[0], 0.58, 0.40]
forward = BASE + [0, 0, 0.12] - T[:3, 3]
forward /= np.linalg.norm(forward)
right = np.array([-1, 0, 0])
T[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
PROJECTION = base_projection(T, K, 1280, 720)


def scene(offset=(0, 0, 0), *, rim=True, body=True, lid=False, tilt=0):
    image = np.full((720, 1280, 3), 190, np.uint8)
    depth = np.zeros((720, 1280), np.float32)

    def paint(x, y, z, color):
        xyz = np.stack((x, y, z), axis=-1).reshape(-1, 3)
        hinge = np.array([-0.031, 0, 0.215])
        moved = Rotation.from_euler("x", tilt, degrees=True).apply(xyz - hinge) + hinge
        uv, d = project(PROJECTION, moved + BASE + offset)
        order = d.argsort()[::-1]
        u, v = np.rint(uv[order]).astype(int).T
        depth[v, u] = d[order]
        image[v, u] = color

    if body:
        a, z = np.meshgrid(np.linspace(0.05, 3.09, 170), np.linspace(0.006, 0.198, 280))
        paint(0.038 * np.cos(a), 0.038 * np.sin(a), z, (171, 170, 173))
    if rim:
        a, z = np.meshgrid(np.linspace(0.05, 3.09, 135), np.linspace(0.199, 0.215, 40))
        paint(0.031 * np.cos(a), 0.031 * np.sin(a), z, (40, 40, 45))
        a, r = np.meshgrid(
            np.linspace(0, 2 * np.pi, 290), np.linspace(0 if lid else 0.028, 0.031, 42)
        )
        paint(r * np.cos(a), r * np.sin(a), np.full_like(a, 0.215), (130, 130, 125))
    image[330:390, 790:850] = 24
    depth[330:390, 790:850] = 0.76
    return image, depth


def select(image):
    uv, _ = project(PROJECTION, BASE + [0, 0.038, 0.11])
    tray = Pick.trace(
        image,
        [
            [x / 1280, y / 720]
            for x, y in [(790, 330), (849, 330), (849, 389), (790, 389)]
        ],
    )
    camera = Camera()
    camera.picks = (None, tray)
    camera.frame = Frame(
        time.perf_counter(), None, [], {}, image, True, picks=camera.picks
    )
    camera.pick("rim", *(uv / [1280, 720]).tolist())
    assert camera.picks[1] is tray
    return Targets(camera.picks)


def observe(a, data, grip=None):
    return a.segment(*data, K, T, BASE[2], gripper=grip)[1]


def test_click_on_body_estimates_near_edge_without_filling_opening():
    data = scene()
    a = select(data[0])
    cloud = observe(a, data)
    assert a.can is None and a.tracking == "visible"
    assert a.bottle.report()["rimDiameterMm"] == pytest.approx(60, abs=3)
    assert a.bottle.report()["diameterMm"] == pytest.approx(76, abs=3)
    np.testing.assert_allclose(a.bottle.contact, BASE + [-0.031, 0, 0.215], atol=0.004)
    assert cloud.shape == (2048, 3)
    part = cloud[:1024] - BASE
    assert (part[:, 2] > 0.201).sum() > 130
    assert np.linalg.norm(part[:, :2], axis=1).min() > 0.026
    preview = np.array(table_points(cloud, False)[0]).reshape(-1, 3)
    assert (preview[:, 2] > 20).sum() > 20


@pytest.mark.parametrize("kwargs", [{"lid": True}, {"body": False}, {"rim": False}])
def test_no_open_lip_or_body_cannot_initialize(kwargs):
    a = select(scene()[0])
    assert observe(a, scene(**kwargs)) is None
    assert a.bottle.radius is None
    assert observe(a, scene()) is not None


def test_red_fingers_do_not_replace_lip_and_body_can_still_move():
    data = scene()
    a = select(data[0])
    observe(a, data)
    tcp = np.eye(4)
    tcp[:3, 3] = a.bottle.contact
    image, depth = scene()
    _, clear = scene(rim=False)
    image[(depth > 0) & (clear == 0)] = (30, 20, 213)
    cloud = observe(a, (image, depth), (tcp.copy(), True))
    assert a.tracking == "partial" and cloud is not None
    assert not a.bottle.report()["rimVisible"] and a.bottle.contact is None
    assert cloud[:1024, 2].max() < BASE[2] + 0.203
    shift = [0.034, 0, 0.035]
    tcp[:3, 3] += shift
    assert observe(a, scene(shift), (tcp, True)) is not None
    assert a.tracking == "visible" and a.bottle.contact[2] > BASE[2] + 0.238


def test_bottle_can_swing_on_the_rim_independently_of_the_wrist():
    data = scene()
    a = select(data[0])
    observe(a, data)
    tcp = np.eye(4)
    contact = a.bottle.contact.copy()
    tcp[:3, 3] = contact
    observe(a, data, (tcp.copy(), True))
    for i, angle in enumerate([0, 2, 10, 18, 24, 22, 18, 10, 10, 2, 0]):
        offset = np.array([0, 0.015 * i, 0.042 + 0.001 * i])
        tcp[:3, 3] = contact + offset
        data = scene(offset, tilt=angle, rim=i % 6 != 2)
        assert observe(a, data, (tcp.copy(), True)) is not None
        assert a.tracking in ("partial", "visible")
        assert a.bottle.pose[1, 2] == pytest.approx(
            -np.sin(np.deg2rad(angle)), abs=0.025
        )


def test_pad_spacing_requires_one_inside_and_one_outside_close_to_the_lip():
    data = scene()
    a = select(data[0])
    observe(a, data)
    tcp = np.eye(4)
    tcp[:3, 3] = BASE + [-0.015, 0, 0.212]
    a.bottle.check_pads(tcp, 20)
    assert a.bottle.report()["padsAcrossRim"] is True
    tcp[0, 3] -= 0.023
    a.bottle.check_pads(tcp, 20)
    assert a.bottle.report()["padsAcrossRim"] is False
    observe(a, data)
    tcp[2, 3] += 0.052
    a.bottle.check_pads(tcp, 20)
    assert a.bottle.report()["padsAcrossRim"] is None


@pytest.mark.parametrize("visible", [True, False])
def test_side_grasp_controller_cannot_treat_rim_like_a_small_bottle(
    monkeypatch, visible
):
    monkeypatch.setattr(
        "damascus.transfer.sensor_check",
        lambda _: SimpleNamespace(bottle={"rimVisible": visible}),
    )
    with pytest.raises(ValueError, match="rim grasp"):
        Transfer(SimpleNamespace(rig=None), None)
