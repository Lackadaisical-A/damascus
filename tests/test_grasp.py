"""Measure actual visual STL faces against the oriented simulated cube."""

from functools import lru_cache
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from damascus import simulation as sim
from damascus.policy import BASE, BODY, KIN

MODEL = BASE / "so101_sim/model"


@lru_cache
def mesh(link, filename):
    # Match the URDF visual transform used by the web renderer. Binary STL
    # records contain a normal, three vertices and two attribute bytes.
    model = ElementTree.parse(MODEL / "so101_new_calib.urdf")
    visual = next(
        v
        for v in model.findall(f'.//link[@name="{link}"]/visual')
        if v.find("geometry/mesh").get("filename") == "assets/" + filename
    )
    origin = visual.find("origin")
    xyz = np.fromstring(origin.get("xyz"), sep=" ")
    rpy = np.fromstring(origin.get("rpy"), sep=" ")
    dtype = [("normal", "<3f"), ("points", "<9f"), ("flags", "<u2")]
    faces = np.fromfile(MODEL / "assets" / filename, dtype=dtype, offset=84)["points"]
    points, indices = np.unique(faces.reshape(-1, 3), axis=0, return_inverse=True)
    rotation = Rotation.from_euler("xyz", rpy).as_matrix()
    return points @ rotation.T + xyz, indices.reshape(-1, 3)


def pad_clearance(geometry, frame, center, yaw, side):
    """Min signed gap over all jaw triangles clipped at the cube top."""
    vertices, faces = geometry
    origin, (w, x, y, z) = frame
    rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
    # Project onto the cube face normal and vertical. If every point at
    # or below the top remains outside that face, the solids cannot cross.
    axes = np.array([[side * np.cos(yaw), side * np.sin(yaw), 0], [0, 0, 1]])
    projected = vertices @ (rotation.T @ axes.T) + (np.array(origin) - center) @ axes.T
    distance, height = (projected - sim.SIDE / 2).T
    inside = height <= 0
    if not inside.any():
        return np.inf
    gap = distance[inside].min()
    clipped = faces[inside[faces].any(axis=1) & ~inside[faces].all(axis=1)]
    a, b = clipped.ravel(), np.roll(clipped, 1, axis=1).ravel()
    crosses = inside[a] != inside[b]
    if not crosses.any():
        return gap
    a, b = a[crosses], b[crosses]
    u = height[a] / (height[a] - height[b])
    return min(gap, (distance[a] + u * (distance[b] - distance[a])).min())


@pytest.mark.parametrize("height", [0, 184.15])
def test_both_fingers_clear_the_block_and_close_on_the_faces(height):
    fixed = mesh("gripper_link", "wrist_roll_follower_so101_v1.stl")
    moving = mesh("moving_jaw_so101_v1_link", "moving_jaw_so101_v1.stl")
    lo, hi = KIN.limits["gripper"]
    times = [
        *np.arange(1, 2.41, 0.05),
        sim.PICK,
        3,
        4,
        5,
        6,
        7,
        sim.PLACE,
        *np.arange(7.41, 9, 0.05),
    ]
    for t in times:
        obs, center, yaw = sim.scene_at(t, height)
        joints = dict(zip(BODY, np.deg2rad(obs.pose[:5])))
        joints["gripper"] = lo + (hi - lo) * obs.pose[-1] / 100
        frames = KIN.frames(joints)
        gaps = np.array(
            [
                pad_clearance(fixed, frames["wrist_roll"], center, yaw, -1),
                pad_clearance(moving, frames["gripper"], center, yaw, 1),
            ]
        )
        assert gaps.min() >= 0, (t, gaps)
        if sim.PICK <= t <= sim.PLACE:
            assert gaps.max() < 0.0001, (t, gaps)
            assert not obs.opened


def test_cube_and_policy_geometry_stay_synchronized():
    height = 184.15
    _, block, tray, floor = sim.layout(height)
    for t in np.linspace(0, sim.END, 191):
        obs, center, yaw = sim.scene_at(t, height)
        cube = (obs.cloud[:800] - center) @ Rotation.from_euler("z", yaw).as_matrix()
        np.testing.assert_allclose(np.abs(cube).max(axis=1), 0.018, atol=1e-7)
        assert cube.shape == (800, 3) and obs.cloud.shape == (2048, 3)
        assert center[2] >= floor + 0.018 - 1e-6
        if t <= sim.PICK:
            np.testing.assert_allclose(center, block, atol=1e-7)
        if t >= sim.PLACE:
            np.testing.assert_allclose(center, tray, atol=1e-7)
            assert center[2] - 0.018 == pytest.approx(floor + 0.008, abs=1e-6)
