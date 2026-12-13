"""Deterministic block-and-tray fixture. Always labeled. Never opens serial ports."""

from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares
from .policy import Observation, tool, BOUNDS
from .workspace import Workspace, PIVOT_X

# The SO-101 URDF's gripper_frame_joint lies on the *fixed pad*.
# At 24.26% of joint travel the opposing pad is 36.035 mm away over the
# gripping zone. Keep ~0.02 mm of numerical clearance on each side.
SIDE = 0.036
PAD_TO_CENTER = SIDE / 2 + 0.000017
OPEN = 45.0
HOLD = 24.26
TRAY_BASE = 0.008
PICK = 2.4
PLACE = 7.4
END = 9.5


def vertical_pose(pan, radius, z, grip):
    """Solve a downward-looking wrist pose in the SO-101 shoulder plane."""

    def position(q):
        shoulder, elbow = q
        wrist = 90 - shoulder - elbow
        return [pan, shoulder, elbow, wrist, 0, grip]

    def error(q):
        xyz = tool(position(q))[:3, 3]
        return [np.hypot(xyz[0] - PIVOT_X, xyz[1]) - radius, xyz[2] - z]

    result = least_squares(
        error, [45, 18], bounds=np.rad2deg(BOUNDS[:, 1:3]), gtol=1.0e-10, max_nfev=22
    )
    pose = position(result.x)
    q = np.deg2rad(pose[:5])
    if (
        np.linalg.norm(result.fun) > 0.002
        or np.any(q < BOUNDS[0])
        or np.any(q > BOUNDS[1])
    ):
        return None
    return pose


def reachability(cloud, contact=None):
    """Geometric screen for a vertical approach, with no connection to the motors."""
    states = []
    for index, part in enumerate(np.split(cloud, 2)):
        x, y, z = (
            contact if index == 0 and contact is not None else np.median(part, axis=0)
        )
        x -= PIVOT_X
        states.append(
            vertical_pose(-np.rad2deg(np.arctan2(y, x)), np.hypot(x, y), z, 50)
            is not None
        )
    return states


def grasp(pose):
    """Block center and yaw for a square block held against the fixed pad."""
    tcp = tool(pose)
    outward = -tcp[:3, 0]
    return tcp[:3, 3] + outward * PAD_TO_CENTER, float(
        np.arctan2(outward[1], outward[0])
    )


@lru_cache(maxsize=8)
def layout(height=0):
    floor = Workspace(height).z
    above = min(0.128, 0.076 + height / 1000)
    pick = SIDE / 2
    place = pick + TRAY_BASE
    # Approach the near face with clearance. The fixed pad travels the last
    # 5 mm as the other pad closes. Reverse that motion after setting down.
    contact, clear = 0.185, 0.180
    # time, pan, horizontal radius, tool height above the table, jaw opening
    keys = [
        (0, 30, clear, above, OPEN),
        (1.8, 30, clear, pick, OPEN),
        (PICK, 30, contact, pick, HOLD),
        (4, 30, contact, above, HOLD),
        (6, -34, contact, above, HOLD),
        (PLACE, -34, contact, place, HOLD),
        (8, -34, clear, place, OPEN),
        (END, -34, clear, above, OPEN),
    ]
    segments = []
    contacts = {}
    last = None
    for start, end in zip(keys, keys[1:]):
        # Interpolating just the two endpoint joint angles cuts through the
        # cube. Sample intermediate IK along each straight vertical path.
        steps = max(1, int(np.ceil(abs(end[3] - start[3]) / 0.024)))
        path = [last] if last is not None else []
        for point in np.linspace(start, end, steps + 1)[len(path) :]:
            _, pan, radius, z, opening = point
            last = vertical_pose(pan, radius, floor + z, opening)
            if last is None or above <= place + 0.025:
                if not height:
                    raise ValueError("The default simulated fixture is out of reach.")
                return layout(0)
            path.append(last)
        segments.append((start[0], end[0], np.asarray(path)))
        if end[0] in (PICK, PLACE):
            contacts[end[0]] = grasp(last)[0]
    return segments, contacts[PICK], contacts[PLACE], floor


def pose_at(t, height=0):
    segments = layout(height)[0]
    for a, b, path in segments:
        if t < b:
            u = max(0, (t - a) / (b - a))
            f = u * u * (3 - 2 * u) * (len(path) - 1)
            i = min(int(f), len(path) - 2)
            return (path[i] + (path[i + 1] - path[i]) * (f - i)).tolist()
    return segments[-1][2][-1].tolist()


def box(center, size, count):
    rng = np.random.default_rng(214)
    points = rng.uniform(-0.5, 0.5, (count, 3))
    points[np.arange(count), rng.integers(0, 3, count)] = rng.choice([-0.5, 0.5], count)
    return (points * size + center).astype("f")


CUBE = box([0, 0, 0], [SIDE] * 3, 800)


@lru_cache(maxsize=8)
def tray_points(height):
    _, _, tray, floor = layout(height)
    pts = [box([*tray[:2], floor + TRAY_BASE / 2], [0.115, 0.10, TRAY_BASE], 448)]
    for sign in (-1, 1):
        pts.extend(
            [
                box(
                    [tray[0] + sign * 0.055, tray[1], floor + 0.012],
                    [0.005, 0.1, 0.024],
                    200,
                ),
                box(
                    [tray[0], tray[1] + sign * 0.048, floor + 0.012],
                    [0.115, 0.005, 0.024],
                    200,
                ),
            ]
        )
    return np.concatenate(pts)


def scene_at(t, height=0):
    """One synchronized sample for the camera, twin and policy observations."""
    pose = pose_at(t, height)
    # Clamp the block's transform to contact times, including its orientation.
    held = PICK <= t <= PLACE
    contact = pose if held else pose_at(PICK if t < PICK else PLACE, height)
    center, yaw = grasp(contact)
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype="f")
    cube = (CUBE @ rotation.T + center).astype("f")
    cloud = np.concatenate([cube, tray_points(height)])
    obs = Observation(pose, cloud, not held, t)
    return obs, center.tolist(), yaw


def observe(t, height=0):
    return scene_at(t, height)[0]
