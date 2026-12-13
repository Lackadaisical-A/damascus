"""Independent depth checks at stationary transfer waypoints.

The tracker may be looking at a finger. Reacquire from aligned camera pixels
in the initial bottle footprint and at the measured jaws. No predicted points
or occlusion fill are allowed to certify a grasp.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import cv2
import numpy as np

from .bottle import Bottle, pads
from .pad_detector import project
from .policy import Observation, tool
from .scan_tip import geometry
from .targets import paired_cloud


@lru_cache(maxsize=32)
def jaw_surface(opening):
    return geometry(opening)[0][::3]


def without_jaws(depth, projection, tcp, opening):
    """Z-buffer the printed fingers. Keep the actual depth image immutable."""
    mesh = jaw_surface(round(opening))
    try:
        uv, z = project(projection, mesh @ tcp[:3, :3].T + tcp[:3, 3])
    except ValueError:
        return depth
    x, y = np.rint(uv).astype(int).T
    h, w = depth.shape
    inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    if not inside.any():
        return depth
    x, y, z = x[inside], y[inside], z[inside]
    left, top = max(0, x.min() - 6), max(0, y.min() - 6)
    roi = np.s_[top : y.max() + 7, left : x.max() + 7]
    area = depth[roi]
    near = np.full(area.shape, np.inf, np.float32)
    far = np.zeros_like(near)
    np.minimum.at(near, (y - top, x - left), z)
    np.maximum.at(far, (y - top, x - left), z)
    kernel = np.ones((11, 11), np.uint8)
    fingers = (area >= cv2.erode(near, kernel) - 0.009) & (
        area <= cv2.dilate(far, kernel) + 0.009
    )
    clean = depth.copy()
    clean[roi][fingers] = 0
    return clean


def unproject(projection, x, y, z):
    rays = (
        np.column_stack([x / 1280, y / 720, np.ones(len(x))])
        @ np.asarray(projection["rays"]).T
    )
    return projection["eye"] + z[:, None] * rays


def tray_surface(frame, depth, reference):
    # Unique pixels only. A few copies of the last visible rim are insufficient.
    uv, expected = project(frame.projection, reference)
    x, y = np.rint(uv).astype(int).T
    if x.min() < 0 or x.max() >= 1280 or y.min() < 0 or y.max() >= 720:
        raise ValueError("Tray left the camera view.")
    _, i = np.unique(y * 1280 + x, return_index=True)
    z = depth[y, x]
    good = i[abs(z[i] - expected[i]) < 0.012]
    if len(good) < max(40, len(i) * 0.45):
        raise ValueError("Tray moved or is obscured.")
    return unproject(frame.projection, x[good], y[good], z[good])


def bottle_surface(frame, depth, center, floor, bottle, *, lifted=False):
    margin = bottle.radius + 0.019
    corners = (
        np.array(
            list(
                product(
                    (-margin, margin), (-margin, margin), (0, bottle.height + 0.012)
                )
            )
        )
        + np.r_[center, floor]
    )
    uv, _ = project(frame.projection, corners)
    left, top = np.maximum(0, np.floor(uv.min(0)).astype(int))
    right, bottom = np.minimum([1280, 720], np.ceil(uv.max(0)).astype(int))
    if left >= right or top >= bottom:
        return None
    roi = np.s_[top:bottom, left:right]
    image = frame.color[roi]
    model = frame.picks[0].model
    if model is None:
        raise ValueError("Outline the bottle before checking the path.")
    selected = model.mask(image)
    # Exclude red printed plastic even with a small pose error. A pink cap
    # alone must never stand in for a lifted bottle body.
    b, g, r = cv2.split(image.astype(np.float32))
    red = (r > 68) & (r > g * 1.35) & (r > b * 1.18) & (r > g + 27)
    y, x = np.nonzero(selected & ~red & (depth[roi] > 0.09))
    x += left
    y += top
    pts = unproject(frame.projection, x, y, depth[y, x])
    z = pts[:, 2] - floor
    keep = (
        (z > 0.005)
        & (z < bottle.height + 0.012)
        & (np.linalg.norm(pts[:, :2] - center, axis=1) < margin)
    )
    points = pts[keep]
    try:
        # Use the known bottle height for partial views where the cap is hidden.
        seen = Bottle.fit(points, floor, bottle.radius, expected_height=bottle.height)
    except ValueError:
        return None
    if np.linalg.norm(seen.center - center) > (0.010 if lifted else 0.016):
        return None
    dist = np.linalg.norm(points[:, :2] - seen.center, axis=1)
    wall = points[
        (abs(dist - bottle.radius) < 0.005)
        & (points[:, 2] < floor + bottle.height - 0.004)
    ]
    if len(wall) < 32 or np.ptp(wall[:, 2]) < 0.012:
        return None
    return seen, points[dist < bottle.radius + 0.005]


@dataclass
class Reading:
    kind: str
    center: np.ndarray
    observation: Observation
    pad_delta: np.ndarray | None = None
    reach_bias: np.ndarray | None = None


@dataclass(frozen=True)
class BottleCarry:
    """Attach a verified cylinder to the measured wrist for this grip only."""

    relative: np.ndarray
    radius: float
    height: float
    opening: float

    @classmethod
    def attach(cls, reading, bottle, floor, grip_origin):
        if reading.kind != "lifted" or reading.observation.estimated:
            raise ValueError("Need a measured bottle lift before carrying.")
        pose = reading.observation.pose
        rise = pads(pose).mean(0)[2] - grip_origin[2]
        if rise < 0.030 or reading.observation.opened:
            raise ValueError("Insufficient verified bottle lift.")
        base = np.eye(4)
        base[:3, 3] = [*reading.center, floor + rise]
        return cls(
            np.linalg.inv(tool(pose)) @ base, bottle.radius, bottle.height, pose[5]
        )

    def inspect(self, frame, pose, tray):
        """Local depth at policy checkpoints. Never pass predicted points to IP."""
        tcp = tool(pose)
        base = tcp @ self.relative
        axis = base[:3, :3]
        origin = base[:3, 3]
        depth = without_jaws(frame.images.depth, frame.projection, tcp, pose[5])
        support = tray_surface(frame, depth, tray)
        r = self.radius + 0.008
        corners = np.array(list(product((-r, r), (-r, r), (0, self.height + 0.008))))
        uv, _ = project(frame.projection, corners @ axis.T + origin)
        left, top = np.maximum(0, np.floor(uv.min(0)).astype(int))
        right, bottom = np.minimum([1280, 720], np.ceil(uv.max(0)).astype(int))
        if left >= right or top >= bottom:
            raise ValueError("Carried bottle left the camera view.")
        y, x = np.nonzero(depth[top:bottom, left:right] > 0.09)
        x += left
        y += top
        world = unproject(frame.projection, x, y, depth[y, x])
        local = (world - origin) @ axis
        radial = np.linalg.norm(local[:, :2], axis=1)
        keep = (
            (radial < self.radius + 0.006)
            & (local[:, 2] > 0.005)
            & (local[:, 2] < self.height + 0.008)
        )
        wall = (
            keep
            & (abs(radial - self.radius) < 0.005)
            & (local[:, 2] < self.height - 0.004)
        )
        if wall.sum() < 32 or np.ptp(local[wall, 2]) < 0.012:
            raise ValueError(
                "Need depth on the held bottle for the next live policy check."
            )
        observed = Bottle.fit(local[keep], 0, self.radius, expected_height=self.height)
        if np.linalg.norm(observed.center) > 0.005:
            raise ValueError("Bottle shifted relative to the jaws.")
        center = origin + axis[:, :2] @ observed.center
        return Reading(
            "lifted",
            center[:2],
            Observation(
                list(pose), paired_cloud([world[keep], support]), False, frame.stamp
            ),
        )


MAX_PAD_ERROR = 0.012
PICKUP_ERROR = 0.005


def pickup_error(delta, desk):
    """Require agreement before and after removing the local desk residual."""
    return max(
        float(np.linalg.norm(delta)),
        float(np.linalg.norm(delta + np.array([0, 0, desk]))),
        abs(float(desk)),
    )


def measured_error(offsets):
    """The stationary diagnostic must also show an out-of-tolerance reading."""
    offsets = [p for p in offsets if p is not None]
    if len(offsets) < 2:
        return None
    center = np.median(offsets, axis=0)
    if (
        not np.isfinite(center).all()
        or np.max(np.linalg.norm(offsets - center, axis=1)) > 0.004
    ):
        return None
    return center


def consistent_error(offsets):
    """Only bounded, repeated measurements may reach the motion controller."""
    center = measured_error(offsets)
    if center is not None and np.linalg.norm(center) > MAX_PAD_ERROR:
        raise ValueError(
            f"Both fingers seen. Camera and model differ by "
            f"{np.linalg.norm(center) * 1000:.1f} mm (limit 12 mm). "
            "Holding. Check the table and base alignment."
        )
    return center


def inspect(frame, pose, bottle, floor, tray, grip_origin=None):
    depth = without_jaws(frame.images.depth, frame.projection, tool(pose), pose[5])
    support = tray_surface(frame, depth, tray)
    below = bottle_surface(frame, depth, bottle.center, floor, bottle)
    if grip_origin is None:
        kind, result = "table", below
    else:
        delta = pads(pose).mean(0) - grip_origin
        if delta[2] < 0.030:
            raise ValueError("Insufficient measured lift to check the bottle.")
        above = bottle_surface(
            frame,
            depth,
            bottle.center + delta[:2],
            floor + delta[2],
            bottle,
            lifted=True,
        )
        if above is not None and below is not None:
            raise ValueError("Conflicting bottle matches at the table and jaws.")
        if above is not None:
            kind, result = "lifted", above
            if np.count_nonzero(above[1][:, 2] > floor + bottle.height + 0.006) < 20:
                raise ValueError("No distinct raised bottle surface.")
        else:
            kind, result = "miss", below
    if result is None:
        raise ValueError("Bottle obscured. Cannot verify its position.")
    seen, part = result
    return Reading(
        kind,
        seen.center,
        Observation(
            list(pose), paired_cloud([part, support]), grip_origin is None, frame.stamp
        ),
    )
