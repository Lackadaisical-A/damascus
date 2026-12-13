"""Track a selected capped bottle using aligned, measured RGB-D samples.

The cap locates the top of the cylinder. A fit to the lower wall establishes
its width independently. Neither a cap match nor a predicted wrist pose can
establish an initial selection or a physical grasp.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .bottle import Bottle
from .occlusion import TRAY_TOLERANCE, measured


@dataclass(frozen=True)
class Cap:
    hue: int

    @classmethod
    def sample(cls, image, x, y):
        patch = image[max(0, y - 4) : y + 5, max(0, x - 4) : x + 5]
        h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
        pixels = h[(s > 80) & (v > 65)]
        if len(pixels) < 12:
            raise ValueError("Click the colored center of the cap, away from glare.")
        # Red wraps through zero in OpenCV hue.
        mean = np.mean(np.exp(1j * pixels * (np.pi / 90)))
        if abs(mean) < 0.85:
            raise ValueError("Click a solid patch in the center of the cap.")
        return cls(round(float(np.angle(mean) * 90 / np.pi)) % 180)

    def colors(self, image):
        h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        delta = cv2.absdiff(h, self.hue)
        lid = (np.minimum(delta, 180 - delta) <= 12) & (s >= 80) & (v > 55)
        # Include white plastic even when it matches the tabletop. The
        # calibrated height and curved wall separate the two surfaces.
        wall = (s < 92) & (v > 55)
        return lid, wall

    def mask(self, image):
        # Also used by the independent stationary transfer checks.
        lid, wall = self.colors(image)
        return lid | wall


def patch(image, depth, k, transform, floor, tray, pixel, model=None, *, margin=110):
    """Back-project only a local crop. Never include a filled or masked depth."""
    x, y = np.rint(pixel).astype(int)
    left, top = max(0, x - margin), max(0, y - margin)
    if left >= depth.shape[1] or top >= depth.shape[0] or x < -margin or y < -margin:
        raise ValueError("Object left the camera view.")
    roi = np.s_[top : y + margin + 1, left : x + margin + 1]
    z = depth[roi]
    valid = (z > 0.09) & (z < 1.7)
    # Reject a white tabletop before allocating a point per pixel.
    dz = transform[2]
    du = (np.arange(left, left + z.shape[1]) - k[0, 2]) * (dz[0] / k[0, 0])
    dv = (np.arange(top, top + z.shape[0]) - k[1, 2]) * (dz[1] / k[1, 1])
    valid &= (du + dv[:, None] + dz[2]) * z + dz[3] > floor + 0.004
    if tray is not None:
        back = tray[roi]
        valid &= (back == 0) | (z < back - TRAY_TOLERANCE)
    if model is not None:
        lid, wall = model.colors(image[roi])
        valid &= lid | wall
    v, u = np.nonzero(valid)
    rows, cols = v + top, u + left
    points, good = measured(rows, cols, depth, k, transform, floor)
    colors = lid[v[good], u[good]] if model is not None else None
    return rows[good], cols[good], points[good], colors


def cap_center(points, seed, radius):
    """Locate a broad, flat patch near the expected top in bottle coordinates."""
    near = points[
        (np.sum((points[:, :2] - seed[:2]) ** 2, axis=1) < (radius + 0.010) ** 2)
        & (np.abs(points[:, 2] - seed[2]) < 0.014)
    ]
    if len(near) < 45:
        raise ValueError("Cap hidden. Show the top of the bottle.")
    z = np.percentile(near[:, 2], 72)
    top = near[abs(near[:, 2] - z) < 0.005]
    if len(top) < 40:
        raise ValueError("Need a clear depth reading on the cap.")
    lo, hi = np.percentile(top[:, :2], [5, 95], axis=0)
    if min(hi - lo) < 0.010 or max(hi - lo) > 0.057:
        raise ValueError("Cap shape is unclear. Move the jaws clear for selection.")
    return np.r_[(lo + hi) / 2, np.median(top[:, 2])]


@dataclass
class Match:
    pose: np.ndarray
    region: tuple
    wall_pixels: int
    cap_seen: bool

    @property
    def complete(self):
        return self.cap_seen and self.wall_pixels > 0


def same_wall(local, lower, dist, radius):
    """Verify the known cylinder when a label obscures part of the arc.

    This check only applies to a previously fitted bottle at rest. A short
    visible arc can poorly constrain a new radius, even with dense depth.
    Require a broad span of current inliers both around and up the wall.
    """
    support = lower & (abs(dist - radius) < 0.004)
    if support.sum() < max(80, lower.sum() * 0.72):
        return None
    x, y, z = local[support].T
    az = np.arctan2(y, x)
    az -= np.arctan2(np.mean(y), np.mean(x))
    angles = np.arctan2(np.sin(az), np.cos(az))
    if (
        np.ptp(np.percentile(z, [5, 95])) < 0.014
        or np.ptp(np.percentile(angles, [5, 95])) < 1.45
        or np.median(abs(dist[support] - radius)) > 0.0025
    ):
        return None
    return support


class CylinderTrack:
    """The initial geometry stays fixed. Only the observed location changes."""

    def __init__(self, pick):
        self.pick = pick
        self.radius = None
        self.top = None
        self.grip = None
        self.pose = np.eye(4)
        self.observed = None
        self.pending = None
        self.wall_count = 0
        self.cap_seen = False

    def grip_point(self, pose):
        return pose[:3, 3] + pose[:3, 2] * self.height / 2

    def predict(self, gripper, covered):
        """Use nearby measured motion only as a search origin."""
        pose = self.pose.copy()
        # The first closed frame can itself be hidden. Only anchor on a
        # recent measured surface or a confirmed, nearer obstruction.
        if (
            self.grip is None
            and self.radius is not None
            and (self.wall_count or self.cap_seen or covered)
            and gripper
            and gripper[1]
        ):
            center = self.grip_point(pose)
            if np.linalg.norm(gripper[0][:3, 3] - center) < 0.070:
                self.grip = gripper[0].copy()
            return pose
        if self.grip is not None and gripper and gripper[1]:
            moved = gripper[0] @ np.linalg.inv(self.grip) @ pose
            if np.linalg.norm(moved[:3, 3] - pose[:3, 3]) < 0.075:
                # Chain consecutive measured poses through a short obstruction.
                # A prediction never contributes pixels to the cloud.
                self.grip = gripper[0].copy()
                self.pose = moved
                return moved.copy()
        self.grip = None
        return pose

    def search(self, image, depth, k, transform, floor, tray, gripper, *, covered):
        pose = self.predict(gripper, covered)
        self.wall_count = 0
        self.cap_seen = False
        args = image, depth, k, transform, floor, tray, gripper
        match = None
        try:
            match = self.measure(pose, *args)
        except ValueError:
            if self.observed is None:
                raise

        # Closed jaws near an object do not imply a pickup. A passing wrist
        # can move the prediction even when the object stays on the table.
        # Look again at the last *observed* pose before declaring it lost.
        pending = self.pending
        self.pending = None
        if not match or not match.complete:
            ref = self.observed
            at_table = abs(ref[2, 3] - floor) < 0.009 and ref[2, 2] > 0.98
            clear = (
                not gripper
                or np.linalg.norm(gripper[0][:3, 3] - self.grip_point(ref))
                > 0.085
            )
            displaced = np.linalg.norm(pose[:3, 3] - ref[:3, 3]) > 0.004
            # A small bump between attempts can put the lid just outside the
            # tight search. Only expand on the table with the wrist clear.
            wider = at_table and clear and not covered
            if displaced or wider:
                try:
                    retry = self.measure(ref.copy(), *args, wider=wider)
                except ValueError:
                    retry = None
                if retry and retry.complete:
                    shift = retry.pose[:3, 3] - ref[:3, 3]
                    if np.linalg.norm(shift) <= 0.014:
                        match = retry
                    elif (
                        wider
                        and abs(shift[2]) <= 0.009
                        and np.linalg.norm(shift) <= 0.045
                    ):
                        if (
                            pending is not None
                            and np.linalg.norm(shift - pending) < 0.005
                        ):
                            match = retry
                        else:
                            self.pending = shift
                            raise ValueError(
                                f"Confirming the {self.name} at its new position."
                            )
                    if match is retry:
                        self.grip = None

        if match is None:
            raise ValueError(self.lost_message)
        return self.accept(match)

    def accept(self, match):
        if match.complete:
            self.observed = match.pose.copy()
            self.pose = match.pose
        self.cap_seen, self.wall_count = match.cap_seen, match.wall_pixels
        return match.region, not match.complete

    def report(self):
        return {
            "wallPixels": self.wall_count,
            "diameterMm": round(self.radius * 2000, 1) if self.radius else None,
            "heightMm": round(float(self.height) * 1000, 1) if self.radius else None,
        }


class BottleTrack(CylinderTrack):
    name = "bottle"
    lost_message = "Bottle lost. Clear the jaws and use Select bottle on the cap."

    def report(self):
        return {**super().report(), "capVisible": self.cap_seen}

    def measure(
        self, pose, image, depth, k, transform, floor, tray, gripper, *, wider=False
    ):
        initial = self.radius is None
        if initial:
            pixel = np.array([self.pick.x, self.pick.y])
        else:
            world = pose[:3, :3] @ self.top + pose[:3, 3]
            uv = k @ (transform[:3, :3].T @ (world - transform[:3, 3]))
            if uv[2] < 0.09:
                raise ValueError("Bottle left the camera view.")
            pixel = uv[:2] / uv[2]
        rows, cols, points, colored = patch(
            image, depth, k, transform, floor, tray, pixel, self.pick.model
        )
        if initial:
            inside = (
                colored
                & (abs(cols - pixel[0]) < 9)
                & (abs(rows - pixel[1]) < 9)
                & (points[:, 2] > floor + 0.035)
                & (points[:, 2] < floor + 0.125)
            )
            if inside.sum() < 18:
                raise ValueError("Show the upright bottle and click its cap in RGB.")
            seed = np.median(points[inside], axis=0)
            if gripper and np.linalg.norm(gripper[0][:3, 3] - seed) < 0.085:
                raise ValueError("Keep the jaws clear of the bottle during selection.")
            top = cap_center(points[colored], seed, 0.022)
            pose[:3, 3] = [*top[:2], floor]
            height = top[2] - floor
            if not 0.035 <= height <= 0.125:
                raise ValueError("Stand the bottle upright on the calibrated table.")
        else:
            local = (points - pose[:3, 3]) @ pose[:3, :3]
            try:
                top = cap_center(
                    local[colored], self.top, self.radius + (0.045 if wider else 0)
                )
            except ValueError:
                # During a lift the fingers can hide the lid while the
                # independently measured wall is still in view.
                top = None
            if top is not None:
                delta = top - self.top
                if np.linalg.norm(delta) > (0.045 if wider else 0.014):
                    top = None
                else:
                    # Start with the last fit when the same lid is in view.
                    # Never let depth jitter on a partial lid walk the model.
                    if (
                        np.linalg.norm(delta) < 0.006
                        and abs(pose[2, 3] - floor) < 0.006
                        and self.grip is None
                    ):
                        delta = np.zeros(3)
                    pose[:3, 3] += pose[:3, :3] @ delta
            height = self.height

        local = (points - pose[:3, 3]) @ pose[:3, :3]
        z = local[:, 2]
        dist = np.linalg.norm(local[:, :2], axis=1)
        lower = (
            ~colored
            & (z >= 0.008)
            & (z < min(0.036, height * 0.72))
            & (dist < (0.030 if initial else self.radius + 0.008))
        )
        if not initial:
            lower &= abs(dist - self.radius) < 0.008
        try:
            wall = Bottle.fit(local[lower], 0, self.radius, expected_height=height)
            if np.linalg.norm(wall.center) > (0.010 if initial else 0.006):
                raise ValueError("Cap and wall centers disagree.")
            support = lower & (
                abs(np.linalg.norm(local[:, :2] - wall.center, axis=1) - wall.radius)
                < 0.005
            )
            if support.sum() < 32 or np.ptp(z[support]) < 0.012:
                raise ValueError("Too little wall depth.")
        except ValueError:
            if initial:
                raise ValueError(
                    "Cap seen. Show the white bottle wall down to the base, clear of the jaws."
                ) from None
            # The live cap and the measured lower wall must both agree with
            # the last independent fit. Do not substitute projected pixels.
            wall = None
            if (
                top is not None
                and self.grip is None
                and abs(pose[2, 3] - floor) < 0.006
                and np.linalg.norm(pose[:3, 3] - self.observed[:3, 3]) < 0.002
            ):
                support = same_wall(local, lower, dist, self.radius)
                if support is not None:
                    wall = Bottle(np.zeros(2), self.radius, height)
        if wall is not None:
            pose[:3, 3] += pose[:3, :2] @ wall.center
            dist = np.linalg.norm(local[:, :2] - wall.center, axis=1)
        radius = wall.radius if initial else self.radius
        # Below the lid require a surface on the cylinder, never just a
        # similarly colored wrist within a bounding rectangle.
        lid = (
            colored
            & (z > height - 0.020)
            & (z < height + 0.007)
            & (dist < radius + 0.005)
        )
        body = (
            ~colored & (abs(dist - radius) < 0.005) & (z > 0.005) & (z < height - 0.004)
        )
        if top is None or lid.sum() < 45:
            if initial or wall is None:
                raise ValueError(
                    "Bottle lost. Reveal the cap and wall or select again."
                )
            lid[:] = False
        if initial:
            self.top = top - pose[:3, 3]
            self.height, self.radius = height, radius
        keep = lid | body
        return Match(
            pose,
            (rows[keep], cols[keep], points[keep]),
            int(support.sum()) if wall is not None else 0,
            bool(lid.any()),
        )
