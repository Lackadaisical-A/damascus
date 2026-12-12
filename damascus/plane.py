"""Check the printed marker against depth on the desk and stabilize its pose."""

import numpy as np


def refine_plane(transform, depth, k, workspace):
    """Fit the local surface near the marker. The rail and desk are assumed parallel."""
    origin = np.array(workspace.origin)
    center = (origin - transform[:3, 3]) @ transform[:3, :3]
    pixel = k @ center
    u, v = np.rint(pixel[:2] / pixel[2]).astype(int)
    # Limit the fit to the paper and nearby table, excluding distant floors and walls.
    radius = int(min(330, np.ceil(0.11 * k[0, 0] / center[2])))
    ys, xs = np.mgrid[
        max(0, v - radius) : min(depth.shape[0], v + radius) : 3,
        max(0, u - radius) : min(depth.shape[1], u + radius) : 3,
    ]
    z = depth[ys, xs]
    pts = np.column_stack(
        [
            ((xs - k[0, 2]) * z / k[0, 0]).ravel(),
            ((ys - k[1, 2]) * z / k[1, 1]).ravel(),
            z.ravel(),
        ]
    )
    pts = pts[np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0.09)]
    local = (pts - center) @ transform[:3, :3].T
    nearby = (np.linalg.norm(local[:, :2], axis=1) < 0.09) & (
        np.abs(local[:, 2]) < 0.032
    )
    local = local[nearby]
    if len(local) < 90:
        raise ValueError("Need more depth around the marker. Check glare and distance.")
    # Reject foreground clutter relative to the nominal surface before least squares.
    keep = np.abs(local[:, 2] - np.median(local[:, 2])) < 0.012
    for _ in range(3):
        subset = local[keep]
        if (
            len(subset) < max(75, 0.50 * len(local))
            or min(np.ptp(subset[:, :2], axis=0)) < 0.055
        ):
            raise ValueError("Keep a flat, clear border around the marker.")
        mean = subset.mean(axis=0)
        _, axes = np.linalg.eigh(np.cov((subset - mean).T))
        normal = axes[:, 0]
        if normal[2] < 0:
            normal = -normal
        distances = (local - mean) @ normal
        keep = np.abs(distances) < 0.006
    if normal[2] < np.cos(np.deg2rad(9)) or keep.sum() < 75:
        raise ValueError("The marker and depth plane disagree. Flatten the paper.")
    rms = float(np.sqrt(np.mean(distances[keep] ** 2)) * 1000)
    # Preserve printed +X and use the measured normal. Intersect the center ray with the fitted plane.
    z_axis = normal @ transform[:3, :3]
    y_axis = np.cross(z_axis, transform[0, :3])
    y_axis /= np.linalg.norm(y_axis)
    rotation = np.stack((np.cross(y_axis, z_axis), y_axis, z_axis))
    denom = float(z_axis @ center)
    if abs(denom) < 0.05:
        raise ValueError("Use a less oblique camera angle.")
    hit = center * (1 + float(normal @ mean) / denom)
    if np.linalg.norm(hit - center) > 0.032:
        raise ValueError("Check the 80 mm print scale and marker depth.")
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = origin - rotation @ hit
    return pose, round(rms, 2)


class Tracker:
    def __init__(self):
        self.pose = None
        self.candidate = None
        self.count = 0
        self.seen = -10.0
        self.rms = None
        self.message = "Show the printed 80 mm marker in the camera view."

    @staticmethod
    def matches(a, b):
        return (
            np.linalg.norm(a[:3, 3] - b[:3, 3]) < 0.035
            and np.linalg.norm(a[:3, :3] - b[:3, :3]) < 0.095
        )

    def update(self, now, pose=None, rms=None, reason=""):
        if pose is None:
            self.count = 0
            self.candidate = None
            if now - self.seen > 1.0:
                self.pose = None
                self.rms = None
                self.message = (
                    reason
                    or "Show all four corners of the 80 mm marker and check depth."
                )
            else:
                self.message = "Checking marker visibility…"
            return
        if self.pose is not None and not self.matches(self.pose, pose):
            self.pose = None
            self.count = 0
            self.candidate = None
        self.seen = now
        if self.pose is None:
            if self.candidate is None or not self.matches(self.candidate, pose):
                self.candidate = pose
                self.count = 0
            self.count += 1
            if self.count < 3:
                self.message = f"Checking table stability · {self.count}/3"
                return
            self.pose = pose
        self.rms = rms
        self.message = "Table aligned. Check the pivot crosshair in Mask."
