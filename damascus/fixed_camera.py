"""A session-only reference for a stationary camera and a parked base."""

import cv2
import numpy as np


class FixedCamera:
    """Keep paper motion out of the transform. Check stationary features separately."""

    def __init__(self, pose, rms, bgr, depth, k, floor):
        self.pose = pose.copy()
        self.rms = rms
        self.gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.failed = False
        self.moved = False
        # A finite volume around the rail ends in base coordinates. A half
        # space behind the bench also picks up people crossing the room.
        v, u = np.mgrid[: depth.shape[0] : 3, : depth.shape[1] : 3]
        d = depth[::3, ::3]
        points = np.column_stack(
            (
                (u.ravel() - k[0, 2]) / k[0, 0],
                (v.ravel() - k[1, 2]) / k[1, 1],
                np.ones(d.size),
            )
        )
        x, y, z = ((points * d.reshape(-1, 1)) @ pose[:3, :3].T + pose[:3, 3]).T
        valid = (d.ravel() > 0.12) & (d.ravel() < 2.5)
        fixed = (
            (x > -0.11)
            & (x < 0.085)
            & (np.abs(y) > 0.095)
            & (np.abs(y) < 0.36)
            & (z > max(floor + 0.065, -0.12))
            & (z < 0.07)
        )
        mask = (valid & fixed).reshape(d.shape).astype("uint8")
        mask = np.repeat(np.repeat(mask, 3, axis=0), 3, axis=1)[
            : depth.shape[0], : depth.shape[1]
        ]
        corners = cv2.goodFeaturesToTrack(self.gray, 100, 0.012, 9, mask=mask)
        if corners is None or len(corners) < 10 or np.ptp(corners[:, 0, 0]) < 100:
            raise ValueError(
                "Need a wider view of the fixed rail or bench edges to lock."
            )
        self.corners = corners
        # Near a support edge the depth at a single pixel may alternate
        # between the foreground and background. Sample a small patch.
        u, v = np.rint(corners[:, 0]).astype(int).T
        dv, du = np.mgrid[-2:3, -2:3]
        self.patches = (
            (v[:, None] + dv.ravel()).clip(0, depth.shape[0] - 1),
            (u[:, None] + du.ravel()).clip(0, depth.shape[1] - 1),
        )
        self.depth = np.median(depth[self.patches], axis=1)

    def check(self, bgr, depth):
        if self.failed:
            return False
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        tracked, good, error = cv2.calcOpticalFlowPyrLK(
            self.gray, gray, self.corners, None, winSize=(19, 19), maxLevel=2
        )
        pixels = np.linalg.norm(tracked - self.corners, axis=2).ravel()
        # Require an absolute majority of original features, including some
        # support on both sides. A failed check latches until explicit unlock.
        stable = (good.ravel() == 1) & (error.ravel() < 28) & (pixels < 4)
        across = self.corners[:, 0, 0]
        reference, actual = self.depth, np.median(depth[self.patches], axis=1)
        valid = (reference > 0.1) & (actual > 0.1)
        stable &= ~valid | (np.abs(actual - reference) < 0.03)
        self.failed = bool(
            stable.mean() < 0.55 or np.ptp(across[stable]) < 0.55 * np.ptp(across)
        )
        return not self.failed

    def status(self, detected):
        if self.failed:
            return "Reference changed or covered. Unlock and recalibrate."
        if detected is not None and not self.moved:
            # Check motion at the working volume, not just at the camera.
            rel = detected @ np.linalg.inv(self.pose)
            samples = np.array([[0, 0, 0], [0.35, 0.2, 0], [0.35, -0.2, 0]])
            drift = samples @ rel[:3, :3].T + rel[:3, 3] - samples
            self.moved = bool(np.max(np.linalg.norm(drift, axis=1)) > 0.018)
        if self.moved:
            return "Locked · marker shift ignored. Check camera and base."
        if detected is None:
            return "Locked · marker out of view"
        return "Locked · paper can be removed"
