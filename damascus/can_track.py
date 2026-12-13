"""Track an upright drink can from its curved wall, including patterned cans.

The metal lid can have no depth. A tall measured arc up to the rim is
sufficient. Never fill holes with the fitted cylinder or count the fit as
evidence that the gripper closed around the object.
"""

import numpy as np
from scipy.optimize import least_squares

from .bottle_track import CylinderTrack, Match, patch


def fit_wall(xy, radius):
    """Fit a local arc. Only acquisition can change the diameter."""
    if len(xy) < 100:
        raise ValueError("Show more of the can's side in depth.")
    sample = xy[:: max(1, len(xy) // 450)]

    def residual(q):
        return np.hypot(sample[:, 0] - q[0], sample[:, 1] - q[1]) - (radius or q[2])

    fit = least_squares(
        residual,
        [0, 0] if radius else [0, 0, 0.030],
        bounds=(-0.046, 0.046)
        if radius
        else ([-0.035, -0.035, 0.022], [0.035, 0.035, 0.039]),
        loss="soft_l1",
        f_scale=0.0025,
        max_nfev=25,
    )
    r = radius or float(fit.x[2])
    arc = sample[abs(fit.fun) < 0.005]
    if (
        not fit.success
        or len(arc) < len(sample) * 0.55
        or np.linalg.svd(arc - arc.mean(0), compute_uv=False)[1]
        < r * 0.085 * np.sqrt(len(arc))
    ):
        raise ValueError("No clear curved wall. Click the middle of the can's side.")
    return fit.x[:2], r


class CanTrack(CylinderTrack):
    name = "can"
    lost_message = "Can lost. Reveal its side and use Reselect can."

    def measure(
        self, pose, image, depth, k, transform, floor, tray, gripper, *, wider=False
    ):
        initial = self.radius is None
        if initial:
            pixel = self.pick.x, self.pick.y
        else:
            center = pose[:3, 3] + pose[:3, 2] * self.height / 2
            uv = k @ (transform[:3, :3].T @ (center - transform[:3, 3]))
            if uv[2] < 0.09:
                raise ValueError(self.lost_message)
            pixel = uv[:2] / uv[2]
        rows, cols, points, _ = patch(
            image, depth, k, transform, floor, tray, pixel, margin=150
        )
        if initial:
            inside = (abs(cols - pixel[0]) <= 7) & (abs(rows - pixel[1]) <= 7)
            if inside.sum() < 24:
                raise ValueError(
                    "Click the middle of the upright can's side, away from glare."
                )
            seed = np.median(points[inside], axis=0)
            if not 0.020 < seed[2] - floor < 0.220:
                raise ValueError("Stand the can on the lower table and click its side.")
            if gripper and np.linalg.norm(gripper[0][:3, 3] - seed) < 0.085:
                raise ValueError("Keep the jaws clear of the can during selection.")
            # The clicked surface is on the near wall, one radius in front
            # of the axis. This is just a seed for the independent arc fit.
            away = seed[:2] - transform[:2, 3]
            pose[:2, 3] = seed[:2] + 0.030 * away / max(np.linalg.norm(away), 1e-6)
            pose[2, 3] = floor

        local = (points - pose[:3, 3]) @ pose[:3, :3]
        xy, z = local[:, :2], local[:, 2]
        dist = np.hypot(*xy.T)
        if initial:
            near = (dist < 0.050) & (z > 0.010) & (z < 0.235)
            if near.sum() < 180:
                raise ValueError("Need more depth on the upright can.")
            height = float(np.percentile(z[near], 97))
            if not 0.100 <= height <= 0.225:
                raise ValueError(
                    "Select a tall upright can. Use Outline block for a short cylinder."
                )
        else:
            height = self.height
            near = abs(dist - self.radius) < (0.045 if wider else 0.020)
        middle = near & (z > 0.014) & (z < height - 0.019)
        shift, radius = fit_wall(xy[middle], self.radius)
        if np.linalg.norm(shift) > (0.045 if wider else 0.028):
            raise ValueError(self.lost_message)
        dist = np.hypot(*(xy - shift).T)
        if initial:
            clicked = np.linalg.norm(seed[:2] - (pose[:2, 3] + shift))
            if abs(clicked - radius) > 0.012:
                raise ValueError("Click the side of the can below the silver rim.")
        # A little vertical slip relative to the jaws is possible. Correct
        # only with current upper AND lower wall evidence, never a lone lid.
        side = (abs(dist - radius) < 0.006) & (z > -0.015) & (z < height + 0.020)
        if side.sum() < 130:
            raise ValueError(self.lost_message)
        low, high = np.percentile(z[side], [4, 96])
        if high - low < max(0.048, 0.40 * height):
            raise ValueError(self.lost_message)
        full = low < height * 0.28 and high > height * 0.76
        if initial:
            if not full:
                raise ValueError("Show the full side of the can from base to rim.")
            self.radius, self.height = radius, height
        elif full and self.grip is not None:
            dz = np.clip((low + high - height) * 0.5, -0.010, 0.010)
            pose[:3, 3] += pose[:3, 2] * dz
            z = z - dz
        pose[:3, 3] += pose[:3, :2] @ shift
        body = side & (z > 0.003) & (z < height + 0.005)
        lid = (dist < radius + 0.004) & (abs(z - height) < 0.009)
        keep = body | lid
        return Match(
            pose, (rows[keep], cols[keep], points[keep]), int(body.sum()), bool(full)
        )
