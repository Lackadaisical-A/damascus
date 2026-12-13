"""Track an upright drink can from its curved wall, including patterned cans.

The metal lid can have no depth. A tall measured arc up to the rim is
sufficient. Never fill holes with the fitted cylinder or count the fit as
evidence that the gripper closed around the object.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .bottle_track import CylinderTrack, Match, patch
from .tracking import bins


def wall_palette(pixels):
    """Freeze the selected label, with room for glare and the wrist's shadow."""
    patches = np.stack((pixels, pixels * 0.60, np.minimum(255, pixels * 1.2)))
    keys = bins(patches.astype(np.uint8))
    hist = np.bincount(keys.ravel(), minlength=32**3).reshape((32,) * 3)
    density = gaussian_filter(hist.astype("f"), (2.5, 1.2, 1.2)).ravel()
    return density > 0.012 * density.max()


def fit_wall(xy, radius, *, max_radius=0.039):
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
        else ([-0.035, -0.035, 0.022], [0.035, 0.035, max_radius]),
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


def carried_axis(pose, points, radius, height):
    """Measure swing relative to the wrist from the visible cylindrical wall.

    The original radius stays fixed. Fit lateral position and two slopes in
    bottle coordinates, where a straight carry has zero slope. The resulting
    pose is a search seed only, subject to the normal live wall tests.
    """
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    local[:, 2] -= height / 2
    near = (np.abs(local[:, 2]) < 0.47 * height) & (
        np.hypot(*local[:, :2].T) < radius + 0.070
    )
    sample = local[near]
    if len(sample) < 200:
        return None
    sample = sample[:: max(1, len(sample) // 600)]
    if np.ptp(sample[:, 2]) < height * 0.52:
        return None

    def residual(q):
        dx = sample[:, 0] - q[0]
        dy = sample[:, 1] - q[1]
        z = sample[:, 2]
        # Distance from each point to the line with direction (a,b,1).
        a, b = q[2:]
        return (
            np.sqrt(
                ((dy - z * b) ** 2 + (dx - z * a) ** 2 + (dx * b - dy * a) ** 2)
                / (1 + a * a + b * b)
            )
            - radius
        )

    limit = np.array([0.052, 0.052, 0.46, 0.46])
    fit = least_squares(
        residual,
        np.zeros(4),
        bounds=(-limit, limit),
        loss="soft_l1",
        f_scale=0.003,
        max_nfev=16,
    )
    good = np.abs(fit.fun) < 0.005
    if (
        not fit.success
        or good.mean() < 0.55
        or np.ptp(sample[good, 2]) < height * 0.52
        or np.linalg.norm(fit.x[:2]) > 0.052
    ):
        return None
    a, b = fit.x[2:]
    slope = np.hypot(a, b)
    tilt = np.array([-b, a, 0]) * (np.arctan(slope) / max(1e-8, slope))
    out = pose.copy()
    out[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(tilt).as_matrix()
    out[:3, 3] += pose[:3, :2] @ fit.x[:2] + (pose[:3, 2] - out[:3, 2]) * height / 2
    return out


class CanTrack(CylinderTrack):
    name = "can"
    lost_message = "Can lost. Reveal its side and use Reselect can."

    def confirm_strip(self, image, matched):
        """Use live RGB-D overlap when the remaining arc is too narrow to refit.

        BlockMemory has already checked the reprojected surface, depth,
        tray and RGB for each unique pixel. Also require a tall, substantial
        strip on the last measured cylinder. Never move the fit on this path.
        """
        if matched is None or self.observed is None:
            return None
        rows, cols, points = matched
        local = (points - self.observed[:3, 3]) @ self.observed[:3, :3]
        x, y, z = local.T
        keep = (
            self.palette[bins(image[rows, cols][None])[0]]
            & (abs(np.hypot(x, y) - self.radius) < 0.005)
            & (z > 0.004)
            & (z < self.height - 0.004)
        )
        count = int(keep.sum())
        if count < 130:
            return None
        span = np.ptp(np.percentile(local[keep], [5, 95], axis=0), axis=0)
        if (
            span[2] < self.height * 0.32
            or np.linalg.norm(span[:2]) < self.radius * 0.50
        ):
            return None
        self.wall_count = count
        return rows[keep], cols[keep], points[keep]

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

            return self.fit(
                pose, image, rows, cols, points, transform[:3, 3], floor, seed=seed
            )

        # Reject the gripper before fitting, including any pixels that
        # survived the projected jaw mask. No color threshold at selection.
        if not len(rows):
            raise ValueError(self.lost_message)
        selected = self.palette[bins(image[rows, cols][None])[0]]
        return self.follow(
            pose,
            image,
            rows[selected],
            cols[selected],
            points[selected],
            transform[:3, 3],
            floor,
            wider=wider,
        )

    def follow(self, pose, image, rows, cols, points, eye, floor, *, wider=False):
        data = image, rows, cols, points, eye, floor
        if self.grip is not None and not wider:
            seed = carried_axis(pose, points, self.radius, self.height)
            if seed is not None:
                try:
                    fitted = self.fit(seed, *data)
                except ValueError:
                    fitted = None
                if (
                    fitted is not None
                    and fitted.complete
                    and np.linalg.norm(self.grip_point(fitted.pose) - self.grip[:3, 3])
                    < 0.085
                ):
                    return fitted
        if pose[2, 2] > 0.998:
            return self.fit(pose, *data, wider=wider)

        # A closing wrist can rotate past an upright can without picking
        # it up. Compare both axes on the same *measured* patch. A stale
        # tilt must not permanently crop the lower wall after release.
        center = pose[:3, 3] + pose[:3, 2] * self.height / 2
        upright = np.eye(4)
        upright[:3, 3] = center - [0, 0, self.height / 2]
        candidates = [pose, upright]
        if np.linalg.norm(upright[:2, 3] - pose[:2, 3]) > 0.020:
            # When the wrist turns about the lower end, the old base can
            # still be correct even though the projected center moved.
            base = np.eye(4)
            base[:3, 3] = pose[:3, 3]
            candidates.append(base)
        matches = []
        for candidate in candidates:
            try:
                matches.append(self.fit(candidate, *data, wider=wider))
            except ValueError:
                continue
        if not matches:
            raise ValueError(self.lost_message)
        return max(matches, key=lambda match: (match.complete, match.wall_pixels))

    def fit(
        self, pose, image, rows, cols, points, eye, floor, *, seed=None, wider=False
    ):
        initial = seed is not None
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
        # Inspect both ends *before* cropping to the expected height. The
        # wrist may move past a stationary can, or lift a wide can without
        # ever crossing the binary closed-jaw threshold.
        margin = 0.015 if initial else 0.080
        side = (abs(dist - radius) < 0.006) & (z > -margin) & (z < height + margin)
        if side.sum() < 130:
            raise ValueError(self.lost_message)
        low, high = np.percentile(z[side], [3, 97])
        if high - low < max(0.048, 0.40 * height):
            raise ValueError(self.lost_message)
        if not initial and 0.79 * height <= high - low <= 1.12 * height:
            # Both ends agree on the displacement. Keep an obscured end
            # from pulling the fit toward the visible half of the wall.
            dz = (low + high - height) * 0.5
            if pose[2, 2] > 0.98 and abs(pose[2, 3] + dz - floor) < 0.010:
                dz = floor - pose[2, 3]
            pose[:3, 3] += pose[:3, 2] * dz
            z = z - dz
            low, high = low - dz, high - dz
        full = (
            -0.018 < low < height * 0.28
            and height * 0.76 < high < height + 0.018
            and high - low >= height * 0.65
        )
        pose[:3, 3] += pose[:3, :2] @ shift
        body = side & (z > 0.003) & (z < height + 0.005)
        if body.sum() < 130:
            raise ValueError(self.lost_message)
        # A short arc can also fit a cylinder on the wrong side of the
        # measured surface. Its visible wall must face the camera.
        toward = (eye - pose[:3, 3]) @ pose[:3, :2]
        if np.median((xy[body] - shift) @ toward) <= 0:
            raise ValueError(self.lost_message)
        if initial:
            if not full:
                raise ValueError("Show the full side of the can from base to rim.")
            self.palette = wall_palette(image[rows[side], cols[side]])
            self.radius, self.height = radius, height
        lid = (dist < radius + 0.004) & (abs(z - height) < 0.009)
        keep = body | lid
        return Match(
            pose, (rows[keep], cols[keep], points[keep]), int(body.sum()), bool(full)
        )
