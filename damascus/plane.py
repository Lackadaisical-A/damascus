"""Check a paper or phone marker against desk depth and stabilize its pose."""

import numpy as np


def desk_width_hint(transform, depth, k, workspace):
    """Diagnose a scale mismatch without using phone glass or accepting a pose."""
    center = (np.array(workspace.origin) - transform[:3, 3]) @ transform[:3, :3]
    normal = transform[2, :3]
    denom = normal @ center
    if abs(denom) < 0.05:
        return None
    y, x = np.mgrid[: depth.shape[0] : 5, : depth.shape[1] : 5]
    z = depth[y, x]
    good = np.isfinite(z) & (z > 0.09)
    z = z[good]
    points = np.column_stack(
        ((x[good] - k[0, 2]) * z / k[0, 0], (y[good] - k[1, 2]) * z / k[1, 1], z)
    )
    # Intersect the center ray with each putative tabletop parallel to the
    # marker. This radius is in metres even when the preset is wrong.
    d = points @ normal
    radius = np.linalg.norm(points - (d / denom)[:, None] * center, axis=1)
    d = d[(radius > 0.105) & (radius < 0.18)]
    if len(d) < 60:
        return None
    plane = d[np.abs(d - np.median(d)) < 0.012]
    if len(plane) < max(50, len(d) * 0.55):
        return None
    return workspace.marker_mm * (np.median(plane) + workspace.screen_mm / 1000) / denom


def refine_plane(transform, depth, k, workspace):
    """Fit the local surface near the marker. The rail and desk are assumed parallel."""
    origin = np.array(workspace.origin)
    center = (origin - transform[:3, 3]) @ transform[:3, :3]
    pixel = k @ center
    u, v = np.rint(pixel[:2] / pixel[2]).astype(int)
    # Leave the whole handset (including the bezel and the camera bump)
    # out of the fit. Only exposed tabletop can establish the object plane.
    rise = workspace.screen_mm / 1000
    inner = max(0.105, 1.3 * workspace.marker_mm / 1000) if rise else 0
    outer = inner + 0.070 if rise else 0.090
    radius = int(min(330, np.ceil((outer + 0.02) * k[0, 0] / center[2])))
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
    distance = np.linalg.norm(local[:, :2], axis=1)
    nearby = (
        (distance >= inner) & (distance < outer) & (np.abs(local[:, 2] + rise) < 0.032)
    )
    local = local[nearby]
    if len(local) < 90:
        if rise:
            raise ValueError(
                "Clear the table around the phone and check the square width and screen height."
            )
        raise ValueError("Need more depth around the marker. Check glare and distance.")
    # Reject foreground clutter relative to the nominal surface before least squares.
    keep = np.abs(local[:, 2] - np.median(local[:, 2])) < (0.022 if rise else 0.012)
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
        if rise:
            raise ValueError(
                "Keep the phone parallel to the table and clear the surrounding surface."
            )
        raise ValueError("The marker and depth plane disagree. Flatten the paper.")
    rms = float(np.sqrt(np.mean(distances[keep] ** 2)) * 1000)
    # Preserve marker +X and use the measured normal. Intersect the center
    # ray with a plane raised above the desk along its normal, not the ray.
    z_axis = normal @ transform[:3, :3]
    y_axis = np.cross(z_axis, transform[0, :3])
    y_axis /= np.linalg.norm(y_axis)
    rotation = np.stack((np.cross(y_axis, z_axis), y_axis, z_axis))
    denom = float(z_axis @ center)
    if abs(denom) < 0.05:
        raise ValueError("Use a less oblique camera angle.")
    hit = center * (1 + (float(normal @ mean) + rise) / denom)
    if np.linalg.norm(hit - center) > 0.032:
        if rise:
            raise ValueError(
                "Remeasure the black square and the screen height. Check phone zoom."
            )
        raise ValueError("Check the measured print size and marker depth.")
    # Rotate around the measured marker center, keeping the fitted table
    # normal and the marker's translation independent of phone orientation.
    angle = np.deg2rad(workspace.yaw)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ rotation
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = origin - rotation @ hit
    return pose, round(rms, 2)


def wide_table(pose, depth, k, workspace):
    """Refine a marker-registered pose using equal-area samples across the desk.

    All geometry is in base_link metres. A large flat object in the foreground
    must not set the plane without support at both the marker and pickup area.
    """
    origin = np.asarray(workspace.origin)
    rise = workspace.screen_mm / 1000
    y, x = np.mgrid[: depth.shape[0] : 4, : depth.shape[1] : 4]
    z = depth[y, x]
    valid = np.isfinite(z) & (z > 0.09)
    z = z[valid]
    camera = np.column_stack(
        ((x[valid] - k[0, 2]) * z / k[0, 0], (y[valid] - k[1, 2]) * z / k[1, 1], z)
    )
    world = camera @ pose[:3, :3].T + pose[:3, 3]
    distance = np.linalg.norm(world[:, :2] - origin[:2], axis=1)
    inside = (
        (world[:, 0] > 0.11)
        & (world[:, 0] < 0.50)
        & (abs(world[:, 1]) < 0.36)
        & (abs(world[:, 2] - workspace.z) < 0.04)
        & (distance < 0.55)
        & (distance > (max(0.105, workspace.marker_mm * 0.0013) if rise else 0))
    )
    pts = world[inside]
    # One median-depth sample per 20 mm cell. Near pixels have more image
    # area, and a bare patch next to the marker can otherwise dominate.
    u, v = np.floor(pts[:, :2].T / 0.020).astype(int)
    cell = u * 64 + v
    order = np.lexsort((pts[:, 2], cell))
    _, first, counts = np.unique(cell[order], return_index=True, return_counts=True)
    tiles = pts[order[(first + counts // 2)[counts >= 6]]]
    issue = "Expose more bare tabletop around the marker and pickup area."
    if len(tiles) < 50:
        raise ValueError(issue)
    xy = tiles[:, :2] - origin[:2]
    height = tiles[:, 2] - workspace.z
    # Deterministic consensus. Do not force the plane through a curled print.
    # Slopes are relative to the already validated local marker plane.
    ix = np.random.default_rng(23).integers(len(tiles), size=(160, 3))
    a, b, c = tiles[ix].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    good = abs(normals[:, 2]) > 0.004
    slopes = -normals[good, :2] / normals[good, 2:]
    intercepts = height[ix[good, 0]] - (xy[ix[good, 0]] * slopes).sum(1)
    valid = (np.linalg.norm(slopes, axis=1) < 0.13) & (abs(intercepts) < 0.008)
    if not valid.any():
        raise ValueError(
            "No continuous plane from marker to pickup. Check the table and print."
        )
    residual = abs(height[:, None] - xy @ slopes[valid].T - intercepts[valid])
    keep = residual[:, (residual < 0.0055).sum(0).argmax()] < 0.0055
    near = np.linalg.norm(tiles[:, :2] - [0.307, -0.066], axis=1) < 0.105
    marker = np.linalg.norm(xy, axis=1) < (0.195 if rise else 0.10)
    for _ in range(3):
        if (
            keep.sum() < max(45, 0.55 * len(tiles))
            or (keep & near).sum() < 8
            or (keep & marker).sum() < 6
            or np.any(np.ptp(tiles[keep, :2], axis=0) < [0.14, 0.22])
            or min(np.ptp(tiles[keep & near, :2], axis=0)) < 0.060
        ):
            raise ValueError(issue)
        mean = tiles[keep].mean(0)
        _, axes = np.linalg.eigh(np.cov(tiles[keep].T))
        normal = axes[:, 0]
        if normal[2] < 0:
            normal = -normal
        errors = (tiles - mean) @ normal
        keep = abs(errors) < 0.0055
    support = keep & near
    if support.sum() < 8 or (keep & marker).sum() < 6:
        raise ValueError(issue)
    rms = float(np.sqrt(np.mean(errors[keep] ** 2)))
    pickup_rms = float(np.sqrt(np.mean(errors[support] ** 2)))
    shift = float(normal @ (mean - origin) + rise)
    if (
        normal[2] < np.cos(np.deg2rad(7.5))
        or abs(shift) > 0.008
        or max(rms, pickup_rms) > 0.0035
    ):
        raise ValueError(
            "Table depth is inconsistent. Flatten the sheet and clear the pickup area."
        )
    # Keep the surveyed marker ray, yaw and base drop. Intersect that ray
    # with the new desk plane, raised by the screen thickness for a phone.
    center = (origin - pose[:3, 3]) @ pose[:3, :3]
    z_axis = normal @ pose[:3, :3]
    denom = float(z_axis @ center)
    if abs(denom) < 0.05 or np.linalg.norm(center * shift / denom) > 0.016:
        raise ValueError("Table and marker depths disagree. Check the viewing angle.")
    hit = center * (1 + shift / denom)
    angle = np.deg2rad(workspace.yaw)
    c, s = np.cos(angle), np.sin(angle)
    yaw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    y_axis = np.cross(z_axis, (yaw.T @ pose[:3, :3])[0])
    y_axis /= np.linalg.norm(y_axis)
    refined = np.eye(4)
    refined[:3, :3] = yaw @ np.stack((np.cross(y_axis, z_axis), y_axis, z_axis))
    refined[:3, 3] = origin - refined[:3, :3] @ hit
    return refined, {
        "tiles": int(keep.sum()),
        "pickupTiles": int(support.sum()),
        "rmsMm": round(rms * 1000, 2),
        "pickupRmsMm": round(pickup_rms * 1000, 2),
        "pickupDeltaMm": round(float(np.median(height[support])) * 1000, 1),
    }


class Tracker:
    def __init__(self):
        self.pose = None
        self.candidate = None
        self.count = 0
        self.seen = -10.0
        self.rms = None
        self.message = "Show one PAUL marker in the camera view."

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
                    reason or "Show all four corners of marker 0 and check depth."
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
