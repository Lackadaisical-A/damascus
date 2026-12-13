"""Register both open SO-101 fingers to a stationary, aligned RGB-D view."""

from dataclasses import dataclass

import cv2
import numpy as np

from .pad_detector import project
from .policy import tool
from .scan_tip import geometry, ray


@dataclass(frozen=True)
class JawReading:
    delta: np.ndarray | None
    detail: str
    desk: float = 0.0


def local_floor(frame, center, floor):
    """Measure height relative to the desk beside the bottle, for optics only.

    The marker plane may extrapolate poorly across the work surface. Reject
    clutter, edges and slopes. Never change the calibrated floor or motor Z.
    """
    projection = frame.projection
    uv, _ = project(projection, np.r_[center, floor])
    u, v = np.rint(uv).astype(int)
    y, x = np.mgrid[
        max(0, v - 96) : min(720, v + 96) : 3, max(0, u - 112) : min(1280, u + 112) : 3
    ]
    rays = np.stack([x / 1280, y / 720, np.ones_like(x)], axis=-1)
    xyz = projection["eye"] + frame.images.depth[y, x, None] * (
        rays @ np.asarray(projection["rays"]).T
    )
    distance = np.linalg.norm(xyz[:, :, :2] - center, axis=2)
    pts = xyz[
        (distance > 0.045) & (distance < 0.120) & (abs(xyz[:, :, 2] - floor) < 0.030)
    ]
    if len(pts) < 220:
        return floor
    # Dominant surface in the annulus. Never use a small raised object
    # or a narrow stripe on one side as the local desk.
    mid = np.median(pts[:, 2])
    keep = abs(pts[:, 2] - mid) < 0.010
    for _ in range(3):
        p = pts[keep]
        if len(p) < max(180, 0.55 * len(pts)):
            return floor
        offset = p.mean(0)
        eigenvalues, axes = np.linalg.eigh(np.cov((p - offset).T))
        normal = axes[:, 0]
        if abs(normal[2]) < 0.992 or eigenvalues[1] < 0.020**2:
            return floor
        keep = abs((pts - offset) @ normal) < 0.006
    height = offset[2] - (center - offset[:2]) @ normal[:2] / normal[2]
    if abs(height - floor) > 0.022 or eigenvalues[0] > 0.0035**2:
        raise ValueError("Desk depth near the bottle disagrees with the marker.")
    return float(height)


def register(frame, pose, bottle, floor):
    """Match only the measured opening and orientation. No roll search.

    Match a single rigid displacement. Each distal finger must have its
    own visible red pixels AND depth support, independently of the housing.
    """
    if not 35 <= pose[5] <= 95:
        raise ValueError("Expected open jaws for the depth check.")
    desk = local_floor(frame, bottle.center, floor)
    projection = frame.projection
    tcp = tool(pose)
    tip = tcp[:3, 3] + [0, 0, desk - floor]
    mesh, count = geometry(pose[5])
    offsets = mesh @ tcp[:3, :3].T
    uv, _ = project(projection, offsets + tip)
    low = np.floor(uv.min(0)).astype(int) - 32
    high = np.ceil(uv.max(0)).astype(int) + 33
    if np.any(low < 0) or np.any(high > [1280, 720]):
        raise ValueError("Open fingers too close to the camera edge.")
    roi = np.s_[low[1] : high[1], low[0] : high[0]]
    depth = frame.images.depth[roi]
    b, g, r = cv2.split(frame.color[roi].astype("f"))
    red = (r > 68) & (r > g * 1.35) & (r > b * 1.18) & (r > g + 27) & (r > b + 14)
    y, x = np.indices(depth.shape)
    rays = np.stack([(x + low[0]) / 1280, (y + low[1]) / 720, np.ones_like(x)], axis=-1)
    world = projection["eye"] + depth[:, :, None] * (
        rays @ np.asarray(projection["rays"]).T
    )
    # Pink caps and labels can pass exactly the same red test as the plastic.
    distance = np.linalg.norm(world[:, :, :2] - bottle.center, axis=2)
    cap = (world[:, :, 2] > floor + bottle.height - 0.020) & (
        distance < bottle.radius + 0.007
    )
    on_bottle = (world[:, :, 2] < floor + bottle.height + 0.012) & (
        cap | (distance < bottle.radius - 0.003)
    )
    red &= ~on_bottle & (world[:, :, 2] > desk + 0.005) & (depth > 0.10)
    image = cv2.GaussianBlur(red.astype("f"), (5, 5), 1)

    ids = np.arange(len(mesh))
    # The two STL samples are in fixed, moving, motor order.
    group = np.where(ids < 15000, 1, np.where(ids < count, 2, 0))
    group[(ids < count) & (mesh[:, 2] < -0.045)] += 2
    kernel = np.ones((3, 3), np.uint8)

    def smooth(mask):
        filled = cv2.morphologyEx(mask.astype("f"), cv2.MORPH_CLOSE, kernel)
        return cv2.GaussianBlur(filled, (5, 5), 1)

    def match(guess):
        pixels, z = project(projection, offsets + guess)
        x, y = np.rint(pixels - low).astype(int).T
        left, top = x.min(), y.min()
        x -= left
        y -= top
        h, w = y.max() + 1, x.max() + 1
        if h >= depth.shape[0] or w >= depth.shape[1]:
            raise ValueError("Cannot project both open fingers.")
        model = np.full((h, w), np.inf, "f")
        np.minimum.at(model, (y, x), z)
        visible = z <= model[y, x] + 0.0001
        regions = np.zeros_like(model, dtype=np.uint8)
        regions[y[visible], x[visible]] = group[visible]
        body = cv2.matchTemplate(image, smooth(regions > 0), cv2.TM_CCOEFF_NORMED)
        shape, support = [], []
        for jaw in (1, 2):
            part = regions == jaw
            if part.sum() < 48:
                raise ValueError("Fingers overlap in this camera view.")
            patch = smooth(part)
            shape.append(cv2.matchTemplate(image, patch, cv2.TM_CCORR) / patch.sum())
            depth_match = red * np.exp(
                -0.5 * ((depth - np.median(model[part])) / 0.021) ** 2
            )
            support.append(
                cv2.matchTemplate(depth_match, part.astype("f"), cv2.TM_CCORR)
                / part.sum()
            )
        score = 0.5 * body + 0.2 * np.minimum(*shape) + 0.3 * np.minimum(*support)
        rows, cols = np.indices(score.shape)
        score -= 0.05 * np.minimum(((cols - left) ** 2 + (rows - top) ** 2) / 28**2, 1)
        _, peak, _, (a, b) = cv2.minMaxLoc(score)
        if peak < 0.47 or body[b, a] < 0.42 or min(s[b, a] for s in shape) < 0.45:
            raise ValueError("Cannot distinguish both open fingers from the bottle.")
        far = (cols - a) ** 2 + (rows - b) ** 2 > 10**2
        if np.max(score[far], initial=-1) > peak - 0.03:
            raise ValueError("Two different open finger positions match.")
        sl = np.s_[b : b + h, a : a + w]
        dz = depth[sl] - model
        good = red[sl] & (abs(dz) < 0.025)
        if np.count_nonzero(good) < 160:
            raise ValueError("Too little gripper depth.")
        shift = np.median(dz[good])
        coherent = good & (abs(dz - shift) < 0.012)
        for jaw, name in ((1, "fixed"), (2, "moving")):
            part = regions == jaw
            if (coherent & part).sum() < max(24, 0.18 * part.sum()):
                raise ValueError(f"Missing depth on the {name} finger.")
        if (coherent & (regions >= 3)).sum() < 80:
            raise ValueError("Gripper housing depth disagrees with the fingers.")
        pixel, z0 = project(projection, guess)
        return projection["eye"] + ray(projection, pixel + [a - left, b - top]) * (
            z0 + shift
        )

    first = match(tip)
    refined = match(first)
    if np.linalg.norm(refined - first) > 0.006:
        raise ValueError("Open finger depth changed during refinement.")
    return JawReading(refined - tip, "Both fingers matched.", desk - floor)


def measure_open(frame, pose, bottle, floor):
    try:
        return register(frame, pose, bottle, floor)
    except ValueError as exc:
        return JawReading(None, str(exc))
