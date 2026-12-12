"""Match the measured SO-101 pose to both jaws in the local RGB-D frame.

The contact point lies inside the silhouette. Fit the red printed surfaces
including their depth offsets from gripper_frame_joint, not the front pixel.
"""

from functools import lru_cache
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .pad_detector import project
from .policy import BASE, tool

MODEL = BASE / "so101_sim/model"
PATCH = 66
SEARCH = 64
SY, SX = np.ogrid[-SEARCH : SEARCH + 1, -SEARCH : SEARCH + 1]
PY, PX = np.ogrid[-PATCH : PATCH + 1, -PATCH : PATCH + 1]
CAP = PX**2 + PY**2 <= 15**2


def origin(node):
    xyz = node.find("origin")
    return (
        np.fromstring(xyz.get("xyz"), sep=" "),
        Rotation.from_euler("xyz", np.fromstring(xyz.get("rpy"), sep=" ")).as_matrix(),
    )


@lru_cache(maxsize=1)
def surfaces():
    """Sample the installed binary STLs once, using their URDF transforms."""
    model = ET.parse(MODEL / "so101_new_calib.urdf")
    rng = np.random.default_rng(101)

    def sample(link, index, count):
        visual = model.find(f"link[@name='{link}']").findall("visual")[index]
        faces = (
            np.fromfile(
                MODEL / visual.find("geometry/mesh").get("filename"),
                dtype=[("normal", "<3f"), ("vertices", "<9f"), ("meta", "<u2")],
                offset=84,
            )["vertices"]
            .reshape(-1, 3, 3)
            .astype(float)
        )
        a, b, c = faces.transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        chosen = faces[rng.choice(len(area), count, p=area / area.sum())]
        pts = np.einsum("ijk,ij->ik", chosen, rng.dirichlet([1, 1, 1], count))
        pos, rot = origin(visual)
        return pts @ rot.T + pos

    pad, axes = origin(model.find("joint[@name='gripper_frame_joint']"))
    jaw = model.find("joint[@name='gripper']")
    pivot, hinge = origin(jaw)
    limits = [float(jaw.find("limit").get(k)) for k in ("lower", "upper")]
    fixed = (sample("gripper_link", 1, 15000) - pad) @ axes
    motor = (sample("gripper_link", 0, 6000) - pad) @ axes
    moving = sample("moving_jaw_so101_v1_link", 0, 8000)
    return fixed, motor, moving, (pivot - pad) @ axes, hinge.T @ axes, limits


def geometry(opening):
    fixed, motor, moving, pivot, axes, limits = surfaces()
    angle = np.interp(opening, (0, 100), limits)
    jaw = moving @ Rotation.from_euler("z", angle).as_matrix().T @ axes + pivot
    return np.vstack((fixed, jaw, motor)), len(fixed) + len(jaw)


def render(projection, offsets, count, center, pitch):
    """Z-buffer of visible red surfaces, relative to the contact point."""
    uv, z = project(projection, offsets + center)
    pixel, origin_z = project(projection, center)
    x, y = np.rint((uv - pixel) / pitch).astype(int).T + PATCH
    shape = (PATCH * 2 + 1,) * 2
    valid = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
    zbuf = np.full(shape, np.inf, dtype="f")
    np.minimum.at(zbuf, (y[valid], x[valid]), z[valid] - origin_z)
    valid[count:] = False
    red = np.full(shape, np.inf, dtype="f")
    np.minimum.at(red, (y[valid], x[valid]), z[valid] - origin_z)
    visible = np.isfinite(red) & (red <= zbuf)
    return visible, red


def ray(projection, uv):
    return np.asarray(projection["rays"]) @ [uv[0] / 1280, uv[1] / 720, 1.0]


def measure_tip(frame, pose, offset=None):
    """Return [u, v, x, y, z] in image pixels and base metres, or a reason."""
    result, reason = _measure(frame, pose, offset)
    if result is None and offset is not None and 0 <= pose[5] <= 4.5:
        # A stale prior must never prevent recovery of a new independent
        # match. The wide fallback requires the complete gripper surface.
        fallback, detail = _measure(frame, pose, None)
        if fallback is not None:
            return fallback, detail
    return result, reason


def _measure(frame, pose, offset):
    if frame.color.shape != (720, 1280, 3) or frame.images.depth.shape != (720, 1280):
        raise ValueError("Need aligned 1280 × 720 RGB and depth.")
    projection = frame.projection
    tcp = tool(pose)
    expected = tcp[:3, 3]
    guided = offset is not None and 0 <= pose[5] <= 4.5
    if guided:
        expected = expected + offset
    pixel, expected_z = project(projection, expected)
    eye = np.array(projection["eye"])
    pitch = (
        0.002 * 1280 / np.linalg.norm(np.asarray(projection["rays"])[:, 0]) / expected_z
    )
    axis = np.arange(-PATCH - SEARCH, PATCH + SEARCH + 1)
    grid = (pixel + pitch * np.stack(np.meshgrid(axis, axis), axis=2)).astype("f")
    b, g, r = cv2.split(
        cv2.remap(frame.color, grid, None, cv2.INTER_LINEAR).astype("f")
    )
    z = cv2.remap(frame.images.depth, grid, None, cv2.INTER_NEAREST)
    red = (r > 68) & (r > g * 1.35) & (r > b * 1.18) & (r > g + 27) & (r > b + 14)
    # Allow holes at narrow edges for silhouette alignment only.
    mask = red & ((z <= 0.1) | (abs(z - expected_z) < 0.20))
    if guided:
        # Suppress distant red background and allow depth holes only next
        # to a measured red surface. Nothing fills in missing tip depths.
        foreground = red & (z > 0.1) & (abs(z - expected_z) < 0.15)
        mask &= cv2.dilate(foreground.astype("uint8"), np.ones((5, 5), "uint8")) > 0
    if mask.sum() < 70:
        return None, "Too little red plastic at gripper depth"
    image = cv2.GaussianBlur(mask.astype("f"), (5, 5), 0.85)
    mesh, count = geometry(pose[5])

    def match(center, angle, roll):
        transform = (
            Rotation.from_euler("z", angle, degrees=True).as_matrix()
            @ tcp[:3, :3]
            @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
        )
        visible, relative = render(projection, mesh @ transform.T, count, center, pitch)
        template = cv2.GaussianBlur(visible.astype("f"), (5, 5), 0.85)
        values = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        if guided:
            # The wrist housing and attached camera can obscure the silhouette.
            # Score the distal 30 mm separately so a housing match cannot win
            # at the expense of the actual fingertip. Keep the full search.
            radius = 15
            patch = template[
                PATCH - radius : PATCH + radius + 1, PATCH - radius : PATCH + radius + 1
            ]
            margin = PATCH - radius
            detail = cv2.matchTemplate(
                image[margin:-margin, margin:-margin], patch, cv2.TM_CCOEFF_NORMED
            )
            if np.std(patch) > 0.12:
                values = 0.7 * values + 0.3 * detail
            values -= 0.08 * np.minimum((SX**2 + SY**2) / (24**2), 1)
        _, score, _, (x, y) = cv2.minMaxLoc(values)
        return score, x, y, visible, relative, angle, roll, values

    def read(hit):
        score, x, y, visible, relative, angle, roll, values = hit
        if score < 0.53 or min(x, y) == 0 or max(x, y) == SEARCH * 2:
            return None, "No clear match to the gripper shape"
        yy, xx = np.ogrid[: values.shape[0], : values.shape[1]]
        if np.max(values[(xx - x) ** 2 + (yy - y) ** 2 > 8**2]) > score - 0.04:
            return None, "Competing gripper matches"
        if guided:
            visible = visible & CAP & (abs(relative) < 0.035)
        rows, cols = np.nonzero(visible)
        depths = z[rows + y, cols + x]
        # Remove the distance from the visible plastic to the actual pad.
        measured = depths - relative[rows, cols]
        good = (
            red[rows + y, cols + x]
            & (depths > 0.1)
            & (abs(measured - expected_z) < (0.065 if guided else 0.115))
        )
        if good.sum() < max(32, len(rows) * 0.19):
            return None, "Missing gripper surface depth"
        depth = np.median(measured[good])
        consistent = good & (abs(measured - depth) < 0.012)
        if consistent.sum() < 0.55 * good.sum():
            return None, "Gripper surface depths disagree"
        tips = (rows - PATCH) ** 2 + (cols - PATCH) ** 2 <= 10**2
        if (consistent & tips).sum() < (12 if guided else 6):
            return None, "Missing depth at the pads"
        uv = pixel + pitch * (np.array([x, y]) - SEARCH)
        if not (6 < uv[0] < 1274 and 6 < uv[1] < 714):
            return None, "Pads at the image edge"
        xyz = eye + ray(projection, uv) * np.median(measured[consistent])
        if guided and np.linalg.norm(xyz - expected) > 0.055:
            return None, "Pad outside the last measured offset"
        return np.r_[uv, xyz], "Gripper matched"

    # Optical hypotheses only. A different printed wrist mount can change
    # apparent roll. Never use a template angle to change a motor target.
    hits = [match(expected, 0, roll) for roll in (0, -30, 30, -60, 60, -90, 90)]
    best_roll = max(hits, key=lambda a: a[0])[6]
    hits.extend(match(expected, yaw, best_roll) for yaw in (-10, 10))
    hypotheses = []
    best_score = max(h[0] for h in hits)
    for hit in sorted(hits, key=lambda a: -a[0]):
        # If the best silhouette is missing surface depth, a much worse
        # optical roll may line up with the motor housing. Reacquire wide.
        if guided and hit[0] < best_score - 0.085:
            break
        reading, reason = read(hit)
        if reading is None:
            continue
        if hypotheses and hypotheses[0][0] - hit[0] > 0.04:
            break
        hypotheses.append((hit[0], reading, hit))
    if not hypotheses:
        return read(max(hits, key=lambda a: a[0]))
    if len(hypotheses) > 1:
        positions = np.stack([h[1][2:] for h in hypotheses])
        if np.max(np.linalg.norm(positions - positions[0], axis=1)) > 0.016:
            # Similar silhouette scores can describe different rolls of
            # the same joined tip. Require a tight majority in real XYZ.
            pixels, axial_depth = project(projection, positions)
            close = (np.linalg.norm(pixels - np.median(pixels, axis=0), axis=1) < 8) & (
                abs(axial_depth - np.median(axial_depth)) < 0.012
            )
            if not guided or close.sum() < max(3, 0.7 * len(hypotheses)):
                return None, "Competing pad positions in depth"
            hypotheses = [h for h, ok in zip(hypotheses, close) if ok]
    if guided and len(hypotheses) >= 3:
        # The roll of closed jaws is ambiguous even when their position
        # is clear. Use the median of the independently depth-checked poses.
        center = np.median([h[1][2:] for h in hypotheses], axis=0)
        return np.r_[project(projection, center)[0], center], "Gripper matched"
    _, reading, hit = hypotheses[0]
    # Refine the apparent size and viewing direction at the observed depth.
    refined, reason = read(match(reading[2:], hit[5], hit[6]))
    if (
        guided
        and refined is not None
        and np.linalg.norm(refined[2:] - reading[2:]) > 0.012
    ):
        return None, "Tip depth shifted during refinement"
    return refined, reason
