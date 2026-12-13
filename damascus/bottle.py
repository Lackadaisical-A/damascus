"""Upright bottle and SO-101 contact geometry, in metres in base_link."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

from .policy import tool
from .scan_tip import geometry


@dataclass(frozen=True)
class Bottle:
    center: np.ndarray
    radius: float
    height: float

    @classmethod
    def fit(cls, part, floor, radius=None, *, expected_height=None):
        # Fit the side wall. A one-sided depth image biases a centroid towards
        # the camera. Keep the cap, bottom rim and tabletop out of this fit.
        if len(part) < 32 or not np.isfinite(part).all():
            raise ValueError("Need a clear bottle surface.")
        z = part[:, 2] - floor
        height = expected_height or float(np.percentile(z, 98))
        pts = part[(z >= 0.008) & (z < min(0.036, height * 0.72)), :2]
        if not 0.035 <= height <= 0.125 or len(pts) < 24:
            raise ValueError("Outline the upright bottle from base to cap.")
        mid = np.median(pts, axis=0)
        if np.linalg.norm(np.ptp(pts, axis=0)) > 0.095:
            raise ValueError("Bottle selection includes other surfaces.")

        def residual(x):
            return np.linalg.norm(pts - x[:2], axis=1) - x[2]

        low, high = (
            (0.009, 0.032) if radius is None else (radius - 0.002, radius + 0.002)
        )
        fit = least_squares(
            residual,
            np.r_[mid, radius or 0.016],
            bounds=(np.r_[mid - 0.024, low], np.r_[mid + 0.024, high]),
            loss="soft_l1",
            f_scale=0.0016,
            max_nfev=35,
        )
        center, r = fit.x[:2], float(fit.x[2])
        support = pts[abs(fit.fun) < 0.005]
        if (
            not fit.success
            or len(support) < max(20, len(pts) * 0.55)
            or len(np.unique(np.round(support * 1000), axis=0)) < 14
            or np.linalg.svd(support - support.mean(0), compute_uv=False)[1]
            < r * 0.09 * np.sqrt(len(support))
        ):
            raise ValueError("Bottle wall is unclear. Check the mask and depth.")
        return cls(center, r, height)


@lru_cache(maxsize=96)
def inner_faces(opening):
    # The URDF origin is on one finger. Sample the two opposed inner surfaces
    # on the last centimetre of the printed jaws at the measured aperture.
    mesh, n = geometry(opening)
    faces = []
    for jaw, sign in ((mesh[:15000], -1), (mesh[15000:n], 1)):
        tip = jaw[jaw[:, 2] > jaw[:, 2].max() - 0.010]
        inward = tip[:, 0] * sign
        faces.append(np.median(tip[inward >= np.percentile(inward, 87)], axis=0))
    return np.array(faces)


def pads(pose, opening=None):
    t = tool(pose)
    points = inner_faces(round(float(pose[5] if opening is None else opening), 1))
    return points @ t[:3, :3].T + t[:3, 3]


def check_contacts(bottle, pose, floor, *, offset=None):
    face = pads(pose)
    if offset is not None:
        face += offset
    rel = face[:, :2] - bottle.center
    radius = np.linalg.norm(rel, axis=1)
    if (
        np.linalg.norm(rel.mean(0)) > 0.005
        or rel[0] @ rel[1] >= 0
        or np.max(abs(radius - bottle.radius)) > 0.006
        or min(face[:, 2]) < floor + 0.005
        or max(face[:, 2]) > floor + bottle.height - 0.005
    ):
        raise ValueError("Both pads must straddle the bottle at the taught opening.")


def centered_pick(bottle, desired, rotation, seed, closed, floor, solve):
    # Refit after IK because the five-axis projection changes the jaw angle.
    xyz = desired.copy()
    for _ in range(4):
        q = solve(xyz, rotation, seed)
        pose = [*q, closed]
        error = bottle.center - pads(pose)[:, :2].mean(0)
        if np.linalg.norm(error) < 0.0006:
            break
        xyz[:2] += error
        if np.linalg.norm(xyz - desired) > 0.035:
            raise ValueError("Bottle is too far from the demonstrated grasp.")
    check_contacts(bottle, pose, floor)
    return q, xyz
