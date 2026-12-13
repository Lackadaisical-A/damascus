"""Measured pose for perception. The servo and wearable command maps stay separate."""

import json
import math
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from robot_control.joints import BODY

# Nominal measured bearings of the extended wrist pair and pickup center.
# This is a bounded visual correction, not a change to any motor registers.
PAN_ANCHOR = -40.0
PAN_SPAN = 55.0


def reach_weight(pan, trim=()):
    """Invert the same ramp when pan already includes the fitted correction."""
    span = PAN_SPAN + (trim[0] if trim else 0)
    return min(1.0, max(0.0, (pan - PAN_ANCHOR) / span))


def reach_pose(pose, trim, *, inverse=False):
    out = list(pose)
    if trim:
        weight = -reach_weight(out[0], trim) if inverse else reach_weight(out[0])
        out[0] += weight * trim[0]
        out[1] += weight * trim[1]
    return out


def swept_poses(start, end, steps, encoder):
    """Interpolate in the controller's linear coordinates before applying trim."""
    if not encoder or not encoder.reach_trim:
        return np.linspace(start, end, steps + 1)
    trim = encoder.reach_trim
    a, b = (reach_pose(q, trim, inverse=True) for q in (start, end))
    # The two ramp breakpoints can occur inside a segment. Include both
    # and bound the step even in the part with the highest slope.
    span = np.max(abs(np.subtract(a, b)))
    count = max(steps, math.ceil(span * (1 + max(map(abs, trim)) / PAN_SPAN) / 1.5))
    fractions = list(np.linspace(0, 1, count + 1))
    if b[0] != a[0]:
        for pan in (PAN_ANCHOR, PAN_ANCHOR + PAN_SPAN):
            f = (pan - a[0]) / (b[0] - a[0])
            if 0 < f < 1:
                fractions.append(f)
    path = np.array(a) + np.array(sorted(set(fractions)))[:, None] * np.subtract(b, a)
    return np.array([reach_pose(q, trim) for q in path])


@dataclass(frozen=True)
class EncoderModel:
    key: str
    scales: tuple
    offsets: tuple
    affine: tuple
    limits: tuple
    reach_trim: tuple | None = None

    @classmethod
    def create(cls, mapping, limits, direction, workspace, calibration=b""):
        # The command mapping stretches the saved endpoints to the URDF limits.
        # Convert back to physical encoder degrees around the registered zero.
        # The inverse command map has already handled direction and wrist trim.
        affine = tuple(mapping.affine(n, limits, direction) for n in BODY)
        ranges = tuple(tuple(limits[n]) for n in BODY)
        gains = mapping.degree_gains(limits, direction)
        scales = tuple(abs(gains[n]) for n in BODY)
        key = sha256(calibration + json.dumps([ranges, affine]).encode()).hexdigest()
        offsets = workspace.model_offsets if workspace.encoder_id == key else ()
        return cls(
            key,
            scales,
            offsets,
            affine,
            ranges,
            workspace.reach_trim if offsets else None,
        )

    def pose(self, angles):
        """First five components only. Gripper aperture remains a percentage."""
        bias = (0, *self.offsets) if self.offsets else (0,) * 5
        scaled = [
            a * k + b for a, k, b in zip(angles[:5], self.scales, bias, strict=True)
        ] + list(angles[5:])
        return reach_pose(scaled, self.reach_trim)

    def raw_pose(self, pose, gripper):
        """Undo the fitted visual offsets and mapping once, without saturation."""
        if len(pose) != 6 or not all(math.isfinite(v) for v in pose):
            raise ValueError("Invalid physical pose.")
        pose = reach_pose(pose, self.reach_trim, inverse=True)
        bias = (0, *self.offsets) if self.offsets else (0,) * 5
        raw = tuple(
            round(zero + slope * math.radians((q - b) / k))
            for q, b, k, (zero, slope) in zip(
                pose[:5], bias, self.scales, self.affine, strict=True
            )
        )
        lo, hi = gripper
        return (*raw, round(lo + pose[5] * (hi - lo) / 100))

    def from_legacy(self, pose):
        # Old reports have no calibration ID. Each median must reconstruct a
        # whole or half tick on this arm before it can be used for review.
        for a, (zero, slope), (lo, hi) in zip(
            pose[:5], self.affine, self.limits, strict=True
        ):
            raw = zero + slope * math.radians(a)
            if not lo <= raw <= hi or abs(raw * 2 - round(raw * 2)) > 0.001:
                raise ValueError("Saved scan does not match the connected arm.")
        return self.pose(pose)
