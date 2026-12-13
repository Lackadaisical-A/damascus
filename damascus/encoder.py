"""Measured pose for perception. The servo and wearable command maps stay separate."""

import json
import math
from dataclasses import dataclass
from hashlib import sha256

from robot_control.joints import BODY


@dataclass(frozen=True)
class EncoderModel:
    key: str
    scales: tuple
    offsets: tuple
    affine: tuple
    limits: tuple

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
        return cls(key, scales, offsets, affine, ranges)

    def pose(self, angles):
        """First five components only. Gripper aperture remains a percentage."""
        bias = (0, *self.offsets) if self.offsets else (0,) * 5
        return [
            a * k + b for a, k, b in zip(angles[:5], self.scales, bias, strict=True)
        ] + list(angles[5:])

    def raw_pose(self, pose, gripper):
        """Undo the fitted visual offsets and mapping once, without saturation."""
        if len(pose) != 6 or not all(math.isfinite(v) for v in pose):
            raise ValueError("Invalid physical pose.")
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
