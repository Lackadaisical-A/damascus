"""Workspace distances are in millimetres at the UI, metres in base_link."""

from dataclasses import dataclass, asdict
import json
import math
import os
from pathlib import Path

PIVOT_X = 0.0388353
PIVOT_Z = 0.0624  # SO-101 shoulder_pan joint in base_link
BASE_BOTTOM = -0.0024
FILE = Path(__file__).resolve().parents[1] / ".runtime/workspace.local.json"


@dataclass(frozen=True)
class Workspace:
    height: float = 0.0
    forward: float = 0.0
    right: float = 150.0
    # Signed manual displacement from a marked home on a side-to-side rail.
    # The marker stays on the table. Positive values move the arm right.
    travel: float = 0.0
    # Outer black edge of ID 0 and its elevation above the object surface.
    # The printed sheet is flush. A phone needs both measured dimensions.
    marker_mm: float = 80.0
    screen_mm: float = 0.0
    # Marker +X relative to the zero-pan direction, positive toward the left.
    yaw: float = 0.0

    def __post_init__(self):
        if any(
            type(v) not in (int, float) or not math.isfinite(v)
            for v in (
                self.height,
                self.forward,
                self.right,
                self.travel,
                self.marker_mm,
                self.screen_mm,
                self.yaw,
            )
        ):
            raise ValueError("Use finite numbers for all workspace measurements.")
        if not -180 <= self.yaw <= 180:
            raise ValueError("Use a marker angle between −180° and 180°.")
        if not (25 <= self.marker_mm <= 120 and 0 <= self.screen_mm <= 50):
            raise ValueError("Use a 25–120 mm square and a screen height up to 50 mm.")
        if self.screen_mm == 0 and self.marker_mm != 80:
            raise ValueError(
                "Enter the phone screen height or use the 80 mm paper marker."
            )
        if (
            not -300 <= self.height <= 600
            or max(
                abs(self.forward),
                abs(self.right),
                abs(self.travel),
                abs(self.right - self.travel),
            )
            > 1000
        ):
            raise ValueError(
                "Use a drop of −300 to 600 mm and offsets within ±1000 mm."
            )

    @property
    def z(self):
        return BASE_BOTTOM - self.height / 1000

    @property
    def origin(self):
        return (
            PIVOT_X + self.forward / 1000,
            (self.travel - self.right) / 1000,
            self.z + self.screen_mm / 1000,
        )

    @classmethod
    def from_env(cls):
        legacy_z = float(os.getenv("MARKER_Z", BASE_BOTTOM))
        return cls(
            round(
                float(os.getenv("BASE_HEIGHT_MM", 1000 * (BASE_BOTTOM - legacy_z))), 3
            ),
            round((float(os.getenv("MARKER_X", PIVOT_X)) - PIVOT_X) * 1000, 3),
            round(-float(os.getenv("MARKER_Y", -0.15)) * 1000, 3),
        )

    @classmethod
    def load(cls):
        if FILE.is_file():
            return cls(**json.loads(FILE.read_text(encoding="utf-8")))
        return cls.from_env()

    def save(self):
        FILE.parent.mkdir(exist_ok=True, parents=True)
        tmp = FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), allow_nan=False), encoding="utf-8")
        tmp.replace(FILE)
