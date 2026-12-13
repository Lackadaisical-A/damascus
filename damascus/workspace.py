"""Workspace distances are in millimetres at the UI, metres in base_link."""

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

PIVOT_X = 0.0388353
PIVOT_Z = 0.0624  # SO-101 shoulder_pan joint in base_link
BASE_BOTTOM = -0.0024
OFFSET_LIMITS = (12, 12, 14, 105)  # lift, elbow, bend, roll in the visual model
REACH_LIMIT = 4.0  # maximum fitted pan and lift correction in degrees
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
    # Older files infer the medium from screen height. A custom print size
    # must be explicit so an omitted phone height never becomes paper.
    source: str = ""
    model_offsets: tuple | None = None
    encoder_id: str = ""
    pickup_fit: bool = False
    reach_trim: tuple | None = None

    def __post_init__(self):
        if type(self.pickup_fit) is not bool or (
            self.pickup_fit and not self.model_offsets
        ):
            raise ValueError("Pickup alignment requires a fitted arm model.")
        if self.model_offsets is not None or self.encoder_id != "":
            if (
                not isinstance(self.model_offsets, (tuple, list))
                or not isinstance(self.encoder_id, str)
                or len(self.encoder_id) != 64
                or len(self.model_offsets) != len(OFFSET_LIMITS)
                or any(
                    type(a) not in (int, float) or not abs(a) < bound
                    for a, bound in zip(self.model_offsets, OFFSET_LIMITS, strict=True)
                )
            ):
                raise ValueError("Invalid arm model offsets.")
            object.__setattr__(self, "model_offsets", tuple(self.model_offsets))
        if self.reach_trim is not None:
            if (
                not isinstance(self.reach_trim, (tuple, list))
                or not self.pickup_fit
                or len(self.reach_trim) != 2
                or any(
                    type(v) not in (int, float) or not abs(v) < REACH_LIMIT
                    for v in self.reach_trim
                )
                or abs(self.model_offsets[0] + self.reach_trim[1]) >= OFFSET_LIMITS[0]
            ):
                raise ValueError("Invalid pickup-area correction.")
            object.__setattr__(self, "reach_trim", tuple(self.reach_trim))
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
        if not self.source and self.screen_mm == 0 and self.marker_mm != 80:
            raise ValueError("Choose Paper or enter the phone screen height.")
        expected = "phone" if self.screen_mm else "paper"
        if self.source not in ("", expected):
            raise ValueError("Paper lies flat. A phone needs a positive screen height.")
        object.__setattr__(self, "source", expected)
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
        return cls.load_pair()[0]

    @classmethod
    def load_pair(cls):
        if FILE.is_file():
            data = json.loads(FILE.read_text(encoding="utf-8"))
            other = data.pop("alternate", None)
            return cls(**data), cls(**other) if other else None
        return cls.from_env(), None

    def save(self, alternate=None):
        FILE.parent.mkdir(exist_ok=True, parents=True)
        tmp = FILE.with_suffix(".tmp")
        data = asdict(self)
        if alternate:
            data["alternate"] = asdict(alternate)
        tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        tmp.replace(FILE)
