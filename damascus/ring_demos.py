"""Four local, versioned PAUL demonstrations for the ring task."""

import time
from pathlib import Path

import numpy as np

from .policy import tool, validate_samples
from .stack_cad import pinch_offset
from .stack_plan import SETTLED, StackLayout, center_of_grip
from .stack_policy import observation


class RingTake:
    def __init__(self, slot, frame, floor):
        view = frame.stack
        self.slot = slot
        self.layout = StackLayout(
            tuple(view["ring"]),
            tuple(view["peg"]),
            floor,
            max(0.0, view.get("supportOffsetMm", 0.0)),
        )
        self.rows = []

    def sample(self, rig):
        frame = rig.frame
        if not rig.history or not frame or not frame.calibrated:
            return False
        stamp, pose, _ = min(rig.history, key=lambda row: abs(row[0] - frame.stamp))
        if abs(stamp - frame.stamp) > 0.075 or (
            self.rows and frame.stamp <= self.rows[-1][0]
        ):
            return False
        view = frame.stack or {}
        missing = [np.nan] * 3
        ring = view.get(
            "ring",
            view.get("rimDepth", {}).get(
                "center",
                view.get(
                    "liftedRing", view.get("rimOutline", {}).get("center", missing)
                ),
            ),
        )
        self.rows.append([frame.stamp, *pose, *ring, *view.get("peg", missing)])
        return True

    def data(self):
        rows = np.asarray(self.rows, dtype=float).reshape(-1, 13)
        if len(rows):
            rows[:, 0] -= rows[0, 0]
        return {
            "rows": rows,
            "ring": self.layout.ring,
            "peg": self.layout.peg,
            "floor": self.layout.floor,
            "surface": self.layout.surface_mm,
        }


def grasp_offset(rows, close, release, layout):
    """Recover the demonstrated wrist-to-bore transform, including reversed grips."""
    wrist = tool(rows[close, 1:7])
    candidates = []
    for row in rows[close:release]:
        if row[0] - rows[close, 0] > 0.65:
            break
        if not np.isfinite(row[7:10]).all():
            continue
        tcp = tool(row[1:7])
        offset = (row[7:10] - tcp[:3, 3]) @ tcp[:3, :3]
        if (
            0.007 <= abs(offset[0]) <= 0.027
            and abs(offset[1]) < 0.012
            and 0.004 <= offset[2] <= 0.032
        ):
            candidates.append(offset)
    if len(candidates) >= 3:
        median = np.median(candidates, axis=0)
        tight = np.linalg.norm(candidates - median, axis=1) <= 0.004
        if tight.sum() >= 3:
            return np.median(np.asarray(candidates)[tight], axis=0)
    # When the jaws hid the entire close, the last grounded position can
    # distinguish the two grips but can't measure where the rim slid.
    grounded = rows[: close + 1, 7:10]
    grounded = grounded[
        (np.abs(grounded[:, 2] - layout.pickup[2]) < 0.006)
        & (np.linalg.norm(grounded - layout.pickup, axis=1) < 0.030)
    ]
    return pinch_offset(
        wrist, grounded[-1] if len(grounded) else layout.pickup, layout.grip_z
    )


def samples(data):
    """Use one demonstrated pinch and release. Keep the raw take intact on disk."""
    rows = data["rows"]
    if len(rows) < 10:
        raise ValueError("Too short. Show a complete pickup and release.")
    layout = StackLayout(
        tuple(data["ring"]),
        tuple(data["peg"]),
        float(data["floor"]),
        float(data["surface"]),
    )
    jaw = rows[:, 6]
    # A rim pinch is much narrower than a bottle grasp. Use hysteresis to
    # avoid toggling at the noise floor and ignore a closed initial rest.
    opened = False
    first = close = None
    pairs = []
    for i, width in enumerate(jaw):
        if width >= 10 and not opened:
            if close is not None:
                a, b = (center_of_grip(rows[j, 1:7], layout) for j in (close, i))
                cost = np.linalg.norm(a - layout.grasped) + np.linalg.norm(
                    b[:2] - layout.peg[:2]
                )
                pairs.append((cost, first, close, i))
            first, close, opened = i, None, True
        elif width <= 5 and opened:
            close, opened = i, False
    if not pairs:
        raise ValueError("Open the jaws, pinch the rim, then open again to release.")
    _, first, close, release = min(pairs)
    if close - first < 3 or release - close < 3:
        raise ValueError("Show a longer approach and carry.")
    ring, peg = layout.pickup, np.asarray(layout.peg)
    wrist_at_grasp = tool(rows[close, 1:7])[:3, :3]
    offset = grasp_offset(rows, close, release, layout)
    result = []
    for i in range(first, len(rows)):
        row = rows[i]
        pose = row[1:7].tolist()
        visible, stand = row[7:10], row[10:13]
        if np.isfinite(stand).all() and np.linalg.norm(stand - layout.peg) < 0.01:
            peg = stand
        held = close <= i < release
        if held or i == release:
            tcp = tool(pose)
            ring = tcp[:3, 3] + tcp[:3, :3] @ offset
        if held:
            if np.isfinite(visible).all() and np.linalg.norm(visible - ring) < 0.004:
                ring = visible
        elif i == release:
            # After release the base can hide the ring. This reconstruction
            # is context only. It never verifies that a placement succeeded.
            if np.linalg.norm(ring[:2] - peg[:2]) < 0.012:
                ring = peg + [0, 0, SETTLED]
        elif np.isfinite(visible).all() and np.linalg.norm(visible - ring) < 0.025:
            ring = visible
        rotation = tcp[:3, :3] @ wrist_at_grasp.T if held else None
        result.append(observation(pose, ring, peg, not held, row[0], rotation))
    validate_samples(result)
    return result


class RingDemos:
    def __init__(self, root):
        self.root = Path(root)
        self.slots = {}
        for slot in range(1, 5):
            latest = max(self.root.glob(f"{slot}-*.npz"), default=None)
            if latest:
                try:
                    with np.load(latest, allow_pickle=False) as data:
                        self.slots[slot] = self.describe(slot, latest, data)
                except (OSError, ValueError, KeyError, IndexError):
                    continue
        self.select_next()

    def select_next(self):
        self.slot = next((n for n in range(1, 5) if n not in self.slots), None)

    @staticmethod
    def describe(slot, path, data):
        rows = data["rows"]
        try:
            samples(data)
            issue = ""
        except ValueError as exc:
            issue = str(exc)
        return {
            "slot": slot,
            "id": path.stem,
            "count": len(rows),
            "issue": issue,
            "seconds": round(float(rows[-1, 0]), 1) if len(rows) else 0,
        }

    def save(self, take):
        if not take.rows:
            raise ValueError("No synchronized ring samples.")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{take.slot}-{time.time_ns()}.npz"
        data = take.data()
        info = self.describe(take.slot, path, data)
        temp = path.with_suffix(".writing")
        with temp.open("wb") as f:
            np.savez_compressed(f, **data)
        temp.replace(path)
        self.slots[take.slot] = info
        self.select_next()
        if info["issue"]:
            self.slot = take.slot
        return info

    def load(self, ids):
        if not 1 <= len(ids) <= 4 or len(set(ids)) != len(ids):
            raise ValueError("Select one to four PAUL demos.")
        known = {meta["id"] for meta in self.slots.values() if not meta["issue"]}
        if not set(ids) <= known:
            raise ValueError("Demo changed. Review the selection again.")
        result = []
        for key in ids:
            with np.load(self.root / (key + ".npz"), allow_pickle=False) as data:
                result.append(samples(data))
        return result
