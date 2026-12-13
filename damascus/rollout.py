"""Closed-loop digital preview. Only simulated observations are fed back to the policy."""

from concurrent.futures import CancelledError

import numpy as np
from scipy.spatial.transform import Rotation

from .policy import preview, tool
from .grasp_check import audit_demo, gap_line, nearest_mm, pad_points
from .simulation import CUBE
from .bottle import Bottle, check_contacts

MAX_QUERIES = 30
# The fixture always preserves the same 800 cube vertices, even during a grasp.
CUBE_FIT = np.linalg.pinv(np.column_stack([CUBE, np.ones(len(CUBE))]))


def table_points(cloud, simulated):
    """Two sets of 256 XYZ points, millimetres in the robot base frame."""
    if cloud is None:
        return None
    split = 800 if simulated else 1024
    return [
        np.rint(part[np.linspace(0, len(part) - 1, 256, dtype=int)] * 1000)
        .astype(int)
        .ravel()
        .tolist()
        for part in (cloud[:split], cloud[split:])
    ]


def geometry(cloud, simulated):
    result = dict(points=table_points(cloud, simulated))
    if simulated:
        # Drive the solid cube and the point view from the very same transform.
        fit = CUBE_FIT @ cloud[: len(CUBE)]
        result["cube"] = [*fit[3], *Rotation.from_matrix(fit[:3].T).as_quat()]
    return result


def teaching(samples, simulated):
    """Keep the original sample times, measured jaws and changing segmented surfaces."""
    first = samples[0]
    return dict(
        start=first.pose,
        origin=tool(first.pose)[:3, 3].tolist(),
        **({} if simulated else {"check": audit_demo(samples)}),
        **geometry(first.cloud, simulated),
        frames=[
            dict(
                pose=s.pose,
                xyz=tool(s.pose)[:3, 3].tolist(),
                time=s.stamp - first.stamp,
                opened=s.opened,
                estimated=s.estimated,
                **geometry(s.cloud, simulated),
            )
            for s in samples[1:]
        ],
    )


class Tabletop:
    """Approximate a grasp from nearby surface points. Never attract a distant part."""

    def __init__(self, current, simulated, floor):
        self.cloud = current.cloud.copy()
        self.part, self.tray = np.split(self.cloud, [800 if simulated else 1024])
        self.floor = floor
        self.local = None
        self.released = False
        self.over_tray = False
        if not current.opened:
            self.close(tool(current.pose))

    def close(self, tcp):
        # The URDF origin is on the fixed pad, with the moving jaw along -X.
        local, between = pad_points(self.part, tcp)
        if between.sum() >= 12:
            self.local = local

    def move(self, tcp, was_open, opened):
        if self.local is not None:
            self.part[:] = self.local @ tcp[:3, :3].T + tcp[:3, 3]
            if opened:
                self.local = None
                self.released = True
                center = np.median(self.part[:, :2], axis=0)
                low, high = np.percentile(self.tray[:, :2], [2, 98], axis=0)
                self.over_tray = bool(np.all((low <= center) & (center <= high)))
                surface = (
                    np.percentile(self.tray[:, 2], 25) if self.over_tray else self.floor
                )
                # Approximate a vertical drop at release. No contact dynamics.
                self.part[:, 2] += surface - np.percentile(self.part[:, 2], 2)
        elif was_open and not opened:
            self.close(tcp)


def rollout(
    samples,
    current,
    query,
    *,
    simulated,
    floor,
    cancel=None,
    progress=None,
    proposal=False,
):
    """Project one horizon at a time, re-observe after grip transitions, and bound failures."""
    world = Tabletop(current, simulated, floor)
    bottle = None
    if not simulated and not proposal:
        try:
            bottle = Bottle.fit(world.part, floor)
        except ValueError:
            # General tabletop previews can contain non-cylindrical objects.
            pass
    pose, opened = current.pose, current.opened
    tcp = tool(pose)
    origin = tcp[:3, 3].copy()
    frames = []
    # Instant Policy predicts a binary gripper. Use the take's jaw openings for display.
    apertures = {}
    for state, fallback in ((False, 0), (True, 55)):
        values = [s.pose[-1] for s in samples if s.opened == state]
        apertures[state] = float(np.median(values)) if values else fallback
    reason = "limit"
    missed_at = None
    misses = 0
    history = [origin]
    for n in range(1, MAX_QUERIES + 1):
        if cancel and cancel.is_set():
            raise CancelledError()
        if progress is not None:
            progress(n)
        result = query(tcp, world.cloud, opened)
        if cancel and cancel.is_set():
            raise CancelledError()
        # All actions within one horizon share the same reference transform.
        # Re-query at the first jaw transition to avoid open/close chatter.
        grips = result["grips"]
        if len(grips) != len(result["targets"]):
            raise ValueError("Mismatched predicted poses and jaw states")
        end = next(
            (i + 1 for i, g in enumerate(grips) if bool(g) != opened), len(grips)
        )
        chunk = preview(pose, dict(targets=result["targets"][:end], grips=grips[:end]))
        for f, grip in zip(chunk["frames"], grips[:end], strict=True):
            if f["reachable"]:
                candidate = tool(f["pose"])
                if candidate[2, 3] < floor:
                    reason = "table"
                    f["reachable"] = False
                else:
                    tcp = candidate
                    contact = True
                    if bottle is not None and opened and not grip:
                        try:
                            check_contacts(
                                bottle, [*f["pose"][:5], apertures[False]], floor
                            )
                        except ValueError:
                            contact = False
                    if contact:
                        world.move(tcp, opened, bool(grip))
                    if opened and not grip and world.local is None:
                        misses += 1
                        missed_at = n
                        f["missMm"] = nearest_mm(world.part, tcp)
                        f["gap"] = gap_line(world.part, tcp)
                    opened = bool(grip)
                    pose = f["pose"]
                    pose[-1] = apertures[opened]
            # Rejections within a chunk must preserve the last displayed opening too.
            f.update(
                pose=pose,
                query=n,
                opened=opened,
                holding=world.local is not None,
                **geometry(world.cloud, simulated),
            )
            frames.append(f)
            if not f["reachable"] or world.released:
                break
        if reason == "table":
            break
        if world.released:
            reason = "over_tray" if world.over_tray else "released"
            break
        if (
            world.local is None
            and missed_at is not None
            and (misses >= 2 or (not opened and n - missed_at >= 2))
        ):
            reason = "missed"
            break
        history.append(tcp[:3, 3].copy())
        if (
            len(history) >= 5
            and np.max(np.linalg.norm(np.array(history[-5:]) - history[-1], axis=1))
            < 0.008
        ):
            reason = "unreachable" if not frames[-1]["reachable"] else "stalled"
            break
    return dict(
        start=current.pose,
        origin=origin.tolist(),
        frames=frames,
        queries=n,
        bottleFit=bottle is not None,
        misses=misses,
        **({} if simulated else {"check": audit_demo(samples)}),
        reason=reason,
        displacement=round(float(np.linalg.norm(tcp[:3, 3] - origin)) * 1000),
        picked=world.local is not None or world.released,
    )
