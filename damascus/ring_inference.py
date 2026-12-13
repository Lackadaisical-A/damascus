"""Convert local Instant Policy horizons into checked SO-101 motions.

No serial access. Keep the raw model outputs separate from the constrained
trajectory. Re-evaluate at the actual hover, grasp, transport and release.
"""

import time
from dataclasses import dataclass, replace

import numpy as np

from .conditioning import cycle, waypoints
from .policy import preview, tool
from .stack_plan import (
    CRUISE,
    OPEN,
    aligned,
    center_of_grip,
    moves,
    plan_stack,
    rim_distances,
)
from .stack_policy import initial_centers, observation
from .stack_vision import BORE, SHAFT
from .transfer_plan import clearance

PHASES = ("Set opening", "Straddle", "Clear post", "Thread")
DESCENT = ("Set opening", "Recenter")
STROKES = {"Straddle": "close", "Thread": "open"}


def pickup_start(xyz, close):
    """Begin at the last measured approach, excluding PAUL recenter travel."""
    away = np.flatnonzero(np.linalg.norm(xyz[:close] - xyz[close], axis=1) > 0.165)
    return max(0, min(int(away[-1]) if len(away) else 0, close - 7))


def ring_waypoints(samples, poses, opened):
    """Ten real observations per demo, focused on the current manipulation phase.

    With one shared ten-frame summary, long motions before pickup dominate
    descent, and the initial sideways swing can dominate the trip to the peg.
    Keep both sides of the relevant jaw transition. No replay or synthetic poses.
    """
    events = cycle(samples)
    if events is None:
        return waypoints(samples, poses)
    _, close, release = events
    xyz = poses[:, :3, 3]

    def along(start, end, fractions):
        distance = np.linalg.norm(np.diff(xyz[start : end + 1], axis=0), axis=1)
        path = np.cumsum(np.r_[0.0, distance])
        selected = []
        for i, fraction in enumerate(fractions):
            candidate = start + int(np.argmin(abs(path - path[-1] * fraction)))
            lower = selected[-1] + 1 if selected else start
            upper = end - (len(fractions) - i - 1)
            selected.append(max(lower, min(candidate, upper)))
        return selected

    if opened:
        top = close + int(np.argmax(xyz[close:release, 2]))
        if close < 7 or top < close + 2:
            return waypoints(samples, poses)
        start = pickup_start(xyz, close)
        approach = along(start, close - 1, (0, 0.17, 0.36, 0.54, 0.77, 0.95, 1))
        lift = along(close, top, (0, 0.20, 0.70))
        return approach + lift
    if release - close < 7 or release == len(samples) - 1:
        return waypoints(samples, poses)
    carry = along(close, release - 1, (0, 0.28, 0.48, 0.61, 0.76, 0.90, 0.97))
    return [close - 1, *carry, release, min(len(samples) - 1, release + 4)]


def predict(policy, contexts, cancel):
    """Network-only 3D rollout. No planner poses, hardware or execution ticket."""
    demo = contexts[0]
    events = cycle(demo)
    start_index = 0
    if events and events[1] >= 7:
        xyz = np.array([tool(o.pose)[:3, 3] for o in demo])
        start_index = pickup_start(xyz, events[1])
    obs = demo[start_index]
    ring, peg = initial_centers(obs)
    start = obs.pose
    origin = tool(start)[:3, 3]
    frames = []
    result = {
        "start": start,
        "startIndex": start_index,
        "origin": origin.tolist(),
        "ring": ring.tolist(),
        "peg": peg.tolist(),
        "frames": frames,
        "reason": "Prediction limit",
    }
    attachment = None
    history = [origin]
    for query in range(1, 17):
        if cancel.is_set():
            raise ValueError("Ring prediction canceled.")
        result["queries"] = query
        (chunk,) = policy.ring_horizons(contexts, [obs], cancel)
        decoded = preview(obs.pose, chunk)
        for frame, grip in zip(decoded["frames"], chunk["grips"], strict=True):
            opened = bool(grip)
            pose = frame["pose"]
            pose[5] = OPEN if opened else 1.65
            frame.update(
                query=query,
                time=0.16 * (len(frames) + 1),
                opened=opened,
                label=f"Query {query} · {'Open' if opened else 'Close'}",
                ring=ring.tolist(),
            )
            frames.append(frame)
            if not frame["reachable"] or clearance(pose, peg[2]) < 0:
                result["reason"] = (
                    "Predicted fingers below table"
                    if frame["reachable"]
                    else "Predicted pose outside SO-101 reach"
                )
                frame.update(pose=obs.pose, reachable=False)
                return result
            tcp = tool(pose)
            changed = opened != obs.opened
            if changed and not opened:
                # No snap to the ring. Test the printed pad faces against
                # the rim at the actual predicted pose before attaching it.
                if max(abs(rim_distances(pose, ring))) > 2.5:
                    result["reason"] = "Predicted close missed the rim"
                    return result
                attachment = np.linalg.inv(tcp) @ np.r_[ring, 1]
                wrist = tcp[:3, :3].T
            rotation = None
            if attachment is not None:
                ring = (tcp @ attachment)[:3]
                rotation = tcp[:3, :3] @ wrist
                frame["ring"] = ring.tolist()
                if opened:
                    miss = np.linalg.norm(ring[:2] - peg[:2])
                    result["reason"] = (
                        f"Predicted release · {miss * 1000:.1f} mm from peg axis"
                    )
                    result["centered"] = bool(miss < BORE - SHAFT)
                    return result
            obs = observation(pose, ring, peg, opened, frame["time"], rotation)
            if changed:
                break
        history.append(tool(obs.pose)[:3, 3])
        if (
            len(history) >= 4
            and np.max(np.linalg.norm(np.array(history[-4:]) - history[-1], axis=1))
            < 0.005
        ):
            result["reason"] = "Prediction stalled at the last pose"
            break
    return result


def axes(layout):
    direction = np.subtract(layout.peg[:2], layout.grasped[:2])
    length = float(np.linalg.norm(direction))
    u = direction / length
    return u, np.array([-u[1], u[0]]), length


def bound(vector, radius):
    norm = np.linalg.norm(vector)
    return vector if norm <= radius else vector * (radius / norm)


@dataclass(frozen=True)
class Guidance:
    # Metres in base_link for the descent and along/across the carry axis.
    lower: tuple
    carry: tuple

    def project(self, layout):
        high = layout.floor + CRUISE
        anchor = layout.grasped
        u, v, _ = axes(layout)
        lower = aligned(layout, anchor[:2] + self.lower[:2], high + self.lower[2], OPEN)
        via = anchor[:2] + self.carry[0] * u + self.carry[1] * v
        carry = aligned(layout, via, high, layout.pinch)
        return lower, carry


def observe(label, pose, layout, view):
    opened = label in (*DESCENT, "Straddle")
    if not opened:
        ring = center_of_grip(pose, layout)
    elif label in DESCENT and view.get("ring") is not None:
        ring = np.add(view["ring"], (0, 0, layout.surface_mm * 0.001))
    else:
        ring = layout.pickup
    peg = view.get("peg")
    if peg is None or np.linalg.norm(np.subtract(peg, layout.peg)) > 0.003:
        peg = layout.peg
    rotation = None if opened else tool(pose)[:3, :3] @ np.diag([1, -1, -1])
    return observation(pose, ring, peg, opened, time.monotonic(), rotation)


class Inconclusive(ValueError):
    """No usable action in this diffusion sample."""


def action(label, obs, chunk, layout):
    targets = np.asarray(chunk["targets"], dtype=float)
    grips = np.asarray(chunk["grips"])
    if (
        not len(grips)
        or targets.shape != (len(grips), 4, 4)
        or not np.isfinite(targets).all()
        or not np.isin(grips, (0, 1)).all()
    ):
        raise ValueError("Invalid Instant Policy predictions.")
    delta = targets[:, :3, 3] - tool(obs.pose)[:3, 3]
    changes = np.flatnonzero(grips != int(obs.opened))
    end = int(changes[0]) if changes.size else len(grips)
    if label in STROKES:
        if not changes.size:
            raise Inconclusive(
                f"Instant Policy did not predict {STROKES[label]} at {label}."
            )
        return end, None
    if not end:
        raise Inconclusive(f"Instant Policy predicted an early jaw change at {label}.")
    # Use only model targets before the first jaw change. Keep the fixed pad
    # vertical and finish lateral adjustments before entering the bore.
    if label in DESCENT:
        distance = layout.floor + CRUISE - layout.pickup[2]
        i = int(np.argmin(delta[:end, 2]))
        if -delta[i, 2] < 0.003:
            raise Inconclusive("Instant Policy did not descend toward the ring.")
        xy = bound(delta[i, :2], 0.004)
        dz = np.clip(delta[i, 2], -distance * 0.65, -distance * 0.20)
        return i, np.r_[xy, dz]
    if label != "Clear post":
        raise ValueError("Unknown ring decision.")
    u, v, distance = axes(layout)
    along = delta[:end, :2] @ u
    i = int(np.argmax(along))
    if along[i] < 0.003:
        raise Inconclusive("Instant Policy did not carry toward the peg.")
    return i, np.array(
        [min(along[i], distance * 0.75), np.clip(delta[i, :2] @ v, -0.006, 0.006)]
    )


def decide(policy, contexts, layout, cancel, labels, observations):
    if cancel.is_set() or not policy.ready:
        raise ValueError("Instant Policy is unavailable or canceled.")
    chunks = policy.ring_horizons(contexts, observations, cancel)
    decisions = {}
    for label, obs, chunk in zip(labels, observations, chunks, strict=True):
        try:
            i, vector = action(label, obs, chunk, layout)
        except Inconclusive:
            # One more diffusion draw at the same pose. Never substitute a
            # scripted action if both horizons disagree with the task.
            (chunk,) = policy.ring_horizons(contexts, [obs], cancel)
            i, vector = action(label, obs, chunk, layout)
        if cancel.is_set():
            raise ValueError("Ring prediction canceled.")
        decisions[label] = i, vector, chunk
    return decisions


def forecast(policy, contexts, layout, cancel):
    """Query at four candidate states, without authorizing a motor run."""
    poses = dict(moves(layout, [0] * 5 + [OPEN]))
    observations = [observe(label, poses[label], layout, {}) for label in PHASES]
    results = decide(policy, contexts, layout, cancel, PHASES[:2], observations[:2])
    results.update(
        decide(policy, contexts, layout, cancel, PHASES[2:], observations[2:])
    )
    guidance = Guidance(
        tuple(results["Set opening"][1]), tuple(results["Clear post"][1])
    )
    forecasts = []
    for obs, label in zip(observations, PHASES, strict=True):
        index, _, chunk = results[label]
        ring = layout.pickup if obs.opened else center_of_grip(obs.pose, layout)
        track = preview(obs.pose, chunk)
        track.update(
            label=label,
            origin=tool(obs.pose)[:3, 3].tolist(),
            ring=ring.tolist(),
            peg=list(layout.peg),
            selected=index,
            targets=chunk["targets"],
            reason="forecast",
        )
        for j, (frame, opened) in enumerate(
            zip(track["frames"], chunk["grips"], strict=True)
        ):
            if frame["reachable"]:
                frame["pose"][5] = OPEN if opened else layout.pinch
            else:
                frame["pose"][5] = (
                    track["frames"][j - 1]["pose"][5] if j else obs.pose[5]
                )
            frame.update(
                label=f"{label} · {j + 1} · {'Open' if opened else 'Close'}",
                time=0.25 * (j + 1),
                opened=bool(opened),
            )
            if not obs.opened and not opened:
                ring = layout.held_center(np.asarray(chunk["targets"][j]))
            frame["ring"] = ring.tolist()
        forecasts.append(track)
    return guidance, forecasts


def update(policy, demos, guidance, route, index, layout, pose, view, cancel):
    """Use measured joints and registered targets. Change only unexecuted motion."""
    label, here = route.goals[index]
    obs = observe(label, pose, layout, view)
    chosen, vector, chunk = decide(policy, demos, layout, cancel, [label], [obs])[label]
    info = {
        "step": label,
        "index": chosen,
        "targets": chunk["targets"],
        "grips": chunk["grips"],
    }
    if label in STROKES:
        info["jaw"] = STROKES[label]
        return guidance, None, info

    field = "lower" if label in DESCENT else "carry"
    old = np.asarray(getattr(guidance, field))
    adjusted = old + bound(vector - old, 0.003)
    new = replace(guidance, **{field: tuple(adjusted)})
    info["projectedMm"] = np.round(adjusted * 1000, 2).tolist()
    # Re-run the full sweep, including the two legs through the new waypoint.
    start = dict(moves(layout, [0] * 5 + [OPEN]))["Set opening"]
    plan, _ = plan_stack(
        layout, start, route.guard.encoder, route.guard.bounds, guidance=new
    )
    cut = index + 1
    if field == "lower":
        if (
            here != plan.goals[1][1]
            or route.goals[cut][0] != "Lower"
            or route.goals[cut + 1 :] != plan.goals[3:]
        ):
            raise ValueError("The predicted descent changed a checked endpoint.")
        revised = replace(route, goals=route.goals[:cut] + plan.goals[2:])
    else:
        if route.goals[index:] != plan.goals[-6:]:
            raise ValueError("The predicted carry changed the checked release.")
        revised = replace(route, carry_via=plan.carry_via)
    if cancel.is_set():
        raise ValueError("Ring prediction canceled.")
    revised.validate(route.origin, route.limits, continuation=True)
    return new, revised, info
