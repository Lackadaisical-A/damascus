"""Recover an explicitly selected, successful physical pick with a lost object track.

The source recording remains untouched. All gripper poses, jaw states, relative
times and tray observations in the copy are measured. Only the object is modeled.
"""

from concurrent.futures import CancelledError
from dataclasses import replace

import numpy as np

from .conditioning import cycle, waypoints
from .grasp_check import nearest_mm, pad_points
from .policy import tool, validate_samples
from .rollout import Tabletop


def completed(result):
    """Only accept a full transfer. Do not reward an earlier empty close."""
    return (
        result.get("reason") == "over_tray"
        and result.get("picked")
        and result.get("misses") == 0
        and all(f["reachable"] for f in result["frames"])
        and any(f["holding"] for f in result["frames"])
    )


def forecast(policy, samples, start, floor, cancel, *, build=None):
    """Run up to three independent diffusion rollouts from the same observation."""
    attempts = []
    error = "No clean simulated transfer. Check the outlines and try again."
    for _ in range(3):
        if cancel.is_set():
            raise CancelledError()
        # A coarse candidate stays private. Only a rebuilt, contact-checked
        # route can become a physical preview.
        result = policy.infer(
            samples,
            start,
            simulated=False,
            floor=floor,
            cancel=cancel,
            **({"proposal": True} if build else {}),
        )
        attempts.append(result["reason"])
        if completed(result):
            if build:
                try:
                    result = build(samples, result)
                except ValueError as exc:
                    error = str(exc)
                    attempts[-1] = "path_rejected"
                    continue
            break
    else:
        if build:
            raise ValueError(error)
    result["attempts"] = attempts
    return result


def reconstruct(samples, floor):
    validate_samples(samples)
    events = cycle(samples)
    if events is None:
        raise ValueError("Need one pickup and one release with open jaws at the end.")
    first, close, release = events
    start = samples[first]
    if any(samples[i].estimated for i in events):
        raise ValueError(
            "Need measured arm and camera samples at the start, pickup and release."
        )
    poses = np.stack([tool(s.pose) for s in samples])
    indices = waypoints(samples, poses)
    if not indices:
        raise ValueError(
            "Need a clear approach, carry and release to recover this pick."
        )
    part = start.cloud[:1024]
    anchor = np.median(part, axis=0)
    centers = np.array(
        [np.median(s.cloud[:1024], axis=0) for s in samples[first : first + 4]]
    )
    if np.max(np.linalg.norm(centers - anchor, axis=1)) > 0.020:
        raise ValueError("The object was moving or poorly tracked at the start.")
    # Require independent evidence that the initial surface fits at the
    # measured close. Never move a distant part to meet the gripper.
    at_close = samples[close].cloud[:1024]
    if pad_points(part, poses[close])[1].sum() < 12:
        raise ValueError("The starting object does not fit between the jaws at pickup.")
    if (
        pad_points(at_close, poses[close])[1].sum() >= 12
        or np.linalg.norm(np.median(at_close, axis=0) - anchor) < 0.040
    ):
        raise ValueError("No clear tracking error at pickup. Use the original demo.")
    trays = np.array([np.median(s.cloud[1024:], axis=0) for s in samples[first:]])
    if np.percentile(np.linalg.norm(trays - trays[0], axis=1), 75) > 0.025:
        raise ValueError("The tray moved or was poorly tracked.")
    if (
        np.linalg.norm(poses[release, :2, 3] - poses[close, :2, 3]) < 0.040
        or np.max(poses[close:release, 2, 3]) < poses[close, 2, 3] + 0.010
    ):
        raise ValueError("Need a measured lift and transfer before release.")
    world = Tabletop(start, False, floor)
    result = [start]
    for i in range(first + 1, len(samples)):
        obs = samples[i]
        world.move(poses[i], samples[i - 1].opened, obs.opened)
        result.append(replace(obs, cloud=np.vstack((world.part, obs.cloud[1024:]))))
    if not world.released or not world.over_tray:
        raise ValueError(
            "The measured release did not place the modeled object over the original tray."
        )
    validate_samples(result)
    return result, {
        "version": 1,
        "firstIndex": first,
        "trimSeconds": round(start.stamp - samples[0].stamp, 3),
        "originalGapMm": nearest_mm(at_close, poses[close]),
        "modeledCount": len(result) - 1,
        "waypoints": [i - first for i in indices],
    }
