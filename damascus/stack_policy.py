"""Registered full-surface context for the PAUL Stack ring and stand."""

import numpy as np

from .policy import Observation
from .stack_cad import surfaces
from .stack_plan import OPEN, SETTLED, StackLayout, center_of_grip, moves
from .stack_vision import (
    BASE_HEIGHT,
    BASE_RADIUS,
    BORE,
    RING_HEIGHT,
    RING_RADIUS,
    SHAFT,
    TOP,
)


def _cylinder(inner, outer, bottom, top, levels):
    # Deterministic surfaces make the same sparse rim visible from every view.
    angle = np.arange(64) * (2 * np.pi / 64)
    vectors = np.column_stack((np.cos(angle), np.sin(angle)))
    profile = [(outer, z) for z in np.linspace(bottom, top, levels)]
    profile += [(r, top) for r in np.linspace(inner, outer, 4, endpoint=False)]
    if inner:
        profile += [(inner, z) for z in np.linspace(bottom, top, levels)]
    return np.concatenate(
        [np.column_stack((r * vectors, np.full(64, z))) for r, z in profile]
    )


_RING = _cylinder(BORE, RING_RADIUS, 0, RING_HEIGHT, 6)
_PEG = np.vstack(
    (
        _cylinder(0, BASE_RADIUS, 0, BASE_HEIGHT, 2),
        _cylinder(0, SHAFT, BASE_HEIGHT, TOP, 6),
    )
)


def observation(pose, ring, peg, opened, stamp, rotation=None):
    """Use 1,024 local samples of each part. Never transform the cached mesh in place."""
    cad = surfaces()
    part, stand = (_RING, _PEG) if cad is None else (cad[0][:1024], cad[1][:1024])
    if rotation is not None:
        part = part @ rotation.T
    points = np.vstack((part + ring, stand + peg)).astype(np.float32)
    return Observation(list(pose), points, opened, stamp)


def initial_centers(obs):
    """The first open frame uses untranslated, upright mesh axes."""
    cad = surfaces()
    part, stand = (_RING, _PEG) if cad is None else (cad[0][:1024], cad[1][:1024])
    return (
        np.median(obs.cloud[:1024] - part, axis=0).astype(float),
        np.median(obs.cloud[1024:] - stand, axis=0).astype(float),
    )


def virtual_demo(floor, rise=0.0):
    """Fixed guide positions, independent of the current camera measurements."""
    example = StackLayout.example(floor, rise)
    samples = []
    held = False
    ring = example.pickup
    for label, pose in moves(example, [0] * 5 + [OPEN]):
        if label == "Approach":
            continue
        if label == "Grip":
            held = True
        elif label == "Release":
            held = False
            ring = np.add(example.peg, (0, 0, SETTLED))
        if held:
            ring = center_of_grip(pose, example)
        samples.append(
            observation(pose, ring, example.peg, not held, 0.2 * len(samples))
        )
    return samples
