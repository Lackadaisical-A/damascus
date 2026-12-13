"""Local PAUL Stack mesh sampling and partial, jaw-masked depth registration."""

from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial import cKDTree

SURFACES = Path(__file__).resolve().parents[1] / "recordings" / "stack-surfaces.npz"
ANGLES = np.arange(64) * np.pi / 32
NORMALS = np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=1)


def pinch_offset(tcp, center, height=0.0134):
    """Estimate which side of the rim was pinched for a PAUL demonstration.

    The TCP is on the fixed face. With that finger outside, the bore is
    across the wall in the opposite direction. Never use this to plan a move.
    """
    local = (center - tcp[:3, 3]) @ tcp[:3, :3]
    return np.array([0.01315 if local[0] >= -0.003 else -0.020, 0.0, height])


def contour_fit(image, uv, fingers=None):
    """Register visible CAD edges where the black filament has no IR return.

    Work in image coordinates at the independently known table/wrist height.
    Never scale an arbitrary blob to the ring or count the projected fingers.
    """
    hull = cv2.convexHull(uv.astype(np.float32))[:, 0]
    edge = hull[np.argmax(hull @ NORMALS.T, axis=0)]
    displacements = np.arange(-6.0, 6.1, 0.5)
    taps = (edge[:, None] + NORMALS[:, None] * displacements[None, :, None]).astype("f")
    if np.any(taps < 1) or np.any(taps >= np.array(image.shape[1::-1]) - 1):
        return None
    # The maximum channel rejects red fingertips even in a shadow.
    strip = cv2.remap(image, taps, None, cv2.INTER_LINEAR).max(axis=2).astype("f")
    rows = np.arange(len(edge))
    gain = strip[:, 6:] - strip[:, :-6]
    best = np.argmax(gain - 6 * abs(displacements[3:-3]), axis=1)
    offsets = displacements[3:-3][best]
    good = (
        (gain[rows, best] > 36)
        & (strip[rows, best] < 92)
        & (strip[rows, best + 6] > 78)
        & (strip[:, -3:].mean(axis=1) > 72)
    )
    if fingers is not None and len(fingers):
        # Conservative exclusion near a jaw silhouette, including the
        # displacement between the calibrated and measured finger position.
        local = fingers[np.linalg.norm(fingers - edge.mean(0), axis=1) < 55]
        if len(local):
            dist, _ = cKDTree(local).query(taps[:, 4:-4:4], distance_upper_bound=3)
            good &= ~np.isfinite(dist).any(axis=1)
    for tolerance in (2.2, 1.6, 1.3):
        if good.sum() < 23:
            return None
        shift = np.linalg.lstsq(NORMALS[good], offsets[good], rcond=None)[0]
        residual = offsets - NORMALS @ shift
        good &= abs(residual) < tolerance
    if (
        good.sum() < 23
        or len(np.unique(rows[good] // 8)) < 4
        or np.linalg.norm(shift) > 3.25
        or np.linalg.norm(NORMALS[good].mean(0)) > 0.75
    ):
        return None
    return shift, np.rint(edge[good] + offsets[good, None] * NORMALS[good]).astype(
        np.int32
    )


def sample_mesh(obj, size, rng):
    vertices = (
        np.array(
            [[float(v.get(c)) for c in "xyz"] for v in obj.iterfind(".//{*}vertex")]
        )
        * 0.001
    )
    faces = np.array(
        [
            [int(t.get(c)) for c in ("v1", "v2", "v3")]
            for t in obj.iterfind(".//{*}triangle")
        ]
    )
    if not (
        vertices.shape[1:] == (3,)
        and np.isfinite(vertices).all()
        and faces.min() >= 0
        and faces.max() < len(vertices)
    ):
        raise ValueError("Invalid PAUL Stack mesh")
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    i = rng.choice(len(area), size, p=area / area.sum())
    u, v = rng.random((2, size, 1))
    r = np.sqrt(u)
    return ((1 - r) * a[i] + r * ((1 - v) * b[i] + v * c[i])).astype(np.float32)


def import_stack(path, destination=SURFACES):
    """Import the known PAUL_Stack.3mf parts in local coordinates, in metres."""
    with ZipFile(path) as z:
        core = "3D/3dmodel.model"
        if z.getinfo(core).file_size > 16_000_000:
            raise ValueError("Unexpected 3MF for PAUL Stack")
        model = ElementTree.fromstring(z.read(core))
    objects = {o.get("name"): o for o in model.iterfind(".//{*}object")}
    if (
        model.get("unit", "millimeter") != "millimeter"
        or not {"Roll 1", "Stand"} <= objects.keys()
    ):
        raise ValueError(
            "Expected the millimetre PAUL Stack 3MF with Roll 1 and Stand."
        )
    rng = np.random.default_rng(101)
    ring = sample_mesh(objects["Roll 1"], 16384, rng)
    stand = sample_mesh(objects["Stand"], 8192, rng)
    for part, dims in [(ring, [40, 40, 18]), (stand, [90, 90, 76])]:
        if not np.allclose(np.ptp(part, axis=0) * 1000, dims, atol=0.15):
            raise ValueError("Mesh dimensions differ from the calibrated Stack kit.")
        if (
            abs(part[:, 2].min()) > 0.0001
            or np.max(abs(part[:, :2].min(0) + part[:, :2].max(0))) > 0.0002
        ):
            raise ValueError("Expected the part origin under the bore or shaft.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_suffix(".writing").open("wb") as f:
        np.savez_compressed(f, ring=ring, stand=stand)
    destination.with_suffix(".writing").replace(destination)
    surfaces.cache_clear()


@lru_cache(maxsize=1)
def surfaces():
    if not SURFACES.is_file():
        return None
    with np.load(SURFACES, allow_pickle=False) as data:
        ring, stand = data["ring"], data["stand"]
    if (
        ring.shape != (16384, 3)
        or stand.shape != (8192, 3)
        or not np.isfinite(ring).all()
        or not np.isfinite(stand).all()
    ):
        raise ValueError("Re-import PAUL_Stack.3mf.")
    return ring, stand, cKDTree(ring)


def fit_ring(points, seed, rotation=None, *, grounded=False):
    """Trimmed scene-to-mesh ICP. The desk or measured wrist supplies the axis.

    Searching all rotations of a partially covered symmetric rim is ill-posed.
    Never infer a grasp from a prior, missing pixels or one stripe on a finger.
    """
    cad = surfaces()
    if cad is None:
        return None
    ring, _, tree = cad
    rotation = np.eye(3) if rotation is None else rotation
    local = (points - seed) @ rotation
    radial = np.hypot(*local[:, :2].T)
    local = local[
        (radial > 0.008)
        & (radial < 0.026)
        & (local[:, 2] > (0.005 if grounded else -0.004))
        & (local[:, 2] < 0.023)
    ]
    if len(local) < 24:
        return None
    if len(local) > 450:
        local = local[np.linspace(0, len(local) - 1, 450, dtype=int)]
    offset = np.zeros(3)
    for radius in (0.005, 0.0038, 0.003, 0.0026):
        d, nearest = tree.query(local - offset, distance_upper_bound=radius)
        ok = np.isfinite(d)
        if ok.sum() < 24:
            return None
        correction = np.median(local[ok] - ring[nearest[ok]], axis=0)
        if grounded:
            correction[2] = 0
        offset = correction
        if np.linalg.norm(offset) > 0.004:
            return None
    d, _ = tree.query(local - offset, distance_upper_bound=0.0026)
    ok = np.isfinite(d)
    good = local[ok] - offset
    if len(good) < max(24, len(local) * 0.50):
        return None
    angle = np.arctan2(good[:, 1], good[:, 0])
    sectors = np.floor((angle + np.pi) * 6 / np.pi).astype(int) % 12
    spread = int(np.count_nonzero(np.bincount(sectors) >= 3))
    if (
        spread < (5 if grounded else 3)
        or np.linalg.norm(np.ptp(good[:, :2], axis=0)) < 0.019
    ):
        return None
    if np.count_nonzero(good[:, 2] > 0.010) < 8:
        return None
    return {
        "center": (seed + rotation @ offset).tolist(),
        "points": len(good),
        "sectors": spread,
        "rmsMm": round(float(np.sqrt(np.mean(d[ok] ** 2)) * 1000), 2),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    import_stack(parser.parse_args().file)
    print("Imported Roll 1 and Stand into", SURFACES)
