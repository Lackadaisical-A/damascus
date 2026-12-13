"""PAUL Stack: register the dark roll and tapered stand on the calibrated table.

The CAD outlines locate the parts. The ring policy samples their full surfaces.
Lengths are metres in base_link unless identified as mm or pixels.
"""

import cv2
import numpy as np

from .stack_cad import contour_fit, fit_ring, pinch_offset, surfaces
from .workspace import PIVOT_X

# PAUL_Stack.3mf, in the as-printed orientation. The bore has a chamfer.
RING_RADIUS = 0.020
SUPPORT_RADII = (0.024, 0.027, 0.030)
BORE = 0.014
RING_HEIGHT = 0.018
SHAFT = 0.008
TOP = 0.076
BASE_RADIUS = 0.045
BASE_HEIGHT = 0.006
BRIGHT_STAND = 144
GUIDE_RING = (0.256, 0.053)
GUIDE_PEG = (0.202, 0.165)
MIN_FORWARD = 0.195
MIN_REACH = 0.165
MAX_REACH = 0.240
# The ring is picked from the table. At the stand the lowest commanded
# position is 74 mm higher. Use its own conservative search envelope and
# still require calibrated IK, encoder margins and the complete swept path.
MAX_PEG_REACH = 0.253
MIN_SPACING = 0.118
MAX_SURFACE_MM = 3.0

# Project a box around *every* legal pickup, with two rim radii of
# padding. The dark passes never depend on a previously tracked center.
_SIDE = np.sqrt(MAX_REACH**2 - (MIN_FORWARD - PIVOT_X) ** 2)
_PICKUP_BOX = np.array(
    [
        [x, y, z]
        for x in (MIN_FORWARD - 2 * RING_RADIUS, PIVOT_X + MAX_REACH + 2 * RING_RADIUS)
        for y in (-_SIDE - 2 * RING_RADIUS, _SIDE + 2 * RING_RADIUS)
        for z in (0, RING_HEIGHT)
    ]
)
ANGLE = np.linspace(0, 2 * np.pi, 64, endpoint=False)
UNIT = np.column_stack([np.cos(ANGLE), np.sin(ANGLE)])
GOLD = (38, 167, 255)
MINT = (189, 243, 86)


def plane(pixel, k, transform, height):
    ray = transform[:3, :3] @ np.linalg.solve(k, [*pixel, 1.0])
    if ray[2] > -0.10:
        raise ValueError("Table plane is out of view.")
    return transform[:3, 3] + ray * ((height - transform[2, 3]) / ray[2])


def project(points, k, transform):
    camera = (points - transform[:3, 3]) @ transform[:3, :3]
    uvw = camera @ k.T
    return uvw[..., :2] / np.maximum(uvw[..., 2:], 0.01)


def circle(center, radius, k, transform):
    xyz = np.column_stack([UNIT * radius, np.zeros(len(UNIT))]) + center
    return project(xyz, k, transform).astype(np.float32)


def shape(center, k, transform, ring):
    profile = (
        [(0.020, 0.001), (0.018, 0.014), (0.0188, 0.0166)]
        if ring
        else [(0.045, 0.001), (0.045, 0.004)]
    )
    contours = [circle(center + [0, 0, z], r, k, transform) for r, z in profile]
    return cv2.convexHull(np.vstack(contours))


def overlap(contour, predicted):
    a = cv2.convexHull(contour.astype(np.float32))
    intersection = cv2.intersectConvexConvex(a, predicted)[0]
    return intersection / max(
        cv2.contourArea(a) + cv2.contourArea(predicted) - intersection, 1
    )


def tall_pixels(depth, k, transform, floor, center, radius, minimum):
    """Support near the vertical post, excluding its disk, table and shadows."""
    p = project(np.array([center, center + [0, 0, TOP]]), k, transform)
    x, y = np.maximum(np.floor(p.min(0)).astype(int) - 18, 0)
    x1, y1 = np.ceil(p.max(0)).astype(int) + 19
    z = depth[y:y1, x:x1]
    v, u = np.nonzero((z > 0.09) & (z < 1.7))
    camera = np.column_stack((x + u, y + v, np.ones(len(u)))) @ np.linalg.inv(k).T
    xyz = (camera * z[v, u, None]) @ transform[:3, :3].T + transform[:3, 3]
    ok = (np.linalg.norm(xyz[:, :2] - center[:2], axis=1) < radius) & (
        (xyz[:, 2] > floor + minimum) & (xyz[:, 2] < floor + TOP + 0.005)
    )
    return xyz[ok]


def stand_axis(image, depth, k, transform, floor, seed):
    """Locate the base even when a held ring joins the post in the image.

    Use the prior only to place radial searches. Each accepted ray needs
    dark plastic inside, a measured edge and light table beyond it. Require
    broad coverage, a circular fit in table coordinates and a real post.
    """
    radii = np.arange(31, 59.1, 0.5)
    center = np.array(seed, dtype=float)
    center[2] = floor + BASE_HEIGHT / 2
    probes = np.zeros((len(UNIT), len(radii), 3))
    probes[:, :, :2] = UNIT[:, None] * radii[None, :, None] / 1000
    uv = project(center + probes, k, transform).astype(np.float32)
    strip = cv2.cvtColor(
        cv2.remap(image, uv, None, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY
    )
    # A bright exposure can wash the black base past the normal cutoff.
    # Reuse the same projected rays. Both fits require the same 3D post.
    for level in (112, BRIGHT_STAND):
        result = fit_stand_edges(strip, radii, level, depth, k, transform, floor, seed)
        if result is not None:
            return result
    return None


def fit_stand_edges(strip, radii, level, depth, k, transform, floor, seed):
    center = np.array(seed, dtype=float)
    light = strip > level
    good = (light[:, :9].sum(1) <= 1) & (light[:, -9:].sum(1) >= 8)
    # Cross the same intensity threshold as the initial silhouette, with
    # subpixel interpolation so raster rounding need not shift the axis.
    idx = np.clip(light.argmax(1), 1, len(radii) - 1)
    row = np.arange(len(UNIT))
    a = strip[row, idx - 1].astype(float)
    b = strip[row, idx].astype(float)
    edge = radii[idx - 1] + 0.5 * np.clip((level - a) / np.maximum(b - a, 1), 0, 1)
    points = UNIT * edge[:, None]
    for threshold in (3.0, 1.8, 1.5):
        if good.sum() < 38 or len(np.unique(row[good] // 8)) < 7:
            return None
        # Solve in mm. Refit the visible disk after removing rays that
        # struck the post, gripper or carried ring instead of the base.
        design = np.column_stack([2 * points[good], np.ones(good.sum())])
        fit = np.linalg.lstsq(design, edge[good] ** 2, rcond=None)[0]
        offset = fit[:2]
        radius = np.linalg.norm(points - offset, axis=1)
        mid = np.median(radius[good])
        good &= abs(radius - mid) < threshold
    if good.sum() < 38 or not 43 < mid < 49 or np.linalg.norm(offset) > 9:
        return None
    center[:2] += offset / 1000
    center[2] = floor
    post = tall_pixels(depth, k, transform, floor, center, 0.014, 0.026)
    if len(post) < 27 or (post[:, 2] > floor + 0.045).sum() < 6:
        return None
    if np.count_nonzero(post[:, 2] < floor + 0.052) < 20:
        return None
    pixels = project(
        np.array(seed)
        + np.column_stack((points[good] / 1000, np.full(good.sum(), BASE_HEIGHT / 2))),
        k,
        transform,
    )
    return center, len(post), np.rint(pixels).astype(np.int32)


def support_samples(depth, k, transform, center):
    """Check the measured light surface immediately around a ring."""
    uv = np.rint(
        np.vstack([circle(center, r, k, transform) for r in SUPPORT_RADII])
    ).astype(int)
    u, v = uv.T
    keep = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    u, v = u[keep], v[keep]
    rays = np.column_stack([u, v, np.ones(len(u))]) @ np.linalg.inv(k).T
    heights = (rays @ transform[2, :3]) * depth[v, u] + transform[2, 3]
    return heights - center[2], len(uv)


def check_support(depth, k, transform, center):
    delta, total = support_samples(depth, k, transform, center)
    return float(np.count_nonzero(abs(delta) < 0.0045) / total)


def shadow_window(gray, k, transform, height):
    """Pixel bounds for the shadow search, recomputed with each table fit."""
    bounds = _PICKUP_BOX + [0, 0, height]
    if np.min((bounds - transform[:3, 3]) @ transform[:3, 2]) < 0.1:
        return 0, 0, gray.shape[1], gray.shape[0]
    uv = project(bounds, k, transform)
    size = gray.shape[::-1]
    x0, y0 = np.clip(np.floor(uv.min(0)).astype(int), 0, size)
    x1, y1 = np.clip(np.ceil(uv.max(0)).astype(int) + 1, 0, size)
    return int(x0), int(y0), int(x1), int(y1)


def rim_edges(gray, depth, k, transform, height, hole):
    """Fit the projected rim without tracing a shadow into the wrist.

    Use the visible opening to seed this frame, never the planned pickup.
    The silhouette includes the foot and raised lip. A circle in the image
    or a circle on the table alone would bias the axis at an oblique view.
    """
    moments = cv2.moments(hole)
    area = moments["m00"]
    if area < 24 or area < 0.75 * cv2.contourArea(cv2.convexHull(hole)):
        return None
    pixel = np.array([moments["m10"], moments["m01"]]) / area
    mid = height + RING_HEIGHT / 2
    try:
        center = plane(pixel, k, transform, mid)
    except ValueError:
        return None
    center[2] = height
    if center[0] < 0.10 or np.linalg.norm(center[:2]) > 0.48:
        return None
    hull = shape(center, k, transform, True)
    if not 0.045 < area / max(cv2.contourArea(hull), 1) < 0.46:
        return None

    # For each outward normal, start at the supporting point of the CAD
    # hull. Sample registered RGB and metric depth on the same short line.
    outline = hull[:, 0]
    edge = outline[np.argmax((outline - pixel) @ UNIT.T, axis=0)]
    steps = np.arange(-6, 6.1, 0.5)
    uv = (edge[:, None] + UNIT[:, None] * steps[None, :, None]).astype("f")
    if np.any(uv < 0) or np.any(uv >= np.array(gray.shape[::-1]) - 1):
        return None
    strip = cv2.remap(gray, uv, None, cv2.INTER_LINEAR).astype("f")
    z = cv2.remap(depth, uv, None, cv2.INTER_NEAREST)
    # Never interpolate across a missing return or count it as an edge.
    a, b, c = transform[2, :3] @ np.linalg.inv(k)
    above = (a * uv[:, :, 0] + b * uv[:, :, 1] + c) * z + transform[2, 3] - height
    raised = (z > 0.09) & (above > 0.006) & (above < RING_HEIGHT + 0.005)
    table = (z > 0.09) & (abs(above) < 0.0045)
    blocked = (z > 0.09) & (above > RING_HEIGHT + 0.008)
    if np.count_nonzero(blocked.any(1)) > 12:
        return None

    # Locate transitions over two pixels. A measured wall-to-table step
    # can recover a missing contrast edge, even in uniform black. Favor
    # optical edges when both exist since the depth sensor is coarser.
    gain = strip[:, 4:] - strip[:, :-4]
    cost = 4 * abs(steps[2:-2])
    rows = np.arange(len(UNIT))
    idx = np.argmax(gain - cost, axis=1)
    optical = (
        (gain[rows, idx] >= 25)
        & (strip[rows, idx] < 90)
        & (strip[:, -3:].mean(1) >= strip[rows, idx] + 20)
    )
    step = raised[:, :-4] & table[:, 4:] & (strip[:, :-4] < 90)
    depth_idx = np.argmax(step * 100 - cost, axis=1)
    offsets = steps[np.where(optical, idx, depth_idx) + 2]
    good = (optical | step.any(1)) & ~blocked.any(1)
    # Robustly fit a single translation. The constant absorbs subpixel
    # rasterization of the edge, but cannot scale another object to fit.
    design = np.column_stack([UNIT, np.ones(len(UNIT))])
    for limit in (2.25, 1.6, 1.25):
        if good.sum() < 40:
            return None
        fit = np.linalg.lstsq(design[good], offsets[good], rcond=None)[0]
        good &= abs(offsets - design @ fit) < limit
    if (
        good.sum() < 42
        or (good & optical).sum() < 32
        or len(np.unique(rows[good] // 8)) < 7
        or abs(fit[2]) > 1.2
        or np.linalg.norm(fit[:2]) > 3.5
    ):
        return None
    center = plane(pixel + fit[:2], k, transform, mid)
    center[2] = height
    support = check_support(depth, k, transform, center)
    if support < 0.64:
        return None
    measured = edge[good] + UNIT[good] * offsets[good, None]
    return center, float(good.mean()), support, np.rint(measured).astype(np.int32)


def shadow_rings(gray, depth, k, transform, height, window):
    """Match bore contours even when the outer contour is one large shadow."""
    x0, y0, x1, y1 = window
    if x1 <= x0 or y1 <= y0:
        return []
    found = []
    for threshold in (112, 55):
        mask = cv2.inRange(gray[y0:y1, x0:x1], 0, threshold)
        contours, tree = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE, offset=(x0, y0)
        )
        if tree is None:
            continue
        for i in np.flatnonzero(tree[0, :, 3] >= 0):
            candidate = rim_edges(gray, depth, k, transform, height, contours[i])
            if candidate is None:
                continue
            if found and np.linalg.norm(found[0][0] - candidate[0]) > 0.002:
                return [found[0], candidate]
            found.append(candidate)
    return [max(found, key=lambda c: c[1])] if found else []


def find_pair(image, depth, k, transform, floor, rise):
    """Fit outer silhouettes using the CAD heights and the camera projection.

    The Orbbec sometimes returns the table through the small black ring.
    Require a real centered opening as well as support at the stated height.
    Reject multiple candidates instead of guessing which roll is intended.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ring, stand = outlines(image, gray, depth, k, transform, floor, rise, 112)
    if len(ring) > 1:
        return ring, stand
    window = shadow_window(gray, k, transform, floor + rise)
    partial = shadow_rings(gray, depth, k, transform, floor + rise, window)
    if len(partial) > 1:
        return partial, stand
    if ring and partial and np.linalg.norm(ring[0][0] - partial[0][0]) > 0.002:
        return ring + partial, stand
    if ring or partial:
        return ring or partial, stand
    # A dark shadow can join the black ring to the wrist silhouette. Split
    # them at darker levels. Require the bore, CAD size and the same center
    # at two contrasts. A shadow alone or the prior is never an observation.
    matches = []
    # In double shadow even a gray value of 37 can connect the ring
    # to the fingers. Look for the darkest stable outline first.
    for threshold in (29, 26, 31, 37, 44, 55):
        found, _ = outlines(
            image, gray, depth, k, transform, floor, rise, threshold, window
        )
        if len(found) > 1:
            return found, stand
        if found:
            if matches and np.linalg.norm(found[0][0] - matches[0][0]) > 0.002:
                return [matches[0], found[0]], stand
            matches.extend(found)
            if len(matches) == 2:
                return [max(matches, key=lambda c: c[1])], stand
    return [], stand


def outlines(
    image,
    gray,
    depth,
    k,
    transform,
    floor,
    rise,
    threshold,
    window=None,
    *,
    peg_only=False,
):
    candidates = [[], []]
    x0, y0, x1, y1 = window or (0, 0, gray.shape[1], gray.shape[0])
    if x1 <= x0 or y1 <= y0:
        return candidates
    binary = cv2.inRange(gray[y0:y1, x0:x1], 0, threshold)
    # Return contours in sensor coordinates so depth and CAD projection
    # still use the original camera intrinsics without a round trip.
    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE, offset=(x0, y0)
    )
    if hierarchy is None:
        return candidates
    keep = hierarchy[0, :, 3] < 0
    if threshold != 112 and not peg_only:
        keep &= hierarchy[0, :, 2] >= 0  # A shadow candidate must have a bore.
    for i in np.flatnonzero(keep):
        outline = contours[i]
        if len(outline) < 8:
            continue
        x, y, w, h = cv2.boundingRect(outline)
        if window and (x <= x0 or y <= y0 or x + w >= x1 or y + h >= y1):
            continue
        if min(w, h) < 15 or max(w, h) > 185 or min(x, y) < 1:
            continue
        area = cv2.contourArea(outline)
        if area < 280 or area < 0.49 * w * h:
            continue
        ellipse, axes, _ = cv2.fitEllipse(outline)
        for kind, (radius, base, mid) in enumerate(
            ((RING_RADIUS, floor + rise, 0.009), (BASE_RADIUS, floor, 0.003))
        ):
            if peg_only and kind == 0:
                continue
            if kind == 1 and threshold != 112 and not peg_only:
                break
            try:
                center = plane(ellipse, k, transform, base + mid)
            except ValueError:
                continue
            center[2] = base
            if center[0] < 0.10 or np.linalg.norm(center[:2]) > 0.48:
                continue
            projected = circle(center, radius, k, transform)
            if not 0.81 < max(axes) / max(np.ptp(projected, axis=0)) < 1.24:
                continue
            expected = shape(center, k, transform, kind == 0)
            # Perspective shifts an ellipse's image center toward the camera.
            # Register the projected CAD silhouette, including the stepped rim,
            # before treating the central ray as the bore or post axis.
            for _ in range(2):
                shift = np.array(ellipse) - cv2.fitEllipse(expected)[0]
                ray = project(center + [0, 0, mid], k, transform) + shift
                center = plane(ray, k, transform, base + mid)
                center[2] = base
                expected = shape(center, k, transform, kind == 0)
            score = overlap(outline, expected)
            if score < (0.79 if kind == 0 else 0.87):
                continue
            if kind == 0:
                hole = hierarchy[0, i, 2]
                valid = False
                while hole >= 0:
                    c = contours[hole]
                    m = cv2.moments(c)
                    if 0.045 * area < m["m00"] < 0.46 * area:
                        offset = np.array([m["m10"], m["m01"]]) / m["m00"] - ellipse
                        if np.linalg.norm(offset) < max(axes) * 0.13:
                            valid = True
                            break
                    hole = hierarchy[0, hole, 0]
                if not valid:
                    continue
                evidence = check_support(depth, k, transform, center)
            else:
                fit = stand_axis(image, depth, k, transform, floor, center)
                if fit is None:
                    continue
                center, evidence, _ = fit
            candidates[kind].append((center, score, evidence, outline))
    return candidates


# This larger volume is for the operator's 3D view only. Hand-held parts
# may be outside the arm's reach and above its working plane.
_LIFT_BOX = np.array(
    [[x, y, z] for x in (0.085, 0.41) for y in (-0.255, 0.295) for z in (0.01, 0.23)]
)
LIFT_COLOR = (255, 173, 205)


def lifted_ring(image, depth, k, transform, support):
    """Estimate a raised ring for display. Never declare a grasp or pickup.

    The bore is often partly covered by the finger carrying the ring.
    Find the remaining arcs in 3D above the support. Missing depth on black
    plastic may connect those arcs in RGB, but contributes no height samples.
    """
    uv = project(_LIFT_BOX + [0, 0, support], k, transform)
    x0, y0 = np.maximum(0, np.floor(uv.min(0)).astype(int))
    x1, y1 = np.minimum(image.shape[1::-1], np.ceil(uv.max(0)).astype(int) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    region = np.s_[y0:y1, x0:x1]
    patch = depth[region]
    color = image[region]
    # Height in the calibrated base frame, not distance along the optical axis.
    a, b, c = (transform[2, :3] @ np.linalg.inv(k)).astype("f")
    u = a * np.arange(x0, x1, dtype="f") + c
    v = b * np.arange(y0, y1, dtype="f")
    height = patch * (u + v[:, None]) + np.float32(transform[2, 3] - support)
    valid = (patch > 0.09) & (height > RING_HEIGHT + 0.007) & (height < 0.235)
    blue, _, red = cv2.split(color)
    dark = (cv2.inRange(color, (0, 0, 0), (65, 60, 60)) != 0) & (
        red <= cv2.add(blue, 14)
    )
    mask = cv2.morphologyEx(
        np.uint8(dark & (valid | (patch == 0))),
        cv2.MORPH_CLOSE,
        np.ones((7, 7), np.uint8),
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = None
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 17 or max(w, h) > 105 or min(w, h) < 0.5 * max(w, h):
            continue
        hull = cv2.convexHull(contour)
        if len(hull) < 5 or cv2.contourArea(hull) < 0.50 * w * h:
            continue
        (cx, cy), _, _ = cv2.fitEllipse(hull)
        if abs(cx - x - w / 2) > 0.16 * w or abs(cy - y - h / 2) > 0.16 * h:
            continue
        ys, xs = np.ogrid[y : y + h, x : x + w]
        radius = ((xs - cx) / (w / 2)) ** 2 + ((ys - cy) / (h / 2)) ** 2
        rim = (radius > 0.54**2) & (radius <= 1.04**2)
        box = np.s_[y : y + h, x : x + w]
        ink = dark[box]
        if ink[rim].mean() < 0.42 or ink[radius < 0.44**2].mean() > 0.83:
            continue
        samples = height[box][valid[box] & ink & (radius <= 1.04**2)]
        if len(samples) < 40 or (valid[box] & ink & rim).sum() < 24:
            continue
        middle = float(np.median(samples))
        if np.mean(abs(samples - middle) < 0.019) < 0.6:
            continue
        try:
            center = plane((cx + x0, cy + y0), k, transform, support + middle)
        except ValueError:
            continue
        center[2] -= RING_HEIGHT / 2
        if not (0.085 <= center[0] <= 0.41 and -0.255 <= center[1] <= 0.295):
            continue
        outline = hull + np.array([x0, y0], np.int32)
        score = overlap(outline, shape(center, k, transform, True))
        if score < 0.69:
            continue
        if found is not None:
            return None
        found = center, outline
    return found


def above_support(image, depth, k, transform, center):
    """Do not project an elevated dark silhouette down onto bare table."""
    x, y, w, h = cv2.boundingRect(shape(center, k, transform, True))
    x, y = max(0, x), max(0, y)
    patch = depth[y : y + h, x : x + w]
    v, u = np.nonzero((patch > 0.09) & (image[y : y + h, x : x + w].max(2) < 90))
    if len(v) < 24:
        return False
    a, b, c = transform[2, :3] @ np.linalg.inv(k)
    z = (a * (u + x) + b * (v + y) + c) * patch[v, u] + transform[2, 3] - center[2]
    return np.count_nonzero(z > RING_HEIGHT + 0.007) >= max(24, len(v) * 0.10)


class RingDisplay:
    """Keep the last known position visible only on the twin, never as evidence."""

    def __init__(self):
        self.xyz = None
        self.seen = None
        self.anchor = self.measured = self.held = None
        self.still = None

    def register(
        self, report, now, depth, k, transform, overlay, tcp, opening, image=None
    ):
        """Keep visual estimates separate from the measured motor-start fields."""
        report["cadMesh"] = surfaces() is not None
        if report.get("ambiguousRing"):
            self.anchor = self.measured = self.held = self.still = None
            return
        valid = "ring" in report and "peg" in report
        if valid:
            centers = np.array([report["ring"], report["peg"]])
            if (
                self.still is None
                or np.max(np.linalg.norm(centers - self.still[0], axis=1)) > 0.004
            ):
                self.still = centers, now
            report["teachingReady"] = now - self.still[1] >= 0.25
        else:
            self.still = None
        if "ring" in report:
            self.anchor = np.array(report["ring"])
            self.anchor[2] += report.get("supportOffsetMm", 0) * 0.001
            self.measured = now
        if tcp is None or opening is None or opening >= 10:
            self.held = None
        if self.anchor is None or self.measured is None:
            return
        if self.held is None and now - self.measured > 1.5:
            return
        seed = self.anchor.copy()
        if tcp is not None and opening is not None:
            # A one-sided grip moves the loose ring inward as the jaw closes.
            # Store the whole grasp transform, including tilt, for display.
            if self.held is None and opening <= 5:
                offset = pinch_offset(tcp, seed)
                center = tcp[:3, 3] + tcp[:3, :3] @ offset
                if np.linalg.norm(center - seed) < 0.025:
                    self.held = tcp[:3, :3].T
                    self.offset = offset
            if self.held is not None:
                seed = tcp[:3, 3] + tcp[:3, :3] @ self.offset
        if self.held is None and ("ring" in report or "liftedRing" in report):
            return
        # Use only the measured cloud near the last known center or gripper.
        # The jaw z-buffer has already removed points on both fingers.
        rotation = tcp[:3, :3] @ self.held if self.held is not None else None
        middle = (
            seed
            + (rotation[:, 2] if rotation is not None else np.array([0, 0, 1])) * 0.009
        )
        x, y = np.rint(project(middle, k, transform)).astype(int)
        h, w = depth.shape
        if x < 0 or y < 0 or x >= w or y >= h:
            return
        x0, y0 = max(0, x - 45), max(0, y - 45)
        patch = depth[y0 : y + 46, x0 : x + 46]
        v, u = np.nonzero((patch > 0.09) & (patch < 1.7))
        rays = np.column_stack((u + x0, v + y0, np.ones(len(u)))) @ np.linalg.inv(k).T
        xyz = (rays * patch[v, u, None]) @ transform[:3, :3].T + transform[:3, 3]
        fit = fit_ring(xyz, seed, rotation, grounded=self.held is None)
        label = "Grip estimate"
        if fit:
            report["rimDepth"] = fit
            seed = np.asarray(fit["center"])
            label = "CAD + depth"
            if self.held is None:
                self.anchor, self.measured = seed, now
        elif image is not None and report["cadMesh"]:
            # Black filament can return table depth. Fit actual visible edges,
            # keeping height supplied by the last support or measured wrist.
            from .feedback import jaw_surface

            part = surfaces()[0][:4096]
            if rotation is not None:
                part = part @ rotation.T
            fingers = None
            if tcp is not None and opening is not None:
                jaw = jaw_surface(round(opening))
                fingers = project(jaw @ tcp[:3, :3].T + tcp[:3, 3], k, transform)
            match = contour_fit(image, project(part + seed, k, transform), fingers)
            if match is not None:
                shift, edges = match
                delta = (
                    plane(
                        project(middle, k, transform) + shift, k, transform, middle[2]
                    )
                    - middle
                )
                if np.linalg.norm(delta) <= 0.004:
                    seed = seed + delta
                    report["rimOutline"] = {
                        "center": seed.tolist(),
                        "points": len(edges),
                    }
                    overlay[edges[:, 1], edges[:, 0]] = LIFT_COLOR
                    label = "CAD + outline"
        if self.held is None and not fit and "rimOutline" not in report:
            return
        # Never supply an estimated pose as evidence of an actual lift.
        report["trackedRing"] = seed.tolist()
        guide(
            overlay,
            k,
            transform,
            seed + [0, 0, 0.009],
            RING_RADIUS,
            label,
            LIFT_COLOR,
        )

    def update(self, report, now):
        if report.get("ambiguousRing"):
            self.xyz = self.seen = None
            return
        if "ring" in report:
            self.xyz, self.seen = report["ring"], now
        elif "trackedRing" in report:
            self.xyz, self.seen = report["trackedRing"], now
        elif "liftedRing" in report:
            xyz = np.asarray(report["liftedRing"])
            # Smooth millimetre-scale depth noise only for the hand-held view.
            if (
                self.seen is not None
                and 0 < now - self.seen < 0.25
                and np.linalg.norm(xyz - self.xyz) < 0.012
            ):
                xyz = 0.65 * xyz + 0.35 * np.asarray(self.xyz)
            self.xyz, self.seen = xyz.tolist(), now
            report["liftedRing"] = self.xyz
        elif self.seen is not None and 0 <= now - self.seen < 1.0:
            report["lastRing"] = self.xyz
            report["ringAgeMs"] = round(1000 * (now - self.seen))
        else:
            self.xyz = self.seen = None


def guide(overlay, k, transform, xyz, radius, label, color):
    curve = circle(np.asarray(xyz), radius, k, transform)
    coords = np.rint(curve).astype(np.int32)
    for i in range(0, len(coords), 4):
        cv2.polylines(overlay, [coords[i : i + 3]], False, color, 2, cv2.LINE_AA)
    x, y = np.rint(curve.mean(0)).astype(int)
    cv2.drawMarker(overlay, (x, y), color, cv2.MARKER_CROSS, 10, 1)
    cv2.putText(
        overlay,
        label,
        (x + 12, y - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        color,
        2,
        cv2.LINE_AA,
    )


def measure_stack(
    image,
    depth,
    k,
    transform,
    floor,
    rise,
    overlay,
    prior_peg=None,
    *,
    carry=None,
    tcp=None,
):
    report = {"riseMm": round(rise * 1000, 1), "issues": []}
    if transform is None:
        report["issues"].append("Show the paper marker to register the table.")
        return report
    if carry is not None:
        # Keep the stand search (including competing stands), but stop
        # searching the table and air for the ring after a verified lift.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ring, peg = outlines(
            image, gray, depth, k, transform, floor, rise, 112, peg_only=True
        )
        prior_peg = carry.peg
        report["carryMode"] = True
        if tcp is not None:
            center = carry.held_center(tcp)
            report["carriedRing"] = center.tolist()
            guide(
                overlay,
                k,
                transform,
                center + [0, 0, RING_HEIGHT / 2],
                RING_RADIUS,
                "Grip estimate",
                LIFT_COLOR,
            )
    else:
        ring, peg = find_pair(image, depth, k, transform, floor, rise)
    # A moving ring can still look like a small, flat target with table
    # visible around it. Only a grounded detection may enter the planner.
    if len(ring) == 1 and above_support(image, depth, k, transform, ring[0][0]):
        ring = []
    if not ring and carry is None:
        airborne = lifted_ring(image, depth, k, transform, floor + rise)
        if airborne is not None:
            center, outline = airborne
            report["liftedRing"] = center.tolist()
            report["issues"].append("Ring lifted. Set it down to check a new pickup.")
            cv2.drawContours(overlay, [outline], -1, LIFT_COLOR, 2, cv2.LINE_AA)
            x, y, w, h = cv2.boundingRect(outline)
            cv2.putText(
                overlay,
                f"Lift ~{(center[2] - floor) * 1000:.0f} mm",
                (x + w + 6, y + h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                LIFT_COLOR,
                1,
                cv2.LINE_AA,
            )
    if not peg:
        # Search the whole frame on startup too, before any prior exists.
        # Never use the brighter pass to select a ring or erase ambiguity.
        if carry is None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, peg = outlines(
            image, gray, depth, k, transform, floor, rise, BRIGHT_STAND, peg_only=True
        )
    if not peg and prior_peg is not None:
        fit = stand_axis(image, depth, k, transform, floor, prior_peg)
        if fit is not None:
            axis, evidence, pixels = fit
            report["pegEdges"] = True
            peg = [(axis, len(pixels) / len(UNIT), evidence, pixels)]
    for name, found, color in (("ring", ring, GOLD), ("peg", peg, MINT)):
        if len(found) != 1:
            if name == "ring" and (carry is not None or "liftedRing" in report):
                continue
            if len(found) > 1:
                report["ambiguous" + name.title()] = True
            report["issues"].append(
                f"Show one {name} on a light background."
                if not found
                else f"Several possible {name}s. Leave just one in view."
            )
            continue
        center, score, evidence, outline = found[0]
        report[name] = center.tolist()
        report[name + "Fit"] = round(score * 100)
        if name == "ring" and outline.ndim == 2:
            report["ringEdges"] = True
        if report.get(name + "Edges"):
            for point in outline:
                cv2.circle(overlay, point, 2, color, -1, cv2.LINE_AA)
        else:
            cv2.drawContours(overlay, [outline], -1, color, 2, cv2.LINE_AA)
        if name == "ring":
            report["supportPct"] = round(evidence * 100)
            if evidence < 0.64:
                report["issues"].append(
                    "Check the support height and show its flat top around the ring."
                )
            else:
                delta, _ = support_samples(depth, k, transform, center)
                height = float(np.median(delta[abs(delta) < 0.0045]))
                report["supportOffsetMm"] = round(1000 * height, 2)
                if not -2 <= report["supportOffsetMm"] <= MAX_SURFACE_MM:
                    report["issues"].append(
                        "Local depth outside the pickup range. Check the support height."
                    )
                elif height > 0:
                    # The outline was fitted at the nominal table height. Project
                    # its center ray onto the raised local plane, or an oblique
                    # camera turns a height change into a sideways pickup error.
                    # Keep Z nominal here. The planner freezes it over six views.
                    middle = center + [0, 0, RING_HEIGHT / 2]
                    axis = plane(
                        project(middle, k, transform), k, transform, middle[2] + height
                    )
                    center = np.array([*axis[:2], center[2]])
                    report["ring"] = center.tolist()
        else:
            report["postPixels"] = evidence
            top = np.rint(project(center + [0, 0, TOP], k, transform)).astype(int)
            cv2.drawMarker(overlay, tuple(top), color, cv2.MARKER_CROSS, 14, 2)
        distance = np.linalg.norm(center[:2] - [PIVOT_X, 0])
        report[name + "RangeMm"] = round(distance * 1000)
        limit = MAX_PEG_REACH if name == "peg" else MAX_REACH
        if not MIN_REACH <= distance <= limit or center[0] < MIN_FORWARD:
            report["issues"].append(f"Move the {name} to the dashed guide.")
    if "ring" in report and "peg" in report:
        gap = np.linalg.norm(np.subtract(report["ring"][:2], report["peg"][:2]))
        if gap < MIN_SPACING:
            report["issues"].append(
                f"Centers {gap * 1000:.0f} mm apart. Move the stand to the mint guide "
                f"for at least {MIN_SPACING * 1000:.0f} mm."
            )
    if 0 < rise < 0.020:
        report["issues"].append("Use the bare table or a 20–40 mm support.")
    if report["issues"] and carry is None:
        guide(
            overlay,
            k,
            transform,
            [*GUIDE_RING, floor + rise],
            RING_RADIUS,
            "Ring",
            GOLD,
        )
        guide(overlay, k, transform, [*GUIDE_PEG, floor], BASE_RADIUS, "Peg", MINT)
    return report
