"""Fit an object's appearance at selection time. Associate only live RGB-D pixels."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .occlusion import TRAY_TOLERANCE, measured, minimum_pixels


def bins(image):
    # Brightness and chroma have separate bandwidths. A navy surface may be
    # dark enough that a single HSV hue threshold is unstable in shadow.
    y, cr, cb = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb))
    return (
        ((y.astype(np.uint16) >> 3) << 10)
        + ((cr.astype(np.uint16) >> 3) << 5)
        + (cb >> 3)
    )


class Appearance:
    """An immutable foreground/background histogram classifier for one pick."""

    def __init__(self, image, polygon):
        x, y, w, h = cv2.boundingRect(polygon)
        left, top = max(0, x - 12), max(0, y - 12)
        roi = image[top : y + h + 12, left : x + w + 12]
        keys = bins(roi)
        mask = np.zeros(keys.shape, np.uint8)
        cv2.fillPoly(mask, [polygon - np.int32([left, top])], 1)
        core = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
        outside = cv2.dilate(mask, np.ones((9, 9), np.uint8)) == 0

        def density(pixels):
            h = np.bincount(pixels, minlength=32**3).reshape((32,) * 3).astype("f")
            return gaussian_filter(h / max(1, pixels.size), (2.8, 1.0, 1.0)).ravel()

        fg = density(keys[core if core.sum() >= 9 else mask > 0])
        bg = density(keys[outside])
        # A tight click can be surrounded by more of the same material.
        # Background evidence suppresses fringe colors, never the primary one.
        self.accepted = (fg > 0.07 * fg.max()) & (
            (fg >= 0.32 * bg) | (fg >= 0.45 * fg.max())
        )
        # Keep a narrower, darkened copy for the wrist's cast shadow. This
        # never changes the selection or learns colours from the gripper.
        pixels = roi[core]
        self.shadow = None
        if len(pixels) >= 9 and np.ptp(np.median(pixels, axis=0)) >= 16:
            shaded = bins(np.uint8(pixels[None, :] * 0.58))
            dark = density(shaded.ravel())
            self.shadow = (dark > 0.35 * dark.max()) & (dark > bg)

    def mask(self, image):
        return self.accepted[bins(image)]


def extent(rows, cols):
    # Width and height swap freely when the wrist rotates.
    size = cv2.minAreaRect(np.column_stack((cols, rows)).astype(np.float32))[1]
    return np.sort(size) + 1


def surface_groups(match, z):
    """Separate adjacent same-colour surfaces across a measured depth step."""
    group = cv2.morphologyEx(
        match.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    group = cv2.morphologyEx(group, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # An RGB silhouette can connect a navy part to a dark wrist or its
    # shadow. Cut *after* closing so the seam cannot be filled again.
    for a, b in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[1:, :], np.s_[:-1, :])):
        seam = match[a] & match[b] & (np.abs(z[a] - z[b]) > 0.018)
        group[a][seam] = 0
        group[b][seam] = 0
    return cv2.connectedComponentsWithStats(group)


class SurfaceTrack:
    """Use the selection's physical size and the last observation for association."""

    def __init__(self, region, depth, model):
        rows, cols, points = region
        self.model = model
        self.center = np.array([np.median(cols), np.median(rows)])
        self.z = float(np.median(depth[rows, cols]))
        self.size = extent(rows, cols) * self.z
        self.area = len(rows) * self.z**2
        self.support = minimum_pixels(len(rows))
        self.world = np.median(points, axis=0)
        self.pending = None

    def search(
        self, image, depth, k, transform, surface, tray, prediction, confirmed=None
    ):
        # Keep the last visual measurement as a second search origin. A wide
        # object need not trigger PAUL's closed-jaw heuristic, and a grasp
        # can slip. Tool motion only guides the search.
        expected = self.center
        expected_z = self.z
        if prediction is not None:
            expected, expected_z = prediction
        radius = int(np.clip(self.size[1] / self.z * 1.2, 48, 145))
        x0, y0 = np.maximum(np.minimum(self.center, expected).astype(int) - radius, 0)
        x1, y1 = np.minimum(
            np.maximum(self.center, expected).astype(int) + radius + 1,
            depth.shape[::-1],
        )
        window = np.s_[y0:y1, x0:x1]
        z = depth[window]
        valid = (z > 0.09) & (z < 1.7)
        valid &= (np.abs(z - self.z) < 0.085) | (np.abs(z - expected_z) < 0.065)
        if tray is not None:
            ref = tray[window]
            valid &= (ref == 0) | (z < ref - TRAY_TOLERANCE)
        keys = bins(image[window])
        match = self.model.accepted[keys] & valid
        shadow = (
            self.model.shadow is not None and np.count_nonzero(match) < self.support
        )
        if shadow:
            match = self.model.shadow[keys] & valid & (np.abs(z - self.z) < 0.020)
        # Close small holes for association only. No filled or invalid pixels
        # may enter the measured surface.
        _, labels, stats, centers = surface_groups(match, z)
        best, cost = None, np.inf
        for i in np.flatnonzero(stats[1:, 4] >= self.support) + 1:
            x, y, w, h, _ = stats[i]
            pos = centers[i] + [x0, y0]
            ahead = np.linalg.norm(pos - expected)
            from_last = np.linalg.norm(pos - self.center)
            delta = min(ahead, from_last)
            if delta > radius * 0.8:
                continue
            local = np.s_[y : y + h, x : x + w]
            rows, cols = np.nonzero((labels[local] == i) & match[local])
            if rows.size < self.support:
                continue
            cols, rows = cols + x + x0, rows + y + y0
            points, good = measured(rows, cols, depth, k, transform, surface)
            if good.sum() < self.support:
                continue
            rows, cols, points = rows[good], cols[good], points[good]
            distance = float(np.median(depth[rows, cols]))
            ratio = len(rows) * distance**2 / self.area
            if not 0.19 <= ratio <= 2.4:
                continue
            spans = extent(rows, cols)
            if len(rows) < 60 and spans.min() < 4:
                continue
            size = spans * distance / self.size
            if size.min() < 0.25 or size.max() > 1.8:
                continue
            if np.ptp(np.percentile(points, [5, 95], axis=0), axis=0).max() > 0.12:
                continue
            center = np.median(points, axis=0)
            step = np.linalg.norm(center - self.world)
            if shadow and (
                step > 0.024
                or not 0.70 <= ratio <= 1.40
                or size.min() < 0.70
                or size.max() > 1.4
            ):
                continue
            score = (
                delta / radius
                + abs(distance - expected_z) * 5
                + step * 9
                + 0.27 * abs(np.log(ratio))
                + 0.18 * np.abs(np.log(size)).sum()
            )
            if score < cost:
                cost = score
                best = ((rows, cols, points), distance, ratio, step, center)
        # A depth seam can split a part, or similar colors can join it to a
        # neighbor. Prefer current pixels verified on the reference surface
        # when the silhouette is missing, split, or unexpectedly large.
        pending, self.pending = self.pending, None
        merged = False
        if confirmed is not None and best is not None:
            # A narrow finger can join a same-color lid without adding much
            # image area. Check the measured 3-D extent against the still
            # visible surface before the merged region can become our memory.
            lo, hi = np.percentile(confirmed[2], [1, 99], axis=0)
            candidate = best[0][2]
            outside = (candidate < lo - 0.010) | (candidate > hi + 0.010)
            merged = np.mean(np.any(outside, axis=1)) > 0.10
        if confirmed is not None and (
            best is None or merged or not 0.58 <= best[2] <= 1.50 or best[3] > 0.045
        ):
            rows, cols, confirmed_points = confirmed
            center = np.median(confirmed_points, axis=0)
            region, self.z, partial = (
                confirmed,
                float(np.median(depth[rows, cols])),
                False,
            )
        elif best is None:
            return None, False
        else:
            region, distance, ratio, step, center = best
            # A brief gripper overlap can move the apparent centre by many
            # centimetres in one frame. Require two *measured* matches before
            # accepting a jump. Never insert the prediction as a detection.
            # An intact silhouette can move several cm toward the camera
            # during a fast lift. Smaller fragments need closer agreement.
            limit = 0.055 if 0.70 <= ratio <= 1.40 else 0.045
            if step > limit and (
                pending is None or np.linalg.norm(center - pending) > 0.025
            ):
                self.pending = center
                return None, False
            self.z = distance
            partial = ratio < 0.58
        rows, cols, _ = region
        self.world = center
        self.center = np.array([np.median(cols), np.median(rows)])
        return region, partial
