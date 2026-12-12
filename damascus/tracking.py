"""Fit an object's appearance at selection time. Associate only live RGB-D pixels."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .occlusion import TRAY_TOLERANCE, measured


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

    def mask(self, image):
        return self.accepted[bins(image)]


def extent(rows, cols):
    # Width and height swap freely when the wrist rotates.
    size = cv2.minAreaRect(np.column_stack((cols, rows)).astype(np.float32))[1]
    return np.sort(size) + 1


class SurfaceTrack:
    """Use the selection's physical size and the last observation for association."""

    def __init__(self, region, depth, model):
        rows, cols, _ = region
        self.model = model
        self.center = np.array([np.median(cols), np.median(rows)])
        self.z = float(np.median(depth[rows, cols]))
        self.size = extent(rows, cols) * self.z
        self.area = len(rows) * self.z**2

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
        match = self.model.mask(image[window])
        match &= (z > 0.09) & (z < 1.7)
        match &= (np.abs(z - self.z) < 0.085) | (np.abs(z - expected_z) < 0.065)
        if tray is not None:
            ref = tray[window]
            match &= (ref == 0) | (z < ref - TRAY_TOLERANCE)
        # Close small holes for association only. No filled or invalid pixels
        # may enter the measured surface.
        group = cv2.morphologyEx(
            match.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        group = cv2.morphologyEx(group, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, labels, stats, centers = cv2.connectedComponentsWithStats(group)
        best, cost = None, np.inf
        for i in np.flatnonzero(stats[1:, 4] >= 60) + 1:
            x, y, w, h, _ = stats[i]
            pos = centers[i] + [x0, y0]
            ahead = np.linalg.norm(pos - expected)
            from_last = np.linalg.norm(pos - self.center)
            delta = min(ahead, from_last)
            if delta > radius * 0.8:
                continue
            local = np.s_[y : y + h, x : x + w]
            rows, cols = np.nonzero((labels[local] == i) & match[local])
            if rows.size < 60:
                continue
            cols, rows = cols + x + x0, rows + y + y0
            points, good = measured(rows, cols, depth, k, transform, surface)
            if good.sum() < 60:
                continue
            rows, cols, points = rows[good], cols[good], points[good]
            distance = float(np.median(depth[rows, cols]))
            ratio = len(rows) * distance**2 / self.area
            if not 0.19 <= ratio <= 2.4:
                continue
            size = extent(rows, cols) * distance / self.size
            if size.min() < 0.25 or size.max() > 1.8:
                continue
            if np.ptp(np.percentile(points, [5, 95], axis=0), axis=0).max() > 0.12:
                continue
            score = (
                delta / radius
                + abs(distance - expected_z) * 5
                + 0.27 * abs(np.log(ratio))
                + 0.18 * np.abs(np.log(size)).sum()
            )
            if score < cost:
                cost = score
                best = ((rows, cols, points), distance, ratio)
        # A depth seam can split a part, or similar colors can join it to a
        # neighbor. Prefer current pixels verified on the reference surface
        # when the silhouette is missing, split, or unexpectedly large.
        if confirmed is not None and (best is None or not 0.58 <= best[2] <= 1.50):
            rows, cols, _ = confirmed
            region, self.z, partial = (
                confirmed,
                float(np.median(depth[rows, cols])),
                False,
            )
        elif best is None:
            return None, False
        else:
            region, self.z, ratio = best
            partial = ratio < 0.58
        rows, cols, _ = region
        self.center = np.array([np.median(cols), np.median(rows)])
        return region, partial
