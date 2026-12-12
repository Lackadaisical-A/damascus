"""Select a stationary tray and follow a separate object in aligned RGB-D."""

from dataclasses import dataclass

import cv2
import numpy as np

from .occlusion import TRAY_TOLERANCE, BlockMemory, measured
from .tracking import Appearance, SurfaceTrack

NAMES = ("Block", "Tray")
COLORS = (
    (33, 141, 255),
    (238, 204, 56),
)  # Mask legend, independent of object appearance
KERNEL = np.ones((3, 3), np.uint8)


def pixel(image, x, y):
    if any(type(v) not in (float, int) or not 0 <= v < 1 for v in (x, y)):
        raise ValueError("Click inside the RGB image.")
    return int(x * image.shape[1]), int(y * image.shape[0])


@dataclass(frozen=True)
class Pick:
    x: int
    y: int
    hue: int | None
    gray: int
    polygon: tuple[tuple[int, int], ...] = ()
    model: Appearance | None = None

    @classmethod
    def trace(cls, image, outline):
        if (
            not isinstance(outline, list)
            or not 3 <= len(outline) <= 120
            or any(not isinstance(p, list) or len(p) != 2 for p in outline)
        ):
            raise ValueError("Outline the object with 3 to 120 points.")
        polygon = tuple(pixel(image, *p) for p in outline)
        contour = np.array(polygon, np.int32)
        if cv2.contourArea(contour) < 60:
            raise ValueError("Trace a larger area around the object.")
        x, y, w, h = cv2.boundingRect(contour)
        return cls(x + w // 2, y + h // 2, None, 0, polygon, Appearance(image, contour))

    @classmethod
    def sample(cls, image, x, y):
        """Sample the interior of a small patch. Hue is unreliable near black."""
        u, v = pixel(image, x, y)
        patch = image[max(0, v - 3) : v + 4, max(0, u - 3) : u + 4]
        bgr = np.median(patch, axis=(0, 1)).astype(np.uint8).reshape(1, 1, 3)
        hue, sat, value = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0, 0]
        gray = int(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)[0, 0])
        contour = np.int32(
            [[u - 3, v - 3], [u + 3, v - 3], [u + 3, v + 3], [u - 3, v + 3]]
        )
        return cls(
            u,
            v,
            int(hue) if value >= 80 and sat >= 85 and gray >= 55 else None,
            gray,
            model=Appearance(image, contour),
        )


def appearance(hsv, gray, pick, default):
    if pick and pick.hue is None:
        # Dark pixels can have high reported saturation even on neutral plastic.
        if pick.gray < 95:
            return cv2.inRange(gray, 0, max(72, pick.gray + 32))
        return cv2.inRange(gray, pick.gray - 32, min(255, pick.gray + 32))
    h, s, v = hsv
    delta = cv2.absdiff(h, default if pick is None else pick.hue)
    return ((np.minimum(delta, 180 - delta) <= 12) & (s > 85) & (v > 45)).astype(
        np.uint8
    ) * 255


def metric_points(rows, cols, depth, k, transform, surface, limit):
    pts, good = measured(rows, cols, depth, k, transform, surface)
    if good.sum() < 50:
        return (
            None,
            "Outside workspace or too close to the table. Check the pivot and offsets.",
        )
    pts = pts[good]
    if np.ptp(np.percentile(pts, [5, 95], axis=0), axis=0).max() > limit:
        return (
            None,
            "Region too large. Separate it from nearby surfaces and click again.",
        )
    return pts, ""


class Targets:
    """Mutable association state belongs only to the camera thread.

    Manual selection is a pair. Never fill in a missing selection with a
    similarly colored part of the arm or an unrelated automatic detection.
    """

    def __init__(self, picks=(None, None)):
        self.picks = picks
        self.tray_depth = None
        self.track = None
        self.memory = BlockMemory()
        self.tracking = "missing"
        self.estimate = None
        self.issues = {}

    def outlined(self, index, image, depth, valid, k, transform, surface, overlay):
        pick = self.picks[index]
        contour = np.array(pick.polygon, np.int32)
        cv2.polylines(overlay, [contour], True, COLORS[index], 2, cv2.LINE_AA)
        mask = np.zeros_like(valid, dtype=np.uint8)
        cv2.fillPoly(mask, [contour], 255)
        mask = cv2.erode(mask, KERNEL)
        minimum = max(60, cv2.countNonZero(mask) // 6)
        mask[~valid] = 0
        if cv2.countNonZero(mask) < minimum:
            return None, "Too little depth inside the outline. Try light matte tape."
        if index == 0 and pick.model is not None:
            x, y, w, h = cv2.boundingRect(contour)
            roi = np.s_[y : y + h, x : x + w]
            mask[roi] &= pick.model.mask(image[roi]).astype(np.uint8) * 255
            if cv2.countNonZero(mask) < minimum:
                return None, "The part moved. Outline it again in the live view."
        if self.tray_depth is not None:
            if index:
                mask[
                    (self.tray_depth == 0)
                    | (np.abs(self.tray_depth - depth) > TRAY_TOLERANCE)
                ] = 0
            else:
                mask[
                    (self.tray_depth > 0) & (depth >= self.tray_depth - TRAY_TOLERANCE)
                ] = 0
        rows, cols = np.nonzero(mask)
        if len(rows) < minimum:
            return (
                None,
                "Tray moved or hidden."
                if index
                else "Block hidden or overlaps the tray.",
            )
        if transform is None:
            return (rows, cols, None), ""
        points, reason = metric_points(
            rows, cols, depth, k, transform, surface, (0.12, 0.35)[index]
        )
        if points is None:
            return None, reason
        if len(points) < minimum:
            return None, "Too little object depth. Trace closer to the edge."
        if index and self.tray_depth is None:
            # The eroded interior is good for policy observations. Also
            # exclude the stationary rim when the part crosses the edge.
            self.tray_depth = np.zeros_like(depth)
            cv2.fillPoly(mask, [contour], 255)
            np.copyto(self.tray_depth, depth, where=(mask != 0) & valid)
        return (rows, cols, points), ""

    def locate(self, index, mask, depth, valid, k, transform, surface):
        pick = self.picks[index]
        if pick is None and any(self.picks):
            return None, "Click to select."
        if index == 0 and self.tray_depth is not None:
            # If two black silhouettes meet, only points visibly in front of
            # the stationary tray can belong to the moving block.
            mask[
                (self.tray_depth > 0) & (depth >= self.tray_depth - TRAY_TOLERANCE)
            ] = 0
        if index == 1 and self.tray_depth is not None:
            mask[
                (self.tray_depth == 0)
                | (np.abs(self.tray_depth - depth) > TRAY_TOLERANCE)
            ] = 0
        mask[~valid] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
        _, regions, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        candidates = np.flatnonzero(stats[1:, 4] >= 60) + 1
        candidates = candidates[np.argsort(-stats[candidates, 4])]
        reason = "No match. Click the object in RGB."
        if not pick:
            candidates = candidates[:4]
        elif index == 0 or self.tray_depth is None:
            patch = np.s_[
                max(0, pick.y - 2) : pick.y + 3, max(0, pick.x - 2) : pick.x + 3
            ]
            if np.count_nonzero(valid[patch]) < 5:
                return None, "No depth here. Try matte tape or another spot."
            if (
                index == 0
                and self.tray_depth is not None
                and (self.tray_depth[patch] > 0).any()
            ):
                return None, "Overlaps the tray. Separate the two, then select again."
            ids = regions[patch]
            candidates = [i for i in candidates if np.count_nonzero(ids == i) >= 5][:1]
            reason = (
                "Too few matching depth pixels. Click a solid patch or use matte tape."
            )
        else:
            reason = "Tray moved or hidden. Uncover it or select again."
        for i in candidates:
            x, y, w, h, _ = stats[i]
            rows, cols = np.nonzero(regions[y : y + h, x : x + w] == i)
            rows += y
            cols += x
            points = None
            if transform is not None:
                points, reason = metric_points(
                    rows, cols, depth, k, transform, surface, (0.12, 0.35)[index]
                )
                if points is None:
                    continue
            if (
                pick
                and transform is not None
                and index == 1
                and self.tray_depth is None
            ):
                self.tray_depth = np.zeros_like(depth)
                self.tray_depth[rows, cols] = depth[rows, cols]
            return (rows, cols, points), ""
        return None, reason

    def segment(self, image, depth, k, transform, surface, hues=(13, 93), gripper=None):
        hsv = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if any(self.picks) else None
        valid = (depth > 0.09) & (depth < 1.7)
        overlay = cv2.convertScaleAbs(image, alpha=0.30)
        self.issues = {}
        self.estimate = None
        self.tracking = "missing"
        if transform is None:
            self.memory = BlockMemory()
        prediction = self.memory.inspect(
            image,
            depth,
            k,
            transform,
            surface,
            gripper,
            self.track.model if self.track else None,
            self.tray_depth,
        )
        found = {}
        # Establish tray support first. Policy input order stays block, tray.
        for i in (1, 0):
            name = NAMES[i]
            pick = self.picks[i]
            tracked = i == 0 and self.track is not None and transform is not None
            if tracked:
                # A lifted object is itself closer to the camera. Look for the
                # selected part before treating the change as an obstruction.
                region, partial = self.track.search(
                    image,
                    depth,
                    k,
                    transform,
                    surface,
                    self.tray_depth,
                    prediction,
                    self.memory.matched if self.memory.intact else None,
                )
                why = "Lost the selected part. Check Mask and reselect it if needed."
                if partial:
                    self.tracking = "partial"
            elif i == 0 and self.memory.obstructed:
                region, why = None, "Block obscured. Uncover it to resume tracking."
            elif pick and pick.polygon:
                region, why = self.outlined(
                    i, image, depth, valid, k, transform, surface, overlay
                )
            else:
                mask = appearance(hsv, gray, pick, int(hues[i]))
                if i == 0 and pick and pick.model is not None:
                    mask[~pick.model.mask(image)] = 0
                region, why = self.locate(i, mask, depth, valid, k, transform, surface)
            if i == 0 and transform is not None:
                if region is not None and self.tracking != "partial":
                    if self.track is None and pick and pick.model is not None:
                        self.track = SurfaceTrack(region, depth, pick.model)
                    # Never shrink the saved reference by learning from a
                    # subset of itself. Refresh it only from a new detection.
                    if region is not self.memory.matched:
                        self.memory.remember(
                            region, image, depth, k, transform, surface
                        )
                    self.tracking = "visible"
                elif region is None and self.memory.matched is not None:
                    region = self.memory.matched
                    self.tracking = "partial"
                elif region is None and self.memory.covered:
                    self.tracking = "covered"
                    why = "Block obscured. Uncover it to resume tracking."
                    self.memory.draw_hidden(overlay)
            if region is None:
                self.issues[name] = why
                if pick and not pick.polygon and (i or self.tracking != "covered"):
                    cv2.drawMarker(
                        overlay, (pick.x, pick.y), COLORS[i], cv2.MARKER_CROSS, 18, 2
                    )
            else:
                found[i] = region
        labels, clouds = [], []
        for i, name in enumerate(NAMES):
            if i not in found:
                continue
            rows, cols, points = found[i]
            x, y = int(cols.min()), int(rows.min())
            color = COLORS[i]
            overlay[rows, cols] = color
            if not self.picks[i] or not self.picks[i].polygon:
                cv2.rectangle(
                    overlay, (x, y), (int(cols.max()), int(rows.max())), color, 2
                )
            cv2.putText(
                overlay,
                "Block (partial match)"
                if i == 0 and self.tracking == "partial"
                else name,
                (x, max(22, y - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )
            labels.append(name)
            if points is not None:
                clouds.append(points)
        # Projected geometry is never a detection. Only the session's
        # bounded teaching buffer may consider it after visual confirmation.
        if (
            self.tracking == "covered"
            and gripper is not None
            and 1 in found
            and found[1][2] is not None
        ):
            self.estimate = paired_cloud([self.memory.points, found[1][2]])
        cloud = None
        if len(clouds) == 2:
            cloud = paired_cloud(clouds)
        return overlay, cloud, labels


def paired_cloud(clouds):
    return np.concatenate(
        [p[np.linspace(0, len(p) - 1, 1024, dtype=int)] for p in clouds]
    ).astype("f")
