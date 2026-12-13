"""Select a stationary tray and follow a separate object in aligned RGB-D."""

from dataclasses import dataclass
from time import monotonic

import cv2
import numpy as np

from .bottle_track import BottleTrack, Cap
from .can_track import CanTrack
from .occlusion import TRAY_TOLERANCE, BlockMemory, measured, minimum_pixels
from .rim_track import RimTrack
from .stack_vision import RingDisplay, measure_stack, project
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
    model: Appearance | Cap | None = None
    is_can: bool = False
    is_rim: bool = False
    stack_mm: float | None = None

    @classmethod
    def rim(cls, image, x, y):
        u, v = pixel(image, x, y)
        return cls(u, v, None, 0, is_rim=True)

    @classmethod
    def can(cls, image, x, y):
        u, v = pixel(image, x, y)
        return cls(u, v, None, 0, is_can=True)

    @classmethod
    def bottle(cls, image, x, y):
        u, v = pixel(image, x, y)
        return cls(u, v, None, 0, model=Cap.sample(image, u, v))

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


def metric_points(rows, cols, depth, k, transform, surface, limit, minimum=50):
    pts, good = measured(rows, cols, depth, k, transform, surface)
    if good.sum() < minimum:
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

    def __init__(self, picks=(None, None), *, previous=None):
        self.picks = picks
        same_tray = previous and picks[1] and previous.picks[1] is picks[1]
        self.tray_depth = previous.tray_depth if same_tray else None
        self.tray_pixels = previous.tray_pixels if same_tray else None
        self.tray_reference = previous.tray_reference if same_tray else None
        self.tray_covered = False
        self.quality = {}
        self.stack = None
        self.ring_display = RingDisplay()
        self.track = None
        part = picks[0]
        # Recheck live pixels, but keep the other target's association when
        # only one selection changes. The original click can now be empty.
        same_part = previous and previous.picks[0] is part
        self.bottle = self.can = None
        if part and part.is_can:
            self.can = previous.can if same_part else CanTrack(part)
        elif part and part.is_rim:
            self.bottle = previous.bottle if same_part else RimTrack(part)
        elif part and isinstance(part.model, Cap):
            self.bottle = previous.bottle if same_part else BottleTrack(part)
        self.memory = BlockMemory()
        self.start_surface = BlockMemory()
        self.lost_since = None
        self.return_matches = 0
        self.tracking = "missing"
        self.estimate = None
        self.issues = {}

    def returned_part(self, image, depth, k, transform, surface):
        """Reacquire a reset part only on its original measured surface."""
        now = monotonic()
        if self.lost_since is None:
            self.lost_since = now
        # The take rejects a missing interval >0.5 s. Never bridge a carry
        # with a jump back to the starting pose or search the entire room.
        if now - self.lost_since < 0.6:
            return None
        self.start_surface.inspect(
            image, depth, k, transform, surface, None, self.track.model, self.tray_depth
        )
        self.return_matches = (
            self.return_matches + 1 if self.start_surface.intact else 0
        )
        if self.return_matches < 2:
            return None
        region = self.start_surface.matched
        self.memory = BlockMemory()
        self.track = SurfaceTrack(region, depth, self.track.model)
        return region

    def stationary_tray(self, image, depth, k, transform, surface, overlay, raw_depth):
        """Recheck the selected support at its original pixels, never the whole room."""
        pick = self.picks[1]
        rows, cols = self.tray_pixels
        if pick.polygon:
            cv2.polylines(
                overlay, [np.int32(pick.polygon)], True, COLORS[1], 2, cv2.LINE_AA
            )
        z = depth[rows, cols]
        good = (
            (z > 0.09)
            & (z < 1.7)
            & (np.abs(z - self.tray_depth[rows, cols]) <= TRAY_TOLERANCE)
        )
        if not pick.polygon:
            # A point pick used the local hue/brightness, including dark trays.
            pixels = image[rows, cols][None, :]
            hsv = cv2.split(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV))
            gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
            good &= appearance(hsv, gray, pick, 0)[0] != 0
        count = int(good.sum())
        self.quality["trayPct"] = round(count * 100 / len(rows))
        raw = (depth if raw_depth is None else raw_depth)[rows, cols]
        ref = self.tray_depth[rows, cols]
        farther = np.mean((raw > ref + TRAY_TOLERANCE) & (raw < 1.7))
        self.quality["trayShifted"] = bool(count < 0.5 * len(rows) and farther >= 0.22)
        if count < max(60, len(rows) // 6):
            # A moved tray exposes the *farther* desk. Only a measured
            # foreground obstruction can temporarily cover a stationary tray.
            closer = (raw > 0.09) & (raw < ref - 0.024)
            self.tray_covered = bool(
                self.tray_reference is not None
                and closer.mean() > 0.55
                and farther < 0.10
            )
            if self.tray_covered:
                return None, "Tray covered. Reveal it briefly to verify its position."
            return None, "Tray moved or hidden."
        rows, cols = rows[good], cols[good]
        if transform is None:
            return (rows, cols, None), ""
        # Render the full mask, but bound the cost of projecting a large tray.
        # Use live depth and spread the sample uniformly across the visible pixels.
        step = max(1, len(rows) // 4096)
        points, reason = metric_points(
            rows[::step], cols[::step], depth, k, transform, surface, 0.35
        )
        return ((rows, cols, points), "") if points is not None else (None, reason)

    def outlined(self, index, image, depth, valid, k, transform, surface, overlay):
        pick = self.picks[index]
        contour = np.array(pick.polygon, np.int32)
        cv2.polylines(overlay, [contour], True, COLORS[index], 2, cv2.LINE_AA)
        mask = np.zeros_like(valid, dtype=np.uint8)
        cv2.fillPoly(mask, [contour], 255)
        mask = cv2.erode(mask, KERNEL)
        area = cv2.countNonZero(mask)
        minimum = max(minimum_pixels(area) if not index else 60, area // 6)
        mask[~valid] = 0
        if cv2.countNonZero(mask) < minimum:
            return None, "Too little depth inside the outline. Try light matte tape."
        if index == 0 and pick.model is not None:
            x, y, w, h = cv2.boundingRect(contour)
            roi = np.s_[y : y + h, x : x + w]
            mask[roi] &= pick.model.mask(image[roi]).astype(np.uint8) * 255
            if cv2.countNonZero(mask) < minimum:
                return None, "The part moved. Outline it again in the live view."
        if self.tray_depth is not None and not index:
            mask[
                (self.tray_depth > 0) & (depth >= self.tray_depth - TRAY_TOLERANCE)
            ] = 0
        rows, cols = np.nonzero(mask)
        if 0 < len(rows) < 60 and min(np.ptp(rows), np.ptp(cols)) < 4:
            return None, "Too little depth across the part. Trace the solid face."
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
            rows,
            cols,
            depth,
            k,
            transform,
            surface,
            (0.12, 0.35)[index],
            min(minimum, 50),
        )
        if points is None:
            return None, reason
        if len(points) < minimum:
            return None, "Too little object depth. Trace closer to the edge."
        if index and self.tray_depth is None:
            # The eroded interior is good for policy observations. Also
            # exclude the stationary rim when the part crosses the edge.
            self.tray_depth = np.zeros_like(depth)
            self.tray_pixels = (rows, cols)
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
        mask[~valid] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
        _, regions, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        minimum = 32 if pick and index == 0 else 60
        candidates = np.flatnonzero(stats[1:, 4] >= minimum) + 1
        candidates = candidates[np.argsort(-stats[candidates, 4])]
        reason = "No match. Click the object in RGB."
        if not pick:
            candidates = candidates[:4]
        else:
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
        for i in candidates:
            x, y, w, h, _ = stats[i]
            if stats[i, 4] < 60 and min(w, h) < 5:
                continue
            rows, cols = np.nonzero(regions[y : y + h, x : x + w] == i)
            rows += y
            cols += x
            points = None
            if transform is not None:
                points, reason = metric_points(
                    rows,
                    cols,
                    depth,
                    k,
                    transform,
                    surface,
                    (0.12, 0.35)[index],
                    min(minimum, 50),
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
                self.tray_pixels = (rows, cols)
                self.tray_depth[rows, cols] = depth[rows, cols]
            return (rows, cols, points), ""
        return None, reason

    def segment(
        self,
        image,
        depth,
        k,
        transform,
        surface,
        hues=(13, 93),
        gripper=None,
        *,
        raw_depth=None,
        stack_carry=None,
        bottle_carry=None,
        jaw_pct=None,
    ):
        hsv = gray = valid = None
        overlay = cv2.convertScaleAbs(image, alpha=0.30)
        self.issues = {}
        self.quality = {}
        self.tray_covered = False
        self.provisional = None
        self.estimate = None
        self.tracking = "missing"
        if transform is None:
            self.memory = BlockMemory()
            self.tray_reference = None
            self.lost_since = None
            self.return_matches = 0
        if self.picks[0] and self.picks[0].stack_mm is not None:
            overlay = cv2.convertScaleAbs(image, alpha=0.68)
            self.stack = measure_stack(
                image, depth, k, transform, surface, self.picks[0].stack_mm / 1000, overlay,
                prior_peg=(self.stack or {}).get("peg"),
                carry=stack_carry, tcp=gripper[0] if gripper is not None else None,
            )
            if transform is None or stack_carry is not None:
                self.ring_display = RingDisplay()
            else:
                now = monotonic()
                self.ring_display.register(self.stack, now, depth, k, transform, overlay,
                    gripper[0] if gripper is not None else None, jaw_pct, image=image)
                self.ring_display.update(self.stack, now)
            labels = [name.title() for name in ("ring", "peg") if name in self.stack]
            if len(labels) == 2:
                self.tracking = "visible"
            self.issues = {"Stack": " ".join(self.stack["issues"])} if self.stack["issues"] else {}
            # Keep the legacy block/tray channel empty. Ring demos serialize
            # registered poses and reconstruct their own CAD surfaces.
            return overlay, None, labels
        rim = isinstance(self.bottle, RimTrack)
        prediction = None if bottle_carry is not None else self.memory.inspect(
            image,
            depth,
            k,
            transform,
            surface,
            gripper,
            self.track.model if self.track else None,
            self.tray_depth,
            occlusion_depth=raw_depth,
            anchor=self.bottle.grip_point(self.bottle.pose)
            if rim and self.bottle.radius is not None
            else None,
        )
        found = {}
        cylinder = self.can or self.bottle
        part_label = cylinder.name.capitalize() if cylinder else "Block"
        # Establish tray support first. Policy input order stays block, tray.
        for i in (1, 0):
            if i == 0 and bottle_carry is not None:
                # Continue measuring the tray. The held-object overlay is
                # descriptive only and must never become a measured cloud.
                self.tracking = "carrying"
                if transform is not None and gripper is not None:
                    base = gripper[0] @ bottle_carry.relative
                    point = base[:3, 3] + base[:3, 2] * (bottle_carry.height / 2)
                    u, v = np.rint(project(point, k, transform)).astype(int)
                    cv2.drawMarker(overlay, (u, v), COLORS[0], cv2.MARKER_CROSS, 16, 2)
                    cv2.putText(overlay, "Grip estimate", (u + 12, v - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[0], 2, cv2.LINE_AA)
                continue
            name = NAMES[i]
            pick = self.picks[i]
            tracked = i == 0 and self.track is not None and transform is not None
            if i == 0 and cylinder:
                region = None
                why = f"Show the table marker before selecting the {cylinder.name}."
                if transform is not None:
                    try:
                        region, partial = cylinder.search(
                            image,
                            depth,
                            k,
                            transform,
                            surface,
                            self.tray_depth,
                            gripper,
                            covered=self.memory.covered,
                        )
                        if partial:
                            self.tracking = "partial"
                    except ValueError as exc:
                        why = str(exc)
                        if self.can or rim:
                            region = cylinder.confirm_strip(image, self.memory.matched)
                            if region is not None:
                                self.tracking = "partial"
            elif tracked:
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
                if (
                    region is None
                    and not self.memory.covered
                    and self.memory.matched is None
                ):
                    region = self.returned_part(image, depth, k, transform, surface)
                if (
                    region is not None
                    or self.memory.covered
                    or self.memory.matched is not None
                ):
                    self.lost_since = None
                    self.return_matches = 0
                if partial:
                    self.tracking = "partial"
            elif i == 0 and self.memory.obstructed:
                region, why = None, "Block obscured. Uncover it to resume tracking."
            elif i == 1 and self.tray_pixels is not None:
                region, why = self.stationary_tray(
                    image, depth, k, transform, surface, overlay, raw_depth
                )
            else:
                if valid is None:
                    valid = (depth > 0.09) & (depth < 1.7)
                if pick and pick.polygon:
                    region, why = self.outlined(
                        i, image, depth, valid, k, transform, surface, overlay
                    )
                else:
                    if hsv is None:
                        hsv = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
                        gray = (
                            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                            if any(self.picks)
                            else None
                        )
                    mask = appearance(hsv, gray, pick, int(hues[i]))
                    if i == 0 and pick and pick.model is not None:
                        mask[~pick.model.mask(image)] = 0
                    region, why = self.locate(
                        i, mask, depth, valid, k, transform, surface
                    )
            if i == 0 and transform is not None:
                if region is not None and self.tracking != "partial":
                    if (
                        not cylinder
                        and self.track is None
                        and pick
                        and pick.model is not None
                    ):
                        self.track = SurfaceTrack(region, depth, pick.model)
                        self.start_surface.remember(
                            region, image, depth, k, transform, surface
                        )
                    # Never shrink the saved reference by learning from a
                    # subset of itself. Refresh it only from a new detection.
                    if region is not self.memory.matched:
                        self.memory.remember(
                            region, image, depth, k, transform, surface
                        )
                    self.tracking = "visible"
                elif (
                    not cylinder and region is None and self.memory.matched is not None
                ):
                    region = self.memory.matched
                    self.tracking = "partial"
                elif region is None and self.memory.covered:
                    self.tracking = "covered"
                    why = f"{part_label} obscured. Uncover it to resume tracking."
                    self.memory.draw_hidden(overlay, part_label)
            if region is None:
                self.issues[name] = why
                if pick and not pick.polygon and (i or self.tracking != "covered"):
                    cv2.drawMarker(
                        overlay, (pick.x, pick.y), COLORS[i], cv2.MARKER_CROSS, 18, 2
                    )
            else:
                found[i] = region
                if i == 1 and region[2] is not None and self.tray_reference is None:
                    self.tray_reference = region[2][
                        :: max(1, len(region[2]) // 2048)
                    ].copy()
        self.quality.update(
            partPixels=len(found[0][0]) if 0 in found else 0,
            trayPixels=len(found[1][0]) if 1 in found else 0,
            trayCovered=self.tray_covered,
            jawPct=round(100 * self.memory.jaw_fraction),
            closerPct=round(100 * self.memory.foreground_fraction),
        )
        labels, clouds = [], []
        for i, name in enumerate(NAMES):
            if i not in found:
                continue
            rows, cols, points = found[i]
            x, y = int(cols.min()), int(rows.min())
            color = COLORS[i]
            overlay[rows, cols] = color
            if i == 0 and rim:
                self.bottle.draw(overlay, k, transform)
                points = self.bottle.policy_points(points)
            if not self.picks[i] or not self.picks[i].polygon:
                cv2.rectangle(
                    overlay, (x, y), (int(cols.max()), int(rows.max())), color, 2
                )
            label = part_label if i == 0 else name
            cv2.putText(
                overlay,
                label + " (partial match)"
                if i == 0 and self.tracking == "partial"
                else label,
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
        elif gripper is not None and transform is not None:
            # Hand teaching only. A provisional frame is never a detection,
            # a live policy query, or permission to continue a physical run.
            # Require live support for one object plus occlusion evidence for
            # the other. A missing tray or bare table cannot initiate a bridge.
            if self.tray_covered and 0 in found:
                self.provisional = paired_cloud([found[0][2], self.tray_reference])
            elif self.tracking == "missing" and 1 in found and self.memory.near_grasp:
                self.provisional = paired_cloud([self.memory.points, found[1][2]])
        cloud = None
        if len(clouds) == 2:
            cloud = paired_cloud(clouds)
        return overlay, cloud, labels


def paired_cloud(clouds):
    return np.concatenate(
        [p[np.linspace(0, len(p) - 1, 1024, dtype=int)] for p in clouds]
    ).astype("f")
