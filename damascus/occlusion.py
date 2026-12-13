"""Use the last clear block surface to test for a *closer* obstruction.

The camera owns this state. Projected samples guide association, never controls.
Only current RGB-D measurements are reported as visible points.
"""

import cv2
import numpy as np

TRAY_TOLERANCE = 0.014


def minimum_pixels(area):
    """Scale support for deliberately selected small parts, never for auto-detection."""
    return int(np.clip(area * 0.4, 32, 60))


def measured(rows, cols, depth, k, transform, surface):
    z = depth[rows, cols]
    xyz = np.column_stack(
        ((cols - k[0, 2]) * z / k[0, 0], (rows - k[1, 2]) * z / k[1, 1], z)
    )
    xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
    inside = (
        (xyz[:, 2] > surface + 0.004)
        & (xyz[:, 2] < max(0.42, surface + 0.42))
        & (np.linalg.norm(xyz[:, :2], axis=1) < 0.50)
    )
    return xyz, inside


class BlockMemory:
    def __init__(self):
        self.points = None
        self.grip = None
        self.appearance = None
        self.near_grasp = False
        self.jaw_fraction = self.foreground_fraction = 0.0
        self.covered = False
        self.matched = None
        self.intact = False

    def remember(self, region, image, depth, k, transform, surface):
        rows, cols, _ = region
        pts, good = measured(rows, cols, depth, k, transform, surface)
        indices = np.flatnonzero(good)
        if len(indices) < min(50, minimum_pixels(len(rows))):
            return
        if len(indices) > 4096:
            indices = indices[np.linspace(0, len(indices) - 1, 4096, dtype=int)]
        self.points = pts[indices]
        self.appearance = image[rows[indices], cols[indices]].astype(np.int16)

    def inspect(
        self,
        image,
        depth,
        k,
        transform,
        surface,
        gripper,
        model=None,
        tray=None,
        *,
        occlusion_depth=None,
        anchor=None,
    ):
        self.matched = None
        self.intact = False
        self.covered = False
        self.obstructed = False
        self.near_grasp = False
        self.jaw_fraction = self.foreground_fraction = 0.0
        if self.points is None or transform is None:
            return None
        # A closed jaw alone does not establish a grasp. Require a nearby
        # measured tool and fresh, continuous poses. No commanded poses here.
        if gripper is None or not gripper[1]:
            self.grip = None
        else:
            tcp = gripper[0]
            if self.grip is not None:
                rotation = tcp[:3, :3] @ self.grip[:3, :3].T
                moved = (self.points - self.grip[:3, 3]) @ rotation.T + tcp[:3, 3]
                if np.linalg.norm((moved - self.points).mean(0)) > 0.075:
                    self.grip = None
                    return None
                self.points = moved
                self.grip = tcp
            else:
                reference = np.median(self.points, axis=0) if anchor is None else anchor
                if np.linalg.norm(reference - tcp[:3, 3]) < 0.07:
                    self.grip = tcp
        camera = (self.points - transform[:3, 3]) @ transform[:3, :3]
        if np.any(camera[:, 2] < 0.09) or np.any(self.points[:, 2] < surface - 0.005):
            return None
        projection = camera @ k.T
        xy = np.rint(projection[:, :2] / projection[:, 2:]).astype(np.int32)
        u, v = xy.T
        h, w = depth.shape
        inside = (u >= 0) & (v >= 0) & (u < w) & (v < h)
        if inside.mean() < 0.90:
            return None
        u, v = u[inside], v[inside]
        z = depth[v, u]
        delta = camera[inside, 2] - z
        valid = (z > 0.09) & (z < 1.7)
        nearer = valid & (delta > 0.020)
        if occlusion_depth is not None:
            # The rendered finger mask only removes depth that agrees with
            # a measured jaw. At contact, that depth can be level with the
            # selected face. Count it as cover, never as a surface match.
            raw = occlusion_depth[v, u]
            nearer |= (raw > 0.09) & (raw < camera[inside, 2] - 0.020)
            if gripper is not None and occlusion_depth is not depth:
                finger = (z == 0) & (raw > 0.09) & (raw <= camera[inside, 2] + 0.003)
                self.jaw_fraction = float(finger.mean())
                nearer |= finger
        pixels = image[v, u]
        reference = self.appearance[inside]
        same = (
            valid
            & (np.abs(delta) < 0.014)
            & (np.max(np.abs(pixels - reference), axis=1) < 55)
        )
        if model is not None and same.any():
            same[same] = model.mask(pixels[same][None, :])[0]
        if model is not None and self.jaw_fraction >= 0.10:
            # A grey puck under the fingers can leave the learned brightness
            # range. Accept a darker version of the same pixel only on the
            # measured surface, never on removed jaws, holes or the bare desk.
            brightness = (pixels.sum(axis=1) + 3.0) / (reference.sum(axis=1) + 3.0)
            shade = np.max(abs(pixels - reference * brightness[:, None]), axis=1)
            same |= (
                valid
                & (abs(delta) < 0.005)
                & (brightness > 0.42)
                & (brightness < 0.94)
                & (shade < 9)
            )
        if tray is not None:
            # The same surface cannot confirm both the part and its tray.
            ref = tray[v, u]
            same &= (ref == 0) | (z < ref - TRAY_TOLERANCE)
        # Require real foreground support. Missing depth or a bare table is
        # never evidence that something is covering the block.
        self.foreground_fraction = float(nearer.mean())
        self.covered = self.foreground_fraction >= 0.55 or (
            self.jaw_fraction >= 0.22 and self.foreground_fraction >= 0.35
        )
        self.obstructed = self.foreground_fraction >= 0.06
        if gripper is not None and (self.obstructed or self.jaw_fraction >= 0.04):
            # A tall bottle can remain visible below the fingers even when
            # the cylinder fit is lost. The wrist must be near the selected
            # surface and part of the view must be blocked, not merely empty.
            pad = gripper[0][:3, 3]
            nearby = np.sum((self.points - pad) ** 2, axis=1) < 0.060**2
            self.near_grasp = bool(
                nearby.sum() >= 8 and (self.jaw_fraction >= 0.04 or same.sum() >= 12)
            )
        support = minimum_pixels(len(self.points))
        # At closure most of a small object can lie behind the projected
        # fingers. A surviving patch must span both dimensions, match the
        # last observed surface and have independent, valid depth pixels.
        contact = self.near_grasp and self.jaw_fraction >= 0.22 and model is not None
        required = (
            max(16, len(same) * 0.06) if contact else max(support, len(same) * 0.16)
        )
        if same.sum() >= required:
            pixels = np.unique(v[same] * w + u[same])
            rows, cols = np.divmod(pixels, w)
            pts, good = measured(rows, cols, depth, k, transform, surface)
            minimum = required if contact else max(min(50, support), len(same) * 0.15)
            if good.sum() >= minimum and (
                not contact or min(np.ptp(rows[good]), np.ptp(cols[good])) >= 3
            ):
                self.matched = (rows[good], cols[good], pts[good])
                # Count unique measured pixels against the entire reference,
                # including invalid and out-of-frame samples in the denominator.
                # A split silhouette can still show both sides of the part.
                if not self.obstructed and good.sum() >= max(
                    support, len(self.points) * 0.72
                ):
                    span = np.ptp(np.column_stack((cols[good], rows[good])), axis=0)
                    self.intact = bool(np.all(span >= np.ptp(xy, axis=0) * 0.75))
        self.bounds = cv2.boundingRect(xy[inside])
        # On release the last projected location can be far from the old
        # tabletop position. Search there even as the jaws open.
        return np.median(xy, axis=0), float(np.median(camera[:, 2]))

    def draw_hidden(self, overlay, name="Block"):
        x, y, w, h = self.bounds
        color = (160, 190, 245)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 1)
        cv2.putText(
            overlay,
            name + " covered",
            (x, max(22, y - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
