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
            # A suppressed jaw is evidence of cover only when it really is
            # closer. Its pixels must never certify the selected surface.
            raw = occlusion_depth[v, u]
            nearer |= (raw > 0.09) & (raw < camera[inside, 2] - 0.020)
        same = (
            valid
            & (np.abs(delta) < 0.014)
            & (np.max(np.abs(image[v, u] - self.appearance[inside]), axis=1) < 55)
        )
        if tray is not None:
            # The same surface cannot confirm both the part and its tray.
            ref = tray[v, u]
            same &= (ref == 0) | (z < ref - TRAY_TOLERANCE)
        if model is not None and same.any():
            same[same] = model.mask(image[v[same], u[same]][None, :])[0]
        # Require real foreground support. Missing depth or a bare table is
        # never evidence that something is covering the block.
        self.covered = nearer.mean() >= 0.55
        self.obstructed = nearer.mean() >= 0.06
        support = minimum_pixels(len(self.points))
        if same.sum() >= max(support, len(same) * 0.16):
            pixels = np.unique(v[same] * w + u[same])
            rows, cols = np.divmod(pixels, w)
            pts, good = measured(rows, cols, depth, k, transform, surface)
            if good.sum() >= max(min(50, support), len(same) * 0.15):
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
