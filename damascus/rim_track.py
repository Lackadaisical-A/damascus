"""Open bottle for hand teaching. Separate measured depth from the rim guide."""

from dataclasses import dataclass

import cv2
import numpy as np

from .bottle_track import Match, patch
from .can_track import CanTrack, fit_wall, wall_palette
from .workspace import PIVOT_X


@dataclass
class RimView(Match):
    lip: tuple | None


class RimTrack(CanTrack):
    name = "bottle"
    lost_message = "Bottle lost. Reselect the rim by clicking the white side."
    reveal = "Show the open mouth and the full white side of the upright bottle."

    def __init__(self, pick):
        super().__init__(pick)
        self.rim_radius = None
        self.lip = self.contact = self.straddle = None

    def report(self):
        return {
            **super().report(),
            "capVisible": False,
            "rimVisible": self.lip is not None,
            "rimPixels": len(self.lip[0]) if self.lip else 0,
            "rimDiameterMm": round(self.rim_radius * 2000) if self.rim_radius else None,
            "padsAcrossRim": self.straddle,
        }

    def search(self, *args, **kwargs):
        self.lip = self.contact = self.straddle = None
        return super().search(*args, **kwargs)

    def grip_point(self, pose):
        # The wall nearest the arm is reachable before the center. Recompute
        # that direction on the tilted mouth plane as the bottle moves.
        center = pose[:3, 3] + self.height * pose[:3, 2]
        toward = (np.array([PIVOT_X, 0, 0]) - center) @ pose[:3, :2]
        radial = pose[:3, :2] @ (toward / max(np.linalg.norm(toward), 1e-6))
        return center + self.rim_radius * radial

    def check_pads(self, tcp, opening):
        """Estimate finger alignment from measured joints, never certify contact."""
        self.straddle = None
        if self.contact is None or np.linalg.norm(tcp[:3, 3] - self.contact) > 0.13:
            return
        from .bottle import inner_faces

        faces = inner_faces(round(opening)) @ tcp[:3, :3].T + tcp[:3, 3]
        local = (faces - self.pose[:3, 3]) @ self.pose[:3, :3]
        distance = np.linalg.norm(local[:, :2], axis=1)
        if np.max(abs(local[:, 2] - self.height)) < 0.025:
            self.straddle = bool(
                distance.min() < self.rim_radius - 0.004
                and distance.max() > self.rim_radius + 0.004
            )

    def accept(self, match):
        region, partial = super().accept(match)
        if not partial and match.lip is not None:
            self.lip = match.lip
            self.contact = self.grip_point(match.pose)
        return region, partial or self.lip is None

    def draw(self, overlay, k, transform):
        if self.lip is None:
            return
        mint = (177, 245, 99)
        overlay[self.lip[0], self.lip[1]] = mint
        # These hollow dots are a guide, not measured fingers or new points.
        center = self.pose[:3, 3] + self.pose[:3, 2] * self.height
        radial = (self.contact - center) / self.rim_radius
        guide = self.contact + np.array([[-0.014], [0], [0.014]]) * radial
        camera = (guide - transform[:3, 3]) @ transform[:3, :3]
        if camera[:, 2].min() < 0.09:
            return
        uv = camera @ k.T
        inside, edge, outside = np.rint(uv[:, :2] / uv[:, 2:]).astype(int)
        for color, width in [((18, 16, 21), 5), (mint, 2)]:
            for p in (inside, outside):
                cv2.circle(overlay, p, 5, color, width, cv2.LINE_AA)
            cv2.drawMarker(
                overlay, edge, color, cv2.MARKER_CROSS, 10, width, cv2.LINE_AA
            )

    def policy_points(self, points):
        # Give the narrow lip a share of the preview without filling the
        # opening or feeding the model any of the projected guide.
        if self.lip is None:
            return points
        lip = self.lip[2]
        n = min(200, len(lip))
        body = points[: -len(lip)]
        return np.concatenate(
            (
                body[np.linspace(0, len(body) - 1, 1024 - n, dtype=int)],
                lip[np.linspace(0, len(lip) - 1, n, dtype=int)],
            )
        )

    def acquire(self, pose, rows, cols, points, white, eye, floor, gripper):
        clicked = white & (abs(cols - self.pick.x) < 8) & (abs(rows - self.pick.y) < 8)
        if clicked.sum() < 35:
            raise ValueError("Click the white side halfway down the open bottle.")
        seed = np.median(points[clicked], axis=0)
        if not 0.035 < seed[2] - floor < 0.22:
            raise ValueError(self.reveal)
        away = seed[:2] - eye[:2]
        axis = seed[:2] + 0.038 * away / max(np.linalg.norm(away), 1e-6)
        z = points[:, 2] - floor
        near = np.linalg.norm(points[:, :2] - axis, axis=1) < 0.061
        side = white & near & (z > 0.015) & (z < 0.17)
        try:
            shift, radius = fit_wall(points[side, :2] - axis, None, max_radius=0.055)
        except ValueError as exc:
            raise ValueError(self.reveal) from exc
        pose[:3, 3] = [*(axis + shift), floor]
        if abs(np.linalg.norm(seed[:2] - pose[:2, 3]) - radius) > 0.013:
            raise ValueError("Click the middle of the white bottle wall.")
        r = np.linalg.norm(points[:, :2] - pose[:2, 3], axis=1)
        side = white & (abs(r - radius) < 0.006) & (z > 0.005) & (z < 0.29)
        if side.sum() < 300:
            raise ValueError(self.reveal)
        low, shoulder = np.percentile(z[side], [3, 98])
        if low > 0.04 or shoulder < 0.15 or shoulder - low < 0.13:
            raise ValueError(self.reveal)
        # Shiny threads can return sparse depth and isolated high spikes.
        # Estimate a circular lip from a band above the broad white wall.
        band = (r > radius * 0.56) & (r < radius + 0.003) & (abs(z - shoulder) < 0.027)
        if band.sum() < 100:
            raise ValueError(self.reveal)
        height = float(np.percentile(z[band], 94))
        crown = band & (abs(z - height) < 0.008)
        if crown.sum() < 60:
            raise ValueError(self.reveal)
        rim = float(np.median(r[crown]))
        # A filled top at the same depth is not an opening. Missing pixels
        # alone are also insufficient, so require an arc below.
        disk = (r < rim * 0.54) & (abs(z - height) < 0.006)
        if disk.sum() > max(50, crown.sum() * 0.22):
            raise ValueError("Use an open bottle with the cap removed.")
        center = pose[:3, 3] + [0, 0, height]
        if gripper and np.linalg.norm(gripper[0][:3, 3] - center) < 0.085:
            raise ValueError("Keep the jaws clear of the rim during selection.")
        return radius, height, rim

    def measure(
        self, pose, image, depth, k, transform, floor, tray, gripper, *, wider=False
    ):
        initial = self.radius is None
        if initial:
            pixel = self.pick.x, self.pick.y
        else:
            center = pose[:3, 3] + pose[:3, 2] * self.height / 2
            uv = k @ (transform[:3, :3].T @ (center - transform[:3, 3]))
            if uv[2] < 0.09:
                raise ValueError(self.lost_message)
            pixel = uv[:2] / uv[2]
        rows, cols, pts, _ = patch(
            image, depth, k, transform, floor, tray, pixel, margin=210
        )
        if len(pts) < 130:
            raise ValueError(self.reveal)
        hsv = cv2.cvtColor(image[rows, cols][None], cv2.COLOR_BGR2HSV)[0]
        neutral = hsv[:, 1] < 90
        white = neutral & (hsv[:, 2] > 62)
        if initial:
            radius, height, rim = self.acquire(
                pose, rows, cols, pts, white, transform[:3, 3], floor, gripper
            )
            full = True
        else:
            radius, height, rim = self.radius, self.height, self.rim_radius
            body = self.follow(
                pose,
                image,
                rows[white],
                cols[white],
                pts[white],
                transform[:3, 3],
                floor,
                wider=wider,
            )
            pose, full = body.pose, body.complete

        local = (pts - pose[:3, 3]) @ pose[:3, :3]
        z = local[:, 2]
        r = np.linalg.norm(local[:, :2], axis=1)
        wall = white & (abs(r - radius) < 0.006) & (z > 0.004) & (z < height - 0.005)
        if wall.sum() < 130:
            raise ValueError(self.reveal)
        edge = neutral & (abs(r - rim) < 0.006) & (abs(z - height) < 0.010)
        arc = local[edge, :2]
        # A single sliver or a nearby finger cannot replace the full rim.
        angles = np.arctan2(arc[:, 1], arc[:, 0])
        sectors = np.bincount(
            np.floor((angles / (2 * np.pi) + 1) * 12).astype(int) % 12
        )
        visible = len(arc) >= 55 and (sectors >= 6).sum() >= 4
        if initial:
            # A truncated front wall can look like half a ring. Acquire only
            # when depth also resolves the back of the open mouth.
            to_eye = transform[:2, 3] - pose[:2, 3]
            far = arc @ to_eye < -0.35 * rim * np.linalg.norm(to_eye)
            if not visible or far.sum() < 15:
                raise ValueError(self.reveal)
            self.height, self.radius, self.rim_radius = height, radius, rim
            self.palette = wall_palette(image[rows[wall], cols[wall]])
        lip = None
        if visible and full:
            lip = rows[edge], cols[edge], pts[edge]
            wall &= ~edge
        region = rows[wall], cols[wall], pts[wall]
        if lip is not None:
            region = tuple(
                np.concatenate(pair) for pair in zip(region, lip, strict=True)
            )
        return RimView(pose, region, int(wall.sum()), full, lip)
