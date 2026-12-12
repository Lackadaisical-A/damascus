"""A single Orbbec owner. Only the local operator can view the RGB-D feed."""

from dataclasses import dataclass
import threading
import time

import cv2
import numpy as np
from .workspace import PIVOT_X, Workspace
from .plane import Tracker, refine_plane

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
DETECT = cv2.aruco.ArucoDetector(DICT)
# A phone marker can be only 20 pixels tall from an oblique camera. Sample
# more densely after rectification and refine corners before metric PnP.
PHONE_PARAMS = cv2.aruco.DetectorParameters()
PHONE_PARAMS.perspectiveRemovePixelPerCell = 8
PHONE_PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
PHONE_DETECT = cv2.aruco.ArucoDetector(DICT, PHONE_PARAMS)


def marker_svg():
    bits = cv2.aruco.generateImageMarker(DICT, 0, 6)
    cells = "".join(
        f'<rect x="{x}" y="{y}" width="1" height="1"/>'
        for y, x in zip(*np.where(bits == 0))
    )
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="80mm" height="80mm" viewBox="0 0 6 6" shape-rendering="crispEdges"><rect width="6" height="6" fill="white"/>{cells}</svg>'


def register(bgr, k, depth, workspace=None):
    """Estimate ID 0 pose. Only refine_plane can accept it for tracking."""
    workspace = workspace or Workspace.from_env()
    detector = PHONE_DETECT if workspace.screen_mm else DETECT
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if ids is None or np.count_nonzero(ids == 0) != 1:
        return None
    image = corners[list(ids.flat).index(0)][0].astype("d")
    square = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype="d") * (
        workspace.marker_mm / 2000
    )
    # IPPE's fronto-parallel ambiguity can invert the normal on overhead views.
    ok, r, t = cv2.solvePnP(square, image, k, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or t[2, 0] < 0.12:
        return None
    fit = cv2.projectPoints(square, r, t, k, None)[0].reshape(4, 2)
    if np.linalg.norm(image - fit, axis=1).max() > 2.0:
        return None
    # Paper provides an extra depth check at the center. Reflective phone
    # glass can give missing or spurious returns, so use the surrounding desk.
    if not workspace.screen_mm:
        x, y = np.rint(image.mean(axis=0)).astype(int)
        patch = depth[max(0, y - 12) : y + 13, max(0, x - 12) : x + 13]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if len(valid) < 40 or abs(np.median(valid) - t[2, 0]) > 0.03:
            return None
    # Known marker pose in base coordinates, with +X to the right, +Y to the top.
    offset = np.array(workspace.origin)
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(r)[0].T
    transform[:3, 3] = offset - transform[:3, :3] @ t[:, 0]
    if transform[2, 3] <= offset[2] + 0.1:
        return None
    return transform


def draw_reference(image, k, transform):
    """Reproject the shoulder pivot and the zero-pan forward direction on Mask."""
    base = np.array([[PIVOT_X, 0, 0.0624], [PIVOT_X + 0.085, 0, 0.0624]])
    camera = (base - transform[:3, 3]) @ transform[:3, :3]
    if np.min(camera[:, 2]) < 0.05:
        return
    coords = camera @ k.T
    pivot, forward = np.rint(coords[:, :2] / coords[:, 2:]).astype(int)
    color = (255, 178, 225)
    cv2.drawMarker(image, pivot, color, cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
    cv2.circle(image, pivot, 10, color, 2, cv2.LINE_AA)
    cv2.arrowedLine(image, pivot, forward, color, 2, cv2.LINE_AA, tipLength=0.12)
    cv2.putText(
        image,
        "Pivot",
        pivot + [-22, -17],
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "+X",
        forward + [3, -6],
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        color,
        2,
        cv2.LINE_AA,
    )


def segment(image, depth, k, transform, hues, workspace=None):
    surface = (workspace or Workspace.from_env()).z
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    overlay = cv2.convertScaleAbs(image, alpha=0.30)
    clouds, labels = [], []
    for center, name, color in zip(
        hues, ["Block", "Tray"], [(33, 141, 255), (238, 204, 56)]
    ):
        delta = cv2.absdiff(h, int(center))
        mask = (
            (np.minimum(delta, 180 - delta) <= 12)
            & (s > 85)
            & (v > 45)
            & (depth > 0.09)
            & (depth < 1.7)
        ).astype("uint8")
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels_map, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for ix in np.argsort(-stats[1:, 4])[:4] + 1:
            x, y, w, ht, n = stats[ix]
            if n < 60:
                break
            segment_mask = labels_map == ix
            rows, cols = np.where(segment_mask)
            z = depth[rows, cols]
            points = np.stack(
                ((cols - k[0, 2]) * z / k[0, 0], (rows - k[1, 2]) * z / k[1, 1], z),
                axis=-1,
            )
            if transform is not None:
                points = points @ transform[:3, :3].T + transform[:3, 3]
                good = (
                    (points[:, 2] > surface + 0.004)
                    & (points[:, 2] < max(0.42, surface + 0.42))
                    & (np.linalg.norm(points[:, :2], axis=1) < 0.50)
                )
                if good.sum() < 50:
                    continue
                points = points[good]
                spread = np.ptp(np.percentile(points, [5, 95], axis=0), axis=0)
                if max(spread) > (0.12 if name == "Block" else 0.35):
                    continue
                clouds.append(points)
            overlay[segment_mask] = color
            cv2.rectangle(overlay, (x, y), (x + w, y + ht), color, 2)
            cv2.putText(
                overlay,
                name,
                (x, max(22, y - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )
            labels.append(name)
            break
    cloud = None
    if len(clouds) == 2:
        cloud = np.concatenate(
            [p[np.linspace(0, len(p) - 1, 1024, dtype=int)] for p in clouds]
        ).astype("f")
    return overlay, cloud, labels


@dataclass
class Frame:
    stamp: float
    cloud: np.ndarray | None
    labels: list
    images: dict
    color: np.ndarray
    calibrated: bool
    alignment: str = ""
    rms: float | None = None
    generation: int = 0
    angle: float | None = None
    reach: list | None = None


class Camera:
    def __init__(self):
        self.request = (0, Workspace.from_env())
        self.error = "Connecting to Gemini 2"
        self.frame = None
        self.close_event = threading.Event()
        self.hues = (13, 93)
        self.thread = threading.Thread(target=self.run, name="Orbbec", daemon=True)

    def configure(self, workspace):
        self.request = (self.request[0] + 1, workspace)
        self.frame = None

    def current(self):
        f = self.frame
        return (
            f
            if f
            and f.generation == self.request[0]
            and time.perf_counter() - f.stamp < 0.5
            else None
        )

    def pick(self, target, x, y):
        f = self.current()
        if f is None or not (0 <= x < 1 and 0 <= y < 1):
            raise ValueError("Click inside the RGB feed")
        bgr = f.color[int(y * f.color.shape[0]), int(x * f.color.shape[1])]
        h, s, v = cv2.cvtColor(bgr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
        if s < 90 or v < 50:
            raise ValueError("Use a brighter, saturated target color")
        hues = list(self.hues)
        hues[["block", "tray"].index(target)] = int(h)
        if abs((hues[0] - hues[1] + 90) % 180 - 90) < 26:
            raise ValueError("Use two distinct object colors")
        self.hues = tuple(hues)

    def run(self):
        import pyorbbecsdk as ob

        cv2.setNumThreads(3)
        while not self.close_event.is_set():
            try:
                self.stream(ob)
            except Exception as exc:
                self.error = "Orbbec unavailable · " + str(exc)[:150]
                self.frame = None
                self.close_event.wait(2)

    def stream(self, ob):
        context = ob.Context()
        devices = context.query_devices()
        idx = next(
            (
                i
                for i in range(devices.get_count())
                if devices.get_device_name_by_index(i)
                .replace(" ", "")
                .endswith("Gemini2")
            ),
            None,
        )
        if idx is None:
            raise ValueError("Connect the Gemini 2")
        pipe = ob.Pipeline(devices.get_device_by_index(idx))
        cfg = ob.Config()
        for sensor, w, h, fmt in [
            (ob.OBSensorType.COLOR_SENSOR, 1280, 720, ob.OBFormat.MJPG),
            (ob.OBSensorType.DEPTH_SENSOR, 640, 400, ob.OBFormat.Y16),
        ]:
            cfg.enable_stream(
                pipe.get_stream_profile_list(sensor).get_video_stream_profile(
                    w, h, fmt, 30
                )
            )
        align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        pipe.enable_frame_sync()
        pipe.start(cfg)
        generation = -1
        tracker = Tracker()
        reach = None
        last_reach = -10.0
        checked = 0.0
        try:
            last = time.perf_counter()
            while not self.close_event.is_set():
                if time.perf_counter() - last > 3:
                    raise ValueError("No synchronized RGB-D frames")
                frames = pipe.wait_for_frames(300)
                received = time.perf_counter()
                if not frames:
                    continue
                aligned = align.process(frames)
                if not aligned:
                    continue
                fs = aligned.as_frame_set()
                c, d = fs.get_color_frame(), fs.get_depth_frame()
                if (
                    not c
                    or not d
                    or abs(c.get_timestamp_us() - d.get_timestamp_us()) > 50000
                ):
                    continue
                bgr = cv2.imdecode(
                    np.frombuffer(c.get_data(), np.uint8), cv2.IMREAD_COLOR
                )
                if bgr is None:
                    continue
                depth = (
                    np.frombuffer(d.get_data(), np.uint16)
                    .reshape(bgr.shape[:2])
                    .astype("f")
                )
                depth *= d.get_depth_scale() * 0.001
                if not np.any(depth):
                    continue
                intr = c.get_stream_profile().as_video_stream_profile().get_intrinsic()
                k = np.array(
                    [[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1.0]]
                )
                last = received
                seq, workspace = self.request
                if seq != generation:
                    generation = seq
                    tracker = Tracker()
                    checked = -10
                    last_reach = -10.0
                if last - checked > 0.25:
                    checked = last
                    marker = register(bgr, k, depth, workspace)
                    if marker is None:
                        tracker.update(last)
                    else:
                        try:
                            pose, rms = refine_plane(marker, depth, k, workspace)
                            tracker.update(last, pose, rms)
                        except ValueError as exc:
                            tracker.update(last, reason=str(exc))
                transform = tracker.pose
                mask, cloud, labels = segment(
                    bgr, depth, k, transform, self.hues, workspace
                )
                if cloud is None:
                    reach = None
                elif last - last_reach > 0.8:
                    from .simulation import reachability

                    reach = reachability(cloud)
                    last_reach = last
                if transform is not None:
                    draw_reference(mask, k, transform)
                colored = cv2.applyColorMap(
                    np.clip(depth * 200, 0, 255).astype("uint8"), cv2.COLORMAP_MAGMA
                )
                imgs = {
                    key: cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])[
                        1
                    ].tobytes()
                    for key, image in (("rgb", bgr), ("depth", colored), ("mask", mask))
                }
                self.frame = Frame(
                    last,
                    cloud,
                    labels,
                    imgs,
                    bgr,
                    transform is not None,
                    tracker.message,
                    tracker.rms,
                    generation,
                    round(
                        float(np.rad2deg(np.arccos(np.clip(-transform[2, 2], -1, 1)))),
                        1,
                    )
                    if transform is not None
                    else None,
                    reach,
                )
                self.error = ""
        finally:
            pipe.stop()

    def close(self):
        self.close_event.set()
        if self.thread.is_alive():
            self.thread.join(2)
