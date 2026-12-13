"""A single Orbbec owner. Only the local operator can view the RGB-D feed."""

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .feedback import without_jaws
from .fixed_camera import FixedCamera
from .live import FrameImages, FrameSignal, LatestPair
from .plane import Tracker, desk_width_hint, refine_plane, wide_table
from .targets import Pick, Targets
from .workspace import PIVOT_X, PIVOT_Z, Workspace

logger = logging.getLogger(__name__)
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


def phone_border(gray, corners):
    # Estimate the four border lines from many black-to-white profiles.
    # Refine against the border itself, skipping the heavily blurred corners.
    along = np.linspace(0.15, 0.85, 19)
    sweep = np.linspace(-1.75, 1.75, 15)
    edge = np.roll(corners, -1, axis=0) - corners
    length = np.linalg.norm(edge, axis=1)
    if min(length) < 16 or min(length) > 55:
        return corners
    normal = np.stack((edge[:, 1], -edge[:, 0]), axis=1) / length[:, None]
    centers = corners[:, None, :] + along[None, :, None] * edge[:, None, :]
    coords = (
        centers[:, :, None, :] + normal[:, None, None, :] * sweep[None, None, :, None]
    )
    samples = (
        cv2.remap(
            gray, np.float32(coords.reshape(-1, len(sweep), 2)), None, cv2.INTER_LINEAR
        )
        .astype(float)
        .reshape(4, -1, len(sweep))
    )
    grad = np.maximum(np.diff(samples, axis=-1), 0)
    offsets = (grad @ ((sweep[1:] + sweep[:-1]) * 0.5)) / np.maximum(grad.sum(-1), 1)
    good = (samples[:, :, -1] - samples[:, :, 0]) > 55
    if good.sum(1).min() < 10:
        return corners
    lines = []
    for i in range(4):
        ok = good[i]
        m, b = np.polyfit(along[ok], offsets[i, ok], 1)
        direction = edge[i] + m * normal[i]
        n = np.array([direction[1], -direction[0]])
        lines.append([*n, -n @ (corners[i] + b * normal[i])])
    intersections = np.cross(np.roll(lines, 1, axis=0), lines)
    if min(abs(intersections[:, 2])) < 1:
        return corners
    refined = intersections[:, :2] / intersections[:, 2:]
    return refined if np.linalg.norm(refined - corners, axis=1).max() < 1.5 else corners


def locate_marker(bgr, k, depth, workspace):
    """Distinguish a missing marker from a bad scale."""
    detector = PHONE_DETECT if workspace.screen_mm else DETECT
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    # Oblique paper targets can be as small in pixels as a phone.
    if not workspace.screen_mm and (ids is None or 0 not in ids):
        corners, ids, _ = PHONE_DETECT.detectMarkers(gray)
    if ids is None or 0 not in ids:
        raise ValueError("Show all four corners of marker 0 and its white border.")
    if np.count_nonzero(ids == 0) != 1:
        raise ValueError(
            "Multiple markers visible. Leave just the paper or the phone in view."
        )
    image = corners[list(ids.flat).index(0)][0].astype("d")
    image = phone_border(gray, image)
    square = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype="d") * (
        workspace.marker_mm / 2000
    )
    # IPPE's fronto-parallel ambiguity can invert the normal on overhead views.
    ok, r, t = cv2.solvePnP(square, image, k, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or t[2, 0] < 0.12:
        raise ValueError("Marker seen. Check the square size and camera distance.")
    fit = cv2.projectPoints(square, r, t, k, None)[0].reshape(4, 2)
    if np.linalg.norm(image - fit, axis=1).max() > 2.0:
        raise ValueError("Marker seen. Keep it flat with all four corners clear.")
    # Paper provides an extra depth check at the center. Reflective phone
    # glass can give missing or spurious returns, so use the surrounding desk.
    if not workspace.screen_mm:
        x, y = np.rint(image.mean(axis=0)).astype(int)
        patch = depth[max(0, y - 12) : y + 13, max(0, x - 12) : x + 13]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if len(valid) < 40:
            raise ValueError("No depth on the print. For a screen, select Phone.")
        measured = float(np.median(valid))
        if abs(measured - t[2, 0]) > 0.03:
            width = workspace.marker_mm * measured / t[2, 0]
            raise ValueError(scale_message(width, workspace))
    # Known marker pose in base coordinates, with +X to the right, +Y to the top.
    offset = np.array(workspace.origin)
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(r)[0].T
    transform[:3, 3] = offset - transform[:3, :3] @ t[:, 0]
    if transform[2, 3] <= offset[2] + 0.1:
        raise ValueError("Marker seen. Move the camera closer to overhead.")
    return transform


def register(bgr, k, depth, workspace=None):
    """Return a pose candidate or None. Only refine_plane can accept it."""
    try:
        return locate_marker(bgr, k, depth, workspace or Workspace.from_env())
    except ValueError:
        return None


def scale_message(width, workspace):
    if 25 <= width <= 120:
        return (
            f"Marker seen. Depth suggests about {width:.0f} mm, set to "
            f"{workspace.marker_mm:g} mm. Check Paper / Phone and measure the black edge."
        )
    return "Marker seen. Check Paper / Phone, the black edge and the table depth."


def check_table(bgr, k, depth, workspace):
    marker = locate_marker(bgr, k, depth, workspace)
    try:
        pose, rms = refine_plane(marker, depth, k, workspace)
        if workspace.pickup_fit:
            pose, stats = wide_table(pose, depth, k, workspace)
            rms = stats["rmsMm"]
        return pose, rms
    except ValueError:
        if workspace.screen_mm:
            width = desk_width_hint(marker, depth, k, workspace)
            if width is not None and abs(width - workspace.marker_mm) > 2:
                raise ValueError(scale_message(width, workspace)) from None
        raise


def base_projection(transform, k, width, height):
    """Map a normalized RGB pixel (x, y, 1) to a ray in base_link."""
    return {
        "eye": transform[:3, 3].tolist(),
        "rays": (
            transform[:3, :3] @ np.linalg.inv(k) @ np.diag([width, height, 1])
        ).tolist(),
        "pivotX": PIVOT_X,
        "pivotZ": PIVOT_Z,
    }


def draw_reference(image, k, transform, tcp=None, part=None, contact=None):
    """Reproject the shoulder pivot and the zero-pan forward direction on Mask."""
    if tcp is not None:
        point = k @ ((tcp[:3, 3] - transform[:3, 3]) @ transform[:3, :3])
        if point[2] > 0.05:
            center = np.rint(point[:2] / point[2]).astype(int)
            u, v = center
            if 0 <= u < image.shape[1] and 0 <= v < image.shape[0]:
                amber = (87, 203, 255)
                cv2.circle(image, center, 10, (20, 20, 20), 4, cv2.LINE_AA)
                cv2.circle(image, center, 10, amber, 2, cv2.LINE_AA)
                cv2.drawMarker(image, center, amber, cv2.MARKER_CROSS, 14, 1)
                label = "Fixed pad"
                if contact is not None:
                    label += f"  |  Rim ~{round(1000 * np.linalg.norm(contact - tcp[:3, 3]))} mm"
                elif part is not None:
                    from .grasp_check import nearest_mm

                    label += f"  |  Part {nearest_mm(part, tcp)} mm"
                x = max(5, min(u + 13, image.shape[1] - 248))
                y = max(20, v - 16)
                cv2.putText(
                    image,
                    label,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (20, 20, 20),
                    4,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    image,
                    label,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    amber,
                    2,
                    cv2.LINE_AA,
                )
    base = np.array([[PIVOT_X, 0, PIVOT_Z], [PIVOT_X + 0.085, 0, PIVOT_Z]])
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
    return Targets().segment(
        image, depth, k, transform, (workspace or Workspace.from_env()).z, hues
    )


@dataclass
class Frame:
    stamp: float
    cloud: np.ndarray | None
    labels: list
    images: FrameImages | dict
    color: np.ndarray
    calibrated: bool
    alignment: str = ""
    rms: float | None = None
    generation: int = 0
    angle: float | None = None
    reach: list | None = None
    picks: tuple = (None, None)
    issues: dict | None = None
    stable: bool = False
    projection: dict | None = None
    tracking: str = "missing"
    estimate: np.ndarray | None = None
    lock_data: tuple | None = None
    reference: FixedCamera | None = None
    bottle: dict | None = None
    can: dict | None = None
    quality: dict | None = None
    provisional: np.ndarray | None = None
    stack: dict | None = None


@dataclass(frozen=True)
class Registration:
    """A synchronized, registered RGB-D pair before object segmentation."""

    stamp: float
    generation: int
    picks: tuple
    projection: dict
    rms: float


class Camera:
    def __init__(self):
        self.request = (0, Workspace.from_env())
        self.error = "Connecting to Gemini 2"
        self.frame = None
        self.registration = None
        self.incoming = None
        self.close_event = threading.Event()
        self.updates = FrameSignal()
        self.picks = (None, None)
        self.gripper = None
        self.stack_carry = None
        self.bottle_carry = None
        self.fixed = None
        self.thread = threading.Thread(target=self.run, name="Orbbec", daemon=True)

    def configure(self, workspace):
        self.fixed = None
        self.registration = None
        self.request = (self.request[0] + 1, workspace)
        self.frame = None

    def lock_reference(self, target):
        if target == "lock" and self.fixed is None:
            f = self.current()
            if f is None or not f.calibrated or f.lock_data is None:
                raise ValueError("Show a steady marker and verify the base first.")
            pose, depth, k, floor = f.lock_data
            self.fixed = FixedCamera(pose, f.rms, f.color, depth, k, floor)
        elif target == "unlock" and self.fixed is not None:
            self.configure(self.request[1])
        else:
            raise ValueError("Check the current lock state.")
        self.frame = None

    def current(self):
        f = self.frame
        return (
            f
            if f
            and f.generation == self.request[0]
            and f.reference is self.fixed
            and f.picks == self.picks
            and time.perf_counter() - f.stamp < 0.5
            else None
        )

    def pick(self, target, x=None, y=None, outline=None, *, height=0):
        f = self.current()
        if target == "standard":
            self.picks = (None, None)
            self.frame = None
            return
        if f is None or target not in ("block", "tray", "bottle", "can", "rim", "stack"):
            raise ValueError("Select the object or tray on the live RGB image.")
        picks = list(self.picks)
        if picks[0] and picks[0].stack_mm is not None:
            picks = [None, None]
        if target == "stack":
            if type(height) not in (int, float) or not 0 <= height <= 40:
                raise ValueError("Enter the support height in millimetres, from 0 to 40.")
            picks = [Pick(0, 0, None, 0, stack_mm=height), None]
        elif target == "bottle":
            picks[0] = Pick.bottle(f.color, x, y)
        elif target == "rim":
            picks[0] = Pick.rim(f.color, x, y)
        elif target == "can":
            picks[0] = Pick.can(f.color, x, y)
        else:
            picks[("block", "tray").index(target)] = (
                Pick.trace(f.color, outline)
                if outline is not None
                else Pick.sample(f.color, x, y)
            )
        self.picks = tuple(picks)
        self.frame = None

    def run(self):
        import pyorbbecsdk as ob

        cv2.setNumThreads(3)
        while not self.close_event.is_set():
            try:
                self.stream(ob)
            except Exception as exc:
                logger.debug("Camera stream interrupted", exc_info=True)
                self.error = "Orbbec unavailable · " + str(exc)[:150]
                fixed = self.fixed
                if fixed is not None:
                    fixed.failed = True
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
        # At 30 Hz a slow fit must not leave multiple old images queued.
        # Snapshot the measured wrist at arrival, before alignment/decoding.
        pairs = LatestPair()
        self.incoming = pairs
        pipe.start(cfg, lambda frames: pairs.put(frames, self.gripper))
        generation = -1
        tracker = Tracker()
        targets = None
        visible_since = None
        reach = None
        last_reach = -10.0
        checked = 0.0
        try:
            last = time.perf_counter()
            while not self.close_event.is_set():
                if time.perf_counter() - last > 3:
                    raise ValueError("No synchronized RGB-D frames")
                pair = pairs.get()
                if pair is None:
                    continue
                received, frames, sample = pair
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
                # The SDK owns the buffer. Copy the compressed bytes before
                # the next acquisition so the HTTP reader can reuse them.
                jpeg = bytes(c.get_data())
                bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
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
                    targets = None
                    checked = -10
                    last_reach = -10.0
                fixed = self.fixed
                if last - checked > 0.25:
                    checked = last
                    try:
                        pose, rms = check_table(bgr, k, depth, workspace)
                        tracker.update(last, pose, rms)
                    except ValueError as exc:
                        tracker.update(last, reason=str(exc))
                    if fixed is not None:
                        fixed.check(bgr, depth)
                if fixed is not None:
                    transform = None if fixed.failed else fixed.pose
                    message = fixed.status(tracker.pose)
                    rms = None if fixed.failed else fixed.rms
                else:
                    transform, message, rms = tracker.pose, tracker.message, tracker.rms
                picks = self.picks
                # A moving, previously checked segment only needs camera
                # registration. CAD fitting can finish on its own clock.
                projection = (
                    base_projection(transform, k, bgr.shape[1], bgr.shape[0])
                    if transform is not None else None
                )
                self.registration = (
                    Registration(last, generation, picks, projection, rms)
                    if projection is not None and fixed is None and rms is not None
                    and tracker.seen == checked and last - tracker.seen < 0.32
                    else None
                )
                if targets is None or targets.picks is not picks:
                    targets = Targets(picks, previous=targets)
                    last_reach = -10.0
                    visible_since = None
                grip = sample[1:3] if sample and abs(last - sample[0]) <= 0.075 else None
                object_depth = depth
                if grip and len(sample) == 4 and transform is not None and workspace.model_offsets:
                    object_depth = without_jaws(
                        depth, projection,
                        grip[0], sample[3])
                bottle_carry = self.bottle_carry
                mask, cloud, labels = targets.segment(
                    bgr, object_depth, k, transform, workspace.z, gripper=grip,
                    raw_depth=depth, stack_carry=self.stack_carry, bottle_carry=bottle_carry,
                    jaw_pct=sample[3] if grip and len(sample) == 4 and workspace.model_offsets else None,
                )
                contact = (
                    getattr(targets.bottle, "contact", None)
                    if transform is not None and bottle_carry is None
                    else None
                )
                if contact is not None and grip and len(sample) == 4 and workspace.model_offsets:
                    targets.bottle.check_pads(grip[0], sample[3])
                if targets.stack is not None:
                    reach = None
                    if targets.stack["issues"] or targets.stack.get("carryMode"):
                        visible_since = None
                    elif visible_since is None:
                        visible_since = last
                elif cloud is None or targets.tracking != "visible":
                    reach = None
                    visible_since = None
                elif visible_since is None:
                    visible_since = last
                    last_reach = -10.0
                elif last - last_reach > 0.8:
                    from .simulation import reachability

                    reach = reachability(cloud, contact)
                    last_reach = last
                if transform is not None:
                    draw_reference(
                        mask,
                        k,
                        transform,
                        grip[0] if grip is not None and targets.stack is None else None,
                        cloud[:1024]
                        if cloud is not None and targets.tracking == "visible"
                        else None,
                        contact,
                    )
                self.frame = Frame(
                    last,
                    cloud,
                    labels,
                    FrameImages(jpeg, bgr, depth, mask),
                    bgr,
                    transform is not None,
                    message,
                    rms,
                    generation,
                    round(
                        float(np.rad2deg(np.arccos(np.clip(-transform[2, 2], -1, 1)))),
                        1,
                    )
                    if transform is not None
                    else None,
                    reach,
                    picks,
                    targets.issues,
                    visible_since is not None and last - visible_since >= 0.35,
                    projection,
                    targets.tracking,
                    targets.estimate,
                    (transform, depth, k, workspace.z)
                    if fixed is None
                    and transform is not None
                    and tracker.seen == checked
                    and last - tracker.seen < 0.32
                    else None,
                    fixed,
                    targets.bottle.report() if targets.bottle and transform is not None and bottle_carry is None else None,
                    targets.can.report() if targets.can else None,
                    {
                        **targets.quality,
                        "skipped": pairs.skipped,
                        "processingMs": round((time.perf_counter() - last) * 1000),
                        "armLagMs": round((last - sample[0]) * 1000) if sample else None,
                        "rgbDepthMs": round((c.get_timestamp_us() - d.get_timestamp_us()) / 1000, 1),
                    },
                    targets.provisional,
                    targets.stack,
                )
                self.error = ""
                self.updates.notify()
        finally:
            self.incoming = None
            self.registration = None
            pipe.stop()

    def close(self):
        self.close_event.set()
        self.updates.notify()
        if self.thread.is_alive():
            self.thread.join(2)
