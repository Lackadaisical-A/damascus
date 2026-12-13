"""Latest-frame delivery from the camera thread to local HTTP viewers."""

import asyncio
import time
from contextlib import contextmanager
from threading import Condition, Lock

import cv2
import numpy as np


class LatestPair:
    """Single-slot handoff from the SDK. Timestamp before segmentation can stall."""

    def __init__(self):
        self.ready = Condition()
        self.latest = None
        self.arrived = None
        self.skipped = 0

    def put(self, frames, gripper):
        stamp = time.perf_counter()
        with self.ready:
            if self.latest is not None:
                self.skipped += 1
            self.latest = stamp, frames, gripper
            self.arrived = stamp
            self.ready.notify()

    def get(self, timeout=0.3):
        with self.ready:
            if not self.ready.wait_for(lambda: self.latest is not None, timeout):
                return None
            pair, self.latest = self.latest, None
            return pair


class FrameImages:
    """Retain camera JPEGs and encode overlays only when a viewer needs them."""

    def __init__(self, jpeg, color, depth, mask):
        self.color = color
        self.depth = depth
        self.mask = mask
        self.cache = {}
        self.lock = Lock()
        # Some MJPEG sensors omit the Huffman table or pad the buffer.
        # Use the decoded image when the packet isn't a standalone JPEG.
        end = jpeg.rfind(b"\xff\xd9")
        if jpeg.startswith(b"\xff\xd8") and end > 2 and b"\xff\xc4" in jpeg[:4096]:
            self.cache["rgb"] = jpeg[: end + 2]

    def __getitem__(self, mode):
        with self.lock:
            if mode not in self.cache:
                if mode == "depth":
                    img = cv2.applyColorMap(
                        np.clip(self.depth * 200, 0, 255).astype("uint8"),
                        cv2.COLORMAP_MAGMA,
                    )
                elif mode == "mask":
                    img = self.mask
                elif mode == "rgb":
                    img = self.color
                else:
                    raise KeyError(mode)
                self.cache[mode] = cv2.imencode(
                    ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82]
                )[1].tobytes()
            return self.cache[mode]


class FrameSignal:
    """A wakeup per viewer, never a queue of frames waiting for a slow client."""

    def __init__(self):
        self.listeners = set()
        self.lock = Lock()

    @contextmanager
    def listen(self):
        event = asyncio.Event()
        event.set()  # Serve the latest available frame on a new connection.
        listener = (asyncio.get_running_loop(), event)
        with self.lock:
            self.listeners.add(listener)
        try:
            yield event
        finally:
            with self.lock:
                self.listeners.discard(listener)

    def notify(self):
        with self.lock:
            for loop, event in tuple(self.listeners):
                try:
                    loop.call_soon_threadsafe(event.set)
                except RuntimeError:
                    self.listeners.discard((loop, event))


async def stream_frames(camera, mode, active):
    """Encode off the camera and control threads. Skip superseded frames."""
    last = None
    with camera.updates.listen() as event:
        while active() and not camera.close_event.is_set():
            await event.wait()
            event.clear()
            if not active() or camera.close_event.is_set():
                return
            frame = camera.current()
            if frame is None or frame.stamp == last:
                continue
            last = frame.stamp
            jpeg = await asyncio.to_thread(frame.images.__getitem__, mode)
            if not active() or camera.close_event.is_set():
                return
            current = camera.current()
            if (
                current is None
                or current.generation != frame.generation
                or current.picks != frame.picks
                or current.reference is not frame.reference
            ):
                continue
            # This measures host receipt to HTTP send, excluding camera exposure,
            # USB transfer and browser display. It isn't glass-to-glass latency.
            age = (time.perf_counter() - frame.stamp) * 1000
            if age >= 500:
                continue
            yield (
                b"--paul\r\nContent-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpeg)}\r\nX-Frame-Age-Ms: {age:.1f}\r\n\r\n".encode()
                + jpeg
                + b"\r\n"
            )
