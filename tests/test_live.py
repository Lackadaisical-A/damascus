import asyncio
import time
from contextlib import aclosing

import cv2
import numpy as np

from damascus.camera import Camera, Frame
from damascus.live import FrameImages, LatestPair, stream_frames


def test_slow_segmentation_only_sees_latest_pair_and_its_original_arm_reading():
    queue = LatestPair()
    for i in range(10):
        queue.put(("rgb", "depth", i), ("jaw", i))
    before_processing = time.perf_counter()
    stamp, frames, jaw = queue.get()
    assert frames == ("rgb", "depth", 9) and jaw == ("jaw", 9)
    assert stamp <= before_processing and queue.skipped == 9
    assert queue.get(0) is None
    queue.put("next", None)
    assert queue.get()[1:] == ("next", None)


def test_sensor_jpeg_is_reused_and_views_are_lazy(monkeypatch):
    color = np.full((36, 48, 3), 155, np.uint8)
    depth = np.full(color.shape[:2], 0.65, np.float32)
    mask = np.zeros_like(color)
    jpeg = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()
    calls = []
    original = cv2.imencode

    def encode(ext, img, params):
        calls.append(img.shape)
        return original(ext, img, params)

    monkeypatch.setattr(cv2, "imencode", encode)
    live = FrameImages(jpeg + bytes(24), color, depth, mask)
    assert live["rgb"] == jpeg and calls == []
    assert live["mask"] is live["mask"] and len(calls) == 1
    assert live["depth"] != live["mask"] and len(calls) == 2
    fallback = FrameImages(b"no jpeg", color, depth, mask)
    assert fallback["rgb"].startswith(b"\xff\xd8") and len(calls) == 3


def test_stream_skips_backlog_and_releases_listeners():
    async def check():
        camera = Camera()

        def send(value):
            camera.frame = Frame(
                time.perf_counter(), None, [], {"rgb": value}, None, False
            )
            camera.updates.notify()

        send(b"first")
        async with (
            aclosing(stream_frames(camera, "rgb", lambda: True)) as slow,
            aclosing(stream_frames(camera, "rgb", lambda: True)) as fast,
        ):
            assert (await anext(slow)).endswith(b"first\r\n")
            assert (await anext(fast)).endswith(b"first\r\n")
            task = asyncio.create_task(anext(fast))
            await asyncio.sleep(0)
            assert not task.done()
            await asyncio.to_thread(send, b"second")
            assert (await task).endswith(b"second\r\n")
            send(b"third")
            send(b"latest")
            newest = await anext(slow)
            assert b"X-Frame-Age-Ms:" in newest and newest.endswith(b"latest\r\n")
            assert len(camera.updates.listeners) == 2
            camera.close()
            assert await anext(fast, None) is None
        assert not camera.updates.listeners

    asyncio.run(asyncio.wait_for(check(), timeout=3))
