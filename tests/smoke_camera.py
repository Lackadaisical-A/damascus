"""Local camera test. Does not display or retain images."""

from damascus.camera import Camera
import time

if __name__ == "__main__":
    camera = Camera()
    camera.thread.start()
    try:
        deadline = time.monotonic() + 12
        stamps = []
        while len(stamps) < 20 and time.monotonic() < deadline:
            f = camera.current()
            if f and (not stamps or stamps[-1] != f.stamp):
                assert all(
                    f.images[k].startswith(b"\xff\xd8")
                    for k in ("rgb", "depth", "mask")
                )
                stamps.append(f.stamp)
            time.sleep(0.01)
        assert len(stamps) == 20, camera.error
        print(
            "RGB, depth, mask OK",
            f.color.shape,
            round(19 / (stamps[-1] - stamps[0]), 1),
            "fps",
        )
    finally:
        camera.close()
