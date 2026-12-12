"""Explicit CUDA integration check via the same process boundary as the server."""

import time
from damascus.policy import Policy
from damascus.simulation import observe
from damascus.workspace import Workspace

if __name__ == "__main__":
    p = Policy()
    p.start()
    try:
        deadline = time.monotonic() + 90
        while (
            not p.ready
            and p.message == "Loading checkpoint"
            and time.monotonic() < deadline
        ):
            time.sleep(0.2)
        print(p.message, flush=True)
        height = Workspace.load().height
        print(f"Testing {height} mm drop", flush=True)
        demo = [observe(i / 10, height) for i in range(96)]
        out = p.infer(demo, demo[0])
        print(out, flush=True)
        assert len(out["frames"]) == 8
    finally:
        p.close()
