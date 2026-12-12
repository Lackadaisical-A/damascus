"""Explicit CUDA integration check via the same process boundary as the server."""

import time
from damascus.policy import Policy
from damascus.simulation import observe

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
        demo = [observe(i / 10) for i in range(96)]
        out = p.infer(demo, demo[0])
        print(out, flush=True)
        assert len(out["frames"]) == 8
    finally:
        p.close()
