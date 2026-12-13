"""A process in WSL with only geometry in and preview transforms out."""

import os
import sys
import io
import json
import hashlib
import traceback
from pathlib import Path

import numpy as np

ROOT = Path.home() / ".local/share/damascus/ip"
SHA = "119fa871091c7082b98d8a795dd80eca38295c4b7ab454e1f88549194bd4a4a5"
DIFFUSION_STEPS = 4
WAYPOINTS = 10


def load():
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    path = ROOT / "checkpoints/model.pt"
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
        if digest.hexdigest() != SHA:
            raise RuntimeError("Invalid checkpoint. Run setup.ps1 again.")
    import torch
    from instant_policy import GraphDiffusion

    if not torch.cuda.is_available():
        raise RuntimeError("Instant Policy requires CUDA in WSL on this machine.")
    torch.set_num_threads(2)
    model = GraphDiffusion.load_from_checkpoint(
        str(path), device="cuda", strict=True, map_location="cuda"
    )
    model.set_num_demos(1)
    model.set_num_diffusion_steps(DIFFUSION_STEPS)
    model.eval()
    return model


def condition(data):
    from instant_policy import sample_to_cond_demo

    poses, clouds, grips = data["poses"], data["clouds"], data["grips"]
    if not (10 <= len(poses) == len(clouds) == len(grips) <= 1200):
        raise ValueError("Need at least ten synchronized observations")
    if not all(np.isfinite(data[k]).all() for k in data):
        raise ValueError("Non-finite inputs")
    sample = dict(
        T_w_es=list(poses), pcds=list(clouds), grips=grips.astype(int).tolist()
    )
    demo = sample_to_cond_demo(sample, WAYPOINTS)
    if len(demo["obs"]) != WAYPOINTS:
        raise ValueError("Could not extract ten waypoints")
    return demo


def predict(model, data, demo):
    import torch
    from utils import subsample_pcd, transform_pcd

    if demo is None:
        raise ValueError("Missing demonstration")
    if not all(np.isfinite(data[k]).all() for k in ("start", "scene", "open")):
        raise ValueError("Non-finite scene")
    start = data["start"]
    obs = transform_pcd(subsample_pcd(data["scene"]), np.linalg.inv(start))
    live = dict(obs=[obs], grips=[int(data["open"])], T_w_es=[start])
    demos = demo if isinstance(demo, list) else [demo]
    model.set_num_demos(len(demos))
    with torch.no_grad():
        actions, grip = model.predict_actions(dict(demos=demos, live=live))
    a = np.asarray(actions)
    g = np.asarray(grip).reshape(-1)
    if (
        a.shape != (len(g), 4, 4)
        or len(g) == 0
        or not np.isfinite(a).all()
        or not np.isfinite(g).all()
    ):
        raise ValueError("Invalid model result")
    # Every transform is relative to the same observation, not the last prediction.
    return dict(targets=(start @ a).tolist(), grips=(g > 0).astype(int).tolist())


def fixture():
    rng = np.random.default_rng(12)
    path = np.tile(np.eye(4), (42, 1, 1))
    path[:, :3, 3] = np.array([0.22, 0, 0.13])
    path[:, 0, 3] += np.linspace(0, 0.12, len(path))
    pts = rng.uniform([0.22, -0.06, 0.0], [0.32, 0.06, 0.04], (len(path), 2048, 3))
    return dict(
        poses=path,
        clouds=pts,
        grips=np.r_[np.ones(14), np.zeros(14), np.ones(14)],
        start=path[0],
        scene=pts[0],
        open=1,
    )


def emit(value):
    print("PAUL " + json.dumps(value, allow_nan=False), flush=True)


if __name__ == "__main__":
    model = load()
    if "--check" in sys.argv:
        import torch

        data = fixture()
        out = predict(model, data, condition(data))
        print(
            "Instant Policy OK",
            torch.cuda.get_device_name(),
            len(out["targets"]),
            "poses, peak",
            round(torch.cuda.max_memory_allocated() / 2**20),
            "MiB",
        )
    else:
        emit(dict(ready=True))
        # One serialized rollout per client. Reuse the ten context waypoints
        # between queries, then discard them on a zero-length message.
        demo = None
        while size := sys.stdin.buffer.readline():
            try:
                length = int(size)
                if length == 0:
                    demo = None
                    continue
                if not 0 < length < 100_000_000:
                    break
                with np.load(
                    io.BytesIO(sys.stdin.buffer.read(length)), allow_pickle=False
                ) as data:
                    if "demo_count" in data:
                        demo = None
                        count = int(data["demo_count"].item())
                        if not 1 <= count <= 4:
                            raise ValueError("Expected one to four demonstrations.")
                        demo = [
                            condition({k: data[f"d{i}_{k}"] for k in ("poses", "clouds", "grips")})
                            for i in range(count)
                        ]
                    elif "poses" in data:
                        demo = None
                        demo = condition(data)
                    emit(predict(model, data, demo))
            except Exception as exc:
                demo = None
                traceback.print_exc()
                emit(dict(error=str(exc) or type(exc).__name__))
