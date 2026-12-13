"""The policy worker receives only metric geometry. There is no motor interface here."""

from __future__ import annotations

import io
import json
import os
import queue
import subprocess
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from robot_control.joints import BODY
from wearable_test.retarget import Kinematics

BASE = Path(__file__).resolve().parents[1]
KIN = Kinematics(BASE / "so101_sim/model/so101_new_calib.urdf")
BOUNDS = np.array([KIN.limits[j] for j in BODY]).T
HOME = [30, -25, 17, 60, 0, 72]
MAX_SAMPLES = 1200


@lru_cache(maxsize=4096)
def arm_geometry(angles):
    """Exact URDF transforms shared by camera, sweep and policy checks.

    The fixed pad, wrist and elbow are independent of the moving finger.
    No encoder rounding, sensor readings or collision decisions are cached.
    """
    frames = KIN.frames(dict(zip(BODY, np.deg2rad(angles), strict=True)))
    xyz, (w, x, y, z) = frames["gripper_frame_joint"]
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    t[:3, 3] = xyz
    t.setflags(write=False)
    return t, tuple(frames["wrist_flex"][0]), tuple(frames["elbow_flex"][0])


def tool(pose):
    """Pose is five URDF angles in degrees and a 0-100 opening. World = base_link."""
    return arm_geometry(tuple(pose[:5]))[0].copy()


@dataclass
class Observation:
    pose: list[float]
    cloud: np.ndarray
    opened: bool
    stamp: float
    estimated: bool = False

    def __post_init__(self):
        if (
            self.cloud.shape != (2048, 3)
            or not np.isfinite(self.cloud).all()
            or len(self.pose) != 6
            or not np.isfinite(self.pose).all()
            or not np.isfinite(self.stamp)
        ):
            raise ValueError("Invalid camera or joint sample")


def validate_samples(samples):
    if len(samples) < 10:
        raise ValueError("Show the whole movement for at least one second.")
    if len(samples) > MAX_SAMPLES or samples[0].estimated or samples[-1].estimated:
        raise ValueError("Incomplete or oversized demonstration.")
    gaps = np.diff([s.stamp for s in samples])
    if (gaps <= 0).any() or (gaps > 0.5).any():
        raise ValueError("Interrupted example. Try again with both objects visible.")


def batch(samples, current):
    validate_samples(samples)
    return dict(
        poses=np.stack([tool(s.pose) for s in samples]),
        clouds=np.stack([s.cloud for s in samples]).astype(np.float32),
        grips=np.array([s.opened for s in samples], dtype=np.int8),
        scene=current.cloud,
        start=tool(current.pose),
        open=int(current.opened),
    )


def preview(initial, result):
    """Bounded 5-axis IK. Do not disguise a projection error as reachable motion."""
    seed = np.clip(np.deg2rad(initial[:5]), *BOUNDS)
    aperture = initial[5]
    frames = []
    for target, opened in zip(result["targets"], result["grips"], strict=True):
        t = np.array(target)
        if t.shape != (4, 4) or not np.isfinite(t).all():
            raise ValueError("Invalid target")

        def residual(q):
            actual = tool(np.rad2deg(q))
            angle = Rotation.from_matrix(t[:3, :3].T @ actual[:3, :3]).as_rotvec()
            return np.r_[actual[:3, 3] - t[:3, 3], 0.035 * angle, 0.002 * (q - seed)]

        fit = least_squares(residual, seed, bounds=BOUNDS, max_nfev=50)
        mm = float(np.linalg.norm(fit.fun[:3]) * 1000)
        deg = float(np.rad2deg(np.linalg.norm(fit.fun[3:6]) / 0.035))
        ok = bool(fit.success and mm < 8 and deg < 12)
        if ok:
            seed = fit.x
            aperture = 100 if opened else 0
        frames.append(
            dict(
                pose=[*np.rad2deg(seed), aperture],
                xyz=t[:3, 3].tolist(),
                reachable=ok,
                mm=round(mm, 1),
                degrees=round(deg, 1),
            )
        )
    if not frames:
        raise ValueError("Empty prediction")
    return dict(start=initial, frames=frames)


class Policy:
    """One warm local WSL process. Its stdout is a private reply channel."""

    def __init__(self):
        self.ready = False
        self.message = "Loading checkpoint"
        self.proc = None
        self.lock = threading.Lock()
        self.replies = queue.Queue()
        self.closed = False

    def start(self):
        (BASE / ".runtime").mkdir(exist_ok=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            with open(BASE / ".runtime/policy-worker.log", "a") as log:
                self.proc = subprocess.Popen(
                    [
                        "wsl.exe",
                        "-d",
                        os.getenv("PAUL_WSL", "Ubuntu-24.04"),
                        "--exec",
                        "/bin/bash",
                        "policy/run.sh",
                    ],
                    cwd=BASE,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if self.closed:
                    self.close()
                    return
                for raw in self.proc.stdout:
                    if not raw.startswith(b"PAUL "):
                        continue
                    msg = json.loads(raw[5:])
                    if msg.get("ready"):
                        self.ready, self.message = True, "CUDA · local"
                    else:
                        self.replies.put(msg)
        except Exception as error:
            self.message = str(error)
        finally:
            self.ready = False
            self.message = (
                "Worker offline. Check .runtime/policy-worker.log and run setup.ps1."
            )
            self.replies.put({"error": self.message})

    def _query(self, fields):
        data = io.BytesIO()
        np.savez(data, **fields)
        buf = data.getbuffer()
        self.proc.stdin.write(f"{len(buf)}\n".encode())
        self.proc.stdin.write(buf)
        self.proc.stdin.flush()
        try:
            result = self.replies.get(timeout=45)
        except queue.Empty:
            self.close()
            raise TimeoutError("Prediction timed out. Restart Damascus.") from None
        if "error" in result:
            raise ValueError(result["error"])
        return result

    def horizon(self, samples, current, cancel):
        """One real observation, one action chunk. Never roll the scene forward."""
        if current.estimated or cancel.is_set():
            raise ValueError("Need current measured geometry.")
        return self.infer(
            samples, current, simulated=False, floor=None, cancel=cancel, single=True
        )

    def ring_horizons(self, demos, observations, cancel):
        """One graph with one to four separate contexts, then one query per pose."""
        from .ring_inference import ring_waypoints

        if not 1 <= len(demos) <= 4 or not observations:
            raise ValueError("Select one to four ring demos.")
        if any(o.opened != observations[0].opened for o in observations):
            raise ValueError("Separate pickup and placement queries.")
        fields = {"demo_count": len(demos)}
        for i, samples in enumerate(demos):
            data = batch(samples, observations[0])
            indices = ring_waypoints(samples, data["poses"], observations[0].opened)
            for name in ("poses", "clouds", "grips"):
                values = data[name]
                fields[f"d{i}_{name}"] = values[indices] if indices else values
        with self.lock:
            if not self.ready:
                raise ValueError(self.message)
            results = []
            try:
                for obs in observations:
                    if cancel.is_set():
                        raise ValueError("Ring prediction canceled.")
                    fields.update(start=tool(obs.pose), scene=obs.cloud, open=int(obs.opened))
                    results.append(self._query(fields))
                    fields.clear()
                return results
            finally:
                if self.ready:
                    self.proc.stdin.write(b"0\n")
                    self.proc.stdin.flush()

    def infer(
        self,
        samples,
        current,
        *,
        simulated,
        floor,
        cancel=None,
        progress=None,
        single=False,
        proposal=False,
    ):
        from .conditioning import waypoints
        from .rollout import rollout

        with self.lock:
            if not self.ready:
                raise ValueError(self.message)
            fields = batch(samples, current)
            indices = None if simulated else waypoints(samples, fields["poses"])
            if indices:
                for name in ("poses", "clouds", "grips"):
                    fields[name] = fields[name][indices]

            def query(start, scene, opened):
                fields.update(start=start, scene=scene, open=int(opened))
                result = self._query(fields)
                fields.clear()  # Further queries only need the new observation.
                return result

            try:
                if single:
                    if cancel.is_set():
                        raise ValueError("Live query canceled.")
                    return self._query(fields)
                result = rollout(
                    samples,
                    current,
                    query,
                    simulated=simulated,
                    floor=floor,
                    cancel=cancel,
                    progress=progress,
                    proposal=proposal,
                )
                if indices:
                    result["waypoints"] = indices
                return result
            finally:
                if self.ready:
                    self.proc.stdin.write(b"0\n")
                    self.proc.stdin.flush()

    def close(self):
        self.closed = True
        self.ready = False
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
