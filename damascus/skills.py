"""Local, versioned teaching examples. The pretrained checkpoint stays shared in WSL."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import uuid
from zipfile import ZipFile, BadZipFile

import numpy as np

from policy.worker import SHA, DIFFUSION_STEPS, WAYPOINTS
from .policy import Observation, MAX_SAMPLES, validate_samples
from .workspace import Workspace
from .grasp_check import hand_states

MODEL = dict(
    name="Instant Policy",
    sha256=SHA,
    diffusionSteps=DIFFUSION_STEPS,
    waypoints=WAYPOINTS,
)


def _write(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())


def _replace(path, data):
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        _write(tmp, data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def clean_title(title):
    title = " ".join(title.split())
    if not 1 <= len(title) <= 64 or not title.isprintable():
        raise ValueError("Use a name between 1 and 64 characters.")
    return title


class Skills:
    def __init__(self, root: Path):
        self.root = root

    def folder(self, key):
        if not re.fullmatch("[0-9a-f]{32}", key):
            raise FileNotFoundError("Unknown skill")
        path = self.root / key
        if path.is_symlink() or path.is_junction():
            raise FileNotFoundError("Unknown skill")
        return path

    def save(
        self,
        samples,
        *,
        source,
        workspace,
        floor,
        duration,
        title="Block to tray",
        recovery=None,
    ):
        validate_samples(samples)
        if source not in ("simulation", "hand", "paul"):
            raise ValueError("Unknown demonstration source.")
        key = uuid.uuid4().hex
        meta = dict(
            version=1,
            id=key,
            title=clean_title(title),
            source=source,
            created=datetime.now(timezone.utc).isoformat(),
            duration=duration,
            count=len(samples),
            estimated=sum(bool(s.estimated) for s in samples),
            workspace=asdict(workspace),
            floor=floor,
            model=MODEL,
        )
        if recovery:
            meta["recovery"] = recovery
        self.root.mkdir(parents=True, exist_ok=True)
        # The directory becomes visible only after both files are durable.
        with TemporaryDirectory(dir=self.root, prefix=".writing-") as temp:
            path = Path(temp)
            with (path / "demo.npz").open("wb") as f:
                np.savez_compressed(
                    f,
                    pose=np.array([s.pose for s in samples], dtype=np.float64),
                    cloud=np.stack([s.cloud for s in samples]).astype(
                        np.float32, copy=False
                    ),
                    time=np.array([s.stamp - samples[0].stamp for s in samples]),
                    opened=np.array([s.opened for s in samples], dtype=bool),
                    estimated=np.array([s.estimated for s in samples], dtype=bool),
                )
                f.flush()
                os.fsync(f.fileno())
            _write(path / "skill.json", meta)
            path.rename(self.folder(key))
        return key

    def recover(self, key, title=None):
        """Create an independent copy, including enough data to run after a restart."""
        from .recovery import reconstruct

        meta, samples = self.load(key)
        if (
            meta["source"] == "simulation"
            or meta.get("recovery")
            or not meta["compatible"]
        ):
            raise ValueError("Select an original physical demo made with this policy.")
        demo, details = reconstruct(samples, meta["floor"])
        return self.save(
            demo,
            title=title or ("Recovered · " + meta["title"])[:64],
            source=meta["source"],
            workspace=Workspace(**meta["workspace"]),
            floor=meta["floor"],
            duration=demo[-1].stamp - demo[0].stamp,
            recovery={"sourceId": key, **details},
        )

    def _metadata(self, key):
        path = self.folder(key)
        meta = json.loads((path / "skill.json").read_text(encoding="utf-8"))
        if (
            not isinstance(meta, dict)
            or meta["version"] != 1
            or meta["id"] != key
            or meta["source"] not in ("simulation", "hand", "paul")
            or type(meta["count"]) is not int
            or not 0 <= meta["count"] <= MAX_SAMPLES
            or not np.isfinite([meta["floor"], meta["duration"]]).all()
            or not isinstance(meta["created"], str)
            or not isinstance(meta["model"]["name"], str)
            or not isinstance(meta["model"]["sha256"], str)
        ):
            raise ValueError("Invalid skill metadata.")
        if "recovery" in meta:
            r = meta["recovery"]
            if (
                not isinstance(r, dict)
                or r["version"] != 1
                or meta["source"] == "simulation"
                or not re.fullmatch("[0-9a-f]{32}", r["sourceId"])
                or r["sourceId"] == key
                or r["modeledCount"] != meta["count"] - 1
                or not isinstance(r["waypoints"], list)
                or len(r["waypoints"]) != WAYPOINTS
                or any(
                    type(i) is not int or not 0 <= i < meta["count"]
                    for i in r["waypoints"]
                )
                or sorted(set(r["waypoints"])) != r["waypoints"]
            ):
                raise ValueError("Invalid recovery details.")
        datetime.fromisoformat(meta["created"])
        clean_title(meta["title"])
        Workspace(**meta["workspace"])
        return meta

    def describe(self, key):
        meta = self._metadata(key)
        path = self.folder(key)
        return dict(
            **meta,
            hasDemo=(path / "demo.npz").is_file(),
            hasPolicy=(path / "policy.json").is_file(),
            compatible=meta["model"] == MODEL,
        )

    def catalog(self):
        skills = []
        skipped = 0
        if self.root.is_dir():
            for path in self.root.iterdir():
                if not re.fullmatch("[0-9a-f]{32}", path.name):
                    continue
                try:
                    skills.append(self.describe(path.name))
                except (OSError, ValueError, TypeError, KeyError, AttributeError):
                    skipped += 1
        return dict(
            skills=sorted(skills, key=lambda s: s["created"], reverse=True),
            skipped=skipped,
        )

    def rename(self, key, title):
        meta = self._metadata(key)
        meta["title"] = clean_title(title)
        _replace(self.folder(key) / "skill.json", meta)
        return self.describe(key)

    def load(self, key):
        meta = self.describe(key)
        if not meta["hasDemo"]:
            raise ValueError("Only a preview is available for this take.")
        path = self.folder(key) / "demo.npz"
        n = meta["count"]
        try:
            with ZipFile(path) as bundle:
                if sum(f.file_size for f in bundle.infolist()) > 32 * 1024 * 1024:
                    raise ValueError("Oversized recording.")
            with np.load(path, allow_pickle=False) as data:
                pose, cloud, times, opened, estimated = (
                    data[k] for k in ("pose", "cloud", "time", "opened", "estimated")
                )
            if (
                pose.shape != (n, 6)
                or cloud.shape != (n, 2048, 3)
                or times.shape != (n,)
                or opened.shape != (n,)
                or estimated.shape != (n,)
                or not (opened.dtype == estimated.dtype == np.bool_)
            ):
                raise ValueError("Invalid sample layout.")
            samples = [
                Observation(
                    pose[i].tolist(),
                    cloud[i],
                    bool(opened[i]),
                    float(times[i]),
                    bool(estimated[i]),
                )
                for i in range(n)
            ]
            validate_samples(samples)
        except (BadZipFile, KeyError, TypeError, EOFError, ValueError) as exc:
            raise ValueError("This saved demonstration is damaged.") from exc
        # Read old hand recordings using their measured apertures. Leave the
        # original archive byte-for-byte intact.
        return meta, hand_states(samples) if meta["source"] == "hand" else samples

    def save_policy(self, key, preview):
        self._metadata(key)
        _replace(self.folder(key) / "policy.json", preview)

    def prediction(self, key):
        self._metadata(key)
        result = json.loads(
            (self.folder(key) / "policy.json").read_text(encoding="utf-8")
        )
        if not result["frames"] or len(result["start"]) != 6:
            raise ValueError("Invalid preview.")
        for frame in result["frames"]:
            if (
                len(frame["pose"]) != 6
                or len(frame["xyz"]) != 3
                or not np.isfinite(frame["pose"] + frame["xyz"]).all()
            ):
                raise ValueError("Invalid preview.")
        return result
