import time
from types import SimpleNamespace
from damascus import rig
from tests.test_follower import Centered
from wearable_test.configuration import load_model
from damascus.simulation import observe


def test_real_adapter_with_generated_imus_and_depth(tmp_path, monkeypatch):
    monkeypatch.setattr(rig, "CACHE", tmp_path)
    monkeypatch.setattr(rig, "MOUNTS", tmp_path / "mounts.json")
    r = rig.Rig()
    r.hub = Centered()
    r.robot.bind_hub(r.hub)
    try:
        for pose in ("A", "B"):
            r.hub.pose = pose
            r.begin_capture()
            for _ in range(30):
                r.poll()
            assert r.complete(pose.lower()) == (pose == "B")
        assert not r.at_reference()
        r.hub.pose = "A"
        r.poll()
        assert r.at_reference()
        # Reopen a mounting without restoring the previous world heading.
        model, _ = load_model(tmp_path / "config.json", rig.MOUNTS)
        assert model.mounts and not model.calibrated
        t = time.perf_counter()
        example = observe(1)
        r.frame = SimpleNamespace(stamp=t, cloud=example.cloud, calibrated=True)
        r.history.append((t - 0.20, example.pose, True))
        assert r.observe() is None
        r.history.append((t - 0.015, example.pose, True))
        assert r.observe().stamp == t
        assert not r.started
    finally:
        r.close()
