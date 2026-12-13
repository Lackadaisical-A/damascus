from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from damascus.conditioning import cycle, waypoints
from damascus.grasp_check import audit_demo
from damascus.policy import Policy, batch
from damascus.recovery import completed, forecast, reconstruct
from damascus.simulation import layout, observe
from damascus.skills import Skills
from damascus.workspace import Workspace

HEIGHT = 180.98
FLOOR = layout(HEIGHT)[3]


def lost_track():
    # Sample a known transfer like the camera, then lose the part on approach.
    samples = []
    for i in range(96):
        obs = observe(i / 10, HEIGHT)
        obs.cloud = np.vstack([obs.cloud[:800], obs.cloud[:224], obs.cloud[800:1824]])
        if i < 4:
            obs.opened = False
            obs.pose[-1] = 15
        if i >= 21:
            obs.cloud[:1024] += [0, 0, 0.11]
        samples.append(obs)
    return samples


def save_lost(store):
    return store.save(
        lost_track(),
        source="hand",
        workspace=Workspace(HEIGHT),
        floor=FLOOR,
        duration=9.5,
    )


def test_recovery_is_an_independent_skill_with_provenance(tmp_path):
    store = Skills(tmp_path)
    key = save_lost(store)
    before = [p.read_bytes() for p in sorted(store.folder(key).iterdir())]
    new = store.recover(key)
    fresh = Skills(tmp_path)
    _, raw = fresh.load(key)
    meta, samples = fresh.load(new)
    details = meta["recovery"]
    first = details["firstIndex"]
    assert new != key and details["sourceId"] == key
    assert details["modeledCount"] == len(samples) - 1
    assert details["originalGapMm"] > 50
    assert samples[0].opened and samples[-1].opened and first >= 4
    assert audit_demo(samples)["problem"] == ""
    assert [p.read_bytes() for p in sorted(store.folder(key).iterdir())] == before
    for a, b in zip(raw[first:], samples, strict=True):
        assert b.pose == a.pose and b.opened == a.opened
        assert b.stamp == pytest.approx(a.stamp - raw[first].stamp)
        np.testing.assert_array_equal(b.cloud[1024:], a.cloud[1024:])
    np.testing.assert_array_equal(samples[0].cloud, raw[first].cloud)
    _, close, release = cycle(samples)
    np.testing.assert_array_equal(samples[close].cloud[:1024], samples[0].cloud[:1024])
    assert (
        np.linalg.norm(
            np.median(samples[release].cloud[:1024] - samples[0].cloud[:1024], axis=0)
        )
        > 0.1
    )
    with pytest.raises(ValueError, match="original"):
        store.recover(new)


@pytest.mark.parametrize(
    "fault",
    [
        "no_close",
        "hidden",
        "wrong_part",
        "already_valid",
        "no_lift",
        "off_tray",
        "moving_tray",
    ],
)
def test_recovery_refuses_unsupported_assumptions(fault):
    raw = lost_track()
    first, close, release = cycle(raw)
    if fault == "no_close":
        for s in raw:
            s.opened = True
    elif fault == "hidden":
        raw[close].estimated = True
    elif fault == "wrong_part":
        for s in raw[first : first + 4]:
            s.cloud[:1024, 0] += 0.15
    elif fault == "already_valid":
        raw[close].cloud = raw[first].cloud.copy()
    elif fault == "no_lift":
        for s in raw[close:release]:
            s.pose = raw[close].pose.copy()
    elif fault == "off_tray":
        for s in raw:
            s.cloud[1024:, 1] += 0.30
    else:
        for s in raw[close:]:
            s.cloud[1024:, 1] -= 0.08
    with pytest.raises(ValueError):
        reconstruct(raw, FLOOR)


def test_model_receives_the_same_ten_aligned_rows_and_keeps_live_start():
    samples, info = reconstruct(lost_track(), FLOOR)
    start = replace(samples[0], cloud=samples[0].cloud + [0, 0.01, 0])
    data = batch(samples, start)
    indices = info["waypoints"]
    assert len(indices) == len(set(indices)) == 10 and indices == sorted(indices)
    assert data["grips"][indices].tolist() == [1] * 4 + [0] * 4 + [1] * 2
    worker = Policy()
    worker.proc = Mock()
    worker.ready = True
    seen = []

    def query(fields):
        seen.append(dict(fields))
        return {"targets": [fields["start"]], "grips": [1]}

    worker._query = query
    result = worker.infer(samples, start, simulated=False, floor=FLOOR)
    assert result["waypoints"] == indices
    for name in ("poses", "grips", "clouds"):
        np.testing.assert_array_equal(seen[0][name], data[name][indices])
    np.testing.assert_array_equal(seen[0]["scene"], start.cloud)
    assert all("poses" not in f for f in seen[1:])
    assert worker.proc.stdin.write.call_count == 1
    assert waypoints(samples[:10], data["poses"][:10]) is None
    seen.clear()
    worker.infer(samples, start, simulated=True, floor=FLOOR)
    assert len(seen[0]["poses"]) == len(samples)


def result(reason):
    return {
        "start": [0] * 6,
        "reason": reason,
        "picked": True,
        "misses": 0,
        "frames": [
            {"xyz": [0] * 3, "pose": [0] * 6, "holding": h, "reachable": True}
            for h in (True, False)
        ],
    }


def test_diffusion_retries_are_bounded_and_never_invent_a_success():
    policy = Mock()
    raw = lost_track()
    cancel = Event()
    policy.infer.side_effect = [result("released"), result("over_tray")]
    out = forecast(policy, raw, raw[0], FLOOR, cancel)
    assert out["attempts"] == ["released", "over_tray"] and completed(out)
    policy.infer.side_effect = [result("missed") for _ in range(3)]
    out = forecast(policy, raw, raw[0], FLOOR, cancel)
    assert not completed(out) and out["attempts"] == ["missed"] * 3
    cancel.set()
    with pytest.raises(CancelledError):
        forecast(policy, raw, raw[0], FLOOR, cancel)
    assert policy.infer.call_count == 5
