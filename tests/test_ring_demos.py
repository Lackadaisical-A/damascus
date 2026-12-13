from types import SimpleNamespace

import numpy as np
import pytest

from damascus.ring_demos import RingDemos, RingTake
from damascus.stack_plan import StackLayout
from damascus.stack_policy import virtual_demo
from tests.test_transfer import station


def frame_for(scene):
    return SimpleNamespace(
        stack={"ring": scene.ring, "peg": scene.peg, "issues": []},
        calibrated=True,
        stamp=0,
        stable=True,
    )


def test_paul_click_records_occluded_ring_and_advances_slot(tmp_path):
    s, _ = station()
    s.transfer = None
    s.ring_demos = RingDemos(tmp_path)
    rig = s.rig
    scene = StackLayout.example(s.workspace.z)
    rig.frame = frame_for(scene)
    rig.camera.picks = (SimpleNamespace(stack_mm=0), None)
    rig.missing.return_value = []
    rig.fresh = True
    rig.at_reference.return_value = rig.aligned.return_value = True
    rig.centered = True
    s.hand = rig.hand = True
    try:
        s.command("click")
        assert s.phase == "preparing" and not s.hand
        s.last_heartbeat = s.now + 1.6
        s.tick(s.last_heartbeat)
        assert s.phase == "ready"
        s.command("ring_button")
        assert s.phase == "capture" and s.ring_take.slot == 1
        s.set("aligning", "")
        s.tick(s.now + 0.2)
        assert s.phase == "teaching"
        for obs in virtual_demo(scene.floor):
            rig.frame.stamp += 0.15
            rig.frame.stack.pop("ring", None)
            rig.history = [(rig.frame.stamp, obs.pose, obs.opened)]
            s.last_heartbeat = s.now + 0.15
            s.tick(s.last_heartbeat)
        s.command("click")
        assert s.phase == "idle" and s.ring_demos.slot == 2
        restored = RingDemos(tmp_path)
        record = restored.slots[1]
        assert not record["issue"] and record["count"] == 12
        assert len(restored.load([record["id"]])[0]) == 12
        rig.robot.begin_transfer.assert_not_called()
    finally:
        s.close()


def test_four_distinct_slots_and_retake(tmp_path):
    store = RingDemos(tmp_path)
    scene = StackLayout.example(-0.18)
    ids = []
    for slot in range(1, 5):
        take = RingTake(slot, frame_for(scene), scene.floor)
        for obs in virtual_demo(scene.floor):
            take.rows.append([obs.stamp, *obs.pose, *scene.ring, *scene.peg])
        ids.append(store.save(take)["id"])
    assert store.slot is None
    assert len(store.load(ids)) == 4
    assert len(store.load(ids[1::2])) == 2
    with pytest.raises(ValueError):
        store.load([ids[0], ids[0]])
    take.rows = list(np.asarray(take.rows))
    store.save(take)
    with pytest.raises(ValueError):
        store.load(ids)
    assert len(list(tmp_path.glob("*.npz"))) == 5
