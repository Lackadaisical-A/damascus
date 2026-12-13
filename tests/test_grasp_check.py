from dataclasses import replace

import numpy as np
import pytest

from damascus.grasp_check import audit_demo, hand_preview, hand_states, live_opening
from damascus.policy import tool, batch
from damascus.rollout import rollout, teaching
from damascus.simulation import observe, layout
from damascus.skills import Skills
from damascus.workspace import Workspace


def narrow_hand():
    result = []
    for i in range(96):
        s = observe(i / 10, 184.15)
        s.cloud = np.vstack([s.cloud[:800], s.cloud[:224], s.cloud[800:1824]])
        s.pose[-1] = 24 if s.opened else 5
        s.opened = False
        result.append(s)
    return result


def test_hand_recovers_subthreshold_jaws_without_rewriting_history(tmp_path):
    demo = narrow_hand()
    demo[3].pose[-1] = 4
    store = Skills(tmp_path)
    key = store.save(
        demo,
        source="hand",
        workspace=Workspace(184.15),
        floor=layout(184.15)[3],
        duration=9.5,
    )
    archive = store.folder(key) / "demo.npz"
    original = archive.read_bytes()
    _, fixed = store.load(key)
    assert fixed[3].opened and not fixed[40].opened and fixed[-1].opened
    assert hand_states(fixed) is fixed
    assert not any(s.opened for s in demo)
    assert archive.read_bytes() == original
    current = live_opening(fixed, demo[1])
    assert current.opened and not demo[1].opened
    assert live_opening(fixed, demo[40]) is demo[40]
    fields = batch(fixed, current)
    assert fields["open"] and np.abs(np.diff(fields["grips"])).sum() == 2
    for s, f in zip(demo, fixed, strict=True):
        assert f.pose == s.pose and f.stamp == s.stamp
        np.testing.assert_array_equal(f.cloud, s.cloud)
    check = teaching(fixed, False)["check"]
    assert check["problem"] == "" and check["transitions"] == 2
    assert 0 < check["closeTime"] < check["releaseTime"] < 9.5


def test_inconclusive_and_hidden_grips_are_flagged():
    demo = narrow_hand()
    fixed = hand_states(demo)
    closed = next(s for s in fixed if not s.opened)
    closed.estimated = True
    assert "hidden" in audit_demo(fixed)["problem"]
    for i, s in enumerate(demo):
        s.pose[-1] = 24 + (i % 3)
    assert hand_states(demo) is demo
    assert "cycle" in audit_demo(demo)["problem"]


def test_wide_object_preview_after_initial_opening_keeps_original_take():
    demo = narrow_hand()
    for i, s in enumerate(demo):
        opening = [25, 29, 45, 63, 86][i] if i < 5 else (58 if 25 <= i < 74 else 96)
        s.pose[-1] = opening
        s.opened = opening >= 36
    original = [(s.opened, s.stamp, list(s.pose)) for s in demo]
    preview = hand_preview(demo)
    assert len(preview) == len(demo) - 5 and preview[0].opened and preview[-1].opened
    assert all(not sample.opened for sample in preview[20:69])
    assert [s.pose for s in preview] == [s.pose for s in demo[5:]]
    assert [(s.opened, s.stamp, s.pose) for s in demo] == original
    assert hand_preview(preview) is preview
    demo[25].estimated = True
    assert hand_preview(demo) is demo
    demo[25].estimated = False
    assert hand_preview(demo[:65]) == demo[:65]
    for sample in demo[25:74]:
        sample.pose[-1] = 94
    assert hand_preview(demo) is demo


@pytest.mark.parametrize("reopen, misses", [(False, 1), (True, 2)])
def test_failed_close_stops_predictions_and_reports_real_spatial_gap(reopen, misses):
    fixed = hand_states(narrow_hand())
    shifted = [replace(s, cloud=s.cloud + [0.25, 0, 0]) for s in fixed]
    tcp = tool(shifted[0].pose)

    def query(pose, points, opened):
        return dict(targets=[tcp], grips=[int(reopen and not opened)])

    result = rollout(
        shifted, shifted[0], query, simulated=False, floor=layout(184.15)[3]
    )
    assert result["reason"] == "missed"
    assert result["misses"] == misses and result["queries"] == 3
    assert len([f for f in result["frames"] if f.get("missMm", 0) > 0]) == misses
    assert not result["picked"]
    assert result["check"]["nearestMm"] > 100
    assert "fixed pad" in result["check"]["problem"]
    start, end = np.array(result["check"]["gap"]).reshape(2, 3)
    assert np.linalg.norm(start - end) * 1000 == pytest.approx(
        result["check"]["nearestMm"], abs=0.5
    )
    assert not any(f["holding"] for f in result["frames"])


def test_mask_projects_only_measured_gripper_in_front_of_camera():
    from damascus.camera import draw_reference

    image = np.zeros((300, 400, 3), dtype=np.uint8)
    k = np.array([[400.0, 0, 200], [0, 400.0, 150], [0, 0, 1]])
    transform = np.eye(4)
    transform[2, 3] = -1
    tcp = np.eye(4)
    tcp[:3, 3] = [-0.2, 0.2, 0]
    draw_reference(image, k, transform)
    assert not image[230, 120].any()
    draw_reference(image, k, transform, tcp, np.array([[0, 0, 0]]))
    np.testing.assert_array_equal(image[230, 120], [87, 203, 255])
    tcp[2, 3] = -1.5
    behind = np.zeros_like(image)
    draw_reference(behind, k, transform, tcp)
    assert not behind[230, 120].any()
