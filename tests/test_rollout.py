from concurrent.futures import CancelledError
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from damascus.policy import tool
from damascus.rollout import rollout, teaching, Tabletop, MAX_QUERIES
from damascus.simulation import observe, layout, PICK, PLACE, scene_at


def chunk(*observations):
    return dict(
        targets=[tool(s.pose) for s in observations],
        grips=[int(s.opened) for s in observations],
    )


@pytest.mark.parametrize("height", [0, 184.15])
def test_reobserve_carried_part_and_replan_on_jaw_transition(height):
    demo = [observe(i / 10, height) for i in range(96)]
    initial, pick, lift, place, release = (demo[i] for i in (0, 24, 40, 74, 80))
    before = initial.cloud.copy()
    queries = []

    def predict(tcp, cloud, opened):
        queries.append((tcp.copy(), cloud.copy(), opened))
        # A spurious extra action after a jaw change must be discarded.
        return [chunk(pick, release), chunk(lift), chunk(place, release, initial)][
            len(queries) - 1
        ]

    out = rollout(demo, initial, predict, simulated=True, floor=layout(height)[3])
    assert len(queries) == out["queries"] == 3
    assert out["reason"] == "over_tray"
    assert [f["holding"] for f in out["frames"]] == [True, True, True, False]
    np.testing.assert_allclose(queries[1][0], tool(pick.pose), atol=0.003)
    assert not queries[2][2]
    np.testing.assert_allclose(queries[2][1][:800], lift.cloud[:800], atol=0.004)
    np.testing.assert_array_equal(queries[2][1][800:], before[800:])
    np.testing.assert_array_equal(initial.cloud, before)
    np.testing.assert_allclose(
        out["frames"][1]["cube"][:3], scene_at(4, height)[1], atol=0.004
    )
    assert out["frames"][-1]["pose"][-1] == pytest.approx(release.pose[-1])


def test_close_in_empty_air_never_picks_up_distant_part():
    initial = observe(0, 184.15)
    scene = Tabletop(initial, True, layout(184.15)[3])
    scene.move(tool(initial.pose), True, False)
    scene.move(tool(observe(PLACE, 184.15).pose), False, True)
    assert scene.local is None and not scene.released
    np.testing.assert_array_equal(scene.cloud, initial.cloud)


def test_camera_split_and_release_away_from_tray():
    # The physical sensor supplies equal point counts for the two selections.
    pick = observe(PICK)
    pick.cloud = np.vstack([pick.cloud[:800], pick.cloud[:224], pick.cloud[800:1824]])
    original = pick.cloud.copy()
    world = Tabletop(pick, False, layout(0)[3])
    assert world.local is not None
    world.move(tool(observe(4).pose), False, False)
    assert np.all(world.part[:, 2] > original[:1024, 2] + 0.04)
    world.move(tool(observe(4).pose), False, True)
    assert world.released and not world.over_tray
    np.testing.assert_array_equal(world.tray, original[1024:])
    np.testing.assert_array_equal(pick.cloud, original)


def test_live_current_pose_seeds_inference_separately_from_teaching():
    demo = [observe(i / 10) for i in range(96)]
    current = observe(1)
    query = Mock(return_value=chunk(current))
    out = rollout(demo, current, query, simulated=True, floor=layout(0)[3])
    assert out["start"] == current.pose and out["start"] != demo[0].pose
    np.testing.assert_allclose(query.call_args_list[0].args[0], tool(current.pose))
    np.testing.assert_allclose(query.call_args_list[0].args[1], current.cloud)


def test_projection_holds_rejected_targets_and_bounds_stall():
    initial = observe(0)
    target = tool(initial.pose)
    target[2, 3] += 1
    query = Mock(return_value=dict(targets=[target], grips=[0]))
    out = rollout([initial], initial, query, simulated=True, floor=0)
    assert out["reason"] == "unreachable"
    assert out["queries"] == 4 < MAX_QUERIES and not out["picked"]
    assert all(f["pose"] == initial.pose and f["opened"] for f in out["frames"])
    for call in query.call_args_list:
        np.testing.assert_allclose(call.args[0], tool(initial.pose))
    query.return_value = chunk(initial)
    assert (
        rollout([initial], initial, query, simulated=True, floor=0)["reason"]
        == "stalled"
    )
    query.return_value = chunk(observe(PICK))
    rejected = rollout([initial], initial, query, simulated=True, floor=0.03)
    assert (
        rejected["reason"] == "table" and rejected["frames"][0]["pose"] == initial.pose
    )


def test_cancellation_between_queries_and_no_fabricated_completion():
    stop = Event()
    obs = observe(0)

    def slow_query(*args):
        stop.set()
        return chunk(obs)

    with pytest.raises(CancelledError):
        rollout([obs], obs, slow_query, simulated=True, floor=0, cancel=stop)
    query = Mock()
    with pytest.raises(CancelledError):
        rollout([obs], obs, query, simulated=True, floor=0, cancel=stop)
    query.assert_not_called()


def test_teaching_timeline_uses_measured_times_and_surfaces():
    demo = [observe(t) for t in (0, PICK, 3.7, PLACE, 9.5)]
    demo[2].estimated = True
    out = teaching(demo, True)
    assert out["start"] == demo[0].pose
    assert len(out["frames"]) == len(demo) - 1
    assert out["frames"][1]["time"] == 3.7 and out["frames"][1]["estimated"]
    assert out["frames"][1]["points"][0] != out["points"][0]
    np.testing.assert_allclose(out["cube"][:3], scene_at(0)[1], atol=1e-6)
    assert out["frames"][-1]["pose"] == demo[-1].pose
    assert "cube" not in teaching(demo, False)
