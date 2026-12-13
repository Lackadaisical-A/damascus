import json
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from damascus import server, voice
from damascus.policy import batch
from damascus.rollout import geometry
from damascus.session import Session
from damascus.simulation import layout, observe
from damascus.skills import MODEL, Skills
from damascus.workspace import Workspace
from tests.test_recovery import result as transfer
from tests.test_recovery import save_lost

HEIGHT = 184.15
origin = "http://127.0.0.1"
headers = {"origin": origin}


def take():
    samples = [observe(i / 10, HEIGHT) for i in range(96)]
    samples[32].estimated = True
    return samples


def save(store, **override):
    args = dict(
        source="simulation",
        workspace=Workspace(HEIGHT),
        floor=layout(HEIGHT)[3],
        duration=9.5,
    )
    return store.save(take(), **(args | override))


@pytest.mark.parametrize("source", ["hand", "paul", "simulation"])
def test_restore_same_policy_inputs_without_camera_or_model(tmp_path, source):
    store = Skills(tmp_path)
    key = save(store, source=source)
    other = Skills(tmp_path)
    meta, demo = other.load(key)
    assert meta["model"] == MODEL
    assert meta["source"] == source and meta["estimated"] == 1
    assert meta["workspace"] == asdict(Workspace(HEIGHT))
    assert meta["hasDemo"] and not meta["hasPolicy"]
    original = take()
    a, b = batch(original, original[0]), batch(demo, demo[0])
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert demo[32].estimated
    with np.load(store.folder(key) / "demo.npz", allow_pickle=False) as data:
        assert set(data) == {"pose", "time", "cloud", "estimated", "opened"}
    other.rename(key, "  Move    pencil   case  ")
    assert store.catalog()["skills"][0]["title"] == "Move pencil case"
    assert save(store) != key and len(other.catalog()["skills"]) == 2


def test_partial_and_damaged_recordings_do_not_break_library(tmp_path, monkeypatch):
    store = Skills(tmp_path)
    key = save(store)
    for name in ("../secret", "fake", key.upper() + "/other"):
        with pytest.raises(FileNotFoundError):
            store.load(name)
    (store.folder(key) / "demo.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="damaged"):
        store.load(key)
    (store.folder(key) / "skill.json").write_text("invalid")
    monkeypatch.setattr(np, "savez_compressed", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError):
        save(store)
    assert store.catalog() == dict(skills=[], skipped=1)
    assert len(list(tmp_path.iterdir())) == 1


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(voice, "key", lambda: None)
    p = Mock(ready=True, message="available")
    p.infer.side_effect = lambda demo, current, **kwargs: dict(
        start=current.pose, frames=[dict(pose=current.pose, xyz=[0, 0, 0])]
    )
    monkeypatch.setattr(server, "Policy", lambda: p)
    monkeypatch.setattr(server, "Speaker", lambda: Mock(enabled=False))
    monkeypatch.setattr(server, "BASE", tmp_path)
    (tmp_path / "frontend/dist").mkdir(parents=True)
    return p


def test_save_precedes_failure_and_survives_restart(tmp_path, fake):
    store = Skills(tmp_path)
    s = Session(None, fake, Mock(), store)
    s.samples = take()

    def fail(*args, **kwargs):
        assert store.catalog()["skills"][0]["hasDemo"]
        raise ValueError("inference failed")

    fake.infer.side_effect = fail
    try:
        s.finish()
        with pytest.raises(ValueError, match="inference failed"):
            s.job.result(timeout=4)
        assert s.saved()["state"] == "saved"
        key = s.saved()["id"]
        s.stop()
        s.prepare()
        assert not s.samples and s.saved() is None
    finally:
        s.close()
    again = Session(None, fake, Mock(), Skills(tmp_path))
    try:
        assert len(again.skills.load(key)[1]) == 96
        assert again.phase == "idle" and not again.authorized and not again.samples
    finally:
        again.close()


def test_no_incomplete_demos_or_duplicate_saves_and_disk_retry(
    tmp_path, fake, monkeypatch
):
    store = Skills(tmp_path)
    s = Session(None, fake, Mock(), store)
    try:
        s.samples = take()
        s.covered = [s.samples[-1]]
        s.finish()
        assert not store.catalog()["skills"]
        s.samples = take()[:3]
        with pytest.raises(ValueError):
            s.finish()
        s.samples = take()
        with monkeypatch.context() as m:
            m.setattr(store, "save", Mock(side_effect=OSError("disk full")))
            s.finish()
            s.job.result(timeout=4)
            s.tick(s.now + 0.1)
            assert s.phase == "preview" and s.saved()["state"] == "error"
        s.command("save_again")
        key = s.save_job.result(timeout=4)
        assert store.prediction(key)["frames"] == s.prediction["frames"]
        s.command("preview")
        s.job.result(timeout=4)
        s.tick(s.now + 0.1)
        assert len(store.catalog()["skills"]) == 1
        assert store.prediction(key)["frames"] == s.prediction["frames"]
        s.command("save_again")
        assert s.saved()["id"] == key
    finally:
        s.close()


def test_library_offline_review_rename_prediction_and_guards(fake, monkeypatch):
    # Drive phases explicitly. The background heartbeat would otherwise end
    # this test's synthetic, unauthorized teaching phase between requests.
    monkeypatch.setattr(Session, "tick", lambda self, now: None)
    app = server.app_for(simulate=True)
    with TestClient(app, base_url=origin) as client:
        s = app.state.session
        key = save(s.skills)
        url = "/api/skills/" + key
        fake.ready = False
        assert client.get("/api/skills").json()["skills"][0]["id"] == key
        assert client.get(url + "/taught").headers["cache-control"] == "no-store"
        assert len(client.get(url + "/taught").json()["frames"]) == 95
        assert client.get(url + "/policy").status_code == 404
        assert client.post(url + "/predict", headers=headers).status_code == 409
        assert client.post(url + "/rename", json=dict(title="oops")).status_code == 403
        assert (
            client.post(
                url + "/rename", json=dict(title="   "), headers=headers
            ).status_code
            == 422
        )
        assert (
            client.post(
                url + "/rename", json=dict(title="Navy block"), headers=headers
            ).json()["title"]
            == "Navy block"
        )
        fake.ready = True
        assert (
            client.post(
                url + "/predict", headers={"origin": "http://example.test"}
            ).status_code
            == 403
        )
        assert (
            client.post(url + "/predict?live=true", headers=headers).status_code == 409
        )
        s.phase = "teaching"
        assert client.post(url + "/predict", headers=headers).status_code == 409
        fake.infer.assert_not_called()
        s.phase = "idle"
        result = client.post(url + "/predict", headers=headers)
        assert (
            result.status_code == 200
            and result.json()["points"] == geometry(take()[0].cloud, True)["points"]
        )
        assert client.get(url + "/policy").json() == result.json()
        assert s.phase == "idle" and not s.authorized and not s.samples and not s.rig
        meta = s.skills._metadata(key)
        meta["model"]["sha256"] = "0" * 64
        (s.skills.folder(key) / "skill.json").write_text(json.dumps(meta))
        assert client.post(url + "/predict", headers=headers).status_code == 409
        assert client.get(url + "/policy").status_code == 200
        (s.skills.folder(key) / "demo.npz").unlink()
        assert client.get(url + "/taught").status_code == 422
        assert client.get(url + "/policy").status_code == 200


def test_live_query_uses_only_current_readings_and_preserves_saved_prediction(fake):
    app = server.app_for(simulate=True)
    with TestClient(app, base_url=origin) as client:
        s = app.state.session
        key = save(s.skills, source="hand")
        url = "/api/skills/" + key
        first = client.post(url + "/predict", headers=headers).json()
        sample = observe(4, HEIGHT)
        rig = Mock(online=True)
        rig.frame.stable = True
        rig.observe.return_value = sample
        try:
            s.rig = rig
            reply = client.post(url + "/predict?live=true", headers=headers)
            assert reply.status_code == 200 and reply.json()["start"] == sample.pose
            assert fake.infer.call_args.args[1] is sample
            assert not fake.infer.call_args.kwargs["simulated"]
            assert client.get(url + "/policy").json() == first
            rig.connect.assert_not_called()
            rig.align.assert_not_called()
            rig.release_for_teaching.assert_not_called()
        finally:
            s.rig = None


def test_recover_then_predict_again_keeps_source_and_successful_preview(fake):
    app = server.app_for(simulate=True)
    with TestClient(app, base_url=origin) as client:
        store = app.state.session.skills
        key = save_lost(store)
        original = "/api/skills/" + key
        store.save_policy(key, transfer("stalled"))
        assert client.post(original + "/recover").status_code == 403
        reply = client.post(original + "/recover", headers=headers)
        assert reply.status_code == 200
        meta = reply.json()
        assert meta["recovery"]["sourceId"] == key
        copy = "/api/skills/" + meta["id"]
        assert client.post(copy + "/recover", headers=headers).status_code == 422
        assert not meta["hasPolicy"] and len(store.catalog()["skills"]) == 2
        assert not client.get(copy + "/taught").json()["check"]["problem"]
        fake.infer.side_effect = [transfer("released"), transfer("over_tray")]
        first = client.post(copy + "/predict", headers=headers).json()
        assert first["reason"] == "over_tray" and first["attempts"] == [
            "released",
            "over_tray",
        ]
        fake.infer.side_effect = [transfer("missed") for _ in range(3)]
        latest = client.post(copy + "/predict", headers=headers).json()
        assert latest["reason"] == "missed" and latest["retained"]
        assert client.get(copy + "/policy").json() == first
        assert client.get(original + "/policy").json()["reason"] == "stalled"
        fake.infer.side_effect = [transfer("over_tray")]
        recovered = store.load(meta["id"])[1]
        current = recovered[9]
        rig = Mock(online=True)
        rig.frame.stable = True
        rig.observe.return_value = current
        app.state.session.rig = rig
        try:
            resp = client.post(copy + "/predict?live=true", headers=headers)
            assert resp.status_code == 200
            assert fake.infer.call_args.args[1].cloud is current.cloud
            assert client.get(copy + "/policy").json() == first
            rig.connect.assert_not_called()
            rig.release_for_teaching.assert_not_called()
        finally:
            app.state.session.rig = None
