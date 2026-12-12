from unittest.mock import Mock
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
import pytest
from damascus import server, voice
from damascus.simulation import observe


def test_local_control_channel_and_revision(monkeypatch, tmp_path):
    monkeypatch.setattr(voice, "key", lambda: None)
    monkeypatch.setattr(server, "Speaker", lambda: Mock(enabled=False))
    monkeypatch.setattr(server, "Policy", lambda: Mock(ready=True, message="test"))
    monkeypatch.setattr(server, "BASE", tmp_path)
    (tmp_path / "frontend/dist").mkdir(parents=True)
    (tmp_path / "output/phone").mkdir(parents=True)
    for name in ("scan", "marker"):
        (tmp_path / f"output/phone/PAUL-{name}.png").write_bytes(name.encode())
    origin = "http://127.0.0.1"
    url = "ws://127.0.0.1/ws"
    with TestClient(server.app_for(simulate=True), base_url=origin) as client:
        assert client.get("/api/status").json()["mode"] == "simulation"
        assert client.get("/api/view/rgb").status_code == 404
        assert (
            client.get("/api/status", headers={"host": "other.test"}).status_code == 400
        )
        marker = client.get("/api/marker.svg")
        assert 'width="80mm"' in marker.text
        assert marker.headers["Cross-Origin-Resource-Policy"] == "same-origin"
        for name in ("scan", "marker"):
            png = client.get(f"/phone-{name}.png")
            assert png.content == name.encode()
            assert png.headers["content-type"] == "image/png"
            assert png.headers["Cross-Origin-Resource-Policy"] == "same-origin"
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(url, headers={"origin": "http://other.test"}):
                pass
        with client.websocket_connect(url, headers={"origin": origin}) as ws:
            initial = ws.receive_json()
            assert initial["phase"] == "idle"
            assert not initial["gemini"]
            ws.send_json({"action": "mode", "target": "hardware", "revision": -1})
            assert ws.receive_json()["mode"] == "simulation"
            ws.send_json({"action": "prepare", "revision": -1})
            assert ws.receive_json()["phase"] == "idle"
            ws.send_json({"action": "prepare", "revision": initial["revision"]})
            assert ws.receive_json()["phase"] == "preparing"
            ws.send_json({"action": "stop", "revision": -1})
            assert ws.receive_json()["phase"] == "stopped"


def test_only_current_preview_is_readable_and_kept_off_heartbeat(monkeypatch, tmp_path):
    monkeypatch.setattr(voice, "key", lambda: None)
    monkeypatch.setattr(server, "Speaker", lambda: Mock(enabled=False))
    monkeypatch.setattr(server, "Policy", lambda: Mock(ready=True, message="test"))
    monkeypatch.setattr(server, "BASE", tmp_path)
    (tmp_path / "frontend/dist").mkdir(parents=True)
    app = server.app_for(simulate=True)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        s = app.state.session
        s.samples = [observe(i / 10) for i in range(11)]
        s.phase, s.preview_id = "processing", "one"
        assert client.get("/api/preview/one/policy").status_code == 404
        assert client.get("/api/preview/stale/taught").status_code == 404
        take = client.get("/api/preview/one/taught")
        assert take.headers["cache-control"] == "no-store"
        assert len(take.json()["frames"]) == 10
        s.prediction, s.phase = dict(frames=[dict(query=1)]), "preview"
        assert client.get("/api/preview/one/policy").json() == s.prediction
        with client.websocket_connect(
            "ws://127.0.0.1/ws", headers={"origin": "http://127.0.0.1"}
        ) as ws:
            state = ws.receive_json()
            assert state["previewId"] == "one" and not state["prediction"]
        s.stop()
        assert s.cancel_rollout.is_set()
        assert client.get("/api/preview/one/taught").status_code == 404
