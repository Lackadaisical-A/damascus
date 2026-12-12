from unittest.mock import Mock
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
import pytest
from damascus import server, voice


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
