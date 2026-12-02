import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import backend.main as backend_main

app = backend_main.app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def receive_type(ws, expected: str, limit: int = 12) -> dict:
    for _ in range(limit):
        message = ws.receive_json()
        if message.get("type") == expected:
            return message
    raise AssertionError(f"did not receive message type {expected!r}")


@pytest.mark.integration
def test_health_metrics_and_security_headers(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/health/live").status_code == 200
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["checks"]["frontend"] is True
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "babel_http_requests_total" in response.text
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-request-id"]
    assert "default-src 'self'" in response.headers["content-security-policy"]


@pytest.mark.integration
def test_index_serves_frontend(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Babel" in response.text
    assert 'href="/game"' in response.text

    game = client.get("/game")
    assert game.status_code == 200
    assert "the whispering dart" in game.text


@pytest.mark.integration
def test_websocket_validation_recovery_and_commands(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_text("{bad")
        error = ws.receive_json()
        assert error["type"] == "error"
        assert error["code"] == "invalid_json"

        ws.send_json({"cmd": "skip", "n": 501})
        error = ws.receive_json()
        assert error["code"] == "invalid_command"

        ws.send_json({"cmd": "skip", "n": 2})
        stats = receive_type(ws, "stats")
        assert stats["epoch"] == 2

        ws.send_json({"cmd": "whisper"})
        assert receive_type(ws, "round")["type"] == "round"
        assert receive_type(ws, "stats")["epoch"] == 3

        ws.send_json({"cmd": "judge_start"})
        judge_round = receive_type(ws, "judge_round")
        assert judge_round["index"] == 1
        assert len(judge_round["options"]) == 4

        ws.send_json({"cmd": "judge_answer", "index": 0})
        result = receive_type(ws, "judge_result")
        assert result["finished"] is False
        assert receive_type(ws, "judge_round")["index"] == 2

        ws.send_json({"cmd": "reset", "seed": 9})
        reset_stats = receive_type(ws, "stats")
        assert reset_stats["epoch"] == 0


@pytest.mark.integration
def test_websocket_evolve_can_be_cancelled(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"cmd": "evolve", "on": True})
        receive_type(ws, "round")
        receive_type(ws, "stats")
        ws.send_json({"cmd": "evolve", "on": False})
        ws.send_json({"cmd": "judge_start"})
        judge_round = receive_type(ws, "judge_round")
        assert judge_round["index"] == 1


@pytest.mark.parametrize("origin", [None, "https://untrusted.example"])
@pytest.mark.integration
@pytest.mark.security
def test_websocket_rejects_missing_or_untrusted_origin(client, monkeypatch, origin):
    from dataclasses import replace

    monkeypatch.setattr(
        backend_main,
        "settings",
        replace(backend_main.settings, allowed_origins=("https://babel.example",)),
    )
    headers = {"origin": origin} if origin else {}
    with pytest.raises(WebSocketDisconnect) as disconnect:
        with client.websocket_connect("/ws", headers=headers):
            pass
    assert disconnect.value.code == 1008


@pytest.mark.integration
def test_readiness_reports_missing_model_dependency(client, monkeypatch):
    monkeypatch.setattr(
        backend_main,
        "_module_available",
        lambda module: module != "torch",
    )
    response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["checks"]["models"] is False
