"""The test UI's server: transparent agent proxy and the simulated Laravel."""

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

_SERVER = Path(__file__).resolve().parents[1] / "test-ui" / "server.py"
_spec = importlib.util.spec_from_file_location("carvaan_test_ui_server", _SERVER)
ui = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ui)

DEMO_AUTH = {"Authorization": "Bearer eval-token"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(ui._demo, "laravel", ui._new_demo_world())
    return TestClient(ui.app)


def test_pages_and_assets_are_served(client):
    assert "Carvaan Agent" in client.get("/").text
    assert "/assets/legacy.js" in client.get("/legacy").text
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/api/config").json()["demoToken"] == "eval-token"


def test_demo_laravel_follows_the_contract(client):
    assert client.get("/fake-laravel/api/my-profile").status_code == 401
    profile = client.get("/fake-laravel/api/my-profile", headers=DEMO_AUTH).json()
    assert (profile["status"], profile["data"]["id"]) == (200, 9001)

    bad = client.post("/fake-laravel/api/create-trip", headers=DEMO_AUTH, json={"user_role": "admin", "name": "Ride"})
    assert bad.status_code == 422 and bad.json()["errors"]["error"] == "The selected user role is invalid."
    good = client.post(
        "/fake-laravel/api/create-trip",
        headers=DEMO_AUTH,
        json={"user_role": "solo", "name": "Ride", "trip_start_time": "07:00:00"},
    )
    assert good.json()["data"]["trip"]["id"] == 500
    assert [w["status"] for w in client.get("/fake-laravel/writes").json()["writes"]] == [422, 200]

    client.post("/fake-laravel/reset")
    assert client.get("/fake-laravel/writes").json()["writes"] == []


def test_demo_trips_are_upcoming(client):
    trip = client.get("/fake-laravel/api/trip-details", params={"trip_id": 128}, headers=DEMO_AUTH).json()["data"]
    # The fixture world is set on 19 Nov 2026 with this trip 3 days later; the demo shifts it to today + 3.
    assert trip["trip_start_date"] == (date.today() + timedelta(days=3)).isoformat()


def test_agent_proxy_passes_status_body_and_headers_through(client, monkeypatch):
    seen = {}

    def backend(request: httpx.Request) -> httpx.Response:
        seen.update(path=request.url.path, query=dict(request.url.params), auth=request.headers.get("authorization"),
                    request_id=request.headers.get("x-request-id"), body=request.content)
        return httpx.Response(
            429,
            json={"status": 0, "message": "slow down", "errors": {"error": "slow down"}, "data": {"retryable": True}},
            headers={"Retry-After": "7", "X-Request-ID": request.headers.get("x-request-id", "")},
        )

    monkeypatch.setattr(ui, "backend_transport", httpx.MockTransport(backend))
    response = client.post(
        "/api/ai/agent/chat",
        json={"message": "hi"},
        headers={"Authorization": "Bearer tok", "X-Request-ID": "ui-12345678"},
    )
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "7" and response.headers["X-Request-ID"] == "ui-12345678"
    assert response.json()["data"]["retryable"] is True
    assert (seen["path"], seen["auth"], seen["request_id"]) == ("/ai/agent/chat", "Bearer tok", "ui-12345678")
    assert seen["body"] == b'{"message":"hi"}'

    client.get("/api/ai/agent/sessions", params={"limit": 5})
    assert (seen["path"], seen["query"]) == ("/ai/agent/sessions", {"limit": "5"})


def test_backend_down_returns_the_error_envelope(client, monkeypatch):
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(ui, "backend_transport", httpx.MockTransport(down))
    response = client.post("/api/ai/agent/chat", json={"message": "hi"})
    assert response.status_code == 503
    assert "not reachable" in response.json()["errors"]["error"]
