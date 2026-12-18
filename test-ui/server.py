"""Local test & demo UI for the Carvaan agent (never deployed; safe to delete).

- `/`         chat UI that behaves like the Flutter app will (chips, Confirm card,
              warnings, 👍/👎, chat history, memory).
- `/legacy`   the old Phase 2 testers (/chat, /tours/plan), dev only.
- `/api/ai/agent/*`  transparent proxy to the backend: method, body, Authorization
              and X-Request-ID go through; status, body, Retry-After and
              X-Request-ID come back unchanged, so the UI sees what Flutter sees.
- `/fake-laravel/api/*`  a simulated Carvaan Laravel (the eval fixture world in
              evals/fixtures.py, same verified contract) for demos without the real
              backend. Run the agent with
              LARAVEL_BASE_URL=http://127.0.0.1:8010/fake-laravel/api and use the
              token "eval-token". `/fake-laravel/writes` lists what the agent wrote.
"""

import os
import sys
from datetime import date
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))  # repo root, for evals.fixtures

from evals.fixtures import FixtureLaravel  # noqa: E402

BACKEND_URL = os.getenv("CARVAAN_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
BACKEND_TIMEOUT_SECONDS = float(os.getenv("CARVAAN_BACKEND_TIMEOUT_SECONDS", "120"))
DEMO_USER_ID = int(os.getenv("CARVAAN_DEMO_USER_ID", "9001"))
DEMO_TOKEN = "eval-token"
# The fixture world is set on Thu 19 Nov 2026; shift its trips so they are upcoming.
_FIXTURE_TODAY = date(2026, 11, 19)

_FORWARD_HEADERS = ("authorization", "content-type", "x-request-id")
_RETURN_HEADERS = ("x-request-id", "retry-after")

# Tests replace this with an httpx.MockTransport.
backend_transport: httpx.AsyncBaseTransport | None = None

app = FastAPI(title="Carvaan Agent Test UI", version="0.2.0")
app.mount("/assets", StaticFiles(directory=BASE_DIR / "assets"), name="assets")


def _new_demo_world() -> FixtureLaravel:
    return FixtureLaravel(DEMO_USER_ID, date_shift_days=(date.today() - _FIXTURE_TODAY).days)


_demo = {"laravel": _new_demo_world()}


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


@app.get("/legacy")
async def legacy() -> FileResponse:
    return FileResponse(BASE_DIR / "legacy.html")


@app.get("/api/config")
async def config(request: Request) -> dict[str, str]:
    return {
        "backendUrl": BACKEND_URL,
        "demoLaravelUrl": f"{str(request.base_url).rstrip('/')}/fake-laravel/api",
        "demoToken": DEMO_TOKEN,
    }


# --- Agent API: transparent proxy ----------------------------------------------------


async def _passthrough(request: Request, path: str) -> Response:
    headers = {k: v for k, v in request.headers.items() if k.lower() in _FORWARD_HEADERS}
    try:
        async with httpx.AsyncClient(timeout=BACKEND_TIMEOUT_SECONDS, transport=backend_transport) as client:
            upstream = await client.request(
                request.method,
                f"{BACKEND_URL}{path}",
                params=request.query_params,
                headers=headers,
                content=await request.body(),
            )
    except httpx.ConnectError:
        return _proxy_error(503, f"Backend is not reachable at {BACKEND_URL}. Start the backend first.")
    except httpx.TimeoutException:
        return _proxy_error(504, "Backend request timed out.")
    except httpx.HTTPError as exc:
        return _proxy_error(502, f"Proxy request failed: {exc}")
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type", "application/json"),
        headers={k: v for k, v in upstream.headers.items() if k.lower() in _RETURN_HEADERS},
    )


def _proxy_error(status_code: int, message: str) -> JSONResponse:
    # Same envelope the backend uses for /ai errors, so the UI handles both alike.
    return JSONResponse(status_code=status_code, content={"status": 0, "message": message, "errors": {"error": message}})


@app.api_route("/api/ai/agent/{path:path}", methods=["GET", "POST", "PATCH", "DELETE"])
async def proxy_agent(path: str, request: Request) -> Response:
    return await _passthrough(request, f"/ai/agent/{path}")


@app.get("/api/health")
async def proxy_health(request: Request) -> Response:
    return await _passthrough(request, "/health")


# --- Simulated Laravel (demo world) ------------------------------------------------------


@app.api_route("/fake-laravel/api/{path:path}", methods=["GET", "POST"])
async def fake_laravel(path: str, request: Request) -> Response:
    simulated = httpx.Request(
        request.method,
        f"http://fake-laravel/api/{path}",
        params=request.query_params,
        headers={"authorization": request.headers.get("authorization", ""), "content-type": "application/json"},
        content=await request.body(),
    )
    response = _demo["laravel"].handler(simulated)
    return Response(content=response.content, status_code=response.status_code, media_type="application/json")


@app.get("/fake-laravel/writes")
async def fake_laravel_writes() -> dict:
    """Every write the agent sent to the simulated Laravel (newest last)."""
    return {"writes": _demo["laravel"].writes}


@app.post("/fake-laravel/reset")
async def fake_laravel_reset() -> dict:
    _demo["laravel"] = _new_demo_world()
    return {"reset": True}


# --- Legacy Phase 2 testers (unchanged behaviour) --------------------------------------


@app.post("/api/chat")
async def proxy_chat(request: Request) -> dict:
    payload = await request.json()
    return await _backend_request("POST", "/chat", json=payload)


@app.post("/api/tours/plan")
async def proxy_tour_plan(request: Request) -> dict:
    payload = await request.json()
    return await _backend_request("POST", "/tours/plan", json=payload)


@app.get("/api/conversations")
async def proxy_conversations() -> dict:
    return await _backend_request("GET", "/conversations")


async def _backend_request(method: str, path: str, **kwargs) -> dict:
    try:
        async with httpx.AsyncClient(timeout=BACKEND_TIMEOUT_SECONDS, transport=backend_transport) as client:
            response = await client.request(method, f"{BACKEND_URL}{path}", **kwargs)
    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Backend is not reachable at {BACKEND_URL}. Start the backend first.",
        ) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Backend request timed out.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Proxy request failed: {exc}") from exc

    try:
        data = response.json()
    except ValueError:
        data = {"raw": response.text}

    if response.is_error:
        raise HTTPException(status_code=response.status_code, detail=data)

    return data
