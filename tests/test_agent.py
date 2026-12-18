"""End-to-end tests for /ai/agent/* with a scripted LLM and a fake Laravel."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import app.main as main_module
from app.agent.service import AgentService
from app.agent.limits import UsageLimiter
from app.agent.memory import MemoryStore
from app.agent.store import AgentStateStore
from app.config import Settings
from app.dependencies import get_current_user
from app.services.conversations import ConversationStore
from app.services.knowledge import KnowledgeBase
from app.services.geo import GeoServiceError
from app.services.laravel import LaravelClient

client = TestClient(main_module.app)

NOW = "2026-11-19T09:00:00Z"  # Thursday 14:00 in Pakistan

PLACES = {
    "naran": {"label": "Naran, Khyber Pakhtunkhwa, Pakistan", "latitude": "34.908600", "longitude": "73.650000"},
    "islamabad": {"label": "Islamabad, Pakistan", "latitude": "33.684400", "longitude": "73.047900"},
    "balakot": {"label": "Balakot, Pakistan", "latitude": "34.550000", "longitude": "73.350000"},
}


class ScriptedLLM:
    """Returns pre-scripted assistant messages: a string, or a list of tool calls."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    async def complete(self, messages, tools=None, tool_choice=None, usage=None):
        if usage is not None:  # pretend every call costs 1000 + 50 tokens
            usage["prompt_tokens"] = usage.get("prompt_tokens", 0) + 1000
            usage["completion_tokens"] = usage.get("completion_tokens", 0) + 50
        self.calls.append(
            {
                "messages": json.loads(json.dumps(messages, default=str)),
                "tools": [t["function"]["name"] for t in tools or []],
            }
        )
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return await step()
        if isinstance(step, str):
            return SimpleNamespace(content=step, tool_calls=None)
        return SimpleNamespace(
            content=None,
            tool_calls=[
                SimpleNamespace(
                    id=f"call_{len(self.calls)}_{i}",
                    type="function",
                    function=SimpleNamespace(name=name, arguments=json.dumps(args)),
                )
                for i, (name, args) in enumerate(step)
            ],
        )

    def tool_results(self):
        """All tool messages the LLM has been shown so far, decoded."""
        results = []
        for call in self.calls:
            for message in call["messages"]:
                if message["role"] == "tool":
                    results.append(json.loads(message["content"]))
        return results


class FakeMaps:
    def __init__(self):
        self.route = {
            "total_distance": "270 km",
            "total_time": "7h 10m",
            "distance_km": 270,
            "duration_minutes": 430,
            "polyline": "",
        }
        self.route_calls = []
        self.fail_route = False

    async def search_places(self, query, near=None, limit=5):
        place = PLACES.get(query.strip().lower())
        return [dict(place, name=query, google_place_id="gp")] if place else []

    async def get_route(self, start, end, waypoints=None):
        self.route_calls.append((start, end, list(waypoints or [])))
        if self.fail_route:
            raise GeoServiceError("maps are down")
        return dict(self.route)

    async def aclose(self):
        pass


class FakeWeather:
    def __init__(self):
        self.calls = []
        self.by_date = {}  # "YYYY-MM-DD" -> overrides for that day
        self.overrides = {}

    async def forecast(self, latitude, longitude, day, today):
        self.calls.append(day.isoformat())
        return {
            "available": True,
            "date": day.isoformat(),
            "summary": "Cold, 2–9°C, clear",
            "condition": "Clear",
            "weather_code": 0,
            "temp_min_c": 2,
            "temp_max_c": 9,
            "rain_chance_percent": 0,
            "wind_max_kmh": 10,
            **self.overrides,
            **self.by_date.get(day.isoformat(), {}),
        }

    async def aclose(self):
        pass


class FakeLaravel:
    def __init__(self):
        self.requests = []
        self.trips = [
            {
                "id": 128, "user_id": 42, "name": "Naran Weekend Ride",
                "start_location_cordinates": "Islamabad", "end_location_cordinates": "Naran, KPK",
                "trip_start_date": "2026-11-22", "trip_start_time": "06:30", "is_bookmarked": "1",
            },
            {
                "id": 130, "user_id": 77, "name": "Murree Chai Run",
                "start_location_cordinates": "Islamabad", "end_location_cordinates": "Murree",
                "trip_start_date": "2026-11-28", "trip_start_time": "07:00", "is_bookmarked": "0",
            },
        ]
        self.create_response = (
            200,
            {"status": 200, "message": "Trip created successfully", "data": {"trip": {"id": 128, "slug": "naran-weekend-ride"}}},
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body, request.headers.get("authorization")))
        path = request.url.path.removeprefix("/api/")
        # The real API envelope's `status` is the HTTP status code (200 ok).
        if path == "my-profile":
            return httpx.Response(
                200,
                json={
                    "status": 200,
                    "data": {
                        "id": 42,
                        "name": "Hassan",
                        "email": "rider@example.com",
                        "city": "Islamabad",
                        "latitude": "33.6844",
                        "longitude": "73.0479",
                    },
                },
            )
        if path == "my-friends-list":
            # friend_id is the other user's id; the name lives in the nested user.
            return httpx.Response(
                200,
                json={"status": 200, "data": {"friends": [
                    {"id": 15, "friend_id": 55, "friend": {"id": 55, "name": "Ali Raza"}},
                    {"id": 16, "friend_id": 61, "friend": {"id": 61, "name": "Sara Khan"}},
                ]}},
            )
        if path == "get-trip-conditions":
            return httpx.Response(
                200,
                json={"status": 200, "data": {"conditions": [{"id": 2, "name": "Scenic"}, {"id": 3, "name": "Chill"}]}},
            )
        if path == "create-trip":
            code, payload = self.create_response
            return httpx.Response(code, json=payload)
        if path == "home":
            return httpx.Response(
                200, json={"status": 200, "data": {"user_device": "fcm", "nearest_trips": [], "all_trips": self.trips}}
            )
        if path == "trip-details":
            trip = next((t for t in self.trips if t["id"] == int(request.url.params["trip_id"])), None)
            if trip is None:
                return httpx.Response(404, json={"status": 404, "message": None, "data": [], "errors": {"error": "Trip not found"}})
            return httpx.Response(200, json={"status": 200, "data": trip})
        if path == "join-trip":
            return httpx.Response(200, json={"status": 200, "message": "Trip join request sent successfully.", "data": []})
        if path == "toggle-bookmark":
            return httpx.Response(200, json={"status": 200, "message": "Bookmark added successfully.", "data": []})
        return httpx.Response(404, json={"status": 404, "message": None, "data": [], "errors": {"error": "Not found"}})


@pytest.fixture
def agent_env(tmp_path, monkeypatch):
    """Install an AgentService wired to fakes; yields a builder taking an LLM script."""
    laravel = FakeLaravel()
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "help_group_trip.md").write_text(
        "# Group trips\nWhen creating a group trip you can add friends as riders and assign a Leader and a Backer.\n",
        encoding="utf-8",
    )
    db = str(tmp_path / "agent.db")
    settings = Settings(_env_file=None, database_path=db, laravel_base_url="https://laravel.test/api")
    conversations = ConversationStore(db)
    maps, weather = FakeMaps(), FakeWeather()

    def build(script, llm_class=None, **setting_overrides):
        llm = (llm_class or ScriptedLLM)(script)
        test_settings = settings.model_copy(update=setting_overrides)
        service = AgentService(
            settings=test_settings,
            llm=llm,
            laravel=LaravelClient("https://laravel.test/api", 5, transport=httpx.MockTransport(laravel.handler)),
            maps=maps,
            weather=weather,
            knowledge=KnowledgeBase(knowledge_dir),
            conversations=conversations,
            state_store=AgentStateStore(db),
            memory=MemoryStore(db),
            limiter=UsageLimiter(db, test_settings),
        )
        monkeypatch.setattr(main_module.app.state, "agent", service)
        return llm

    main_module.app.dependency_overrides[get_current_user] = lambda: {"id": "42", "token": "tok-42", "profile": {}}
    yield SimpleNamespace(build=build, laravel=laravel, maps=maps, weather=weather)
    main_module.app.dependency_overrides.clear()


def chat(message, session_id=None, mode="auto", message_id=None):
    body = {
        "session_id": session_id,
        "message": message,
        "mode": mode,
        "context": {"latitude": "33.6844", "longitude": "73.0479", "current_time": NOW},
    }
    if message_id:
        body["message_id"] = message_id
    return client.post("/ai/agent/chat", json=body)


FIRST_TURN = [
    [("search_places", {"query": "Naran"}), ("list_friends", {}), ("get_trip_conditions", {})],
    [
        (
            "update_trip_draft",
            {
                "name": "Naran Weekend Ride",
                "end_place_id": "p1",
                "trip_start_date": "2026-11-21",
                "rider_friend_ids": [55],
                "condition_ids": [3],
                "gear": ["tire_repair_kit", "mechanic_tools"],
            },
        )
    ],
    "Sat 21 Nov with Ali, nice! What time do you want to start, and from where?",
]

SECOND_TURN = [
    [("search_places", {"query": "Islamabad"}), ("search_places", {"query": "Balakot"})],
    [("update_trip_draft", {"start_place_id": "p2", "stop_place_ids": ["p3"], "trip_start_time": "6:30"})],
    [("propose_action", {"action": "create_trip"})],
    "Naran Weekend Ride, Sat 21 Nov 06:30 from Islamabad via Balakot with Ali. Tap Confirm to create it.",
]


def test_trip_is_drafted_across_turns_then_created_on_confirm(agent_env):
    llm = agent_env.build(FIRST_TURN + SECOND_TURN)

    first = chat("plan me a chill weekend ride to Naran next Saturday with Ali")
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["status"] == 1
    data = body["data"]
    assert data["finish_reason"] == "awaiting_input"
    assert data["pending_action"]["type"] == "create_trip"
    assert data["pending_action"]["draft"]["missing"] == ["start_location_cordinates", "trip_start_time"]
    assert data["pending_action"]["draft"]["end_location_cordinates"].startswith("Naran")

    # The model is given a precomputed calendar instead of working out weekdays itself.
    system_prompt = llm.calls[0]["messages"][0]["content"]
    assert "Thu 2026-11-19 (today)" in system_prompt
    assert "Sat 2026-11-21" in system_prompt

    session_id = data["session_id"]
    second = chat("06:30 from Islamabad, stop at Balakot", session_id=session_id)
    data = second.json()["data"]
    assert data["finish_reason"] == "awaiting_confirmation"
    pending = data["pending_action"]
    assert pending["confirm_token"].startswith("act_")
    assert pending["draft"] == {
        "user_role": "group",
        "name": "Naran Weekend Ride",
        "start_location_latitude": "33.684400",
        "start_location_longitude": "73.047900",
        "start_location_cordinates": "Islamabad, Pakistan",
        "end_location_latitude": "34.908600",
        "end_location_longitude": "73.650000",
        "end_location_cordinates": "Naran, Khyber Pakhtunkhwa, Pakistan",
        "trip_start_date": "2026-11-21",
        "trip_start_time": "06:30:00",
        "total_distance": "270",
        "total_time": "07:10:00",
        "weather": "Cold, 2–9°C, clear",
        "tire_repair_kit": "1",
        "machanic_tools": "1",
        "stops": [{"latitude": "34.550000", "longitude": "73.350000", "cordinates": "Balakot, Pakistan", "order_by": 1}],
        "users": [55],
        "conditions": [3],
    }
    # The Confirm card text is built in code from exactly this request.
    assert pending["summary"] == (
        "Create trip “Naran Weekend Ride”: Islamabad → Naran via Balakot, Sat 21 Nov 2026 at 06:30"
        " · 270 km, about 7h 10m riding · with Ali Raza · weather: Cold, 2–9°C, clear"
    )
    assert [(w["code"], w["severity"]) for w in pending["warnings"]] == [("long_day", "info")]
    # Nothing has been written to Laravel yet.
    assert not [r for r in agent_env.laravel.requests if r[1].endswith("create-trip")]

    confirmed = client.post(
        "/ai/agent/confirm",
        json={"session_id": session_id, "confirm_token": pending["confirm_token"], "approved": True},
    )
    assert confirmed.status_code == 200, confirmed.text
    body = confirmed.json()
    assert body["message"] == "Trip created"
    assert body["data"]["finish_reason"] == "stop"
    assert body["data"]["result"] == {"trip_id": 128, "slug": "naran-weekend-ride"}
    assert {"type": "open_trip", "trip_id": 128} in body["data"]["ui_actions"]

    creates = [r for r in agent_env.laravel.requests if r[1].endswith("create-trip")]
    assert len(creates) == 1
    method, _, sent_body, auth = creates[0]
    assert method == "POST" and auth == "Bearer tok-42"
    assert sent_body == pending["draft"]  # exactly what the rider confirmed

    # A retry (e.g. the first response was lost on a bad connection) gets the
    # same result back, and the trip is still only created once.
    again = client.post(
        "/ai/agent/confirm",
        json={"session_id": session_id, "confirm_token": pending["confirm_token"], "approved": True},
    )
    assert again.status_code == 200
    assert again.json() == body
    assert len([r for r in agent_env.laravel.requests if r[1].endswith("create-trip")]) == 1


def test_profile_tool_hides_email_from_the_model(agent_env):
    llm = agent_env.build([[("get_my_profile", {})], "Hi Hassan!"])
    chat("who am I?")
    profile = llm.tool_results()[0]
    assert profile["name"] == "Hassan"
    assert "email" not in profile


def test_invented_place_ids_and_friend_ids_are_rejected(agent_env):
    llm = agent_env.build(
        [
            [("list_friends", {})],
            [("update_trip_draft", {"name": "Ride", "end_place_id": "naran", "rider_friend_ids": [999]})],
            "Which Naran do you mean?",
        ]
    )
    data = chat("ride to naran with my mate").json()["data"]
    result = llm.tool_results()[-1]
    assert any("not a known place_id" in e for e in result["errors"])
    assert any("[999]" in e for e in result["errors"])
    assert data["pending_action"]["draft"]["end_location_cordinates"] is None


def test_propose_is_refused_while_draft_is_incomplete(agent_env):
    llm = agent_env.build(
        [
            [("update_trip_draft", {"name": "Ride"}), ("propose_action", {"action": "create_trip"})],
            "Where are you heading?",
        ]
    )
    data = chat("make a ride").json()["data"]
    assert "missing" in llm.tool_results()[-1]["error"]
    assert data["finish_reason"] == "awaiting_input"


def test_past_dates_and_bad_times_are_rejected(agent_env):
    llm = agent_env.build(
        [[("update_trip_draft", {"trip_start_date": "2026-11-18", "trip_start_time": "25:00"})], "?"]
    )
    chat("yesterday at 25:00")
    errors = llm.tool_results()[-1]["errors"]
    assert any("in the past" in e for e in errors)
    assert any("HH:mm" in e for e in errors)


def test_laravel_validation_error_returns_to_collecting_details(agent_env):
    agent_env.build(FIRST_TURN + SECOND_TURN)
    agent_env.laravel.create_response = (
        422,
        {"status": 422, "message": None, "data": [], "errors": {"error": "trip_start_time is required"}},
    )
    session_id = chat("plan Naran").json()["data"]["session_id"]
    token = chat("06:30 from Islamabad", session_id=session_id).json()["data"]["pending_action"]["confirm_token"]

    response = client.post(
        "/ai/agent/confirm", json={"session_id": session_id, "confirm_token": token, "approved": True}
    )
    data = response.json()["data"]
    assert response.status_code == 200
    assert data["finish_reason"] == "awaiting_input"
    assert "trip_start_time is required" in data["reply"]
    assert data["pending_action"]["type"] == "create_trip"


def test_cancel_then_confirm_does_nothing(agent_env):
    agent_env.build(FIRST_TURN + SECOND_TURN)
    session_id = chat("plan Naran").json()["data"]["session_id"]
    token = chat("06:30 from Islamabad", session_id=session_id).json()["data"]["pending_action"]["confirm_token"]

    cancelled = client.post(
        "/ai/agent/confirm", json={"session_id": session_id, "confirm_token": token, "approved": False}
    )
    assert cancelled.json()["message"] == "Cancelled"
    late = client.post(
        "/ai/agent/confirm", json={"session_id": session_id, "confirm_token": token, "approved": True}
    )
    assert late.status_code == 409
    assert not [r for r in agent_env.laravel.requests if r[1].endswith("create-trip")]


def test_other_rider_cannot_use_session_or_token(agent_env):
    agent_env.build(FIRST_TURN + SECOND_TURN)
    session_id = chat("plan Naran").json()["data"]["session_id"]
    token = chat("06:30 from Islamabad", session_id=session_id).json()["data"]["pending_action"]["confirm_token"]

    main_module.app.dependency_overrides[get_current_user] = lambda: {"id": "99", "token": "tok-99"}
    hijack_chat = chat("show me this draft", session_id=session_id)
    hijack_confirm = client.post(
        "/ai/agent/confirm", json={"session_id": session_id, "confirm_token": token, "approved": True}
    )
    assert hijack_chat.status_code == 404
    assert hijack_chat.json() == {"status": 0, "message": "Session not found.", "errors": {"error": "Session not found."}}
    assert hijack_confirm.status_code == 404
    assert not [r for r in agent_env.laravel.requests if r[1].endswith("create-trip")]


def test_assistant_mode_only_offers_rag_and_returns_citations(agent_env):
    llm = agent_env.build(
        [[("rag_search", {"query": "invite friends to a group trip"})], "Add friends as riders when creating the trip."]
    )
    data = chat("how do I invite friends to a trip?", mode="assistant").json()["data"]
    assert llm.calls[0]["tools"] == ["rag_search", "suggest_replies", "remember_fact", "forget_memory"]
    assert data["finish_reason"] == "stop"
    assert data["citations"][0]["doc_id"] == "help_group_trip"
    assert "pending_action" not in data


def test_write_tools_blocked_in_assistant_mode(agent_env):
    llm = agent_env.build([[("propose_action", {"action": "join_trip", "trip_id": 5})], "I can't do that here."])
    data = chat("join trip 5", mode="assistant").json()["data"]
    assert "not available" in llm.tool_results()[-1]["error"]
    assert data["finish_reason"] == "stop"


def test_llm_failure_returns_error_envelope(agent_env):
    from app.services.llm import LLMServiceError

    llm = agent_env.build([])

    async def boom(*args, **kwargs):
        raise LLMServiceError("down")

    llm.complete = boom
    response = chat("hello")
    assert response.status_code == 502
    body = response.json()
    assert body["status"] == 0
    assert body["data"]["finish_reason"] == "error"
    assert body["errors"]["error"]


def test_validation_errors_use_app_envelope():
    response = client.post("/ai/agent/chat", json={"message": "   "})
    assert response.status_code == 422
    body = response.json()
    assert body["status"] == 0
    assert body["message"] == "Validation failed"
    assert "message" in body["errors"]["error"]


def test_auth_fails_closed_in_production():
    settings = Settings(_env_file=None, environment="production", laravel_base_url=None)
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            get_current_user(request=SimpleNamespace(client=None), credentials=None, settings=settings, laravel=None)
        )
    assert exc_info.value.status_code == 503


PLACES["lahore"] = {"label": "Lahore, Punjab, Pakistan", "latitude": "31.549700", "longitude": "74.343600"}


def test_missing_destination_gets_tappable_suggestions_and_tap_continues_the_trip(agent_env):
    llm = agent_env.build(
        [
            # Turn 1: rider gives only the start.
            [("search_places", {"query": "Lahore"})],
            [
                ("update_trip_draft", {"name": "Lahore Ride", "start_place_id": "p1"}),
                ("suggest_replies", {"suggestions": ["Islamabad", "Murree", "Naran", "islamabad", "x" * 41]}),
            ],
            "Nice, starting from Lahore! Where do you want to ride to?",
            # Turn 2: rider taps "Islamabad" — it arrives as a normal message.
            [("search_places", {"query": "Islamabad"})],
            [("update_trip_draft", {"end_place_id": "p2", "name": "Lahore to Islamabad Ride"})],
            "Islamabad it is. Which day, and what time do you want to leave?",
        ]
    )

    first = chat("create a trip from lahore").json()["data"]
    assert first["finish_reason"] == "awaiting_input"
    # Duplicates and over-long chips are dropped.
    assert first["suggestions"] == ["Islamabad", "Murree", "Naran"]
    assert first["pending_action"]["draft"]["start_location_cordinates"].startswith("Lahore")

    tapped = chat(first["suggestions"][0], session_id=first["session_id"]).json()["data"]
    assert tapped["pending_action"]["draft"]["end_location_cordinates"] == "Islamabad, Pakistan"
    assert tapped["pending_action"]["draft"]["missing"] == ["trip_start_date", "trip_start_time"]
    # The model didn't offer chips this time, so code offers upcoming dates
    # (today is Thu 19 Nov 2026).
    assert tapped["suggestions"] == ["Tomorrow (Fri 20 Nov)", "Sat 21 Nov", "Sun 22 Nov"]
    # The tapped text reached the model as the rider's own message, with history.
    turn2_messages = llm.calls[3]["messages"]
    assert turn2_messages[-1] == {"role": "user", "content": "Islamabad"}
    assert any(m["role"] == "assistant" and "Where do you want" in (m["content"] or "") for m in turn2_messages)


def test_fallback_suggestions_for_start_time_and_start_place(agent_env):
    agent_env.build(FIRST_TURN)
    data = chat("plan Naran").json()["data"]
    # start is the first missing field and the app sent a location.
    assert data["suggestions"] == ["From my current location"]


def test_no_suggestions_when_nothing_is_asked(agent_env):
    agent_env.build(["Hello! How can I help with your rides?"])
    data = chat("hi").json()["data"]
    assert data["finish_reason"] == "stop"
    assert data["suggestions"] == []


# --- Long-term memory, summaries and chat history ------------------------------


def confirm(session_id, token, approved=True):
    return client.post(
        "/ai/agent/confirm",
        json={"session_id": session_id, "confirm_token": token, "approved": approved},
    )


def create_naran_trip():
    session_id = chat("plan a chill weekend ride to Naran with Ali").json()["data"]["session_id"]
    token = chat("06:30 from Islamabad", session_id=session_id).json()["data"]["pending_action"]["confirm_token"]
    assert confirm(session_id, token).status_code == 200
    return session_id


def test_rider_facts_are_remembered_across_sessions_and_can_be_forgotten(agent_env):
    llm = agent_env.build(
        [
            [("remember_fact", {"category": "riding_rule", "fact": "Doesn't ride after dark"})],
            "Got it, no night riding. I'll keep that in mind.",
            "Sure! Since you don't ride after dark, let's plan an early start.",
        ]
    )
    chat("btw I never ride at night")
    # A brand-new chat session still knows it.
    chat("plan something for Saturday")
    new_session_prompt = llm.calls[-1]["messages"][0]["content"]
    assert "Doesn't ride after dark" in new_session_prompt

    memory = client.get("/ai/agent/memory").json()["data"]
    assert [f["fact"] for f in memory["facts"]] == ["Doesn't ride after dark"]

    memory_id = memory["facts"][0]["id"]
    assert client.delete(f"/ai/agent/memory/{memory_id}").json()["message"] == "Forgotten"
    assert client.get("/ai/agent/memory").json()["data"]["facts"] == []


def test_sensitive_facts_are_refused(agent_env):
    llm = agent_env.build(
        [[("remember_fact", {"category": "other", "fact": "Phone is 0300 1234567"})], "I won't store that."]
    )
    chat("remember my number 0300 1234567")
    assert "sensitive" in llm.tool_results()[-1]["error"]
    assert client.get("/ai/agent/memory").json()["data"]["facts"] == []


def test_confirmed_trips_teach_patterns_used_in_the_next_chat(agent_env):
    agent_env.build(
        FIRST_TURN + SECOND_TURN
        + [[("update_trip_draft", {"name": "Next Ride"})], "Where to this time?"]
    )
    create_naran_trip()

    patterns = client.get("/ai/agent/memory").json()["data"]["patterns"]
    assert patterns["usual_start"]["label"] == "Islamabad, Pakistan"
    assert patterns["usual_start_time"]["time"] == "06:30"
    assert patterns["frequent_riders"] == [{"friend_id": 55, "name": "Ali Raza", "count": 1}]
    assert patterns["favourite_conditions"] == ["Chill"]
    assert patterns["recent_destinations"][0]["label"].startswith("Naran")

    # New chat: the model sees the patterns, and fallback chips use them.
    data = chat("new ride please").json()["data"]
    assert data["suggestions"][0] == "From Islamabad"


def test_remembered_places_are_usable_without_searching(agent_env):
    agent_env.build(
        FIRST_TURN + SECOND_TURN
        + [
            [("update_trip_draft", {"name": "Again", "start_place_id": "usual_start", "end_place_id": "recent_dest_1"})],
            "Same route as last time. Which day?",
        ]
    )
    create_naran_trip()
    draft = chat("same as last time").json()["data"]["pending_action"]["draft"]
    assert draft["start_location_cordinates"] == "Islamabad, Pakistan"
    assert draft["end_location_cordinates"].startswith("Naran")
    assert draft["missing"] == ["trip_start_date", "trip_start_time"]


def test_chat_history_endpoints_redraw_the_chat(agent_env):
    agent_env.build(FIRST_TURN + SECOND_TURN)
    session_id = chat("plan a chill weekend ride to Naran with Ali").json()["data"]["session_id"]
    pending = chat("06:30 from Islamabad", session_id=session_id).json()["data"]["pending_action"]

    sessions = client.get("/ai/agent/sessions").json()["data"]["sessions"]
    assert sessions[0]["session_id"] == session_id
    assert sessions[0]["title"] == "Naran Weekend Ride"
    assert sessions[0]["message_count"] == 4

    detail = client.get(f"/ai/agent/sessions/{session_id}").json()["data"]
    roles = [m["role"] for m in detail["messages"]]
    assert roles == ["user", "assistant", "user", "assistant"]
    first_reply = detail["messages"][1]
    assert first_reply["finish_reason"] == "awaiting_input"
    assert first_reply["suggestions"]
    # The Confirm button can be shown again after an app restart...
    assert detail["active_pending_action"]["confirm_token"] == pending["confirm_token"]
    # ...but tokens are never stored inside message history.
    assert "confirm_token" not in detail["messages"][3]["pending_action"]

    confirm(session_id, pending["confirm_token"])
    detail = client.get(f"/ai/agent/sessions/{session_id}").json()["data"]
    assert "active_pending_action" not in detail
    assert detail["messages"][-2] == {**detail["messages"][-2], "role": "user", "content": "Confirm", "kind": "confirmation"}
    assert detail["messages"][-1]["result"]["trip_id"] == 128

    assert client.patch(f"/ai/agent/sessions/{session_id}", json={"title": "Naran!"}).status_code == 200
    assert client.get("/ai/agent/sessions").json()["data"]["sessions"][0]["title"] == "Naran!"
    assert client.delete(f"/ai/agent/sessions/{session_id}").json()["message"] == "Chat deleted"
    assert client.get(f"/ai/agent/sessions/{session_id}").status_code == 404


def test_other_rider_cannot_see_history_or_memory(agent_env):
    agent_env.build([[("remember_fact", {"category": "bike", "fact": "Rides a Honda CB150F"})], "Nice bike!"])
    session_id = chat("I ride a CB150F").json()["data"]["session_id"]

    main_module.app.dependency_overrides[get_current_user] = lambda: {"id": "99", "token": "tok-99"}
    assert client.get(f"/ai/agent/sessions/{session_id}").status_code == 404
    assert client.get("/ai/agent/sessions").json()["data"]["sessions"] == []
    assert client.get("/ai/agent/memory").json()["data"]["facts"] == []


def test_long_chats_are_summarised_in_the_background(agent_env, monkeypatch):
    from app.agent import service as service_module

    monkeypatch.setattr(service_module, "SUMMARY_MIN_BATCH", 2)
    # history limit 12 -> after 7 turns (14 messages), 2 have scrolled out.
    script = []
    for turn in range(7):
        script.append(f"reply {turn}")
    script.append("Rider wants a Naran trip; prefers early starts.")  # summary call
    script.append("ok")  # next turn
    script.append("Summary v2.")  # that turn scrolls 2 more messages out
    llm = agent_env.build(script)

    session_id = None
    for turn in range(7):
        session_id = chat(f"message {turn}", session_id=session_id).json()["data"]["session_id"]
    chat("and now?", session_id=session_id)

    summary_call = llm.calls[7]
    assert "message 0" in summary_call["messages"][1]["content"]
    # The next turn's system prompt carries the summary of scrolled-out messages...
    next_turn_prompt = llm.calls[8]["messages"][0]["content"]
    assert "Rider wants a Naran trip; prefers early starts." in next_turn_prompt
    # ...and the following summary builds on the previous one instead of starting over.
    assert "Rider wants a Naran trip" in llm.calls[9]["messages"][1]["content"]


def test_complete_draft_gets_a_confirm_button_even_if_model_forgets_to_propose(agent_env):
    agent_env.build(
        FIRST_TURN
        + [
            [("search_places", {"query": "Islamabad"})],
            [("update_trip_draft", {"start_place_id": "p2", "trip_start_time": "07:00"})],
            "All set: Islamabad to Naran, Sat 21 Nov 07:00. Ready to go?",  # no propose_action
        ]
    )
    session_id = chat("plan Naran").json()["data"]["session_id"]
    data = chat("7am from Islamabad", session_id=session_id).json()["data"]
    assert data["finish_reason"] == "awaiting_confirmation"
    assert data["pending_action"]["confirm_token"].startswith("act_")
    assert data["pending_action"]["draft"]["trip_start_time"] == "07:00:00"
