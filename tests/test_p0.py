"""P0 production fixes: safety checks, enrichment, confirm cards, idempotency,
per-rider locking, auth abuse protection, exposure settings, SQLite WAL."""

import asyncio
import sqlite3
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

import app.main as main_module
from app.agent.drafts import Place, TripDraft
from app.agent.safety import roads_near, sun_times, trip_warnings
from app.agent.service import AgentTurnError
from app.config import Settings
from app.dependencies import get_current_user, reset_auth_state
from app.schemas.agent import AgentChatRequest
from app.services.conversations import ConversationStore
from app.services.geo import decode_polyline
from app.services.laravel import LaravelAuthError
from tests.test_agent import (  # noqa: F401  (agent_env is a fixture)
    FIRST_TURN,
    PLACES,
    SECOND_TURN,
    ScriptedLLM,
    agent_env,
    chat,
    client,
    confirm,
)

PLACES["skardu"] = {"label": "Skardu, Gilgit-Baltistan, Pakistan", "latitude": "35.297100", "longitude": "75.633300"}

ISLAMABAD = Place(label="Islamabad, Pakistan", latitude="33.684400", longitude="73.047900")
SKARDU = Place(label="Skardu, Pakistan", latitude="35.297100", longitude="75.633300")
NARAN = Place(label="Naran, Pakistan", latitude="34.908782", longitude="73.652698")


def encode_polyline(points):
    """Google polyline encoder (test helper; the app only decodes)."""
    out, prev_lat, prev_lng = [], 0, 0
    for lat, lng in points:
        ilat, ilng = round(lat * 1e5), round(lng * 1e5)
        for delta in (ilat - prev_lat, ilng - prev_lng):
            delta = ~(delta << 1) if delta < 0 else delta << 1
            while delta >= 0x20:
                out.append(chr((0x20 | (delta & 0x1F)) + 63))
                delta >>= 5
            out.append(chr(delta + 63))
        prev_lat, prev_lng = ilat, ilng
    return "".join(out)


VIA_BABUSAR = encode_polyline([(33.6844, 73.0479), (35.0817, 73.9264), (35.1462, 74.0482), (35.2971, 75.6333)])


# --- Pure safety logic ----------------------------------------------------------------


@pytest.mark.parametrize(
    "lat,lng,sunrise,sunset",
    [  # Open-Meteo reference times for 2026-11-21 (Asia/Karachi)
        (33.6844, 73.0479, "06:44", "17:02"),  # Islamabad
        (35.2971, 75.6333, "06:38", "16:48"),  # Skardu
        (31.5497, 74.3436, "06:35", "17:01"),  # Lahore
        (24.8607, 67.0011, "06:52", "17:43"),  # Karachi
    ],
)
def test_sun_times_match_open_meteo_within_two_minutes(lat, lng, sunrise, sunset):
    rise, set_ = sun_times(lat, lng, date(2026, 11, 21), 5)

    def minutes(text):
        return int(text[:2]) * 60 + int(text[3:])

    assert abs(rise - minutes(sunrise)) <= 2
    assert abs(set_ - minutes(sunset)) <= 2


def test_decode_polyline_matches_googles_reference_example():
    assert decode_polyline("_p~iF~ps|U_ulLnnqC_mqNvxq`@") == [(38.5, -120.2), (40.7, -120.95), (43.252, -126.453)]
    assert decode_polyline(VIA_BABUSAR)[2] == (35.1462, 74.0482)


def test_roads_near_finds_babusar_on_route_but_not_on_the_kkh():
    assert roads_near(decode_polyline(VIA_BABUSAR)) == ["Babusar Pass road"]
    assert roads_near([(34.8700, 72.9400), (35.4200, 74.1000)]) == []  # Besham, Chilas (KKH)


def _draft(**kwargs):
    base = dict(name="Ride", start=ISLAMABAD, end=SKARDU, trip_start_date="2026-11-21", trip_start_time="05:00")
    return TripDraft(**{**base, **kwargs})


def codes(warnings, severity=None):
    return [w["code"] for w in warnings if severity is None or w["severity"] == severity]


def test_skardu_via_babusar_in_november_is_flagged_on_every_count():
    draft = _draft(
        riding_minutes=1137,  # 18h 57m, as Google returned live
        route_roads=["Babusar Pass road"],
        weather_code=71,
        weather_condition="Light snow",
        temp_min_c=-1,
    )
    warnings = trip_warnings(draft, 5)
    assert codes(warnings, "high") == ["long_day", "after_dark", "road_closed", "severe_weather"]
    assert codes(warnings, "info") == ["dark_start", "freezing"]
    assert "next day" in next(w["message"] for w in warnings if w["code"] == "after_dark")


def test_babusar_is_fine_in_july():
    draft = _draft(trip_start_date="2026-07-18", trip_start_time="06:00", riding_minutes=480, route_roads=["Babusar Pass road"])
    assert "road_closed" not in codes(trip_warnings(draft, 5))


def test_late_start_arrives_after_sunset_and_night_start_is_high():
    evening = _draft(end=NARAN, trip_start_time="12:00", riding_minutes=430)  # arrives 19:55
    assert codes(trip_warnings(evening, 5), "high") == ["after_dark"]
    night = _draft(end=NARAN, trip_start_time="23:00")
    assert codes(trip_warnings(night, 5), "high") == ["dark_start"]


def test_comfortable_day_ride_has_no_warnings():
    draft = _draft(end=NARAN, trip_start_time="07:00", riding_minutes=360, weather_code=1, temp_min_c=4)
    assert trip_warnings(draft, 5) == []


# --- Enrichment: route/weather computed in code, never stale ------------------------


def test_changing_the_date_refreshes_weather_but_not_the_route(agent_env):
    agent_env.weather.by_date["2026-11-22"] = {"summary": "Warm, 13–21°C, overcast", "condition": "Overcast", "weather_code": 3}
    agent_env.build(
        FIRST_TURN
        + SECOND_TURN
        + [[("update_trip_draft", {"trip_start_date": "2026-11-22"})], [("propose_action", {"action": "create_trip"})], "Moved to Sunday."]
    )
    session_id = chat("plan Naran").json()["data"]["session_id"]
    chat("06:30 from Islamabad", session_id=session_id)
    assert len(agent_env.maps.route_calls) == 1
    assert agent_env.weather.calls == ["2026-11-21"]

    data = chat("actually make it sunday", session_id=session_id).json()["data"]
    assert data["pending_action"]["draft"]["trip_start_date"] == "2026-11-22"
    assert data["pending_action"]["draft"]["weather"] == "Warm, 13–21°C, overcast"  # not Saturday's
    assert agent_env.weather.calls == ["2026-11-21", "2026-11-22"]
    assert len(agent_env.maps.route_calls) == 1  # route unchanged, not re-fetched


def test_model_supplied_distance_and_weather_are_ignored(agent_env):
    llm = agent_env.build(
        FIRST_TURN
        + [
            [("search_places", {"query": "Islamabad"})],
            [("update_trip_draft", {"start_place_id": "p2", "total_distance": "1 km", "weather": "Sunny"})],
            "ok",
        ]
    )
    session_id = chat("plan Naran").json()["data"]["session_id"]
    data = chat("from islamabad", session_id=session_id).json()["data"]
    assert data["pending_action"]["draft"]["total_distance"] == "270 km"
    assert data["pending_action"]["draft"]["weather"] == "Cold, 2–9°C, clear"
    assert any("ignored" in note for note in llm.tool_results()[-1]["notes"])


def test_route_failure_clears_stale_values_and_retries_on_next_update(agent_env):
    agent_env.maps.fail_route = True
    llm = agent_env.build(
        FIRST_TURN
        + [[("search_places", {"query": "Islamabad"})], [("update_trip_draft", {"start_place_id": "p2"})], "hmm"]
        + [[("update_trip_draft", {"name": "Naran Ride"})], "better"]
    )
    session_id = chat("plan Naran").json()["data"]["session_id"]
    data = chat("from islamabad", session_id=session_id).json()["data"]
    assert data["pending_action"]["draft"].get("total_distance") is None
    assert any("Couldn't calculate the route" in n for n in llm.tool_results()[-1]["notes"])

    agent_env.maps.fail_route = False
    data = chat("call it Naran Ride", session_id=session_id).json()["data"]
    assert data["pending_action"]["draft"]["total_distance"] == "270 km"


# --- Safety warnings in the conversation -------------------------------------------


SKARDU_TURN = [
    [("search_places", {"query": "Islamabad"}), ("search_places", {"query": "Skardu"})],
    [
        (
            "update_trip_draft",
            {"name": "Islamabad to Skardu", "start_place_id": "p1", "end_place_id": "p2", "trip_start_date": "2026-11-21", "trip_start_time": "05:00"},
        )
    ],
    "Heads up: this is about 19 hours of riding and Babusar is usually closed now. Want to split it?",
]


def test_dangerous_trip_is_not_auto_proposed_and_warnings_reach_the_rider(agent_env):
    agent_env.maps.route = {
        "total_distance": "775 km", "total_time": "18h 57m", "distance_km": 775,
        "duration_minutes": 1137, "polyline": VIA_BABUSAR,
    }
    agent_env.weather.overrides = {"weather_code": 71, "condition": "Light snow", "temp_min_c": -1, "summary": "Cold, -1–8°C, light snow"}
    llm = agent_env.build(
        SKARDU_TURN
        + [[("propose_action", {"action": "create_trip"})], "Understood. Tap Confirm if you're sure."]
    )
    data = chat("islamabad to skardu via babusar this saturday 5am").json()["data"]

    # Complete draft, but serious risks: no Confirm button yet, the rider decides first.
    assert data["finish_reason"] == "awaiting_input"
    assert "confirm_token" not in data["pending_action"]
    assert codes(data["pending_action"]["warnings"], "high") == ["long_day", "after_dark", "road_closed", "severe_weather"]
    # No start time makes a 19-hour ride safe, so "start earlier" is never offered here.
    assert data["suggestions"] == ["Split it into 2 days", "Take another route", "Pick another day", "Go ahead anyway"]
    # The model saw the same warnings in the tool result.
    assert codes(llm.tool_results()[-1]["warnings"], "high")[0] == "long_day"

    # The rider insists: the model may propose, and the card carries the warnings.
    data = chat("I know the risks, go ahead anyway", session_id=data["session_id"]).json()["data"]
    assert data["finish_reason"] == "awaiting_confirmation"
    pending = data["pending_action"]
    assert pending["summary"].startswith("Create trip “Islamabad to Skardu”: Islamabad → Skardu, Sat 21 Nov 2026 at 05:00 · 775 km")
    assert "road_closed" in codes(pending["warnings"])

    # After an app restart the chat history still shows the card with its warnings.
    detail = client.get(f"/ai/agent/sessions/{data['session_id']}").json()["data"]
    assert detail["active_pending_action"]["summary"] == pending["summary"]
    assert "road_closed" in codes(detail["active_pending_action"]["warnings"])


def test_unsafe_time_chips_never_reach_the_rider(agent_env):
    llm = agent_env.build(
        [
            [("search_places", {"query": "Islamabad"}), ("search_places", {"query": "Naran"})],
            [("update_trip_draft", {"name": "Naran Ride", "start_place_id": "p1", "end_place_id": "p2", "trip_start_date": "2026-11-21"})],
            [("suggest_replies", {"suggestions": ["06:30", "10:00", "11pm"]})],
            "What time do you want to leave?",
        ]
    )
    data = chat("islamabad to naran on saturday").json()["data"]
    # 270 km / 7h10m: leaving at 10:00 or 23:00 arrives after sunset.
    assert data["suggestions"] == ["06:30"]
    trace = main_module.app.state.agent.traces.get(data["turn_id"], "42")
    assert trace["unsafe_chips_removed"] == 2
    # The model was given the daylight window to choose from.
    window = llm.tool_results()[-2]["start_window"]
    assert window["possible"] and window["latest"] == "09:00"


# --- Join / bookmark: only trips actually looked up -----------------------------------


def test_unseen_trip_ids_cannot_be_proposed(agent_env):
    llm = agent_env.build([[("propose_action", {"action": "bookmark_trip", "trip_id": 5})], "Which trip?"])
    data = chat("bookmark trip 5").json()["data"]
    assert "hasn't been looked up" in llm.tool_results()[-1]["error"]
    assert data["finish_reason"] == "stop"


def test_bookmark_card_uses_the_real_trip_and_toggle_direction(agent_env):
    llm = agent_env.build(
        [[("list_my_trips", {})], [("propose_action", {"action": "bookmark_trip", "trip_id": 128})], "Tap Confirm.", "Sure."]
    )
    data = chat("unbookmark my naran ride").json()["data"]
    pending = data["pending_action"]
    assert pending["summary"] == "Remove bookmark from “Naran Weekend Ride” (#128): Islamabad → Naran, Sun 22 Nov 2026 at 06:30"
    assert confirm(data["session_id"], pending["confirm_token"]).json()["message"] == "Bookmark updated"
    assert ("POST", "/api/toggle-bookmark", {"type": "trip", "type_id": 128}, "Bearer tok-42") in agent_env.laravel.requests

    # Seen trips stay available to the model on later turns.
    chat("thanks", session_id=data["session_id"])
    assert "#128 Naran Weekend Ride" in llm.calls[-1]["messages"][0]["content"]


def test_join_rules(agent_env):
    llm = agent_env.build(
        [
            [("list_my_trips", {})],
            [("propose_action", {"action": "join_trip", "trip_id": 128})],
            [("propose_action", {"action": "join_trip", "trip_id": 130})],
            "Tap Confirm to ask to join.",
        ]
    )
    data = chat("join the murree ride").json()["data"]
    assert "created this trip" in llm.tool_results()[-2]["error"]  # can't join your own trip
    assert data["pending_action"]["summary"] == "Ask to join “Murree Chai Run” (#130): Islamabad → Murree, Sat 28 Nov 2026 at 07:00"


# --- Idempotency and per-rider locking ------------------------------------------------


def test_retried_message_id_returns_the_same_reply_without_rerunning(agent_env):
    llm = agent_env.build(["Hello rider!"])
    first = chat("hi", message_id="msg-0001").json()
    again = chat("hi", message_id="msg-0001").json()
    assert again == first
    assert len(llm.calls) == 1
    session = client.get(f"/ai/agent/sessions/{first['data']['session_id']}").json()["data"]
    assert len(session["messages"]) == 2
    assert client.get("/ai/agent/usage").json()["data"]["messages_last_24h"] == 1


def test_cancel_is_idempotent_and_superseded_tokens_explain_themselves(agent_env):
    agent_env.build(FIRST_TURN + SECOND_TURN + [[("propose_action", {"action": "create_trip"})], "Here it is again."])
    session_id = chat("plan Naran").json()["data"]["session_id"]
    old_token = chat("06:30 from Islamabad", session_id=session_id).json()["data"]["pending_action"]["confirm_token"]
    new_token = chat("show it again", session_id=session_id).json()["data"]["pending_action"]["confirm_token"]

    stale = confirm(session_id, old_token)
    assert stale.status_code == 409
    assert "replaced by a newer version" in stale.json()["message"]

    assert confirm(session_id, new_token, approved=False).json()["message"] == "Cancelled"
    assert confirm(session_id, new_token, approved=False).json()["message"] == "Cancelled"  # double tap
    late = confirm(session_id, new_token)
    assert late.status_code == 409 and "You cancelled this" in late.json()["message"]


class SlowLLM(ScriptedLLM):
    delay = 0.2

    async def complete(self, *args, **kwargs):
        await asyncio.sleep(self.delay)
        return await super().complete(*args, **kwargs)


def test_two_messages_at_once_are_processed_in_order_without_losing_data(agent_env):
    agent_env.build(
        [[("update_trip_draft", {"name": "Naran Ride"})], "Named it.", [("update_trip_draft", {"trip_start_time": "06:30"})], "Time set."],
        llm_class=SlowLLM,
    )
    service = main_module.app.state.agent
    user = {"id": "42", "token": "tok-42"}
    session_id = service._conversations.create_conversation("42")

    async def both():
        return await asyncio.gather(
            service.chat(user, AgentChatRequest(session_id=session_id, message="call it Naran Ride")),
            service.chat(user, AgentChatRequest(session_id=session_id, message="leave at 06:30")),
        )

    replies = asyncio.run(both())
    assert [r.reply for r in replies] == ["Named it.", "Time set."]
    draft = service._store.load_state(session_id, "42")["draft"]
    assert (draft["name"], draft["trip_start_time"]) == ("Naran Ride", "06:30")


def test_a_message_that_waits_too_long_gets_a_retryable_409(agent_env):
    SlowLLM.delay = 0.5
    try:
        agent_env.build(["first", "second"], llm_class=SlowLLM, turn_lock_wait_seconds=0.05)
        service = main_module.app.state.agent
        user = {"id": "42", "token": "tok-42"}

        async def both():
            return await asyncio.gather(
                service.chat(user, AgentChatRequest(message="one")),
                service.chat(user, AgentChatRequest(message="two")),
                return_exceptions=True,
            )

        results = asyncio.run(both())
    finally:
        SlowLLM.delay = 0.2
    busy = [r for r in results if isinstance(r, AgentTurnError)]
    assert len(busy) == 1 and busy[0].status_code == 409 and busy[0].retryable


# --- Auth abuse protection --------------------------------------------------------------


class CountingLaravel:
    def __init__(self):
        self.calls = 0

    async def get_authenticated_user(self, token):
        self.calls += 1
        if token == "good":
            return {"id": "42", "token": token, "profile": {}}
        raise LaravelAuthError("Invalid or expired token.", 401)


def _auth(token, ip, settings, laravel):
    return asyncio.run(
        get_current_user(
            request=SimpleNamespace(client=SimpleNamespace(host=ip)),
            credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials=token),
            settings=settings,
            laravel=laravel,
        )
    )


def _status(token, ip, settings, laravel):
    try:
        _auth(token, ip, settings, laravel)
        return 200
    except HTTPException as exc:
        return exc.status_code


@pytest.fixture
def auth_settings():
    reset_auth_state()
    yield Settings(_env_file=None, laravel_base_url="https://laravel.test/api", auth_failures_per_ip=3, auth_failures_global_per_minute=6)
    reset_auth_state()


def test_rejected_token_is_not_rechecked_with_laravel(auth_settings):
    laravel = CountingLaravel()
    assert _status("bad", "1.1.1.1", auth_settings, laravel) == 401
    assert _status("bad", "1.1.1.1", auth_settings, laravel) == 401
    assert laravel.calls == 1
    assert _status("good", "1.1.1.1", auth_settings, laravel) == 200
    assert _status("good", "1.1.1.1", auth_settings, laravel) == 200
    assert laravel.calls == 2  # valid token cached too


def test_repeated_failures_from_one_ip_are_throttled(auth_settings):
    laravel = CountingLaravel()
    assert [_status(f"bad-{i}", "6.6.6.6", auth_settings, laravel) for i in range(3)] == [401, 401, 401]
    assert _status("bad-x", "6.6.6.6", auth_settings, laravel) == 429
    assert laravel.calls == 3  # the throttled attempt never reached Laravel
    assert _status("good", "7.7.7.7", auth_settings, laravel) == 200  # other riders unaffected


def test_global_failure_flood_is_cut_off(auth_settings):
    laravel = CountingLaravel()
    for i in range(6):
        _status(f"bad-{i}", f"10.0.0.{i}", auth_settings, laravel)
    assert _status("bad-new", "10.0.0.99", auth_settings, laravel) == 429
    assert laravel.calls == 6


# --- Exposure & storage settings --------------------------------------------------------


def test_legacy_endpoints_and_docs_are_off_in_production():
    production = Settings(_env_file=None, environment="production")
    assert production.legacy_enabled is False and production.docs_enabled is False
    development = Settings(_env_file=None, environment="development")
    assert development.legacy_enabled is True and development.docs_enabled is True
    forced = Settings(_env_file=None, environment="production", legacy_endpoints_enabled=True)
    assert forced.legacy_enabled is True


def test_sqlite_runs_in_wal_mode(tmp_path):
    path = tmp_path / "wal.db"
    ConversationStore(str(path))
    assert sqlite3.connect(path).execute("PRAGMA journal_mode").fetchone()[0] == "wal"
