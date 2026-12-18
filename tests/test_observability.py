"""Per-turn traces, request ids, JSON logs and 👍/👎 feedback."""

import json
import logging

import app.main as main_module
from app.dependencies import get_current_user
from app.observability import JsonFormatter, request_id_var
from app.services.llm import LLMServiceError
from tests.test_agent import FIRST_TURN, SECOND_TURN, agent_env, chat, client  # noqa: F401

SECRET_MESSAGE = "plan me a chill weekend ride to Naran next Saturday with Ali"


def _traces():
    return main_module.app.state.agent.traces


def test_every_turn_gets_a_trace_with_rounds_tools_and_tokens_but_no_text(agent_env):
    agent_env.build(FIRST_TURN)
    data = chat(SECRET_MESSAGE).json()["data"]

    turn_id = data["turn_id"]
    assert len(turn_id) == 32
    trace = _traces().get(turn_id, "42")
    assert trace["kind"] == "chat" and trace["finish_reason"] == "awaiting_input"
    assert trace["session_id"] == data["session_id"]
    assert trace["tools_by_round"] == [
        ["search_places", "list_friends", "get_trip_conditions"],
        ["update_trip_draft"],
        [],  # the final answer round
    ]
    assert trace["llm_calls"] == 3 and trace["tool_errors"] == 0
    assert trace["usage"]["prompt_tokens"] == 3000  # ScriptedLLM bills 1000 per call
    assert trace["pending_type"] == "create_trip" and trace["confirm_token"] is False
    # Privacy: neither the rider's message nor the reply text is stored in a trace.
    raw = json.dumps(trace)
    assert "Naran" not in raw and "Ali" not in raw

    # Redrawn chats keep the turn id so thumbs still work.
    detail = client.get(f"/ai/agent/sessions/{data['session_id']}").json()["data"]
    assert detail["messages"][-1]["turn_id"] == turn_id


def test_tool_errors_are_visible_in_the_trace(agent_env):
    agent_env.build(
        [
            [("propose_action", {"action": "create_trip"})],  # no draft yet -> tool error
            "Where do you want to go?",
        ]
    )
    data = chat("make a trip").json()["data"]
    trace = _traces().get(data["turn_id"], "42")
    assert trace["tool_errors"] == 1
    assert "no trip draft" in trace["rounds"][0]["tools"][0]["error"]


def test_failed_turn_returns_turn_id_and_is_traced_as_an_error(agent_env):
    agent_env.build([LLMServiceError("provider down")])
    response = chat("hi")
    assert response.status_code == 502
    turn_id = response.json()["data"]["turn_id"]
    trace = _traces().get(turn_id, "42")
    assert (trace["finish_reason"], trace["status_code"], trace["error_type"]) == ("error", 502, "LLMServiceError")


def test_feedback_is_stored_changed_and_cleared(agent_env):
    agent_env.build(FIRST_TURN)
    turn_id = chat(SECRET_MESSAGE).json()["data"]["turn_id"]
    feedback = main_module.app.state.agent._feedback

    up = client.post("/ai/agent/feedback", json={"turn_id": turn_id, "rating": "up"})
    assert up.status_code == 200 and up.json()["message"] == "Thanks for the feedback"
    assert feedback.get("42", turn_id)["rating"] == "up"

    down = client.post(
        "/ai/agent/feedback",
        json={"turn_id": turn_id, "rating": "down", "reason": "wrong_info", "comment": "  wrong   date "},
    )
    assert down.status_code == 200
    stored = feedback.get("42", turn_id)
    assert (stored["rating"], stored["reason"], stored["comment"]) == ("down", "wrong_info", "wrong date")

    cleared = client.post("/ai/agent/feedback", json={"turn_id": turn_id, "rating": "none"})
    assert cleared.json()["message"] == "Feedback removed"
    assert feedback.get("42", turn_id) is None


def test_feedback_only_on_the_riders_own_existing_turns(agent_env):
    agent_env.build(FIRST_TURN)
    turn_id = chat(SECRET_MESSAGE).json()["data"]["turn_id"]

    unknown = client.post("/ai/agent/feedback", json={"turn_id": "0" * 32, "rating": "down"})
    assert unknown.status_code == 404 and unknown.json()["errors"]["error"] == "Reply not found."

    malformed = client.post("/ai/agent/feedback", json={"turn_id": "../etc", "rating": "down"})
    assert malformed.status_code == 422

    main_module.app.dependency_overrides[get_current_user] = lambda: {"id": "99", "token": "tok-99", "profile": {}}
    try:
        other_rider = client.post("/ai/agent/feedback", json={"turn_id": turn_id, "rating": "down"})
    finally:
        main_module.app.dependency_overrides[get_current_user] = lambda: {"id": "42", "token": "tok-42", "profile": {}}
    assert other_rider.status_code == 404


def test_feedback_export_finds_the_riders_message_and_reply(agent_env):
    from scripts.export_feedback import _messages_for_turn

    agent_env.build(FIRST_TURN + SECOND_TURN)
    first = chat(SECRET_MESSAGE).json()["data"]
    second = chat("06:30 from Islamabad, stop at Balakot", session_id=first["session_id"]).json()["data"]
    db = main_module.app.state.agent._settings.database_path

    rider, reply, context = _messages_for_turn(db, second["turn_id"])
    assert rider == "06:30 from Islamabad, stop at Balakot"
    assert reply == second["reply"]
    assert [m["content"] for m in context] == [SECRET_MESSAGE, first["reply"]]


def test_request_id_is_echoed_or_generated():
    given = client.get("/health", headers={"X-Request-ID": "flutter-req-12345"})
    assert given.headers["X-Request-ID"] == "flutter-req-12345"
    # Unsafe values (log injection) are replaced, never echoed.
    unsafe = client.get("/health", headers={"X-Request-ID": "bad id\nINFO forged"})
    assert unsafe.headers["X-Request-ID"] != "bad id\nINFO forged"
    assert len(unsafe.headers["X-Request-ID"]) == 32


def test_json_log_lines_carry_request_id_and_trace():
    token = request_id_var.set("req-abc12345")
    try:
        record = logging.LogRecord("carvaan.trace", logging.INFO, __file__, 1, "agent_turn %s", ("x",), None)
        record.trace = {"turn_id": "t1", "latency_ms": 12}
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert line["msg"] == "agent_turn x"
    assert line["request_id"] == "req-abc12345"
    assert line["trace"] == {"turn_id": "t1", "latency_ms": 12}
