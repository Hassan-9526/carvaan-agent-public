"""Retries / failover, turn timeouts, and per-rider usage limits."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, BadRequestError

from app.config import Settings
from app.services.llm import LLMService, LLMServiceError
from tests.test_agent import FIRST_TURN, agent_env, chat, client  # noqa: F401  (fixture import)


# --- Usage limits -------------------------------------------------------------------


def test_messages_per_minute_limit_returns_429_without_calling_the_llm(agent_env):
    llm = agent_env.build(["one", "two", "three"], user_messages_per_minute=2)
    assert chat("hi").status_code == 200
    assert chat("hi again").status_code == 200

    limited = chat("third")
    assert limited.status_code == 429
    body = limited.json()
    assert body["status"] == 0
    assert body["data"]["finish_reason"] == "error"
    assert body["data"]["retryable"] is True
    assert 1 <= body["data"]["retry_after_seconds"] <= 60
    assert limited.headers["Retry-After"] == str(body["data"]["retry_after_seconds"])
    assert len(llm.calls) == 2  # the third message never reached the LLM


def test_daily_token_cap_per_rider(agent_env):
    # Every scripted LLM call "costs" 1050 tokens.
    agent_env.build(["one", "two"], user_tokens_per_day=1500)
    assert chat("hi").status_code == 200  # 1050 tokens used
    assert chat("again").status_code == 200  # 2100 used: over the cap after this turn
    limited = chat("and again")
    assert limited.status_code == 429
    assert "today's chat limit" in limited.json()["message"]

    usage = client.get("/ai/agent/usage").json()["data"]
    assert usage["tokens_last_24h"] == 2100
    assert usage["messages_last_24h"] == 2


def test_global_token_cap_is_a_kill_switch_for_everyone(agent_env):
    from app.dependencies import get_current_user
    import app.main as main_module

    agent_env.build(["one", "two"], global_tokens_per_day=1000)
    assert chat("hi").status_code == 200  # 1050 tokens: global cap now exceeded

    main_module.app.dependency_overrides[get_current_user] = lambda: {"id": "77", "token": "t"}
    other_rider = chat("hello")
    assert other_rider.status_code == 429
    assert "short break" in other_rider.json()["message"]


def test_limits_can_be_disabled(agent_env):
    agent_env.build(["one", "two", "three"], user_messages_per_minute=1, rate_limit_enabled=False)
    assert all(chat(f"m{i}").status_code == 200 for i in range(3))


# --- Failures during a turn ---------------------------------------------------------


def test_llm_failure_is_retryable_and_keeps_draft_progress(agent_env):
    llm = agent_env.build(
        [
            [("update_trip_draft", {"name": "Naran Ride", "trip_start_time": "06:30"})],
            LLMServiceError("OpenAI unreachable"),
            # The rider taps Retry and resends the same message:
            "Got it, 06:30. Where are you heading?",
        ]
    )
    failed = chat("naran ride at 6:30")
    assert failed.status_code == 502
    data = failed.json()["data"]
    assert data["retryable"] is True and data["finish_reason"] == "error"

    retried = chat("naran ride at 6:30", session_id=data["session_id"]).json()["data"]
    assert retried["pending_action"]["draft"]["trip_start_time"] == "06:30"
    assert retried["pending_action"]["draft"]["name"] == "Naran Ride"
    # The retry's prompt already includes the saved draft.
    assert "Naran Ride" in llm.calls[-1]["messages"][0]["content"]


def test_rejected_request_is_not_retryable(agent_env):
    agent_env.build([LLMServiceError("bad request", retryable=False)])
    data = chat("hi").json()["data"]
    assert data["retryable"] is False


def test_turn_timeout(agent_env):
    async def slow():
        await asyncio.sleep(5)

    agent_env.build([slow], agent_turn_timeout_seconds=0.1)
    response = chat("hi")
    assert response.status_code == 504
    assert response.json()["data"]["retryable"] is True


# --- Provider failover (LLMService) -------------------------------------------------


class _FakeCompletions:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def _completion(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
    )


def _service(monkeypatch, outcomes, **settings_kwargs):
    settings = Settings(
        _env_file=None,
        openai_api_key="sk-openai",
        deepseek_api_key="sk-deepseek",
        **settings_kwargs,
    )
    service = LLMService(settings)
    fakes = {provider: _FakeCompletions(outcome) for provider, outcome in outcomes.items()}
    monkeypatch.setattr(
        service,
        "_client",
        lambda provider: SimpleNamespace(chat=SimpleNamespace(completions=fakes[provider])),
    )
    return service, fakes


def _request():
    return httpx.Request("POST", "https://api.example/v1/chat/completions")


def test_failover_to_deepseek_when_openai_is_down(monkeypatch):
    service, fakes = _service(
        monkeypatch,
        {"openai": APIConnectionError(request=_request()), "deepseek": _completion("from deepseek")},
        llm_fallback_provider="deepseek",
    )
    usage: dict = {}
    message = asyncio.run(service.complete([{"role": "user", "content": "hi"}], usage=usage))
    assert message.content == "from deepseek"
    assert fakes["openai"].calls == 1 and fakes["deepseek"].calls == 1
    # fallback_calls makes provider failover visible in the per-turn trace.
    assert usage == {"prompt_tokens": 100, "completion_tokens": 20, "fallback_calls": 1}


def test_sampling_settings_are_sent_and_can_be_omitted(monkeypatch):
    service, fakes = _service(monkeypatch, {"openai": _completion("hi")})
    sent = {}

    async def create(**kwargs):
        sent.update(kwargs)
        return _completion("hi")

    fakes["openai"].create = create
    asyncio.run(service.complete([{"role": "user", "content": "hi"}]))
    assert (sent["temperature"], sent["max_tokens"]) == (0.3, 1024)

    # Reasoning models reject these parameters: an empty env value omits them.
    service, fakes = _service(monkeypatch, {"openai": _completion("hi")}, llm_temperature="", llm_max_tokens="none")
    sent.clear()
    fakes["openai"].create = create
    asyncio.run(service.complete([{"role": "user", "content": "hi"}]))
    assert "temperature" not in sent and "max_tokens" not in sent


def test_no_failover_configured_raises_retryable_error(monkeypatch):
    service, fakes = _service(monkeypatch, {"openai": APIConnectionError(request=_request())})
    with pytest.raises(LLMServiceError) as exc_info:
        asyncio.run(service.complete([{"role": "user", "content": "hi"}]))
    assert exc_info.value.retryable is True


def test_bad_request_does_not_fail_over(monkeypatch):
    bad = BadRequestError(
        "context too long",
        response=httpx.Response(400, request=_request()),
        body=None,
    )
    service, fakes = _service(
        monkeypatch,
        {"openai": bad, "deepseek": _completion("unused")},
        llm_fallback_provider="deepseek",
    )
    with pytest.raises(LLMServiceError) as exc_info:
        asyncio.run(service.complete([{"role": "user", "content": "hi"}]))
    assert exc_info.value.retryable is False
    assert fakes["deepseek"].calls == 0


def test_missing_primary_key_uses_fallback(monkeypatch):
    service, fakes = _service(
        monkeypatch,
        {"openai": _completion("unused"), "deepseek": _completion("fallback only")},
        llm_fallback_provider="deepseek",
    )
    service._settings.openai_api_key = None
    message = asyncio.run(service.complete([{"role": "user", "content": "hi"}]))
    assert message.content == "fallback only"
    assert fakes["openai"].calls == 0


def test_failed_primary_is_skipped_during_cooldown(monkeypatch):
    service, fakes = _service(
        monkeypatch,
        {"openai": APIConnectionError(request=_request()), "deepseek": _completion("deepseek")},
        llm_fallback_provider="deepseek",
    )
    for _ in range(3):
        asyncio.run(service.complete([{"role": "user", "content": "hi"}]))
    # OpenAI was tried once, then skipped while cooling down.
    assert fakes["openai"].calls == 1
    assert fakes["deepseek"].calls == 3

    # After the cooldown OpenAI is tried first again, and used once it recovers.
    service._cooldown_until["openai"] = 0
    fakes["openai"].outcome = _completion("openai back")
    assert asyncio.run(service.complete([{"role": "user", "content": "hi"}])).content == "openai back"
