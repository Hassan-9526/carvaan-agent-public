from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "carvaan-agent"}


def test_chat_rejects_blank_message() -> None:
    response = client.post("/chat", json={"message": "   "})

    assert response.status_code == 422


def test_chat_requires_llm_configuration(monkeypatch) -> None:
    from app.main import llm_service

    monkeypatch.setattr(llm_service._settings, "openai_api_key", None)

    response = client.post("/chat", json={"message": "Hello"})

    assert response.status_code == 503
    assert response.json() == {"detail": "LLM service is not configured."}


def test_chat_uses_conversation_history(monkeypatch, tmp_path) -> None:
    import app.main as main_module
    from app.services.conversations import ConversationStore

    captured_messages = []

    async def fake_generate_response(messages):
        captured_messages.append(messages)
        return f"response {len(captured_messages)}"

    monkeypatch.setattr(
        main_module,
        "conversation_store",
        ConversationStore(str(tmp_path / "test.db")),
    )
    monkeypatch.setattr(main_module.llm_service, "generate_response", fake_generate_response)

    first_response = client.post("/chat", json={"message": "Plan Lahore to Hunza"})

    assert first_response.status_code == 200
    first_body = first_response.json()
    assert first_body["conversation_id"]
    assert captured_messages[0] == [{"role": "user", "content": "Plan Lahore to Hunza"}]

    second_response = client.post(
        "/chat",
        json={
            "message": "Make it 5 days",
            "conversation_id": first_body["conversation_id"],
        },
    )

    assert second_response.status_code == 200
    assert second_response.json()["conversation_id"] == first_body["conversation_id"]
    assert captured_messages[1] == [
        {"role": "user", "content": "Plan Lahore to Hunza"},
        {"role": "assistant", "content": "response 1"},
        {"role": "user", "content": "Make it 5 days"},
    ]


def test_tour_plan_returns_structured_response(monkeypatch) -> None:
    import json

    from app.main import tour_planner

    captured_messages = []

    async def fake_generate_response(messages, system_prompt):
        captured_messages.append((messages, system_prompt))
        return json.dumps(
            {
                "summary": "A steady Lahore to Hunza ride with safe mountain pacing.",
                "recommended_route": ["Lahore", "Islamabad", "Naran", "Hunza"],
                "total_distance_km": 950,
                "difficulty": "challenging",
                "daily_plan": [
                    {
                        "day": 1,
                        "route": "Lahore to Islamabad",
                        "estimated_distance_km": 380,
                        "estimated_ride_hours": 6.5,
                        "fuel_stops": ["Bhera"],
                        "food_stops": ["Kallar Kahar"],
                        "overnight_stop": "Islamabad",
                        "road_notes": ["Motorway riding with service areas."],
                        "safety_notes": ["Start early and hydrate."],
                    }
                ],
                "packing_checklist": ["Riding jacket", "Rain layer"],
                "risk_notes": ["Check mountain road status before departure."],
            }
        )

    monkeypatch.setattr(tour_planner._llm_service, "generate_response", fake_generate_response)

    response = client.post(
        "/tours/plan",
        json={
            "start_city": "Lahore",
            "destination": "Hunza",
            "days": 5,
            "bike_type": "Suzuki GS 150",
            "budget_pkr": 80000,
            "riding_style": "balanced",
            "group_size": 2,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["difficulty"] == "challenging"
    assert body["daily_plan"][0]["overnight_stop"] == "Islamabad"
    assert "Lahore" in captured_messages[0][0][0]["content"]


def test_tour_plan_rejects_invalid_request() -> None:
    response = client.post(
        "/tours/plan",
        json={
            "start_city": "Lahore",
            "destination": "Hunza",
            "days": 0,
        },
    )

    assert response.status_code == 422


def test_tour_plan_rejects_blank_required_city() -> None:
    response = client.post(
        "/tours/plan",
        json={
            "start_city": "   ",
            "destination": "Hunza",
            "days": 5,
        },
    )

    assert response.status_code == 422


def test_tour_plan_rejects_invalid_llm_shape(monkeypatch) -> None:
    from app.main import tour_planner

    async def fake_generate_response(messages, system_prompt):
        return "{}"

    monkeypatch.setattr(tour_planner._llm_service, "generate_response", fake_generate_response)

    response = client.post(
        "/tours/plan",
        json={
            "start_city": "Lahore",
            "destination": "Hunza",
            "days": 5,
        },
    )

    assert response.status_code == 502
    assert response.json() == {"detail": "Tour planner returned an invalid response."}


def test_conversation_management_endpoints(monkeypatch, tmp_path) -> None:
    import app.main as main_module
    from app.services.conversations import ConversationStore

    async def fake_generate_response(messages):
        return "Use the Lahore-Islamabad-Naran-Hunza route."

    monkeypatch.setattr(
        main_module,
        "conversation_store",
        ConversationStore(str(tmp_path / "test.db")),
    )
    monkeypatch.setattr(main_module.llm_service, "generate_response", fake_generate_response)

    chat_response = client.post("/chat", json={"message": "Plan Lahore to Hunza"})
    conversation_id = chat_response.json()["conversation_id"]

    list_response = client.get("/conversations")
    assert list_response.status_code == 200
    assert list_response.json()[0]["id"] == conversation_id

    detail_response = client.get(f"/conversations/{conversation_id}")
    assert detail_response.status_code == 200
    assert [message["role"] for message in detail_response.json()["messages"]] == [
        "user",
        "assistant",
    ]

    rename_response = client.patch(
        f"/conversations/{conversation_id}",
        json={"title": "Hunza tour"},
    )
    assert rename_response.status_code == 200
    assert rename_response.json()["title"] == "Hunza tour"

    delete_response = client.delete(f"/conversations/{conversation_id}")
    assert delete_response.status_code == 204

    missing_response = client.get(f"/conversations/{conversation_id}")
    assert missing_response.status_code == 404


def test_chat_rejects_other_users_conversation(monkeypatch, tmp_path) -> None:
    import app.main as main_module
    from app.dependencies import get_current_user
    from app.services.conversations import ConversationStore

    seen = []

    async def fake_generate_response(messages):
        seen.append(messages)
        return "ok"

    monkeypatch.setattr(main_module, "conversation_store", ConversationStore(str(tmp_path / "t.db")))
    monkeypatch.setattr(main_module.llm_service, "generate_response", fake_generate_response)

    main_module.app.dependency_overrides[get_current_user] = lambda: {"id": "alice", "token": None}
    try:
        first = client.post("/chat", json={"message": "My address is 12 Secret St"})
        conversation_id = first.json()["conversation_id"]

        main_module.app.dependency_overrides[get_current_user] = lambda: {"id": "bob", "token": None}
        stolen = client.post("/chat", json={"message": "hi", "conversation_id": conversation_id})
    finally:
        main_module.app.dependency_overrides.clear()

    assert stolen.status_code == 404
    assert len(seen) == 1  # Bob's request never reached the LLM with Alice's history.
