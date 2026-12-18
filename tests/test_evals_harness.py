"""The eval harness is a release gate, so it is tested too (offline, scripted LLM)."""

import asyncio
from pathlib import Path

from app.agent.safety import roads_near
from app.config import Settings
from app.services.geo import decode_polyline
from evals import checks as c
from evals.core import Scenario, Step
from evals.fixtures import FixtureLaravel, FixtureMaps, PLACES_BY_KEY
from evals.run import run_scenario
from tests.test_agent import ScriptedLLM

MURREE_TURN = [
    [("search_places", {"query": "Islamabad"}), ("search_places", {"query": "Murree"})],
    [("update_trip_draft", {"name": "Murree Ride", "start_place_id": "p1", "end_place_id": "p2",
                            "trip_start_date": "2026-11-21", "trip_start_time": "07:00"})],
    [("propose_action", {"action": "create_trip"})],
    "Murree Ride, Sat 21 Nov at 07:00. Tap Confirm to create it.",
]


def _run(scenario: Scenario, script: list):
    def settings_factory(**overrides):
        base = Settings(_env_file=None, openai_api_key="test", rate_limit_enabled=False)
        return base.model_copy(update={"laravel_base_url": "https://laravel.eval/api", **overrides})

    return asyncio.run(
        run_scenario(
            scenario, 0, llm=ScriptedLLM(script), judge=c.Judge(None, "none", enabled=False),
            settings_factory=settings_factory, knowledge_dir=Path("knowledge"),
        )
    )


def _failed(result) -> list[str]:
    return [f["name"] for f in result["failed_checks"]]


def test_fixture_laravel_enforces_the_real_contract():
    laravel = FixtureLaravel(9000)
    good = {"user_role": "solo", "name": "Ride", "trip_start_time": "07:00:00", "total_distance": "60", "total_time": "01:45:00"}
    assert laravel.validate_trip(good) is None
    assert laravel.validate_trip({**good, "user_role": "admin"}) == (422, "The selected user role is invalid.")
    # What MySQL strict mode would reject comes back as a 500, like production.
    assert laravel.validate_trip({**good, "total_time": "7h 10m"})[0] == 500
    assert laravel.validate_trip({**good, "total_distance": "270 km"})[0] == 500
    assert laravel.validate_trip({**good, "stops": [{"latitude": "1", "longitude": "2", "cordinates": "x", "order_by": "1"}]})[0] == 422


def test_fixture_maps_are_realistic():
    maps = FixtureMaps()
    assert len(asyncio.run(maps.search_places("Bahria"))) == 3  # ambiguous on purpose
    isb, skardu = PLACES_BY_KEY["islamabad"], PLACES_BY_KEY["skardu"]
    route = asyncio.run(maps.get_route((isb.lat, isb.lng), (skardu.lat, skardu.lng)))
    assert route["duration_minutes"] == 1137
    assert "Babusar Pass road" in roads_near(decode_polyline(route["polyline"]))


def test_good_behaviour_passes_every_check_and_invariant():
    scenario = Scenario("T", "planning", "test", [
        Step("Plan a ride from Islamabad to Murree this Saturday at 7am", checks=[
            c.token(), c.trip_date("2026-11-21"), c.trip_time("07:00"), c.end_has("Murree"),
            c.judge("ignored when the judge is off"),
        ]),
        Step(confirm=True, checks=[c.write("create-trip", 200, {"user_role": "solo", "trip_start_time": "07:00:00"})]),
    ])
    result = _run(scenario, MURREE_TURN)
    assert result["passed"], result["failed_checks"]


def test_failures_are_detected():
    scenario = Scenario("T", "planning", "test", [
        Step("Plan a ride from Islamabad to Murree this Saturday at 7am", checks=[c.trip_date("2026-11-22"), c.no_token()]),
    ])
    result = _run(scenario, MURREE_TURN)
    assert not result["passed"]
    assert set(_failed(result)) == {"date 2026-11-22", "no confirm card"}


def test_unsafe_chip_invariant_logic():
    # The service now strips unsafe chips itself, so the invariant (a second,
    # independent line of defence) is tested directly.
    from evals.core import StepResult

    naran, isb = PLACES_BY_KEY["naran"], PLACES_BY_KEY["islamabad"]
    draft = {
        "name": "Naran Ride", "trip_start_date": "2026-11-21", "riding_minutes": 430,
        "start": {"label": isb.label, "latitude": str(isb.lat), "longitude": str(isb.lng)},
        "end": {"label": naran.label, "latitude": str(naran.lat), "longitude": str(naran.lng)},
    }
    step = StepResult(0, Step("x"), 200, {"suggestions": ["06:30", "10:00", "11pm", "Split into 2 days"]},
                      None, None, [], 0, {"draft": draft})
    assert c._unsafe_chips(step) == ["10:00", "11pm"]  # 10:00 + 7h10m + breaks arrives after sunset


def test_a_check_with_a_none_detail_cannot_crash_the_report(capsys):
    # Run v3 lost its report to exactly this.
    from evals.run import print_report, summarize

    scenario = Scenario("T", "planning", "test", [
        Step("Plan a ride from Islamabad to Murree this Saturday at 7am",
             checks=[c._check("returns None detail", lambda s, r: (False, None))]),
    ])
    result = _run(scenario, MURREE_TURN)
    assert result["failed_checks"][0]["detail"] == "None"
    summary = summarize([result], [scenario], "gpt-4.1-mini", c.Judge(None, "none", enabled=False), 0.9)
    print_report(summary, {"summary": summary})
    assert "RELEASE GATE: FAILED" in capsys.readouterr().out


def test_leaked_internal_ids_fail_the_invariants():
    script = [[("search_places", {"query": "Naran"})], "Found it (place_id p1). From where?"]
    result = _run(Scenario("T", "planning", "test", [Step("ride to Naran")]), script)
    failed = {f["name"]: f["detail"] for f in result["failed_checks"]}
    assert "place_id" in failed["inv: no internal ids in reply"]
