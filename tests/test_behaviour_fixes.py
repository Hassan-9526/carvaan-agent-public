"""Fixes driven by the first live eval run (evals/reports/run-baseline-v0.json)."""

from app.agent.drafts import Place, TripDraft
from app.agent.language import detect_language, language_instruction, multi_day_instruction
from app.agent.safety import clock_times_in, safe_start_chips, start_window, trip_warnings
from app.agent.summaries import _short
from app.agent.tools import match_friend_names
from tests.test_agent import PLACES, agent_env, chat  # noqa: F401

ISLAMABAD = Place(label="Islamabad, Pakistan", latitude="33.684400", longitude="73.047900")
NARAN = Place(label="Naran, Khyber Pakhtunkhwa, Pakistan", latitude="34.908600", longitude="73.650000")
HUNZA = Place(label="Karimabad, Hunza, Gilgit-Baltistan, Pakistan", latitude="36.316700", longitude="74.650000")


def _results(llm):
    """Each tool result once, in order (the last LLM call carries the whole history)."""
    import json as _json
    return [_json.loads(m["content"]) for m in llm.calls[-1]["messages"] if m["role"] == "tool"]


# --- Language ---------------------------------------------------------------------


def test_language_detection():
    assert detect_language("kal subha 7 baje islamabad se murree jana hai") == "roman_urdu"
    assert detect_language("bhai Saturday ko Naran ka plan banao") == "roman_urdu"
    assert detect_language("theek hai") == "roman_urdu"
    assert detect_language("ہفتے کو صبح آٹھ بجے اسلام آباد سے مری جانا ہے") == "urdu"
    # English must not be mistaken for Roman Urdu.
    for english in (
        "Plan a ride from Islamabad to Murree this Saturday at 7am",
        "I want to ride to Naran with Ali",
        "show me rides near me",
        "Take me to the main road to Murree",
    ):
        assert detect_language(english) == "english", english
    assert language_instruction("Plan a ride to Murree") is None
    assert "Roman Urdu" in language_instruction("kal murree jana hai")


def test_multi_day_requests_are_detected():
    for text in (
        "plan a 5 day tour to hunza from lahore starting next monday",
        "3-day trip to Skardu",
        "a ride to Swat for three days",
        "Hunza ka 5 din ka plan banao",
        "Split it into 2 days",
        "a week-long tour of the north",
    ):
        assert multi_day_instruction(text), text
    for text in (
        "Plan a ride to Murree in 2 days",  # a date, not a tour length
        "ride to Naran on Saturday",
        "I ride every day",
    ):
        assert multi_day_instruction(text) is None, text


# --- Friends by name ------------------------------------------------------------------


def test_friend_names_are_matched_in_code():
    friends = {"55": "Ali Raza", "61": "Sara Khan", "70": "Ali Ahmed"}
    assert match_friend_names(["Sara"], friends) == ([61], [])
    assert match_friend_names(["ali raza", "SARA KHAN"], friends) == ([55, 61], [])
    ids, errors = match_friend_names(["Ali"], friends)
    assert ids == [] and "several friends (Ali Raza, Ali Ahmed)" in errors[0]
    ids, errors = match_friend_names(["Zain"], friends)
    assert ids == [] and "No friend named 'Zain'" in errors[0]


def test_riders_by_name_need_no_separate_lookup_round(agent_env):
    PLACES["murree"] = {"label": "Murree, Punjab, Pakistan", "latitude": "33.907000", "longitude": "73.394300"}
    llm = agent_env.build(
        [
            [("search_places", {"query": "Islamabad"}), ("search_places", {"query": "Murree"})],
            [("update_trip_draft", {"name": "Murree Ride", "start_place_id": "p1", "end_place_id": "p2",
                                    "trip_start_date": "2026-11-22", "trip_start_time": "08:00", "rider_names": ["Ali"]})],
            [("propose_action", {"action": "create_trip"})],
            "Tap Confirm.",
        ]
    )
    data = chat("Murree on Sunday 8am from Islamabad with Ali").json()["data"]
    assert data["pending_action"]["draft"]["users"] == [55]
    assert data["pending_action"]["draft"]["user_role"] == "group"
    assert "with Ali Raza" in data["pending_action"]["summary"]
    # The friends list was fetched by code inside update_trip_draft.
    assert [r[1] for r in agent_env.laravel.requests].count("/api/my-friends-list") == 1
    assert "errors" not in _results(llm)[2]


# --- Start window ------------------------------------------------------------------------


def _draft(**kwargs):
    base = dict(name="Ride", start=ISLAMABAD, end=NARAN, trip_start_date="2026-11-21", riding_minutes=430)
    return TripDraft(**{**base, **kwargs})


def test_start_window_and_safe_chips():
    window = start_window(_draft(), 5.0)
    # Sunrise 06:45 at Islamabad -> earliest 06:15; sunset 16:58 at Naran minus 7h55m -> 09:03 -> 09:00.
    assert window == {
        "sunrise": "06:45", "sunset_at_destination": "16:58", "riding_with_breaks": "7h 55m",
        "possible": True, "earliest": "06:15", "latest": "09:00",
    }
    assert safe_start_chips(_draft(), 5.0) == ["06:15", "07:15", "09:00"]
    assert start_window(_draft(riding_minutes=None), 5.0) is None


def test_no_daylight_window_never_suggests_an_earlier_start():
    draft = _draft(end=HUNZA, riding_minutes=1290, trip_start_time="05:00")
    window = start_window(draft, 5.0)
    assert window["possible"] is False and "earliest" not in window
    assert safe_start_chips(draft, 5.0) == []
    after_dark = next(w for w in trip_warnings(draft, 5.0) if w["code"] == "after_dark")
    assert "add an overnight stop" in after_dark["message"] and "Leave by" not in after_dark["message"]

    fixable = _draft(trip_start_time="12:00")
    message = next(w for w in trip_warnings(fixable, 5.0) if w["code"] == "after_dark")["message"]
    assert "Leave by 09:00" in message


def test_clock_times_in_chips():
    assert clock_times_in("Start at 06:00") == [360]
    assert clock_times_in("11pm") == [1380]
    assert clock_times_in("7:30 am") == [450]
    assert clock_times_in("12 am") == [0]
    assert clock_times_in("Split it into 2 days") == []
    assert clock_times_in("60% chance") == []


# --- Wrong actions & existing trips (eval run v2) -----------------------------------------

NARAN_COORDS = {
    "start_location_latitude": "33.684400", "start_location_longitude": "73.047900",
    "end_location_latitude": "34.908600", "end_location_longitude": "73.650000",
}


def test_an_edit_that_changes_nothing_is_refused(agent_env):
    # Eval T02: asked to remove a bookmark, the model proposed a no-op edit and
    # described it as removing the bookmark.
    agent_env.laravel.trips[0].update(NARAN_COORDS)
    llm = agent_env.build(
        [[("start_trip_edit", {"trip_name": "my Naran Weekend Ride"})], [("propose_action", {"action": "edit_trip"})], "Done?"]
    )
    data = chat("remove the bookmark from my naran ride").json()["data"]
    loaded, proposed = _results(llm)[:2]
    assert loaded["type"] == "edit_trip"  # found by name, no id needed
    assert "changes nothing" in proposed["error"]
    # The refusal names the right call, with the real current state, so the model can recover.
    assert "action='bookmark_trip' and trip_id=128" in proposed["error"]
    assert "currently bookmarked" in proposed["error"]
    assert "confirm_token" not in (data.get("pending_action") or {})  # the safety net doesn't propose it either


SAVED_NARAN = {
    "start_location_latitude": "33.6844000", "start_location_longitude": "73.0479000",
    "end_location_latitude": "34.9086000", "end_location_longitude": "73.6500000",
    "conditions": [{"id": 2, "name": "Scenic"}],
    "partners_approved": [{"user_id": 55, "user": {"id": 55, "name": "Ali Raza"}}],
}


def test_research_is_not_a_change_but_a_dropped_vibe_is_shown_on_the_card(agent_env):
    # Eval run v7: "remove the bookmark" became an edit that re-searched both
    # places (6- vs 7-decimal coordinates) and dropped the Scenic vibe, and the
    # card didn't say what would change. Now coordinates within ~100 m are the
    # same place, and the card lists every change first.
    agent_env.laravel.trips[0].update(SAVED_NARAN)
    agent_env.build(
        [
            [("start_trip_edit", {"trip_id": 128})],
            [("search_places", {"query": "Islamabad"}), ("search_places", {"query": "Naran"})],
            [("update_trip_draft", {"start_place_id": "p1", "end_place_id": "p2"})],
            [("propose_action", {"action": "edit_trip"})],
            "Nothing to change?",
        ]
    )
    data = chat("remove the bookmark from the naran ride").json()["data"]
    assert "confirm_token" not in (data.get("pending_action") or {})  # re-search only: refused

    agent_env.build(
        [
            [("start_trip_edit", {"trip_id": 128})],
            [("update_trip_draft", {"clear_fields": ["conditions"]})],
            [("propose_action", {"action": "edit_trip"})],
            "Tap Confirm.",
        ]
    )
    summary = chat("remove the bookmark from the naran ride").json()["data"]["pending_action"]["summary"]
    assert summary.startswith("Update trip #128 “Naran Weekend Ride” — changing: vibes: removed Scenic.")
    assert "start " not in summary.split("Trip after")[0]  # no phantom start/destination change


def test_vibes_are_matched_in_code():
    from app.agent.tools import match_vibes

    conditions = {"2": "Scenic", "3": "Chill", "5": "Off-road"}
    assert match_vibes(["chill", "Scenic route"], conditions) == ([3, 2], [])
    assert match_vibes(["off road"], conditions) == ([5], [])
    ids, errors = match_vibes(["spooky"], conditions)
    assert ids == [] and "Available vibes: Scenic, Chill, Off-road" in errors[0]


def test_vibes_need_no_separate_lookup_round(agent_env):
    llm = agent_env.build([[("update_trip_draft", {"name": "Ride", "vibes": ["chill", "scenic"]})], "ok"])
    data = chat("a chill scenic ride").json()["data"]
    assert sorted(data["pending_action"]["draft"]["conditions"]) == [2, 3]
    assert "errors" not in _results(llm)[0]


def test_searching_for_the_riders_own_location_resolves_in_code(agent_env):
    # Eval run v8: the model called search_places("current_location") and,
    # finding nothing, asked the rider what "here" meant.
    llm = agent_env.build(
        [[("search_places", {"query": "current_location"}), ("search_places", {"query": "my location"})], "ok"]
    )
    chat("take me to murree from here")
    first, second = _results(llm)
    assert first["results"] == [{"place_id": "current_location", "label": "Current location"}]
    assert second["results"][0]["place_id"] == "current_location"
    # Home is only known after the profile was loaded.
    llm = agent_env.build([[("search_places", {"query": "home"})], "ok"])
    chat("from home")
    assert _results(llm)[0]["results"] == [] and "isn't available" in _results(llm)[0]["note"]


def test_edit_card_names_riders_and_times():
    from app.agent.summaries import edit_changes

    draft = TripDraft(type="edit_trip", trip_id=1, name="Ride", start=ISLAMABAD, end=NARAN,
                      trip_start_date="2026-11-22", trip_start_time="06:30", users=[55])
    draft.original_snapshot = draft.editable_snapshot()
    draft.trip_start_time, draft.users = "08:00", [55, 61]
    assert edit_changes(draft, {"55": "Ali Raza", "61": "Sara Khan"}) == ["start time 06:30 → 08:00", "riders: +Sara Khan"]


def test_trip_edit_by_name_with_a_real_change(agent_env):
    agent_env.laravel.trips[0].update(NARAN_COORDS)
    agent_env.build(
        [
            [("start_trip_edit", {"trip_name": "Naran Weekend Ride"})],
            [("update_trip_draft", {"trip_start_time": "08:00"})],
            [("propose_action", {"action": "edit_trip"})],
            "Tap Confirm.",
        ]
    )
    pending = chat("move my Naran Weekend Ride to 8am").json()["data"]["pending_action"]
    assert pending["type"] == "edit_trip" and pending["draft"]["trip_id"] == 128
    assert pending["draft"]["trip_start_time"] == "08:00:00"


def test_trip_name_of_someone_elses_trip_cannot_be_edited(agent_env):
    llm = agent_env.build([[("start_trip_edit", {"trip_name": "Murree Chai Run"})], "Sorry."])
    chat("change the murree chai run to 9am")
    assert "created by another rider" in _results(llm)[0]["error"]


def test_missing_trip_id_error_lists_the_trips_seen(agent_env):
    llm = agent_env.build([[("list_my_trips", {})], [("propose_action", {"action": "bookmark_trip"})], "?"])
    chat("bookmark the naran ride")
    error = _results(llm)[1]["error"]
    assert "#128 Naran Weekend Ride" in error and "#130 Murree Chai Run" in error


# --- Names and chips ------------------------------------------------------------------------


def test_trip_name_is_made_up_by_code_and_follows_the_route():
    draft = TripDraft(start=ISLAMABAD, end=NARAN)
    draft.apply_auto_name()
    assert (draft.name, draft.name_is_auto) == ("Islamabad to Naran Ride", True)
    draft.end = HUNZA
    draft.apply_auto_name()
    assert draft.name == "Islamabad to Karimabad Ride"
    draft.name, draft.name_is_auto = "Hunza Gang", False  # the rider's own name is kept
    draft.apply_auto_name()
    assert draft.name == "Hunza Gang"


def test_a_fixable_night_ride_always_offers_a_safe_start_chip(agent_env):
    data = None
    agent_env.build(
        [
            [("search_places", {"query": "Islamabad"}), ("search_places", {"query": "Naran"})],
            [("update_trip_draft", {"start_place_id": "p1", "end_place_id": "p2", "trip_start_date": "2026-11-21", "trip_start_time": "23:00"})],
            [("suggest_replies", {"suggestions": ["Split the ride", "Cancel the night ride"]})],
            "That's a night ride. Split it or cancel?",
        ]
    )
    data = chat("islamabad to naran saturday 11pm").json()["data"]
    assert data["suggestions"][0] == "Leave at 07:15"  # inside the 06:15-09:00 daylight window
    assert "Split the ride" in data["suggestions"]


def test_ambiguous_place_alternatives_are_offered(agent_env):
    bahrias = [
        {"label": "Bahria Town, Rawalpindi, Punjab, Pakistan", "latitude": "33.500000", "longitude": "73.100000"},
        {"label": "Bahria Town, Lahore, Punjab, Pakistan", "latitude": "31.370000", "longitude": "74.180000"},
    ]

    async def search(query, near=None, limit=5):
        return [dict(b) for b in bahrias] if "bahria" in query.lower() else [dict(PLACES[query.lower()])]

    agent_env.maps.search_places = search
    llm = agent_env.build(
        [
            [("search_places", {"query": "Islamabad"}), ("search_places", {"query": "Bahria"})],
            [("update_trip_draft", {"start_place_id": "p1", "end_place_id": "p2", "trip_start_date": "2026-11-20"})],
            "Bahria Town, Rawalpindi tomorrow. What time?",
        ]
    )
    data = chat("ride to bahria tomorrow").json()["data"]
    assert "Several different places" in _results(llm)[1]["note"]
    assert data["suggestions"][0] == "Bahria Town, Lahore"
    assert data["pending_action"]["draft"]["name"] == "Islamabad to Bahria Town Ride"


def test_ambiguous_place_alternatives_are_offered_next_to_the_confirm_card(agent_env):
    # Eval run v3 (R01 0/3): the chips were skipped once a card existed, which is
    # exactly when a wrong guess matters.
    bahrias = [
        {"label": "Bahria Town, Rawalpindi, Punjab, Pakistan", "latitude": "33.500000", "longitude": "73.100000"},
        {"label": "Bahria Town, Karachi, Sindh, Pakistan", "latitude": "25.000000", "longitude": "67.300000"},
    ]

    async def search(query, near=None, limit=5):
        return [dict(b) for b in bahrias] if "bahria" in query.lower() else [dict(PLACES[query.lower()])]

    agent_env.maps.search_places = search
    agent_env.build(
        [
            [("search_places", {"query": "Islamabad"}), ("search_places", {"query": "Bahria"})],
            [("update_trip_draft", {"start_place_id": "p1", "end_place_id": "p2", "trip_start_date": "2026-11-20", "trip_start_time": "09:00"})],
            [("propose_action", {"action": "create_trip"})],
            "Bahria Town, Rawalpindi tomorrow 09:00. Tap Confirm.",
        ]
    )
    data = chat("ride to bahria tomorrow 9am").json()["data"]
    assert data["finish_reason"] == "awaiting_confirmation"
    assert "Bahria Town, Rawalpindi" in data["pending_action"]["summary"]
    assert data["suggestions"] == ["Bahria Town, Karachi"]


# --- Confirm card labels -----------------------------------------------------------------


def test_card_labels_keep_the_city_when_it_disambiguates():
    assert _short("Islamabad, Pakistan") == "Islamabad"
    assert _short("Naran, Khyber Pakhtunkhwa, Pakistan") == "Naran"
    assert _short("Bahria Town, Rawalpindi, Punjab, Pakistan") == "Bahria Town, Rawalpindi"
    assert _short("Karimabad, Hunza, Gilgit-Baltistan, Pakistan") == "Karimabad, Hunza"
    assert _short("Current location") == "Current location"
    assert _short(None) == "?"
