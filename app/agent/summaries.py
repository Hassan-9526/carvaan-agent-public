"""Confirm-card summaries, built in code from the exact stored request.

The app shows these on the Confirm card instead of trusting the model's reply
text, so what the rider approves always matches what is sent to Laravel (and
prompt-injected trip names or model mistakes can't misdescribe the action).
"""

from typing import TYPE_CHECKING, Any

from app.agent.drafts import parse_date

if TYPE_CHECKING:
    from app.agent.drafts import TripDraft


_REGIONS = frozenset(
    {
        "pakistan", "punjab", "sindh", "balochistan", "khyber pakhtunkhwa", "kpk", "gilgit-baltistan",
        "gilgit baltistan", "azad kashmir", "azad jammu and kashmir", "islamabad capital territory", "ict",
    }
)


def _short(label: str | None) -> str:
    """Short place name for the Confirm card, keeping the city when the name
    alone could mean several places ("Bahria Town, Rawalpindi" vs "… Lahore")."""
    parts = [part.strip() for part in (label or "?").split(",") if part.strip()]
    if not parts:
        return "?"
    if len(parts) > 1 and parts[1].lower() not in _REGIONS:
        return f"{parts[0]}, {parts[1]}"
    return parts[0]


short_place = _short


def _when(date_text: str | None, time_text: str | None) -> str:
    day = parse_date(date_text) if date_text else None
    when = f"{day:%a %d %b %Y}" if day else (date_text or "date not set")
    # Laravel stores H:i:s; riders read HH:mm.
    return f"{when} at {str(time_text)[:5]}" if time_text else when


def _place_key(place: dict[str, Any] | None) -> tuple | None:
    """Same place = same name and within ~100 m (a re-search of the same city
    returns slightly different coordinates, which is not a change)."""
    if not place:
        return None
    return (
        place["label"].split(",")[0].strip().lower(),
        round(float(place["latitude"]), 3),
        round(float(place["longitude"]), 3),
    )


def edit_changes(
    draft: "TripDraft",
    friend_names: dict[str, str] | None = None,
    condition_names: dict[str, str] | None = None,
) -> list[str]:
    """What an edit changes compared with the saved trip, in rider words.
    Empty when nothing a rider can see would change."""
    old = draft.original_snapshot
    if draft.type != "edit_trip" or old is None:
        return []
    new = draft.editable_snapshot()
    friend_names = friend_names or {}
    condition_names = condition_names or {}
    changes: list[str] = []

    if new["name"] != old["name"]:
        changes.append(f"name “{old['name']}” → “{new['name']}”")
    for key, label in (("start", "start"), ("end", "destination")):
        if _place_key(new[key]) != _place_key(old[key]):
            before = _short(old[key]["label"]) if old[key] else "none"
            after = _short(new[key]["label"]) if new[key] else "none"
            changes.append(f"{label} {before} → {after}")
    if new["date"] != old["date"]:
        changes.append(f"date {_when(old['date'], None)} → {_when(new['date'], None)}")
    if (new["time"] or "")[:5] != (old["time"] or "")[:5]:
        changes.append(f"start time {(old['time'] or '?')[:5]} → {(new['time'] or '?')[:5]}")
    if [_place_key(s) for s in new["stops"]] != [_place_key(s) for s in old["stops"]]:
        before = ", ".join(_short(s["label"]) for s in old["stops"]) or "none"
        after = ", ".join(_short(s["label"]) for s in new["stops"]) or "none"
        changes.append(f"stops {before} → {after}")

    def set_change(label: str, before: list, after: list, name) -> None:
        added = [name(x) for x in after if x not in before]
        removed = [name(x) for x in before if x not in after]
        parts = [f"+{', '.join(added)}" if added else "", f"removed {', '.join(removed)}" if removed else ""]
        if added or removed:
            changes.append(f"{label}: " + "; ".join(p for p in parts if p))

    set_change("riders", old["users"], new["users"], lambda i: friend_names.get(str(i), f"rider #{i}"))
    set_change("vibes", old["conditions"], new["conditions"], lambda i: condition_names.get(str(i), f"vibe #{i}"))
    set_change("gear", old["gear"], new["gear"], lambda g: g.replace("_", " "))
    for key, label in (("leader", "leader"), ("backer", "backer")):
        if new[key] != old[key]:
            changes.append(f"{label} → {friend_names.get(str(new[key]), new[key] or 'none')}")
    return changes


def describe_draft_action(
    action: str,
    draft: "TripDraft",
    friend_names: dict[str, str],
    condition_names: dict[str, str] | None = None,
) -> str:
    """Confirm-card text, built from the draft's display values (km, 24-hour time)
    rather than the API payload (which carries H:i:s / numeric formats). For an
    edit the changes come first, so the rider sees exactly what they approve."""
    start = draft.start.label if draft.start else None
    end = draft.end.label if draft.end else None
    route = f"{_short(start)} → {_short(end)}"
    stops = [_short(stop.label) for stop in draft.stops]
    if stops:
        route += " via " + ", ".join(stops)
    parts = [f"{route}, {_when(draft.trip_start_date, draft.trip_start_time)}"]
    if draft.total_distance and draft.total_time:
        parts.append(f"{draft.total_distance}, about {draft.total_time} riding")
    riders = draft.users
    if riders:
        names = [friend_names.get(str(rider)) for rider in riders]
        parts.append("with " + (", ".join(n for n in names if n) if all(names) else f"{len(riders)} riders"))
    else:
        parts.append("solo")
    if draft.weather:
        parts.append(f"weather: {draft.weather}")
    name = draft.name or "Untitled ride"
    if action == "create_trip":
        return f"Create trip “{name}”: " + " · ".join(parts)
    changes = edit_changes(draft, friend_names, condition_names)
    changing = f" — changing: {'; '.join(changes)}" if changes else ""
    return f"Update trip #{draft.trip_id} “{name}”{changing}. Trip after the change: " + " · ".join(parts)


def describe_trip_action(action: str, trip_id: int, trip: dict[str, Any]) -> str:
    label = f"“{trip.get('name') or f'Trip #{trip_id}'}” (#{trip_id})"
    details = []
    if trip.get("from") and trip.get("to"):
        details.append(f"{_short(trip['from'])} → {_short(trip['to'])}")
    if trip.get("date"):
        details.append(_when(trip.get("date"), trip.get("time")))
    suffix = f": {', '.join(details)}" if details else ""
    if action == "join_trip":
        return f"Ask to join {label}{suffix}"
    verb = "Remove bookmark from" if trip.get("bookmarked") else "Bookmark"
    return f"{verb} {label}{suffix}"
