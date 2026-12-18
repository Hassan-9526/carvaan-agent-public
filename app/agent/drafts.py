"""Trip drafts: the trip the agent is building across chat turns.

All validation and the mapping to Laravel's `create-trip` body happen here in
code, never in the model: required fields, date/time formats, real place
coordinates, known friend/condition ids, and the gear-flag field names.
"""

import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

DraftType = Literal["create_trip", "edit_trip"]

REQUIRED_FIELDS = (
    "name",
    "start_location_cordinates",
    "end_location_cordinates",
    "trip_start_date",
    "trip_start_time",
)

# Friendly gear name -> real Laravel `trips` column (verified 2026-12-03 against
# the Laravel source: six enum('0','1') columns). The model only sees the friendly
# keys. NOTE: the DB column `machanic_tools` is misspelled in the schema on purpose
# — it must be sent exactly like that.
GEAR_FIELDS: dict[str, str] = {
    "tire_repair_kit": "tire_repair_kit",
    "first_aid_kit": "first_aid_tool",
    "mechanic_tools": "machanic_tools",
    "tool_kit": "tool_kit",
    "protective_gear": "protective_gear",
    "license_insurance": "license_insurance",
}

CLEARABLE_FIELDS = (
    "stops",
    "gear",
    "riders",
    "trip_leader_id",
    "trip_backer_id",
    "conditions",
)

MAX_STOPS = 10
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^(\d{1,2}):(\d{2})$")


class Place(BaseModel):
    label: str
    latitude: str
    longitude: str


class TripDraft(BaseModel):
    type: DraftType = "create_trip"
    trip_id: int | None = None
    name: str | None = None
    # True while the name was made up by code ("Islamabad to Naran Ride"), so it
    # follows route changes; a name from the rider/model is never overwritten.
    name_is_auto: bool = False
    # For edits: the rider-editable fields as saved in Carvaan, so an "edit" that
    # changes nothing (a wrong action) can be refused.
    original_snapshot: dict[str, Any] | None = None
    start: Place | None = None
    end: Place | None = None
    trip_start_date: str | None = None
    trip_start_time: str | None = None
    total_distance: str | None = None
    total_time: str | None = None
    weather: str | None = None
    gear: list[str] = Field(default_factory=list)
    stops: list[Place] = Field(default_factory=list)
    users: list[int] = Field(default_factory=list)
    # The riders the trip already had when an edit started, so edit payloads can
    # split them into Laravel's old_partners (keep) / new_partners (add) lists.
    original_users: list[int] = Field(default_factory=list)
    trip_leader_id: int | None = None
    trip_backer_id: int | None = None
    conditions: list[int] = Field(default_factory=list)

    # Filled in by code (app/agent/enrichment.py), never by the model. They
    # feed the payload (total_distance, total_time, weather) and the safety checks.
    distance_km: int | None = None
    riding_minutes: int | None = None
    route_roads: list[str] = Field(default_factory=list)
    route_key: str | None = None
    weather_key: str | None = None
    weather_code: int | None = None
    weather_condition: str | None = None
    temp_min_c: float | None = None
    rain_chance: int | None = None
    wind_max_kmh: int | None = None

    def editable_snapshot(self) -> dict[str, Any]:
        """The fields a rider can change, for comparing an edit with the saved trip."""
        return {
            "name": self.name,
            "start": self.start.model_dump() if self.start else None,
            "end": self.end.model_dump() if self.end else None,
            "date": self.trip_start_date,
            "time": self.trip_start_time,
            "stops": [stop.model_dump() for stop in self.stops],
            "users": sorted(self.users),
            "conditions": sorted(self.conditions),
            "gear": sorted(self.gear),
            "leader": self.trip_leader_id,
            "backer": self.trip_backer_id,
        }

    def apply_auto_name(self) -> None:
        """Give the trip a sensible name so the rider is never asked for one."""
        if self.end is None or (self.name and not self.name_is_auto):
            return
        end = self.end.label.split(",")[0].strip()
        start = self.start.label.split(",")[0].strip() if self.start else None
        self.name = f"{start} to {end} Ride" if start and start != "Current location" else f"{end} Ride"
        self.name_is_auto = True

    def missing(self) -> list[str]:
        missing = []
        if not self.name:
            missing.append("name")
        if self.start is None:
            missing.append("start_location_cordinates")
        if self.end is None:
            missing.append("end_location_cordinates")
        if not self.trip_start_date:
            missing.append("trip_start_date")
        if not self.trip_start_time:
            missing.append("trip_start_time")
        return missing

    def to_payload(self) -> dict[str, Any]:
        """The exact body for Laravel `create-trip` / `edit-trip/{id}`."""
        if self.missing():
            raise ValueError(f"Draft is incomplete: {self.missing()}")
        assert self.start is not None and self.end is not None

        # user_role is `in:solo,group` on the Laravel side; "group" the moment
        # there are co-riders. Times go to MySQL `time` columns (H:i:s) and
        # distance to a `decimal` column, so send API formats here, not the
        # human-readable strings kept for the Confirm card / display.
        payload: dict[str, Any] = {
            "user_role": "group" if self.users else "solo",
            "name": self.name,
            "start_location_latitude": self.start.latitude,
            "start_location_longitude": self.start.longitude,
            "start_location_cordinates": self.start.label,
            "end_location_latitude": self.end.latitude,
            "end_location_longitude": self.end.longitude,
            "end_location_cordinates": self.end.label,
            "trip_start_date": self.trip_start_date,
            "trip_start_time": _api_time(self.trip_start_time),
        }
        if self.distance_km is not None:
            payload["total_distance"] = str(self.distance_km)
        if self.riding_minutes is not None:
            payload["total_time"] = _minutes_to_time(self.riding_minutes)
        # `weather` is validated but not fillable on the trips model, so Laravel
        # silently drops it; sent anyway in case that changes, harmless meanwhile.
        if self.weather:
            payload["weather"] = self.weather
        for gear in self.gear:
            payload[GEAR_FIELDS[gear]] = "1"
        if self.stops:
            payload["stops"] = [
                {
                    "latitude": stop.latitude,
                    "longitude": stop.longitude,
                    "cordinates": stop.label,
                    "order_by": index,
                }
                for index, stop in enumerate(self.stops, start=1)
            ]
        if self.type == "edit_trip":
            # Laravel's edit replaces partners via old_partners (keep) + new_partners (add).
            original = set(self.original_users)
            if self.users or self.original_users:
                payload["old_partners"] = [u for u in self.users if u in original]
            added = [u for u in self.users if u not in original]
            if added:
                payload["new_partners"] = added
        elif self.users:
            payload["users"] = list(self.users)
        if self.trip_leader_id is not None:
            payload["trip_leader_id"] = self.trip_leader_id
        if self.trip_backer_id is not None:
            payload["trip_backer_id"] = self.trip_backer_id
        if self.conditions:
            payload["conditions"] = list(self.conditions)
        return payload

    def to_public(self) -> dict[str, Any]:
        """Draft as shown to Flutter in `pending_action.draft` while incomplete."""
        public: dict[str, Any] = {
            "name": self.name,
            "start_location_cordinates": self.start.label if self.start else None,
            "start_location_latitude": self.start.latitude if self.start else None,
            "start_location_longitude": self.start.longitude if self.start else None,
            "end_location_cordinates": self.end.label if self.end else None,
            "end_location_latitude": self.end.latitude if self.end else None,
            "end_location_longitude": self.end.longitude if self.end else None,
            "trip_start_date": self.trip_start_date,
            "trip_start_time": self.trip_start_time,
        }
        if self.trip_id is not None:
            public["trip_id"] = self.trip_id
        for key in ("total_distance", "total_time", "weather"):
            if getattr(self, key):
                public[key] = getattr(self, key)
        if self.gear:
            public["gear"] = list(self.gear)
        if self.stops:
            public["stops"] = [stop.label for stop in self.stops]
        if self.users:
            public["users"] = list(self.users)
        if self.conditions:
            public["conditions"] = list(self.conditions)
        public["missing"] = self.missing()
        return public


def _api_time(value: str | None) -> str | None:
    """Laravel's trip time columns are MySQL `time`, which expects H:i:s."""
    if not value:
        return None
    return f"{value}:00" if value.count(":") == 1 else value


def _minutes_to_time(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def normalize_time(value: str) -> str | None:
    match = _TIME.match(value.strip())
    if not match:
        return None
    hours, minutes = int(match.group(1)), int(match.group(2))
    if hours > 23 or minutes > 59:
        return None
    return f"{hours:02d}:{minutes:02d}"


def parse_date(value: str) -> date | None:
    value = value.strip()
    if not _DATE.match(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_int_list(value: Any) -> list[int] | None:
    if not isinstance(value, list):
        return None
    result = [_as_int(v) for v in value]
    return None if any(v is None for v in result) else result  # type: ignore[return-value]


def apply_updates(
    draft: TripDraft,
    args: dict[str, Any],
    *,
    places: dict[str, dict],
    today: date,
    friend_ids: list[int] | None,
    condition_ids: list[int] | None,
    self_id: str | None,
) -> list[str]:
    """Apply `update_trip_draft` arguments to the draft. Returns error strings.

    Valid fields are applied even when others fail, so the model can fix just
    the broken ones.
    """
    errors: list[str] = []

    for field_name in args.get("clear_fields") or []:
        if field_name == "stops":
            draft.stops = []
        elif field_name == "gear":
            draft.gear = []
        elif field_name == "riders":
            draft.users = []
        elif field_name == "conditions":
            draft.conditions = []
        elif field_name in CLEARABLE_FIELDS:
            setattr(draft, field_name, None)
        else:
            errors.append(f"clear_fields: '{field_name}' cannot be cleared.")

    if "name" in args and args["name"] is not None:
        name = str(args["name"]).strip()
        if 1 <= len(name) <= 120:
            draft.name = name
            draft.name_is_auto = False
        else:
            errors.append("name must be 1-120 characters.")

    def resolve(place_id: Any, field_name: str) -> Place | None:
        place = places.get(str(place_id))
        if place is None:
            errors.append(
                f"{field_name}: '{place_id}' is not a known place_id. "
                "Call search_places and use one of the place_ids it returns."
            )
            return None
        return Place(label=place["label"], latitude=place["latitude"], longitude=place["longitude"])

    if args.get("start_place_id"):
        place = resolve(args["start_place_id"], "start_place_id")
        if place:
            draft.start = place
    if args.get("end_place_id"):
        place = resolve(args["end_place_id"], "end_place_id")
        if place:
            draft.end = place
    if "stop_place_ids" in args and args["stop_place_ids"] is not None:
        ids = args["stop_place_ids"]
        if not isinstance(ids, list) or len(ids) > MAX_STOPS:
            errors.append(f"stop_place_ids must be a list of at most {MAX_STOPS} place_ids.")
        else:
            resolved = [resolve(pid, "stop_place_ids") for pid in ids]
            if all(resolved):
                draft.stops = resolved  # type: ignore[assignment]

    if args.get("trip_start_date"):
        parsed = parse_date(str(args["trip_start_date"]))
        if parsed is None:
            errors.append("trip_start_date must be a real date in YYYY-MM-DD format.")
        elif parsed < today:
            errors.append(f"trip_start_date {parsed.isoformat()} is in the past (today is {today.isoformat()}).")
        else:
            draft.trip_start_date = parsed.isoformat()

    if args.get("trip_start_time"):
        normalized = normalize_time(str(args["trip_start_time"]))
        if normalized is None:
            errors.append("trip_start_time must be 24-hour HH:mm, e.g. 06:30.")
        else:
            draft.trip_start_time = normalized

    # total_distance / total_time / weather are calculated by code
    # (app/agent/enrichment.py); values sent by the model are ignored.

    if "gear" in args and args["gear"] is not None:
        gear = args["gear"]
        unknown = [g for g in gear if g not in GEAR_FIELDS] if isinstance(gear, list) else ["?"]
        if unknown:
            errors.append(f"gear must only contain: {', '.join(GEAR_FIELDS)}.")
        else:
            draft.gear = [g for g in GEAR_FIELDS if g in gear]

    if "rider_friend_ids" in args and args["rider_friend_ids"] is not None:
        ids = _as_int_list(args["rider_friend_ids"])
        if ids is None:
            errors.append("rider_friend_ids must be a list of friend_id integers.")
        elif friend_ids is None:
            errors.append("Call list_friends first, then use friend_id values from it.")
        elif unknown := [i for i in ids if i not in friend_ids]:
            errors.append(f"rider_friend_ids {unknown} are not in the user's friends list.")
        else:
            draft.users = list(dict.fromkeys(ids))

    allowed_roles = set(draft.users)
    own_id = _as_int(self_id)
    if own_id is not None:
        allowed_roles.add(own_id)
    for key in ("trip_leader_id", "trip_backer_id"):
        if key in args and args[key] is not None:
            value = _as_int(args[key])
            if value is None or value not in allowed_roles:
                errors.append(f"{key} must be the user's own id or one of the trip riders.")
            else:
                setattr(draft, key, value)

    if "condition_ids" in args and args["condition_ids"] is not None:
        ids = _as_int_list(args["condition_ids"])
        if ids is None:
            errors.append("condition_ids must be a list of integers.")
        elif condition_ids is None:
            errors.append("Call get_trip_conditions first, then use ids from it.")
        elif unknown := [i for i in ids if i not in condition_ids]:
            errors.append(f"condition_ids {unknown} are not valid trip conditions.")
        else:
            draft.conditions = list(dict.fromkeys(ids))

    return errors


def draft_from_trip(trip: dict[str, Any]) -> tuple[TripDraft, dict[str, dict]]:
    """Build an edit draft from a Laravel trip. Returns the draft and its places."""
    places: dict[str, dict] = {}

    def place(prefix: str, key: str) -> Place | None:
        lat, lng = trip.get(f"{prefix}_latitude"), trip.get(f"{prefix}_longitude")
        label = trip.get(f"{prefix}_cordinates")
        if lat in (None, "") or lng in (None, "") or not label:
            return None
        value = {"label": str(label), "latitude": str(lat), "longitude": str(lng)}
        places[key] = value
        return Place(**value)

    stops: list[Place] = []
    for index, stop in enumerate(
        sorted(trip.get("stops") or [], key=lambda s: _as_int(s.get("order_by")) or 0), start=1
    ):
        if stop.get("latitude") and stop.get("longitude") and stop.get("cordinates"):
            value = {
                "label": str(stop["cordinates"]),
                "latitude": str(stop["latitude"]),
                "longitude": str(stop["longitude"]),
            }
            places[f"trip_stop_{index}"] = value
            stops.append(Place(**value))

    users = [
        uid
        for partner in trip.get("partners_approved") or []
        if (uid := _as_int(partner.get("user_id"))) is not None
    ]
    conditions = [
        cid for c in trip.get("conditions") or [] if (cid := _as_int(c.get("id"))) is not None
    ]
    gear = [name for name, field in GEAR_FIELDS.items() if str(trip.get(field, "")) == "1"]
    time_value = normalize_time(str(trip.get("trip_start_time") or "")[:5])

    draft = TripDraft(
        type="edit_trip",
        trip_id=_as_int(trip.get("id")),
        name=trip.get("name"),
        start=place("start_location", "trip_start"),
        end=place("end_location", "trip_end"),
        trip_start_date=trip.get("trip_start_date"),
        trip_start_time=time_value,
        total_distance=trip.get("total_distance"),
        total_time=trip.get("total_time"),
        weather=trip.get("weather"),
        gear=gear,
        stops=stops,
        users=users,
        original_users=list(users),
        trip_leader_id=_as_int(trip.get("trip_leader_id")),
        trip_backer_id=_as_int(trip.get("trip_backer_id")),
        conditions=conditions,
    )
    draft.original_snapshot = draft.editable_snapshot()
    return draft, places
