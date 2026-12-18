"""Tools the model can call, and their execution.

Read tools call Laravel, Google Maps, Open-Meteo or the help articles.
The model never gets a tool that writes to Laravel: `propose_action` only
stores the exact write and returns a confirm token. The write runs later in
AgentService.confirm, after the rider taps Confirm.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Awaitable, Callable
from uuid import UUID

from app.agent.drafts import (
    CLEARABLE_FIELDS,
    GEAR_FIELDS,
    TripDraft,
    apply_updates,
    draft_from_trip,
    parse_date,
)
from app.agent.enrichment import enrich_draft
from app.agent.memory import FACT_CATEGORIES, MemoryStore, RiderMemoryError
from app.agent.safety import has_high_warning, start_window, trip_warnings
from app.agent.store import AgentStateStore
from app.agent.summaries import describe_draft_action, describe_trip_action, edit_changes
from app.services.geo import GeoServiceError, GoogleMapsClient, OpenMeteoClient
from app.services.knowledge import KnowledgeBase
from app.services.laravel import LaravelClient, LaravelError

logger = logging.getLogger(__name__)

WRITE_ACTIONS = ("create_trip", "edit_trip", "join_trip", "bookmark_trip")
MAX_REMEMBERED_PLACES = 40
MAX_SUGGESTIONS = 4
MAX_SUGGESTION_LENGTH = 40
MAX_SEEN_TRIPS = 30
PROFILE_FIELDS = ("id", "name", "city", "bike", "friends_count")
COMPUTED_DRAFT_FIELDS = ("total_distance", "total_time", "weather")


@dataclass
class ToolContext:
    user: dict
    session_id: UUID
    state: dict[str, Any]
    today: date
    latitude: float | None = None
    longitude: float | None = None
    citations: list[dict] = field(default_factory=list)
    pending_action: dict | None = None
    suggestions: list[str] = field(default_factory=list)
    memory_changed: bool = False
    utc_offset_hours: float = 5.0
    # This turn's ambiguous searches: place label -> labels of the other matches.
    ambiguous: dict[str, list[str]] = field(default_factory=dict)

    @property
    def token(self) -> str | None:
        return self.user.get("token")

    @property
    def user_id(self) -> str:
        return str(self.user["id"])

    @property
    def places(self) -> dict[str, dict]:
        return self.state.setdefault("places", {})

    def remember_place(self, place: dict, place_id: str | None = None) -> str:
        if place_id is None:
            seq = int(self.state.get("place_seq", 0)) + 1
            self.state["place_seq"] = seq
            place_id = f"p{seq}"
        self.places[place_id] = {
            "label": place["label"],
            "latitude": str(place["latitude"]),
            "longitude": str(place["longitude"]),
        }
        while len(self.places) > MAX_REMEMBERED_PLACES:
            self.places.pop(next(iter(self.places)))
        return place_id

    @property
    def draft(self) -> TripDraft | None:
        raw = self.state.get("draft")
        return TripDraft.model_validate(raw) if raw else None

    def save_draft(self, draft: TripDraft | None) -> None:
        self.state["draft"] = draft.model_dump() if draft else None

    @property
    def seen_trips(self) -> dict[str, dict]:
        """Trips fetched from Laravel in this chat. Only these ids can be
        joined or bookmarked, and their real names go on the Confirm card."""
        return self.state.setdefault("seen_trips", {})

    def remember_trip(self, summary: dict) -> None:
        if summary.get("id") is None:
            return
        key = str(summary["id"])
        self.seen_trips.pop(key, None)  # re-insert so the most recent is last
        self.seen_trips[key] = {
            k: summary.get(k) for k in ("name", "date", "time", "from", "to", "bookmarked", "created_by_me")
        }
        while len(self.seen_trips) > MAX_SEEN_TRIPS:
            self.seen_trips.pop(next(iter(self.seen_trips)))


def _fn(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
            },
        },
    }


_PLACE_ID = {"type": "string", "description": "A place_id returned by search_places."}
_TRIP_ID = {"type": "integer", "description": "Trip id from list_my_trips or get_trip_details."}

TOOL_DEFINITIONS: dict[str, dict] = {
    "rag_search": _fn(
        "rag_search",
        "Search Carvaan help articles. Use for questions about how the Carvaan app works "
        "and for touring/gear/safety advice before answering. Not for unrelated topics, and not "
        "when the rider asks you to do something you can do yourself (create, edit, join or "
        "bookmark/unbookmark a trip): do it with your tools instead of explaining app steps.",
        {
            "query": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 8},
        },
        ["query"],
    ),
    "get_my_profile": _fn(
        "get_my_profile",
        "Get the rider's profile: id, name, home city, bike. Also makes the home "
        "location available as place_id 'home'.",
        {},
    ),
    "list_my_trips": _fn(
        "list_my_trips",
        "List trips: the rider's own trips (all_trips) and other riders' group rides near the rider "
        "(nearest_trips). Use for 'show my trips', 'what's my next ride', 'rides near me', "
        "'any group rides this weekend?'.",
        {},
    ),
    "get_trip_details": _fn(
        "get_trip_details",
        "Get one trip with riders, stops and conditions.",
        {"trip_id": _TRIP_ID},
        ["trip_id"],
    ),
    "get_trip_conditions": _fn(
        "get_trip_conditions",
        "List valid trip 'vibe' conditions (e.g. Chill, Scenic) and their ids.",
        {},
    ),
    "list_friends": _fn(
        "list_friends",
        "List the rider's friends with friend_id. Use to turn names into rider ids.",
        {},
    ),
    "search_places": _fn(
        "search_places",
        "Find a place by name (city, town, landmark) in Pakistan. Returns place_ids "
        "to use in update_trip_draft, get_route and get_weather.",
        {"query": {"type": "string"}},
        ["query"],
    ),
    "get_route": _fn(
        "get_route",
        "Road distance and riding time between places, for questions like 'how far is X'. "
        "Not needed for the trip draft: update_trip_draft calculates its route automatically.",
        {
            "start_place_id": _PLACE_ID,
            "end_place_id": _PLACE_ID,
            "stop_place_ids": {"type": "array", "items": {"type": "string"}},
        },
        ["start_place_id", "end_place_id"],
    ),
    "get_weather": _fn(
        "get_weather",
        "Weather forecast for a place on a date (up to 16 days ahead), for questions. "
        "Not needed for the trip draft: update_trip_draft adds the forecast automatically.",
        {"place_id": _PLACE_ID, "date": {"type": "string", "description": "YYYY-MM-DD"}},
        ["place_id", "date"],
    ),
    "update_trip_draft": _fn(
        "update_trip_draft",
        "Create or update the trip draft for this conversation. Only send fields "
        "that change. Distance, riding time and the destination forecast are then "
        "calculated automatically. Returns the draft, the still-missing required "
        "fields, errors to fix, safety warnings to tell the rider about, and "
        "start_window: the daylight window for leaving (only suggest start times inside it).",
        {
            "name": {"type": "string", "description": "Short trip name, e.g. 'Naran Weekend Ride'."},
            "start_place_id": _PLACE_ID,
            "end_place_id": _PLACE_ID,
            "stop_place_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Stops in riding order. Replaces existing stops.",
            },
            "trip_start_date": {"type": "string", "description": "YYYY-MM-DD"},
            "trip_start_time": {"type": "string", "description": "24-hour HH:mm"},
            "gear": {
                "type": "array",
                "items": {"type": "string", "enum": list(GEAR_FIELDS)},
                "description": "Required gear checklist. Replaces the existing list.",
            },
            "rider_names": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Friends riding along, as the rider named them (e.g. ['Ali', 'Sara']). "
                "Matched to the rider's friends list automatically; no need to call list_friends first. "
                "Replaces existing riders; [] removes all riders.",
            },
            "rider_friend_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Alternative to rider_names: friend_id values from list_friends.",
            },
            "trip_leader_id": {"type": "integer"},
            "trip_backer_id": {"type": "integer"},
            "vibes": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Trip vibes as the rider said them (e.g. ['chill', 'scenic']). Matched to Carvaan's "
                "trip conditions automatically; no need to call get_trip_conditions first. Replaces existing vibes.",
            },
            "condition_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Alternative to vibes: ids from get_trip_conditions.",
            },
            "clear_fields": {
                "type": "array",
                "items": {"type": "string", "enum": list(CLEARABLE_FIELDS)},
            },
        },
    ),
    "start_trip_edit": _fn(
        "start_trip_edit",
        "Load one of the rider's existing trips into the draft to change its details (time, date, route, "
        "stops, riders, gear, vibes), e.g. 'move my Naran ride to 8am'; never start a new draft for it. "
        "NOT for bookmarking/unbookmarking or joining: those are propose_action with bookmark_trip or "
        "join_trip. Give trip_id if known, otherwise trip_name as the rider said it.",
        {
            "trip_id": _TRIP_ID,
            "trip_name": {"type": "string", "description": "The trip's name as the rider said it, e.g. 'Naran ride'."},
        },
    ),
    "discard_trip_draft": _fn(
        "discard_trip_draft",
        "Throw away the current trip draft when the rider no longer wants it.",
        {},
    ),
    "propose_action": _fn(
        "propose_action",
        "Ask the rider to confirm a change in Carvaan. The app shows a Confirm "
        "card with an exact summary; nothing happens until they tap it. "
        "create_trip/edit_trip use the current draft (must be complete). "
        "bookmark_trip toggles the bookmark: use it for 'bookmark', 'save', 'unbookmark' and "
        "'remove the bookmark' (never edit_trip). join_trip asks to join someone else's trip. "
        "join_trip/bookmark_trip need the id of a trip already looked up in this chat "
        "with list_my_trips or get_trip_details.",
        {
            "action": {"type": "string", "enum": list(WRITE_ACTIONS)},
            "trip_id": _TRIP_ID,
        },
        ["action"],
    ),
    "suggest_replies": _fn(
        "suggest_replies",
        "Offer 2-4 short replies the rider can tap instead of typing. A tapped "
        "suggestion is sent back to you as the rider's next message, word for word. "
        "Use it whenever you ask a question with likely answers (destination, start "
        "place, date, time, riders, vibe) or to suggest a sensible next step.",
        {
            "suggestions": {
                "type": "array",
                "items": {"type": "string", "maxLength": MAX_SUGGESTION_LENGTH},
                "minItems": 1,
                "maxItems": MAX_SUGGESTIONS,
                "description": "Written as the rider would say it, e.g. 'Islamabad', "
                "'This Saturday', '06:30', 'Add a stop at Balakot'.",
            }
        },
        ["suggestions"],
    ),
}

TOOL_DEFINITIONS["remember_fact"] = _fn(
    "remember_fact",
    "Save a lasting fact or preference about how this rider rides, for future chats "
    "(e.g. 'Doesn't ride at night', 'Rides a Honda CB150F', 'Prefers scenic routes over motorways'). "
    "Not for one-off trip details or anything sensitive (contacts, exact address, health, money).",
    {
        "category": {"type": "string", "enum": list(FACT_CATEGORIES)},
        "fact": {"type": "string", "description": "Short third-person statement, max 160 chars."},
    },
    ["category", "fact"],
)
TOOL_DEFINITIONS["forget_memory"] = _fn(
    "forget_memory",
    "Delete a remembered fact (by its id from the memory list) when the rider says it is wrong, "
    "outdated, or asks you to forget it.",
    {"memory_id": {"type": "integer"}},
    ["memory_id"],
)

MEMORY_TOOLS = ["remember_fact", "forget_memory"]
ASSISTANT_TOOLS = ["rag_search", "suggest_replies", *MEMORY_TOOLS]
AGENT_TOOLS = [name for name in TOOL_DEFINITIONS if name != "rag_search"]


def tools_for_mode(mode: str) -> list[str]:
    if mode == "assistant":
        return ASSISTANT_TOOLS
    if mode == "agent":
        return AGENT_TOOLS
    return list(TOOL_DEFINITIONS)


class ToolError(Exception):
    pass


class AgentTools:
    def __init__(
        self,
        laravel: LaravelClient,
        maps: GoogleMapsClient,
        weather: OpenMeteoClient,
        knowledge: KnowledgeBase,
        state_store: AgentStateStore,
        memory: MemoryStore,
        confirm_ttl_seconds: int,
    ) -> None:
        self._laravel = laravel
        self._maps = maps
        self._weather = weather
        self._knowledge = knowledge
        self._store = state_store
        self._memory = memory
        self._confirm_ttl = confirm_ttl_seconds
        self._handlers: dict[str, Callable[[dict, ToolContext], Awaitable[dict]]] = {
            "rag_search": self._rag_search,
            "get_my_profile": self._get_my_profile,
            "list_my_trips": self._list_my_trips,
            "get_trip_details": self._get_trip_details,
            "get_trip_conditions": self._get_trip_conditions,
            "list_friends": self._list_friends,
            "search_places": self._search_places,
            "get_route": self._get_route,
            "get_weather": self._get_weather,
            "update_trip_draft": self._update_trip_draft,
            "start_trip_edit": self._start_trip_edit,
            "discard_trip_draft": self._discard_trip_draft,
            "propose_action": self._propose_action,
            "suggest_replies": self._suggest_replies,
            "remember_fact": self._remember_fact,
            "forget_memory": self._forget_memory,
        }

    def definitions(self, mode: str) -> list[dict]:
        return [TOOL_DEFINITIONS[name] for name in tools_for_mode(mode)]

    async def execute(self, name: str, raw_arguments: str | None, ctx: ToolContext, mode: str) -> dict:
        if name not in tools_for_mode(mode):
            return {"error": f"Tool '{name}' is not available in {mode} mode."}
        try:
            args = json.loads(raw_arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            return {"error": "Tool arguments must be a JSON object."}

        try:
            return await self._handlers[name](args, ctx)
        except ToolError as exc:
            return {"error": str(exc)}
        except (LaravelError, GeoServiceError) as exc:
            logger.info("Tool %s failed: %s", name, exc)
            return {"error": str(exc)}

    # --- Knowledge ------------------------------------------------------

    async def _rag_search(self, args: dict, ctx: ToolContext) -> dict:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ToolError("query is required.")
        top_k = min(max(int(args.get("top_k") or 4), 1), 8)
        chunks = self._knowledge.search(query, top_k)
        if not chunks:
            return {
                "chunks": [],
                "note": "No Carvaan help article matched. If the rider asked you to do something you can do "
                "(create, edit, join, bookmark or unbookmark a trip), do it with your tools now. Otherwise say "
                "you are not sure about app-specific steps; general touring advice is fine.",
            }
        known = {c["doc_id"] for c in ctx.citations}
        for chunk in chunks:
            if chunk["doc_id"] not in known and chunk["score"] >= 0.3:
                ctx.citations.append(
                    {"doc_id": chunk["doc_id"], "title": chunk["title"], "snippet": chunk["text"][:200]}
                )
                known.add(chunk["doc_id"])
        return {"chunks": chunks}

    # --- Laravel reads --------------------------------------------------

    async def _get_my_profile(self, args: dict, ctx: ToolContext) -> dict:
        data = await self._laravel.get_my_profile(ctx.token)
        profile = data.get("user", data) if isinstance(data, dict) else {}
        result = {key: profile.get(key) for key in PROFILE_FIELDS if profile.get(key) is not None}
        lat, lng = profile.get("latitude"), profile.get("longitude")
        if lat and lng:
            ctx.remember_place(
                {"label": profile.get("city") or "Home", "latitude": lat, "longitude": lng},
                place_id="home",
            )
            result["home_place_id"] = "home"
        return result

    def _location(self, ctx: ToolContext) -> tuple[float, float]:
        if ctx.latitude is not None and ctx.longitude is not None:
            return ctx.latitude, ctx.longitude
        home = ctx.places.get("home")
        if home:
            return float(home["latitude"]), float(home["longitude"])
        raise ToolError("The rider's location is unknown. Call get_my_profile first.")

    async def _list_my_trips(self, args: dict, ctx: ToolContext) -> dict:
        latitude, longitude = self._location(ctx)
        data = await self._laravel.home(ctx.token, latitude, longitude)
        data = data if isinstance(data, dict) else {}
        result = {
            "nearest_trips": [_trip_summary(t, ctx.user_id) for t in (data.get("nearest_trips") or [])[:10]],
            "all_trips": [_trip_summary(t, ctx.user_id) for t in (data.get("all_trips") or [])[:15]],
        }
        for trip in [*result["all_trips"], *result["nearest_trips"]]:
            ctx.remember_trip(trip)
        return result

    async def _get_trip_details(self, args: dict, ctx: ToolContext) -> dict:
        trip_id = _require_int(args, "trip_id")
        trip = await self._laravel.trip_details(ctx.token, trip_id)
        if not isinstance(trip, dict):
            raise ToolError("Trip not found.")
        summary = _trip_summary(trip, ctx.user_id)
        ctx.remember_trip(summary)
        summary["riders"] = [
            (p.get("user") or {}).get("name") or p.get("user_id")
            for p in trip.get("partners_approved") or []
        ]
        summary["pending_requests"] = len(trip.get("pending_trip_partners") or [])
        summary["stops"] = [s.get("cordinates") for s in trip.get("stops") or []]
        return summary

    async def _get_trip_conditions(self, args: dict, ctx: ToolContext) -> dict:
        data = await self._laravel.trip_conditions(ctx.token)
        items = data.get("conditions", []) if isinstance(data, dict) else data or []
        conditions = [
            {"id": int(c["id"]), "name": c.get("name"), "emoji": c.get("emoji")}
            for c in items
            if isinstance(c, dict) and c.get("id") is not None
        ]
        ctx.state["condition_ids"] = [c["id"] for c in conditions]
        ctx.state["condition_names"] = {str(c["id"]): c["name"] for c in conditions}
        return {"conditions": conditions}

    async def _list_friends(self, args: dict, ctx: ToolContext) -> dict:
        data = await self._laravel.friends(ctx.token)
        items = data.get("friends", []) if isinstance(data, dict) else data or []
        friends = []
        for item in items:
            if not isinstance(item, dict):
                continue
            # friend_id is the other user's id; the pivot-row `id` is NOT a user
            # id. The friend's name lives in the nested `friend` user object.
            friend_id = item.get("friend_id")
            if friend_id is None:
                continue
            nested = item.get("friend") if isinstance(item.get("friend"), dict) else {}
            friends.append({"friend_id": int(friend_id), "name": nested.get("name") or item.get("name")})
        ctx.state["friend_ids"] = [f["friend_id"] for f in friends]
        ctx.state["friend_names"] = {str(f["friend_id"]): f["name"] for f in friends}
        return {"friends": friends}

    # --- Maps & weather -------------------------------------------------

    async def _search_places(self, args: dict, ctx: ToolContext) -> dict:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ToolError("query is required.")
        # The model sometimes searches for the rider's own location by name (even
        # for the literal place_id); answer from what is known instead of Google.
        own = _OWN_PLACES.get(" ".join(query.lower().replace("_", " ").split()))
        if own:
            place = ctx.places.get(own)
            if place is None:
                return {"results": [], "note": f"The rider's {own.replace('_', ' ')} isn't available. Ask where they start."}
            return {
                "results": [{"place_id": own, "label": place["label"]}],
                "note": f"This is the rider's {own.replace('_', ' ')}: use place_id '{own}' directly, no search needed.",
            }
        near = (ctx.latitude, ctx.longitude) if ctx.latitude is not None and ctx.longitude is not None else None
        results = await self._maps.search_places(query, near=near)
        if not results:
            return {"results": [], "note": f"No place found for '{query}'. Ask the rider to be more specific."}
        output: dict[str, Any] = {
            "results": [
                {"place_id": ctx.remember_place(place), "label": place["label"]} for place in results
            ]
        }
        names = [place["label"].split(",")[0].strip().lower() for place in results]
        if len(set(names)) < len(names):
            labels = [place["label"] for place in results]
            for label in labels:
                ctx.ambiguous[label] = [other for other in labels if other != label]
            output["note"] = (
                "Several different places share this name. Unless the rider already made clear which one, use "
                "the one nearest to them, name its city in your reply, and offer the others as suggestion chips."
            )
        return output

    def _place(self, ctx: ToolContext, place_id: Any) -> tuple[float, float]:
        place = ctx.places.get(str(place_id))
        if place is None:
            raise ToolError(f"'{place_id}' is not a known place_id. Call search_places first.")
        return float(place["latitude"]), float(place["longitude"])

    async def _get_route(self, args: dict, ctx: ToolContext) -> dict:
        start = self._place(ctx, args.get("start_place_id"))
        end = self._place(ctx, args.get("end_place_id"))
        stops = [self._place(ctx, pid) for pid in args.get("stop_place_ids") or []]
        route = await self._maps.get_route(start, end, stops)
        return {
            "total_distance": route["total_distance"],
            "total_time": route["total_time"],
            "note": "Riding time is a road estimate without breaks.",
        }

    async def _get_weather(self, args: dict, ctx: ToolContext) -> dict:
        latitude, longitude = self._place(ctx, args.get("place_id"))
        day = parse_date(str(args.get("date") or ""))
        if day is None:
            raise ToolError("date must be YYYY-MM-DD.")
        return await self._weather.forecast(latitude, longitude, day, ctx.today)

    # --- Drafts & proposals ---------------------------------------------

    async def _update_trip_draft(self, args: dict, ctx: ToolContext) -> dict:
        draft = ctx.draft or TripDraft()
        args = dict(args)
        name_errors: list[str] = []
        names = args.pop("rider_names", None)
        if names is not None:
            if not isinstance(names, list):
                name_errors.append("rider_names must be a list of names.")
            else:
                if ctx.state.get("friend_ids") is None:
                    try:
                        await self._list_friends({}, ctx)
                    except LaravelError as exc:
                        name_errors.append(f"Couldn't load the rider's friends ({exc}); riders were not changed.")
                if ctx.state.get("friend_ids") is not None:
                    ids, name_errors = match_friend_names(names, ctx.state.get("friend_names") or {})
                    if not name_errors:
                        given = args.get("rider_friend_ids") or []
                        args["rider_friend_ids"] = list(dict.fromkeys([*given, *ids]))
        vibes = args.pop("vibes", None)
        if vibes is not None:
            if not isinstance(vibes, list):
                name_errors.append("vibes must be a list of names.")
            else:
                if ctx.state.get("condition_ids") is None:
                    try:
                        await self._get_trip_conditions({}, ctx)
                    except LaravelError as exc:
                        name_errors.append(f"Couldn't load the trip vibes ({exc}); vibes were not changed.")
                if ctx.state.get("condition_ids") is not None:
                    ids, vibe_errors = match_vibes(vibes, ctx.state.get("condition_names") or {})
                    name_errors.extend(vibe_errors)
                    if not vibe_errors:
                        given = args.get("condition_ids") or []
                        args["condition_ids"] = list(dict.fromkeys([*given, *ids]))
        errors = name_errors + apply_updates(
            draft,
            args,
            places=ctx.places,
            today=ctx.today,
            friend_ids=ctx.state.get("friend_ids"),
            condition_ids=ctx.state.get("condition_ids"),
            self_id=ctx.user_id,
        )
        draft.apply_auto_name()
        notes = await enrich_draft(draft, self._maps, self._weather, ctx.today)
        if any(key in args for key in COMPUTED_DRAFT_FIELDS):
            notes.append("Distance, riding time and weather are calculated automatically; the values you sent were ignored.")
        ctx.save_draft(draft)
        # Any earlier confirm token now refers to a stale draft.
        self._store.cancel_session_pending(ctx.session_id, ctx.user_id)
        ctx.state.pop("pending", None)
        return self._draft_result(draft, ctx, errors=errors, notes=notes)

    @staticmethod
    def _draft_result(draft: TripDraft, ctx: ToolContext, errors: list[str] | None = None, notes: list[str] | None = None) -> dict:
        result = {
            "type": draft.type,
            "draft": draft.to_public(),
            "missing": draft.missing(),
            "warnings": trip_warnings(draft, ctx.utc_offset_hours),
        }
        window = start_window(draft, ctx.utc_offset_hours)
        if window:
            result["start_window"] = window
            if not window["possible"]:
                result["start_window"]["note"] = (
                    "No start time reaches the destination in daylight: propose daily stages with an "
                    "overnight stop instead of an earlier start."
                )
        if errors:
            result["errors"] = errors
        if notes:
            result["notes"] = notes
        return result

    async def _find_own_trip(self, name: str, ctx: ToolContext) -> int:
        """Resolve a trip name the rider used to the id of one of their trips."""
        listed = await self._list_my_trips({}, ctx)
        query = " ".join(name.lower().split())
        trips = [t for t in listed["all_trips"] + listed["nearest_trips"] if t.get("name")]
        matches = [t for t in trips if query in t["name"].lower() or t["name"].lower() in query]
        own = [t for t in matches if t.get("created_by_me")]
        if len(own) == 1:
            return int(own[0]["id"])
        if not matches:
            names = ", ".join(f"'{t['name']}'" for t in trips if t.get("created_by_me")) or "none"
            raise ToolError(f"No trip of the rider matches '{name}'. Their own trips: {names}.")
        if not own:
            raise ToolError(f"'{matches[0]['name']}' was created by another rider, so the rider can't edit it.")
        raise ToolError(
            f"'{name}' matches several of the rider's trips ("
            + ", ".join(f"#{t['id']} {t['name']} on {t.get('date')}" for t in own)
            + "). Ask which one."
        )

    async def _start_trip_edit(self, args: dict, ctx: ToolContext) -> dict:
        if args.get("trip_id") is None and args.get("trip_name"):
            trip_id = await self._find_own_trip(str(args["trip_name"]), ctx)
        else:
            trip_id = _require_int(args, "trip_id")
        trip = await self._laravel.trip_details(ctx.token, trip_id)
        if not isinstance(trip, dict) or not trip.get("id"):
            raise ToolError("Trip not found.")
        owner = trip.get("user_id")
        if owner is not None and str(owner) != ctx.user_id:
            raise ToolError("Only the rider who created this trip can edit it.")
        ctx.remember_trip(_trip_summary(trip, ctx.user_id))
        # Names for the Confirm card's list of changes ("vibes: removed Scenic").
        friend_names = ctx.state.setdefault("friend_names", {})
        for partner in trip.get("partners_approved") or []:
            name = (partner.get("user") or {}).get("name")
            if partner.get("user_id") is not None and name:
                friend_names.setdefault(str(partner["user_id"]), name)
        condition_names = ctx.state.setdefault("condition_names", {})
        for condition in trip.get("conditions") or []:
            if isinstance(condition, dict) and condition.get("id") is not None and condition.get("name"):
                condition_names.setdefault(str(condition["id"]), condition["name"])
        draft, places = draft_from_trip(trip)
        for place_id, place in places.items():
            ctx.remember_place(place, place_id=place_id)
        notes = await enrich_draft(draft, self._maps, self._weather, ctx.today)
        ctx.save_draft(draft)
        self._store.cancel_session_pending(ctx.session_id, ctx.user_id)
        ctx.state.pop("pending", None)
        return self._draft_result(draft, ctx, notes=notes)

    async def _discard_trip_draft(self, args: dict, ctx: ToolContext) -> dict:
        ctx.save_draft(None)
        self._store.cancel_session_pending(ctx.session_id, ctx.user_id)
        ctx.state.pop("pending", None)
        return {"discarded": True}

    async def _propose_action(self, args: dict, ctx: ToolContext) -> dict:
        action = args.get("action")
        if action not in WRITE_ACTIONS:
            raise ToolError(f"action must be one of {', '.join(WRITE_ACTIONS)}.")

        if action in ("create_trip", "edit_trip"):
            draft = ctx.draft
            if draft is None:
                raise ToolError("There is no trip draft yet. Use update_trip_draft first.")
            if draft.type != action:
                raise ToolError(f"The current draft is for {draft.type}, not {action}.")
            if missing := draft.missing():
                raise ToolError(f"The draft is missing: {', '.join(missing)}. Ask the rider for them.")
            if draft.type == "edit_trip" and draft.original_snapshot is not None and not edit_changes(draft):
                bookmarked = (ctx.seen_trips.get(str(draft.trip_id)) or {}).get("bookmarked")
                raise ToolError(
                    f"This edit changes nothing on trip {draft.trip_id}, so there is nothing to confirm. If the rider "
                    f"wants to add or remove a bookmark, call propose_action with action='bookmark_trip' and "
                    f"trip_id={draft.trip_id} now (it is currently {'bookmarked' if bookmarked else 'not bookmarked'}); "
                    f"to join, action='join_trip'. Otherwise ask the rider what to change."
                )
            payload = draft.to_payload()
            if action == "edit_trip":
                payload = {"trip_id": draft.trip_id, **payload}
            summary = describe_draft_action(
                action, draft, ctx.state.get("friend_names") or {}, ctx.state.get("condition_names") or {}
            )
            warnings = trip_warnings(draft, ctx.utc_offset_hours)
        else:
            if args.get("trip_id") is None:
                seen = ", ".join(f"#{tid} {t.get('name')}" for tid, t in ctx.seen_trips.items()) or "none yet"
                raise ToolError(
                    f"trip_id is required for {action}. Trips looked up in this chat: {seen}. "
                    "If the trip isn't there, call list_my_trips first."
                )
            trip_id = _require_int(args, "trip_id")
            trip = ctx.seen_trips.get(str(trip_id))
            if trip is None:
                raise ToolError(
                    f"Trip {trip_id} hasn't been looked up in this chat. Call list_my_trips or "
                    "get_trip_details first, and use an id from there."
                )
            if action == "join_trip" and trip.get("created_by_me"):
                raise ToolError("The rider created this trip, so they can't join it.")
            payload = {"trip_id": trip_id}
            summary = describe_trip_action(action, trip_id, trip)
            warnings = []

        token = self._store.create_pending(
            ctx.session_id, ctx.user_id, action, payload, self._confirm_ttl, summary=summary, warnings=warnings
        )
        ctx.pending_action = {
            "type": action,
            "confirm_token": token,
            "draft": payload,
            "summary": summary,
            "warnings": warnings,
        }
        ctx.state["pending"] = {"type": action}
        return {
            "status": "awaiting_user_confirmation",
            "card_summary": summary,
            "warnings": warnings,
            "instruction": "The app shows a Confirm card with this summary and the warnings. Reply in one or "
            "two short sentences (mention any high-severity warning) and ask the rider to tap Confirm. "
            "Do not say it is done.",
        }


    async def propose_complete_draft(self, ctx: ToolContext) -> bool:
        """Safety net: if the draft is complete but the model didn't propose it,
        prepare the confirmation anyway. Safe because nothing is written until
        the rider taps Confirm."""
        draft = ctx.draft
        if ctx.pending_action or ctx.state.get("pending") or draft is None or draft.missing():
            return False
        if has_high_warning(trip_warnings(draft, ctx.utc_offset_hours)):
            # The rider must hear about serious risks first; the model proposes
            # only once they still want to go ahead.
            return False
        try:
            await self._propose_action({"action": draft.type}, ctx)
        except ToolError:
            return False
        return True

    async def _suggest_replies(self, args: dict, ctx: ToolContext) -> dict:
        raw = args.get("suggestions")
        if not isinstance(raw, list):
            raise ToolError("suggestions must be a list of short strings.")
        cleaned: list[str] = []
        for item in raw:
            text = " ".join(str(item).split())
            if text and len(text) <= MAX_SUGGESTION_LENGTH and text.lower() not in {s.lower() for s in cleaned}:
                cleaned.append(text)
        if not cleaned:
            raise ToolError(f"Each suggestion must be 1-{MAX_SUGGESTION_LENGTH} characters.")
        ctx.suggestions = cleaned[:MAX_SUGGESTIONS]
        return {"shown": ctx.suggestions, "instruction": "Now write your reply; the chips appear under it."}


    async def _remember_fact(self, args: dict, ctx: ToolContext) -> dict:
        try:
            saved = self._memory.add_fact(ctx.user_id, str(args.get("category") or "other"), str(args.get("fact") or ""))
        except RiderMemoryError as exc:
            raise ToolError(str(exc)) from exc
        ctx.memory_changed = True
        return {"saved": saved}

    async def _forget_memory(self, args: dict, ctx: ToolContext) -> dict:
        memory_id = _require_int(args, "memory_id")
        if not self._memory.delete_fact(ctx.user_id, memory_id):
            raise ToolError(f"No memory with id {memory_id}.")
        ctx.memory_changed = True
        return {"forgotten": memory_id}


_OWN_PLACES = {
    **{alias: "current_location" for alias in (
        "current location", "my location", "my current location", "here", "where i am", "my gps location",
    )},
    **{alias: "home" for alias in ("home", "my home", "my house", "ghar")},
}


def match_friend_names(names: list[Any], friends: dict[str, str]) -> tuple[list[int], list[str]]:
    """Match names as the rider said them ("Ali", "sara khan") to friend ids.

    A name matches a friend's full name, or one word of it, or the start of it.
    Ambiguous or unknown names become errors for the model to ask about; the
    model never has to (and never can) pick an id itself.
    """
    ids: list[int] = []
    errors: list[str] = []
    for raw in names:
        query = " ".join(str(raw).lower().split())
        if not query:
            continue
        exact = [fid for fid, name in friends.items() if (name or "").lower() == query]
        candidates = exact or [
            fid
            for fid, name in friends.items()
            if name and (query in name.lower().split() or name.lower().startswith(query))
        ]
        if len(candidates) == 1:
            ids.append(int(candidates[0]))
        elif not candidates:
            errors.append(
                f"No friend named '{raw}' in the rider's Carvaan friends. Ask the rider (they may need "
                "to add them as a friend in the app first)."
            )
        else:
            options = ", ".join(friends[c] for c in candidates[:5])
            errors.append(f"'{raw}' matches several friends ({options}). Ask the rider which one.")
    return list(dict.fromkeys(ids)), errors


def match_vibes(names: list[Any], conditions: dict[str, str]) -> tuple[list[int], list[str]]:
    """Match vibe words ("chill", "scenic route") to trip-condition ids."""
    ids: list[int] = []
    unknown: list[str] = []
    for raw in names:
        query = " ".join(str(raw).lower().replace("-", " ").split())
        if not query:
            continue
        hits = []
        for cid, name in conditions.items():
            vibe = " ".join(str(name or "").lower().replace("-", " ").split())
            if vibe and (vibe in query or query.startswith(vibe[:4])):
                hits.append(cid)
        if len(hits) == 1:
            ids.append(int(hits[0]))
        else:
            unknown.append(str(raw))
    errors = []
    if unknown:
        available = ", ".join(name for name in conditions.values() if name)
        errors.append(f"No single Carvaan vibe matches {unknown}. Available vibes: {available}. Ask the rider if unsure.")
    return list(dict.fromkeys(ids)), errors


def _require_int(args: dict, key: str) -> int:
    try:
        return int(args[key])
    except (KeyError, TypeError, ValueError):
        raise ToolError(f"{key} must be an integer.") from None


def _trip_summary(trip: dict, user_id: str) -> dict:
    return {
        "id": trip.get("id"),
        "name": trip.get("name"),
        "from": trip.get("start_location_cordinates"),
        "to": trip.get("end_location_cordinates"),
        "date": trip.get("trip_start_date"),
        "time": trip.get("trip_start_time"),
        "distance": trip.get("total_distance"),
        "duration": trip.get("total_time"),
        "weather": trip.get("weather"),
        "created_by_me": str(trip.get("user_id")) == user_id if trip.get("user_id") is not None else None,
        "bookmarked": str(trip.get("is_bookmarked")) == "1",
        "conditions": [c.get("name") for c in trip.get("conditions") or [] if isinstance(c, dict)],
    }
