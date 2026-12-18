"""Fill route and weather on a trip draft in code, whenever their inputs change.

The model never sets distance, riding time or weather itself. This keeps them
correct (no stale Saturday forecast on a Sunday trip), saves several LLM round
trips per trip, and provides the inputs for the safety checks.
"""

import asyncio
import logging

from app.agent.drafts import TripDraft, parse_date
from app.agent.safety import roads_near
from app.services.geo import GeoServiceError, decode_polyline

logger = logging.getLogger(__name__)


def route_key(draft: TripDraft) -> str | None:
    if draft.start is None or draft.end is None:
        return None
    points = [draft.start, *draft.stops, draft.end]
    return "|".join(f"{p.latitude},{p.longitude}" for p in points)


def weather_key(draft: TripDraft) -> str | None:
    if draft.end is None or not draft.trip_start_date:
        return None
    return f"{draft.end.latitude},{draft.end.longitude}|{draft.trip_start_date}"


async def enrich_draft(draft: TripDraft, maps, weather, today) -> list[str]:
    """Recompute whatever is stale. Returns notes for the model (e.g. failures)."""
    notes: list[str] = []
    jobs = []
    new_route_key = route_key(draft)
    if new_route_key != draft.route_key:
        jobs.append(_refresh_route(draft, maps, new_route_key, notes))
    new_weather_key = weather_key(draft)
    if new_weather_key != draft.weather_key:
        jobs.append(_refresh_weather(draft, weather, new_weather_key, today, notes))
    if jobs:
        await asyncio.gather(*jobs)
    return notes


def _clear_route(draft: TripDraft) -> None:
    draft.total_distance = None
    draft.total_time = None
    draft.distance_km = None
    draft.riding_minutes = None
    draft.route_roads = []
    draft.route_key = None


async def _refresh_route(draft: TripDraft, maps, key: str | None, notes: list[str]) -> None:
    _clear_route(draft)
    if key is None:
        return
    assert draft.start is not None and draft.end is not None
    start = (float(draft.start.latitude), float(draft.start.longitude))
    end = (float(draft.end.latitude), float(draft.end.longitude))
    stops = [(float(s.latitude), float(s.longitude)) for s in draft.stops]
    try:
        route = await maps.get_route(start, end, stops)
    except GeoServiceError as exc:
        # route_key stays None, so the next draft update tries again.
        notes.append(f"Couldn't calculate the route right now ({exc}). Distance, riding time and route checks are missing.")
        return
    draft.total_distance = route.get("total_distance")
    draft.total_time = route.get("total_time")
    draft.distance_km = route.get("distance_km")
    draft.riding_minutes = route.get("duration_minutes")
    draft.route_roads = roads_near(decode_polyline(route.get("polyline") or ""))
    draft.route_key = key


def _clear_weather(draft: TripDraft) -> None:
    draft.weather = None
    draft.weather_code = None
    draft.weather_condition = None
    draft.temp_min_c = None
    draft.rain_chance = None
    draft.wind_max_kmh = None
    draft.weather_key = None


async def _refresh_weather(draft: TripDraft, weather, key: str | None, today, notes: list[str]) -> None:
    _clear_weather(draft)
    if key is None:
        return
    assert draft.end is not None
    day = parse_date(draft.trip_start_date or "")
    if day is None:
        return
    try:
        forecast = await weather.forecast(float(draft.end.latitude), float(draft.end.longitude), day, today)
    except GeoServiceError as exc:
        notes.append(f"Couldn't get the weather forecast ({exc}).")
        return
    draft.weather_key = key
    if not forecast.get("available"):
        notes.append(forecast.get("message") or "No forecast is available for that date yet.")
        return
    draft.weather = forecast.get("summary")
    draft.weather_code = forecast.get("weather_code")
    draft.weather_condition = forecast.get("condition")
    draft.temp_min_c = forecast.get("temp_min_c")
    draft.rain_chance = forecast.get("rain_chance_percent")
    draft.wind_max_kmh = forecast.get("wind_max_kmh")
