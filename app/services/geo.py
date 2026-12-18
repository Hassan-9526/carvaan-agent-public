"""Places, routes (Google Maps Platform) and weather (Open-Meteo)."""

import logging
from datetime import date
from typing import Any

import httpx
from pydantic import SecretStr

logger = logging.getLogger(__name__)

PLACES_TEXT_SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"
LEGACY_TEXT_SEARCH_URL = "https://maps.googleapis.com/maps/api/place/textsearch/json"
ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
LEGACY_DIRECTIONS_URL = "https://maps.googleapis.com/maps/api/directions/json"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

LatLng = tuple[float, float]


class GeoServiceError(Exception):
    pass


class GoogleMapsClient:
    """Text search and routing.

    Tries the current Google APIs (Places API (New), Routes API) first and
    falls back to the legacy Places / Directions web services, so it works
    with whichever of them is enabled on the key.
    """

    def __init__(
        self,
        api_key: SecretStr | None,
        timeout: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key.get_secret_value().strip() if api_key else ""
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _key(self) -> str:
        if not self._api_key:
            raise GeoServiceError("Place search is not configured (GOOGLE_MAPS_API_KEY).")
        return self._api_key

    # --- Places --------------------------------------------------------------

    async def search_places(
        self,
        query: str,
        near: LatLng | None = None,
        limit: int = 5,
    ) -> list[dict[str, str]]:
        key = self._key()
        body: dict[str, Any] = {
            "textQuery": query,
            "regionCode": "pk",
            "languageCode": "en",
            "pageSize": limit,
        }
        if near:
            body["locationBias"] = {
                "circle": {
                    "center": {"latitude": near[0], "longitude": near[1]},
                    "radius": 50000.0,
                }
            }

        response = await self._send(
            "POST",
            PLACES_TEXT_SEARCH_URL,
            json=body,
            headers={
                "X-Goog-Api-Key": key,
                "X-Goog-FieldMask": (
                    "places.id,places.displayName,places.formattedAddress,places.location"
                ),
            },
        )
        if response.status_code == 200:
            results = []
            for place in response.json().get("places", [])[:limit]:
                location = place.get("location") or {}
                if "latitude" not in location or "longitude" not in location:
                    continue
                name = (place.get("displayName") or {}).get("text") or ""
                results.append(
                    _place(
                        label=place.get("formattedAddress") or name,
                        name=name,
                        latitude=location["latitude"],
                        longitude=location["longitude"],
                        google_place_id=place.get("id", ""),
                    )
                )
            return results

        logger.info(
            "Places API (New) failed (%s: %s); trying the legacy Places API.",
            response.status_code,
            _google_error(response),
        )
        return await self._legacy_search(key, query, near, limit)

    async def _legacy_search(
        self,
        key: str,
        query: str,
        near: LatLng | None,
        limit: int,
    ) -> list[dict[str, str]]:
        params: dict[str, Any] = {"query": query, "key": key, "region": "pk", "language": "en"}
        if near:
            params["location"] = f"{near[0]},{near[1]}"
            params["radius"] = 50000
        response = await self._send("GET", LEGACY_TEXT_SEARCH_URL, params=params)
        body = _json(response)
        status = body.get("status")
        if status == "ZERO_RESULTS":
            return []
        if status != "OK":
            logger.warning("Legacy Places search failed: %s %s", status, body.get("error_message"))
            raise GeoServiceError("Place search failed. Check that the Places API is enabled for the key.")

        results = []
        for place in body.get("results", [])[:limit]:
            location = (place.get("geometry") or {}).get("location") or {}
            if "lat" not in location or "lng" not in location:
                continue
            results.append(
                _place(
                    label=place.get("formatted_address") or place.get("name", ""),
                    name=place.get("name", ""),
                    latitude=location["lat"],
                    longitude=location["lng"],
                    google_place_id=place.get("place_id", ""),
                )
            )
        return results

    # --- Routes -------------------------------------------------------------

    async def get_route(
        self,
        start: LatLng,
        end: LatLng,
        waypoints: list[LatLng] | None = None,
    ) -> dict[str, Any]:
        key = self._key()
        waypoints = waypoints or []

        def waypoint(point: LatLng) -> dict:
            return {"location": {"latLng": {"latitude": point[0], "longitude": point[1]}}}

        last_error = ""
        # Two-wheeler routing matches Carvaan best but is not available in every
        # region, so fall back to car routing.
        for travel_mode in ("TWO_WHEELER", "DRIVE"):
            body: dict[str, Any] = {
                "origin": waypoint(start),
                "destination": waypoint(end),
                "travelMode": travel_mode,
                "units": "METRIC",
            }
            if waypoints:
                body["intermediates"] = [waypoint(p) for p in waypoints]

            response = await self._send(
                "POST",
                ROUTES_URL,
                json=body,
                headers={
                    "X-Goog-Api-Key": key,
                    "X-Goog-FieldMask": (
                        "routes.distanceMeters,routes.duration,routes.polyline.encodedPolyline"
                    ),
                },
            )
            if response.status_code in (401, 403, 404):
                last_error = _google_error(response)
                break  # API not enabled for this key — go to the legacy API.
            if response.status_code == 200:
                routes = response.json().get("routes") or []
                if routes and routes[0].get("distanceMeters") is not None:
                    route = routes[0]
                    seconds = _parse_duration(route.get("duration"))
                    return _route_result(
                        route["distanceMeters"],
                        seconds,
                        (route.get("polyline") or {}).get("encodedPolyline", ""),
                        travel_mode,
                    )
            last_error = _google_error(response)

        logger.info("Routes API unavailable (%s); trying the legacy Directions API.", last_error)
        return await self._legacy_route(key, start, end, waypoints)

    async def _legacy_route(
        self,
        key: str,
        start: LatLng,
        end: LatLng,
        waypoints: list[LatLng],
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "origin": f"{start[0]},{start[1]}",
            "destination": f"{end[0]},{end[1]}",
            "mode": "driving",
            "region": "pk",
            "key": key,
        }
        if waypoints:
            params["waypoints"] = "|".join(f"{lat},{lng}" for lat, lng in waypoints)
        response = await self._send("GET", LEGACY_DIRECTIONS_URL, params=params)
        body = _json(response)
        status = body.get("status")
        if status == "ZERO_RESULTS":
            raise GeoServiceError("No road route found between those places.")
        if status != "OK" or not body.get("routes"):
            logger.warning("Legacy Directions failed: %s %s", status, body.get("error_message"))
            raise GeoServiceError(
                "Route lookup failed. Check that the Routes API or Directions API is enabled for the key."
            )
        route = body["routes"][0]
        legs = route.get("legs") or []
        meters = sum((leg.get("distance") or {}).get("value", 0) for leg in legs)
        seconds = sum((leg.get("duration") or {}).get("value", 0) for leg in legs)
        polyline = (route.get("overview_polyline") or {}).get("points", "")
        return _route_result(meters, seconds, polyline, "DRIVE")

    async def _send(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        try:
            return await self._client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise GeoServiceError("The maps service is unreachable right now.") from exc


class OpenMeteoClient:
    """Daily forecasts (up to 16 days ahead) from Open-Meteo. No API key needed."""

    MAX_DAYS_AHEAD = 15

    def __init__(self, timeout: float, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def forecast(self, latitude: float, longitude: float, day: date, today: date) -> dict:
        if day < today:
            raise GeoServiceError("That date is in the past.")
        if (day - today).days > self.MAX_DAYS_AHEAD:
            return {
                "available": False,
                "date": day.isoformat(),
                "message": "Forecasts are only available up to 16 days ahead.",
            }

        params = {
            "latitude": latitude,
            "longitude": longitude,
            "daily": (
                "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max,wind_speed_10m_max"
            ),
            "timezone": "auto",
            "start_date": day.isoformat(),
            "end_date": day.isoformat(),
        }
        try:
            response = await self._client.get(OPEN_METEO_URL, params=params)
        except httpx.HTTPError as exc:
            raise GeoServiceError("The weather service is unreachable right now.") from exc
        if response.is_error:
            raise GeoServiceError("The weather service returned an error.")

        daily = _json(response).get("daily") or {}

        def first(key: str) -> Any:
            values = daily.get(key) or [None]
            return values[0]

        code = first("weather_code")
        t_max, t_min = first("temperature_2m_max"), first("temperature_2m_min")
        rain = first("precipitation_probability_max")
        wind = first("wind_speed_10m_max")
        if t_max is None or t_min is None:
            raise GeoServiceError("No forecast available for that place and date.")

        condition = describe_weather_code(code)
        summary = f"{_feel(t_max)}, {round(t_min)}–{round(t_max)}°C, {condition.lower()}"
        return {
            "available": True,
            "date": day.isoformat(),
            "summary": summary,
            "condition": condition,
            "weather_code": int(code) if code is not None else None,
            "temp_min_c": round(t_min),
            "temp_max_c": round(t_max),
            "rain_chance_percent": rain,
            "wind_max_kmh": round(wind) if wind is not None else None,
        }


def describe_weather_code(code: int | None) -> str:
    """WMO weather interpretation codes, as used by Open-Meteo."""
    if code is None:
        return "Unknown"
    table = {
        0: "Clear",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Freezing fog",
        51: "Light drizzle",
        53: "Drizzle",
        55: "Heavy drizzle",
        56: "Freezing drizzle",
        57: "Freezing drizzle",
        61: "Light rain",
        63: "Rain",
        65: "Heavy rain",
        66: "Freezing rain",
        67: "Freezing rain",
        71: "Light snow",
        73: "Snow",
        75: "Heavy snow",
        77: "Snow grains",
        80: "Rain showers",
        81: "Rain showers",
        82: "Violent rain showers",
        85: "Snow showers",
        86: "Heavy snow showers",
        95: "Thunderstorm",
        96: "Thunderstorm with hail",
        99: "Thunderstorm with hail",
    }
    return table.get(int(code), "Unknown")


def decode_polyline(encoded: str) -> list[tuple[float, float]]:
    """Decode a Google encoded polyline into (latitude, longitude) points."""
    points: list[tuple[float, float]] = []
    index = latitude = longitude = 0
    length = len(encoded)
    while index < length:
        deltas = []
        for _ in range(2):
            shift = result = 0
            while True:
                if index >= length:
                    return points  # malformed tail: keep what decoded cleanly
                byte = ord(encoded[index]) - 63
                index += 1
                result |= (byte & 0x1F) << shift
                shift += 5
                if byte < 0x20:
                    break
            deltas.append(~(result >> 1) if result & 1 else result >> 1)
        latitude += deltas[0]
        longitude += deltas[1]
        points.append((latitude / 1e5, longitude / 1e5))
    return points


def format_distance(meters: float) -> str:
    return f"{round(meters / 1000)} km"


def format_duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    hours, minutes = divmod(minutes, 60)
    if hours and minutes:
        return f"{hours}h {minutes}m"
    if hours:
        return f"{hours}h"
    return f"{minutes}m"


def _route_result(meters: float, seconds: float, polyline: str, travel_mode: str) -> dict[str, Any]:
    return {
        "total_distance": format_distance(meters),
        "total_time": format_duration(seconds),
        "distance_km": round(meters / 1000),
        "duration_minutes": round(seconds / 60),
        "travel_mode": travel_mode,
        "polyline": polyline,
    }


def _place(label: str, name: str, latitude: float, longitude: float, google_place_id: str) -> dict[str, str]:
    return {
        "label": label,
        "name": name,
        "latitude": f"{float(latitude):.6f}",
        "longitude": f"{float(longitude):.6f}",
        "google_place_id": google_place_id,
    }


def _parse_duration(value: Any) -> float:
    if isinstance(value, str) and value.endswith("s"):
        try:
            return float(value[:-1])
        except ValueError:
            return 0.0
    return float(value or 0)


def _feel(t_max: float) -> str:
    if t_max < 10:
        return "Cold"
    if t_max < 20:
        return "Cool"
    if t_max < 30:
        return "Warm"
    return "Hot"


def _json(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _google_error(response: httpx.Response) -> str:
    error = _json(response).get("error")
    if isinstance(error, dict):
        return f"{error.get('status', '')} {error.get('message', '')}".strip()
    return f"HTTP {response.status_code}"
