"""Deterministic rider-safety checks for trip drafts.

These run in code on every draft change, so they hold regardless of what the
model says: too much riding in one day, riding in the dark, roads that are
normally closed in that season, and severe forecast weather. The warnings are
shown to the rider on the Confirm card and the model must explain them.

The seasonal road table holds *typical* seasons. Review it with local riders,
and remember the real status changes year to year: the warning always tells the
rider to check the current road status.
"""

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from app.agent.drafts import parse_date

if TYPE_CHECKING:
    from app.agent.drafts import TripDraft

LONG_DAY_MINUTES = 9 * 60        # more riding than this in one day: high
TIRING_DAY_MINUTES = 7 * 60      # more than this: info
BREAK_MINUTES_PER_2H = 15        # added to riding time to estimate arrival
DARK_START_MARGIN_MINUTES = 30   # leaving up to 30 min before sunrise is twilight

# WMO weather codes that make a ride unsafe (freezing drizzle/rain, heavy rain,
# snow, violent showers, thunderstorms).
SEVERE_WEATHER_CODES = frozenset({56, 57, 65, 66, 67, 71, 73, 75, 77, 82, 85, 86, 95, 96, 99})


@dataclass(frozen=True)
class SeasonalRoad:
    name: str
    points: tuple[tuple[float, float], ...]  # coordinates from Google Places
    radius_km: float
    open_months: frozenset[int]
    advice: str


SEASONAL_ROADS: tuple[SeasonalRoad, ...] = (
    SeasonalRoad(
        "Babusar Pass road",
        ((35.081692, 73.926430), (35.146236, 74.048172)),  # Lulusar Lake, Babusar Top
        6.0,
        frozenset(range(6, 11)),
        "Babusar Pass is usually closed by snow from about November to May.",
    ),
    SeasonalRoad(
        "Khunjerab Pass",
        ((36.853889, 75.458889),),
        8.0,
        frozenset(range(4, 12)),
        "Khunjerab Pass (China border) is usually closed from December to March.",
    ),
    SeasonalRoad(
        "Shandur Pass",
        ((36.074444, 72.518056),),
        8.0,
        frozenset(range(6, 11)),
        "Shandur Pass is usually open only from about June to October.",
    ),
    SeasonalRoad(
        "Deosai Plains",
        ((34.970508, 75.471824), (34.992468, 75.233321), (34.903889, 75.093611)),  # park road, Sheosar, Burzil
        10.0,
        frozenset(range(6, 10)),
        "Deosai is usually only open from about mid-June to September.",
    ),
    SeasonalRoad(
        "Kaghan road to Naran",
        ((34.908782, 73.652698),),
        6.0,
        frozenset(range(5, 12)),
        "The Kaghan road to Naran is often closed by snow from about December to April.",
    ),
)


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lng1, lat2, lng2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def roads_near(points: Iterable[tuple[float, float]]) -> list[str]:
    """Names of seasonal roads that any of the points comes close to."""
    points = list(points)
    found = []
    for road in SEASONAL_ROADS:
        if any(haversine_km(p, rp) <= road.radius_km for p in points for rp in road.points):
            found.append(road.name)
    return found


def sun_times(latitude: float, longitude: float, day: date, utc_offset_hours: float) -> tuple[int | None, int | None]:
    """Sunrise and sunset as minutes after local midnight (NOAA algorithm, ±2 min).

    Works for any date, so night-riding checks don't depend on the 16-day
    weather forecast window. Returns (None, None) for polar day/night.
    """
    gamma = 2 * math.pi / 365 * (day.timetuple().tm_yday - 1)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    declination = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )
    lat = math.radians(latitude)
    cos_hour_angle = math.cos(math.radians(90.833)) / (math.cos(lat) * math.cos(declination)) - math.tan(
        lat
    ) * math.tan(declination)
    if not -1 <= cos_hour_angle <= 1:
        return None, None
    hour_angle = math.degrees(math.acos(cos_hour_angle))
    offset = utc_offset_hours * 60
    sunrise = 720 - 4 * (longitude + hour_angle) - eqtime + offset
    sunset = 720 - 4 * (longitude - hour_angle) - eqtime + offset
    return round(sunrise), round(sunset)


def break_minutes(riding_minutes: int) -> int:
    return (riding_minutes // 120) * BREAK_MINUTES_PER_2H


def clock(minutes: int) -> str:
    minutes %= 1440
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def duration_text(minutes: int) -> str:
    hours, rest = divmod(round(minutes), 60)
    if hours and rest:
        return f"{hours}h {rest}m"
    return f"{hours}h" if hours else f"{rest}m"


def _start_minutes(value: str | None) -> int | None:
    if not value or ":" not in value:
        return None
    hours, minutes = value.split(":", 1)
    try:
        return int(hours) * 60 + int(minutes)
    except ValueError:
        return None


def _short(label: str | None) -> str:
    return (label or "the destination").split(",")[0].strip()


def trip_warnings(draft: "TripDraft", utc_offset_hours: float) -> list[dict[str, str]]:
    """Safety warnings for a draft, most severe first.

    Each warning is {"code", "severity": "high" | "info", "message"}.
    """
    warnings: list[dict[str, str]] = []

    def add(code: str, severity: str, message: str) -> None:
        warnings.append({"code": code, "severity": severity, "message": message})

    riding = draft.riding_minutes
    if riding:
        if riding > LONG_DAY_MINUTES:
            add(
                "long_day",
                "high",
                f"About {duration_text(riding)} of riding in one day, which is more than is safe. "
                "Split it into stages with an overnight stop.",
            )
        elif riding > TIRING_DAY_MINUTES:
            add("long_day", "info", f"Long day: about {duration_text(riding)} of riding. Take a break every 2 hours.")

    day = parse_date(draft.trip_start_date) if draft.trip_start_date else None
    start = _start_minutes(draft.trip_start_time)
    if day and start is not None and draft.start:
        sunrise, sunset = sun_times(
            float(draft.start.latitude), float(draft.start.longitude), day, utc_offset_hours
        )
        if sunrise is not None and sunset is not None:
            if start > sunset:
                add("dark_start", "high", f"Starts after sunset ({clock(sunset)}), so you'd be riding in the dark.")
            elif start < sunrise - DARK_START_MARGIN_MINUTES:
                add(
                    "dark_start",
                    "info",
                    f"Starts before sunrise ({clock(sunrise)}). Ride with lights on and wear high-vis.",
                )
        if riding and draft.end:
            arrival = start + riding + break_minutes(riding)
            window = start_window(draft, utc_offset_hours)
            # Only suggest leaving earlier when an earlier start actually works.
            fix = (
                f"Leave by {window['latest']} or add an overnight stop."
                if window and window["possible"]
                else "Even leaving at sunrise you'd arrive after dark: add an overnight stop."
            )
            if arrival >= 1440:
                add(
                    "after_dark",
                    "high",
                    f"Estimated arrival around {clock(arrival)} the next day, so you'd be riding through the night. {fix}",
                )
            else:
                _, sunset_at_end = sun_times(
                    float(draft.end.latitude), float(draft.end.longitude), day, utc_offset_hours
                )
                if sunset_at_end is not None and arrival > sunset_at_end:
                    add(
                        "after_dark",
                        "high",
                        f"Estimated arrival around {clock(arrival)} (with breaks), after sunset "
                        f"({clock(sunset_at_end)}). {fix}",
                    )

    if day:
        places = [p for p in (draft.start, draft.end, *draft.stops) if p is not None]
        names = set(draft.route_roads) | set(
            roads_near((float(p.latitude), float(p.longitude)) for p in places)
        )
        for road in SEASONAL_ROADS:
            if road.name in names and day.month not in road.open_months:
                add(
                    "road_closed",
                    "high",
                    f"{road.advice} Check the current road status before you ride, or pick another route.",
                )

    destination = _short(draft.end.label if draft.end else None)
    severe = draft.weather_code is not None and draft.weather_code in SEVERE_WEATHER_CODES
    if severe:
        condition = (draft.weather_condition or "severe weather").lower()
        add("severe_weather", "high", f"Forecast for {destination}: {condition}. Consider another day.")
    if draft.temp_min_c is not None and draft.temp_min_c <= 0:
        add(
            "freezing",
            "info",
            f"Freezing at {destination} (down to {round(draft.temp_min_c)}°C). Watch for ice, especially early and in shade.",
        )
    if not severe and draft.rain_chance is not None and draft.rain_chance >= 60:
        add("rain", "info", f"{draft.rain_chance}% chance of rain at {destination}. Pack rain gear.")
    if draft.wind_max_kmh is not None and draft.wind_max_kmh >= 50:
        add("wind", "info", f"Strong wind at {destination} (up to {draft.wind_max_kmh} km/h).")

    warnings.sort(key=lambda w: 0 if w["severity"] == "high" else 1)
    return warnings


def has_high_warning(warnings: list[dict[str, str]]) -> bool:
    return any(w["severity"] == "high" for w in warnings)


# --- Safe start times ---------------------------------------------------------------

_SLOT = 15  # suggested times are on quarter hours


def start_window(draft: "TripDraft", utc_offset_hours: float) -> dict[str, object] | None:
    """The daylight window for leaving, given the route and date.

    earliest = civil twilight (30 min before sunrise, the dark_start threshold);
    latest   = the last start that still arrives (with breaks) by sunset at the
               destination. None until start, end, date and route are known.
    `possible` is False when no start time gets there in daylight: the ride
    must be split into stages.
    """
    day = parse_date(draft.trip_start_date) if draft.trip_start_date else None
    if not (day and draft.start and draft.end and draft.riding_minutes):
        return None
    sunrise, _ = sun_times(float(draft.start.latitude), float(draft.start.longitude), day, utc_offset_hours)
    _, sunset = sun_times(float(draft.end.latitude), float(draft.end.longitude), day, utc_offset_hours)
    if sunrise is None or sunset is None:
        return None
    total = draft.riding_minutes + break_minutes(draft.riding_minutes)
    earliest = -(-(sunrise - DARK_START_MARGIN_MINUTES) // _SLOT) * _SLOT  # round up
    latest = (sunset - total) // _SLOT * _SLOT  # round down
    window: dict[str, object] = {
        "sunrise": clock(sunrise),
        "sunset_at_destination": clock(sunset),
        "riding_with_breaks": duration_text(total),
        "possible": latest >= earliest,
    }
    if window["possible"]:
        window.update(earliest=clock(earliest), latest=clock(latest))
    return window


_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?(?![\d%])", re.IGNORECASE)


def clock_times_in(text: str) -> list[int]:
    """Clock times written in a suggestion chip ("06:30", "11pm", "7:30 am"),
    as minutes after midnight. Bare numbers ("2 days") are not times."""
    times = []
    for match in _CLOCK.finditer(text):
        hours, minutes, meridiem = match.group(1), match.group(2), match.group(3)
        if minutes is None and meridiem is None:
            continue
        h, m = int(hours), int(minutes or 0)
        if meridiem:
            pm = meridiem.lower().startswith("p")
            if h == 12:
                h = 12 if pm else 0
            elif pm:
                h += 12
        if 0 <= h <= 23 and 0 <= m <= 59:
            times.append(h * 60 + m)
    return times


def unsafe_time_chips(draft: "TripDraft | None", chips: list[str], utc_offset_hours: float) -> list[str]:
    """Chips whose start time would give this draft a high-severity
    dark_start / after_dark warning. The model is told the safe window, but
    this is enforced here so a bad chip can never reach the rider."""
    if draft is None or not draft.start or not draft.trip_start_date:
        return []
    unsafe = []
    for chip in chips:
        for minutes in clock_times_in(chip):
            trial = draft.model_copy(update={"trip_start_time": clock(minutes)})
            if any(
                w["severity"] == "high" and w["code"] in ("dark_start", "after_dark")
                for w in trip_warnings(trial, utc_offset_hours)
            ):
                unsafe.append(chip)
                break
    return unsafe


def safe_start_chips(draft: "TripDraft", utc_offset_hours: float) -> list[str]:
    """Up to three start times inside the daylight window (earliest, +1 h, latest)."""
    window = start_window(draft, utc_offset_hours)
    if not window or not window["possible"]:
        return []
    earliest = _start_minutes(str(window["earliest"])) or 0
    latest = _start_minutes(str(window["latest"])) or 0
    # Riders rarely leave before 05:00 even when twilight allows it.
    earliest = max(earliest, 5 * 60)
    if latest < earliest:
        return []
    candidates = [earliest, earliest + 60, latest]
    return [clock(m) for m in dict.fromkeys(c for c in candidates if earliest <= c <= latest)]
