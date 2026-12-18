"""Live check of the external services, using the keys in .env.

Does not touch Laravel and writes nothing. Run from the project root:

    .\\.venv\\Scripts\\python.exe scripts\\smoke_live.py
"""

import asyncio
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.services.geo import GoogleMapsClient, OpenMeteoClient  # noqa: E402
from app.services.llm import LLMService  # noqa: E402


async def main() -> int:
    settings = get_settings()
    failures = 0

    llm = LLMService(settings)
    try:
        message = await llm.complete([{"role": "user", "content": "Reply with the single word: ready"}])
        print(f"[ok]   LLM {llm.provider_label} / {llm.model}: {message.content!r}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"[FAIL] LLM {llm.provider_label} / {llm.model}: {exc}")
    finally:
        await llm.aclose()

    maps = GoogleMapsClient(settings.google_maps_api_key, settings.external_timeout_seconds)
    naran = islamabad = None
    try:
        results = await maps.search_places("Naran")
        naran = results[0] if results else None
        islamabad = (await maps.search_places("Islamabad"))[0]
        print(f"[ok]   Places: Naran -> {naran}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"[FAIL] Places: {exc}")

    if naran and islamabad:
        try:
            route = await maps.get_route(
                (float(islamabad["latitude"]), float(islamabad["longitude"])),
                (float(naran["latitude"]), float(naran["longitude"])),
            )
            route.pop("polyline", None)
            print(f"[ok]   Route Islamabad -> Naran: {route}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] Route: {exc}")
    await maps.aclose()

    weather = OpenMeteoClient(settings.external_timeout_seconds)
    try:
        today = date.today()
        forecast = await weather.forecast(34.9086, 73.65, today + timedelta(days=2), today)
        print(f"[ok]   Weather Naran: {forecast.get('summary')}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"[FAIL] Weather: {exc}")
    await weather.aclose()

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
