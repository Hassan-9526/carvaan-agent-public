"""Long-term rider memory, kept across chat sessions.

Two sources:
- Facts: lasting preferences the rider tells the agent ("I don't ride at night").
  The model saves them with `remember_fact` and removes them with `forget_memory`.
- Trip log: written by code whenever a trip the agent proposed is confirmed.
  Patterns (usual start, usual time, regular riding friends, recent destinations,
  favourite vibes) are derived from it, so they are never invented by the model.

Riders can see and clear everything via /ai/agent/memory.
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from app.services.db import connect

FACT_CATEGORIES = ("preference", "riding_rule", "bike", "companion", "home_area", "other")
MAX_FACTS_PER_RIDER = 30
MAX_FACT_LENGTH = 160
PATTERN_WINDOW = 20  # most recent confirmed trips used for patterns

_SENSITIVE = [
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),           # email
    re.compile(r"(?:\+?\d[\s-]?){10,}"),               # phone-like numbers
    re.compile(r"\b\d{5}-\d{7}-\d\b"),                 # CNIC
    re.compile(r"\b(?:password|passcode|pin|cvv|iban)\b", re.IGNORECASE),
]


class RiderMemoryError(Exception):
    pass


class MemoryStore:
    def __init__(self, database_path: str | Path) -> None:
        self._path = Path(database_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with connect(self._path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS rider_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'chat',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_rider_memories_user ON rider_memories (user_id);

                CREATE TABLE IF NOT EXISTS rider_trip_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    trip_id INTEGER,
                    start_label TEXT,
                    start_latitude TEXT,
                    start_longitude TEXT,
                    end_label TEXT,
                    end_latitude TEXT,
                    end_longitude TEXT,
                    start_time TEXT,
                    riders TEXT NOT NULL DEFAULT '[]',
                    conditions TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_rider_trip_log_user ON rider_trip_log (user_id);
                """
            )

    # --- Facts ----------------------------------------------------------

    def list_facts(self, user_id: str) -> list[dict[str, Any]]:
        with connect(self._path) as connection:
            rows = connection.execute(
                """
                SELECT id, category, fact, source, created_at, updated_at
                FROM rider_memories WHERE user_id = ?
                ORDER BY updated_at DESC, id DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_fact(self, user_id: str, category: str, fact: str, source: str = "chat") -> dict[str, Any]:
        category = category if category in FACT_CATEGORIES else "other"
        fact = " ".join(str(fact).split())
        if not 3 <= len(fact) <= MAX_FACT_LENGTH:
            raise RiderMemoryError(f"A memory must be 3-{MAX_FACT_LENGTH} characters.")
        if any(pattern.search(fact) for pattern in _SENSITIVE):
            raise RiderMemoryError("That looks like personal or sensitive information; it was not saved.")

        with connect(self._path) as connection:
            existing = connection.execute(
                "SELECT id FROM rider_memories WHERE user_id = ? AND lower(fact) = lower(?)",
                (user_id, fact),
            ).fetchone()
            if existing:
                memory_id = existing["id"]
                connection.execute(
                    "UPDATE rider_memories SET category = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (category, memory_id),
                )
            else:
                cursor = connection.execute(
                    "INSERT INTO rider_memories (user_id, category, fact, source) VALUES (?, ?, ?, ?)",
                    (user_id, category, fact, source),
                )
                memory_id = cursor.lastrowid
                # Keep the store small: drop the least recently updated facts.
                connection.execute(
                    """
                    DELETE FROM rider_memories WHERE user_id = ? AND id NOT IN (
                        SELECT id FROM rider_memories WHERE user_id = ?
                        ORDER BY updated_at DESC, id DESC LIMIT ?
                    )
                    """,
                    (user_id, user_id, MAX_FACTS_PER_RIDER),
                )
        return {"id": memory_id, "category": category, "fact": fact}

    def delete_fact(self, user_id: str, memory_id: int) -> bool:
        with connect(self._path) as connection:
            cursor = connection.execute(
                "DELETE FROM rider_memories WHERE id = ? AND user_id = ?",
                (memory_id, user_id),
            )
            return cursor.rowcount == 1

    def clear(self, user_id: str) -> None:
        with connect(self._path) as connection:
            connection.execute("DELETE FROM rider_memories WHERE user_id = ?", (user_id,))
            connection.execute("DELETE FROM rider_trip_log WHERE user_id = ?", (user_id,))

    # --- Trip log & patterns ---------------------------------------------

    def log_trip(self, user_id: str, trip_id: int | None, payload: dict[str, Any], riders: list[dict], conditions: list[str]) -> None:
        with connect(self._path) as connection:
            connection.execute(
                """
                INSERT INTO rider_trip_log (
                    user_id, trip_id, start_label, start_latitude, start_longitude,
                    end_label, end_latitude, end_longitude, start_time, riders, conditions
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    trip_id,
                    payload.get("start_location_cordinates"),
                    payload.get("start_location_latitude"),
                    payload.get("start_location_longitude"),
                    payload.get("end_location_cordinates"),
                    payload.get("end_location_latitude"),
                    payload.get("end_location_longitude"),
                    # Store HH:mm (the payload carries H:i:s for Laravel's time column);
                    # habit granularity is minutes, and this is shown back in chips.
                    (payload.get("trip_start_time") or "")[:5] or None,
                    json.dumps(riders, ensure_ascii=False),
                    json.dumps(conditions, ensure_ascii=False),
                ),
            )

    def patterns(self, user_id: str) -> dict[str, Any]:
        with connect(self._path) as connection:
            rows = connection.execute(
                """
                SELECT * FROM rider_trip_log WHERE user_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (user_id, PATTERN_WINDOW),
            ).fetchall()
        if not rows:
            return {}

        total = len(rows)
        patterns: dict[str, Any] = {"trips_logged": total}

        starts = Counter(r["start_label"] for r in rows if r["start_label"])
        if starts:
            label, count = starts.most_common(1)[0]
            row = next(r for r in rows if r["start_label"] == label)
            patterns["usual_start"] = {
                "label": label,
                "latitude": row["start_latitude"],
                "longitude": row["start_longitude"],
                "count": count,
            }

        times = Counter(r["start_time"] for r in rows if r["start_time"])
        if times:
            value, count = times.most_common(1)[0]
            patterns["usual_start_time"] = {"time": value, "count": count}

        riders: Counter[tuple[int, str]] = Counter()
        for r in rows:
            for rider in json.loads(r["riders"] or "[]"):
                if rider.get("id") is not None:
                    riders[(int(rider["id"]), rider.get("name") or f"friend {rider['id']}")] += 1
        frequent = [
            {"friend_id": fid, "name": name, "count": count}
            for (fid, name), count in riders.most_common(3)
            if count >= 2 or total == 1
        ]
        if frequent:
            patterns["frequent_riders"] = frequent

        vibes = Counter(c for r in rows for c in json.loads(r["conditions"] or "[]") if c)
        favourite = [name for name, count in vibes.most_common(2) if count >= 2 or total == 1]
        if favourite:
            patterns["favourite_conditions"] = favourite

        recent, seen = [], set()
        for r in rows:  # newest first
            if r["end_label"] and r["end_label"] not in seen and r["end_latitude"]:
                seen.add(r["end_label"])
                recent.append(
                    {"label": r["end_label"], "latitude": r["end_latitude"], "longitude": r["end_longitude"]}
                )
            if len(recent) == 3:
                break
        if recent:
            patterns["recent_destinations"] = recent

        return patterns
