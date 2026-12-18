"""Rider feedback (👍/👎) on individual agent turns.

Feedback points at a turn_id from the rider's own traces, so it can always be
joined to what the agent did (tools, warnings, latency) and to the chat text.
scripts/export_feedback.py turns 👎 turns into candidate eval scenarios.
"""

import time
from pathlib import Path
from typing import Any

from app.services.db import connect

FEEDBACK_REASONS = ("wrong_info", "unsafe", "didnt_understand", "wrong_language", "too_slow", "other")


class FeedbackStore:
    def __init__(self, database_path: str | Path) -> None:
        self._path = Path(database_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with connect(self._path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_feedback (
                    user_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL,
                    session_id TEXT,
                    rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
                    reason TEXT,
                    comment TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (user_id, turn_id)
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_time ON agent_feedback (updated_at);
                """
            )

    def upsert(
        self,
        user_id: str,
        turn_id: str,
        session_id: str | None,
        rating: str,
        reason: str | None,
        comment: str | None,
    ) -> None:
        now = time.time()
        with connect(self._path) as connection:
            if rating == "none":
                connection.execute(
                    "DELETE FROM agent_feedback WHERE user_id = ? AND turn_id = ?", (user_id, turn_id)
                )
                return
            connection.execute(
                """
                INSERT INTO agent_feedback (user_id, turn_id, session_id, rating, reason, comment, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (user_id, turn_id) DO UPDATE SET
                    rating = excluded.rating, reason = excluded.reason,
                    comment = excluded.comment, updated_at = excluded.updated_at
                """,
                (user_id, turn_id, session_id, rating, reason, comment, now, now),
            )

    def get(self, user_id: str, turn_id: str) -> dict[str, Any] | None:
        with connect(self._path) as connection:
            row = connection.execute(
                "SELECT * FROM agent_feedback WHERE user_id = ? AND turn_id = ?", (user_id, turn_id)
            ).fetchone()
        return dict(row) if row else None

    def since(self, since: float, rating: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM agent_feedback WHERE updated_at >= ?"
        params: list[Any] = [since]
        if rating:
            query += " AND rating = ?"
            params.append(rating)
        with connect(self._path) as connection:
            rows = connection.execute(query + " ORDER BY updated_at", params).fetchall()
        return [dict(row) for row in rows]
