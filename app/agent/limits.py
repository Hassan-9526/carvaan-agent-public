"""Per-rider rate limits and token (cost) caps, stored in SQLite.

Rolling windows: messages per minute, messages per 24 h, tokens per 24 h per
rider, and a global tokens-per-24 h kill switch for total spend. Counts survive
restarts. With several app instances they would share the SQLite file only if
it is on a shared volume — move to Redis/Postgres when scaling out.
"""

import logging
import time
from pathlib import Path
from typing import Any

from app.config import Settings
from app.services.db import connect

logger = logging.getLogger(__name__)

MINUTE = 60
DAY = 24 * 60 * 60
RETENTION = 2 * DAY


class RateLimitExceeded(Exception):
    def __init__(self, message: str, retry_after: int, scope: str) -> None:
        super().__init__(message)
        self.retry_after = max(1, int(retry_after))
        self.scope = scope


class UsageLimiter:
    def __init__(self, database_path: str | Path, settings: Settings) -> None:
        self._path = Path(database_path)
        self._settings = settings
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with connect(self._path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS usage_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    kind TEXT NOT NULL CHECK (kind IN ('message', 'tokens')),
                    amount INTEGER NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_usage_user_time ON usage_events (user_id, kind, created_at);
                CREATE INDEX IF NOT EXISTS idx_usage_time ON usage_events (kind, created_at);
                """
            )

    def check_and_record_message(self, user_id: str) -> None:
        """Raise RateLimitExceeded if this rider may not send a message now;
        otherwise count the message."""
        now = time.time()
        settings = self._settings
        with connect(self._path) as connection:
            connection.execute("DELETE FROM usage_events WHERE created_at < ?", (now - RETENTION,))

            if settings.rate_limit_enabled:
                global_tokens, _ = self._window(connection, None, "tokens", now - DAY)
                if global_tokens >= settings.global_tokens_per_day:
                    logger.error("Global daily token cap reached (%s tokens).", global_tokens)
                    raise RateLimitExceeded(
                        "The assistant is taking a short break. Please try again in a while.",
                        retry_after=3600,
                        scope="global",
                    )

                tokens, oldest = self._window(connection, user_id, "tokens", now - DAY)
                if tokens >= settings.user_tokens_per_day:
                    raise RateLimitExceeded(
                        "You've reached today's chat limit. It resets within 24 hours.",
                        retry_after=(oldest or now) + DAY - now,
                        scope="user_tokens_day",
                    )

                count, oldest = self._window(connection, user_id, "message", now - DAY)
                if count >= settings.user_messages_per_day:
                    raise RateLimitExceeded(
                        "You've reached today's message limit. It resets within 24 hours.",
                        retry_after=(oldest or now) + DAY - now,
                        scope="user_messages_day",
                    )

                count, oldest = self._window(connection, user_id, "message", now - MINUTE)
                if count >= settings.user_messages_per_minute:
                    raise RateLimitExceeded(
                        "You're sending messages a bit fast. Please wait a moment.",
                        retry_after=(oldest or now) + MINUTE - now,
                        scope="user_messages_minute",
                    )

            connection.execute(
                "INSERT INTO usage_events (user_id, kind, amount, created_at) VALUES (?, 'message', 1, ?)",
                (user_id, now),
            )

    def record_tokens(self, user_id: str, usage: dict[str, int]) -> None:
        total = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
        if total <= 0:
            return
        with connect(self._path) as connection:
            connection.execute(
                "INSERT INTO usage_events (user_id, kind, amount, created_at) VALUES (?, 'tokens', ?, ?)",
                (user_id, total, time.time()),
            )

    def usage(self, user_id: str) -> dict[str, Any]:
        now = time.time()
        with connect(self._path) as connection:
            messages_day, _ = self._window(connection, user_id, "message", now - DAY)
            tokens_day, _ = self._window(connection, user_id, "tokens", now - DAY)
        return {
            "messages_last_24h": messages_day,
            "messages_limit_24h": self._settings.user_messages_per_day,
            "tokens_last_24h": tokens_day,
            "tokens_limit_24h": self._settings.user_tokens_per_day,
        }

    @staticmethod
    def _window(connection, user_id: str | None, kind: str, since: float) -> tuple[int, float | None]:
        """Sum of `amount` and the oldest timestamp in the window."""
        if user_id is None:
            row = connection.execute(
                "SELECT COALESCE(SUM(amount), 0) AS total, MIN(created_at) AS oldest "
                "FROM usage_events WHERE kind = ? AND created_at >= ?",
                (kind, since),
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT COALESCE(SUM(amount), 0) AS total, MIN(created_at) AS oldest "
                "FROM usage_events WHERE user_id = ? AND kind = ? AND created_at >= ?",
                (user_id, kind, since),
            ).fetchone()
        return int(row["total"]), row["oldest"]
