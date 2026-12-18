"""Per-session agent state, confirmation tokens and processed turns (SQLite)."""

import json
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from app.services.db import connect

TURN_RETENTION_SECONDS = 2 * 24 * 60 * 60


@dataclass
class PendingAction:
    token: str
    action_type: str
    payload: dict[str, Any]


class AgentStateStore:
    def __init__(self, database_path: str | Path) -> None:
        self._path = Path(database_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with connect(self._path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_sessions (
                    session_id TEXT PRIMARY KEY
                        REFERENCES conversations (id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS agent_pending_actions (
                    token TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL
                        REFERENCES conversations (id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    expires_at REAL NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_agent_pending_session
                    ON agent_pending_actions (session_id, status);

                -- Replies already sent, keyed by the client's message_id, so a
                -- retried request returns the same reply instead of running twice.
                CREATE TABLE IF NOT EXISTS agent_turns (
                    user_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    session_id TEXT NOT NULL
                        REFERENCES conversations (id) ON DELETE CASCADE,
                    response TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (user_id, message_id)
                );
                """
            )
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(agent_pending_actions)")}
            for column in ("summary", "warnings", "result"):
                if column not in columns:
                    connection.execute(f"ALTER TABLE agent_pending_actions ADD COLUMN {column} TEXT")

    # --- Session state --------------------------------------------------

    def load_state(self, session_id: UUID, user_id: str) -> dict[str, Any]:
        with connect(self._path) as connection:
            row = connection.execute(
                "SELECT state FROM agent_sessions WHERE session_id = ? AND user_id = ?",
                (str(session_id), user_id),
            ).fetchone()
        return json.loads(row["state"]) if row else {}

    def save_state(self, session_id: UUID, user_id: str, state: dict[str, Any]) -> None:
        with connect(self._path) as connection:
            connection.execute(
                """
                INSERT INTO agent_sessions (session_id, user_id, state)
                VALUES (?, ?, ?)
                ON CONFLICT (session_id) DO UPDATE
                    SET state = excluded.state, updated_at = CURRENT_TIMESTAMP
                    WHERE agent_sessions.user_id = excluded.user_id
                """,
                (str(session_id), user_id, json.dumps(state, ensure_ascii=False)),
            )

    # --- Processed turns (idempotency) --------------------------------------

    def get_turn(self, user_id: str, message_id: str) -> dict[str, Any] | None:
        with connect(self._path) as connection:
            row = connection.execute(
                "SELECT response FROM agent_turns WHERE user_id = ? AND message_id = ?",
                (user_id, message_id),
            ).fetchone()
        return json.loads(row["response"]) if row else None

    def save_turn(self, user_id: str, message_id: str, session_id: UUID, response: dict[str, Any]) -> None:
        now = time.time()
        with connect(self._path) as connection:
            connection.execute("DELETE FROM agent_turns WHERE created_at < ?", (now - TURN_RETENTION_SECONDS,))
            connection.execute(
                """
                INSERT OR REPLACE INTO agent_turns (user_id, message_id, session_id, response, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, message_id, str(session_id), json.dumps(response, ensure_ascii=False), now),
            )

    # --- Confirmation tokens -------------------------------------------

    def create_pending(
        self,
        session_id: UUID,
        user_id: str,
        action_type: str,
        payload: dict[str, Any],
        ttl_seconds: int,
        summary: str | None = None,
        warnings: list[dict[str, str]] | None = None,
    ) -> str:
        """Store the exact write to perform and return its confirm token.

        Any earlier unconfirmed action in the same session is superseded, so only
        the latest proposal can ever be confirmed.
        """
        token = "act_" + secrets.token_urlsafe(16)
        with connect(self._path) as connection:
            connection.execute(
                """
                UPDATE agent_pending_actions SET status = 'superseded'
                WHERE session_id = ? AND user_id = ? AND status = 'pending'
                """,
                (str(session_id), user_id),
            )
            connection.execute(
                """
                INSERT INTO agent_pending_actions
                    (token, session_id, user_id, action_type, payload, expires_at, summary, warnings)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    token,
                    str(session_id),
                    user_id,
                    action_type,
                    json.dumps(payload, ensure_ascii=False),
                    time.time() + ttl_seconds,
                    summary,
                    json.dumps(warnings or [], ensure_ascii=False),
                ),
            )
        return token

    def cancel_session_pending(self, session_id: UUID, user_id: str) -> None:
        with connect(self._path) as connection:
            connection.execute(
                """
                UPDATE agent_pending_actions SET status = 'superseded'
                WHERE session_id = ? AND user_id = ? AND status = 'pending'
                """,
                (str(session_id), user_id),
            )

    def get_action(self, token: str, session_id: UUID, user_id: str) -> dict[str, Any] | None:
        """Status and stored outcome of a token owned by this rider and session."""
        with connect(self._path) as connection:
            row = connection.execute(
                """
                SELECT action_type, status, expires_at, result FROM agent_pending_actions
                WHERE token = ? AND session_id = ? AND user_id = ?
                """,
                (token, str(session_id), user_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "action_type": row["action_type"],
            "status": row["status"],
            "expired": row["expires_at"] <= time.time(),
            "result": json.loads(row["result"]) if row["result"] else None,
        }

    def claim_pending(self, token: str, session_id: UUID, user_id: str) -> PendingAction | None:
        """Atomically move a valid token from pending to executing.

        Returns None if the token is unknown, belongs to someone else, expired,
        or was already used — so a double tap can never run the write twice.
        """
        with connect(self._path) as connection:
            cursor = connection.execute(
                """
                UPDATE agent_pending_actions SET status = 'executing'
                WHERE token = ? AND session_id = ? AND user_id = ?
                    AND status = 'pending' AND expires_at > ?
                """,
                (token, str(session_id), user_id, time.time()),
            )
            if cursor.rowcount != 1:
                return None
            row = connection.execute(
                "SELECT action_type, payload FROM agent_pending_actions WHERE token = ?",
                (token,),
            ).fetchone()
        return PendingAction(token=token, action_type=row["action_type"], payload=json.loads(row["payload"]))

    def get_active_pending(self, session_id: UUID, user_id: str) -> dict[str, Any] | None:
        """The still-confirmable action in a session, if any (for chat history)."""
        with connect(self._path) as connection:
            row = connection.execute(
                """
                SELECT token, action_type, payload, expires_at, summary, warnings FROM agent_pending_actions
                WHERE session_id = ? AND user_id = ? AND status = 'pending' AND expires_at > ?
                ORDER BY rowid DESC LIMIT 1
                """,
                (str(session_id), user_id, time.time()),
            ).fetchone()
        if row is None:
            return None
        return {
            "type": row["action_type"],
            "confirm_token": row["token"],
            "draft": json.loads(row["payload"]),
            "summary": row["summary"],
            "warnings": json.loads(row["warnings"] or "[]"),
            "expires_in_seconds": max(0, int(row["expires_at"] - time.time())),
        }

    def cancel_pending(self, token: str, session_id: UUID, user_id: str) -> bool:
        with connect(self._path) as connection:
            cursor = connection.execute(
                """
                UPDATE agent_pending_actions SET status = 'cancelled'
                WHERE token = ? AND session_id = ? AND user_id = ? AND status = 'pending'
                """,
                (token, str(session_id), user_id),
            )
            return cursor.rowcount == 1

    def finish(self, token: str, status: str, result: dict[str, Any] | None = None) -> None:
        """Record the final status, and the reply to replay if the rider retries."""
        with connect(self._path) as connection:
            connection.execute(
                "UPDATE agent_pending_actions SET status = ?, result = ? WHERE token = ?",
                (status, json.dumps(result, ensure_ascii=False) if result is not None else None, token),
            )

    def set_status(self, token: str, status: str) -> None:
        with connect(self._path) as connection:
            connection.execute(
                "UPDATE agent_pending_actions SET status = ? WHERE token = ?",
                (status, token),
            )
