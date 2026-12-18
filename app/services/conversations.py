import json
import sqlite3
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from app.schemas.conversations import (
    ConversationDetail,
    ConversationMessage,
    ConversationSummary,
)
from app.services.db import connect


Role = Literal["user", "assistant"]


class ConversationAccessError(Exception):
    """The conversation id exists but belongs to a different user."""


class ConversationStore:
    def __init__(self, database_path: str) -> None:
        self._database_path = Path(database_path)
        self._initialize()

    @property
    def database_path(self) -> Path:
        return self._database_path

    def create_conversation(self, user_id: str) -> UUID:
        conversation_id = uuid4()

        with connect(self._database_path) as connection:
            connection.execute(
                "INSERT INTO conversations (id, user_id) VALUES (?, ?)",
                (str(conversation_id), user_id),
            )

        return conversation_id

    def conversation_exists(self, conversation_id: UUID, user_id: str) -> bool:
        with connect(self._database_path) as connection:
            row = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND user_id = ?",
                (str(conversation_id), user_id),
            ).fetchone()

        return row is not None

    def get_recent_messages(
        self,
        conversation_id: UUID,
        user_id: str,
        limit: int,
    ) -> list[dict[str, str]]:
        with connect(self._database_path) as connection:
            rows = connection.execute(
                """
                SELECT m.role, m.content
                FROM conversation_messages AS m
                JOIN conversations AS c ON c.id = m.conversation_id
                WHERE m.conversation_id = ? AND c.user_id = ?
                ORDER BY m.id DESC
                LIMIT ?
                """,
                (str(conversation_id), user_id, limit),
            ).fetchall()

        return [
            {"role": row["role"], "content": row["content"]}
            for row in reversed(rows)
        ]

    def list_conversations(self, user_id: str, limit: int = 50) -> list[ConversationSummary]:
        with connect(self._database_path) as connection:
            rows = connection.execute(
                """
                SELECT id, title, summary, created_at, updated_at
                FROM conversations
                WHERE user_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()

        return [self._conversation_summary_from_row(row) for row in rows]

    def list_sessions(self, user_id: str, limit: int = 30) -> list[dict[str, Any]]:
        """Chat list for the app: title, last message preview, timestamps."""
        with connect(self._database_path) as connection:
            rows = connection.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at,
                    (SELECT m.content FROM conversation_messages AS m
                     WHERE m.conversation_id = c.id ORDER BY m.id DESC LIMIT 1) AS preview,
                    (SELECT COUNT(*) FROM conversation_messages AS m
                     WHERE m.conversation_id = c.id) AS message_count
                FROM conversations AS c
                WHERE c.user_id = ?
                    AND EXISTS (SELECT 1 FROM conversation_messages AS m WHERE m.conversation_id = c.id)
                ORDER BY c.updated_at DESC, c.rowid DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            {
                "session_id": row["id"],
                "title": row["title"],
                "preview": (row["preview"] or "")[:120],
                "message_count": row["message_count"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def get_session(self, conversation_id: UUID, user_id: str, limit: int = 100) -> dict[str, Any] | None:
        """One chat with its latest `limit` messages (oldest first), including
        the UI metadata (suggestions, finish_reason, ...) stored per message."""
        with connect(self._database_path) as connection:
            conversation = connection.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
                (str(conversation_id), user_id),
            ).fetchone()
            if conversation is None:
                return None
            rows = connection.execute(
                """
                SELECT id, role, content, meta, created_at
                FROM conversation_messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(conversation_id), limit),
            ).fetchall()

        messages = []
        for row in reversed(rows):
            message = {
                "id": row["id"],
                "role": row["role"],
                "content": row["content"],
                "created_at": row["created_at"],
            }
            if row["meta"]:
                message.update(json.loads(row["meta"]))
            messages.append(message)
        return {
            "session_id": conversation["id"],
            "title": conversation["title"],
            "created_at": conversation["created_at"],
            "updated_at": conversation["updated_at"],
            "messages": messages,
        }

    def get_conversation(self, conversation_id: UUID, user_id: str) -> ConversationDetail | None:
        with connect(self._database_path) as connection:
            conversation_row = connection.execute(
                """
                SELECT id, title, summary, created_at, updated_at
                FROM conversations
                WHERE id = ? AND user_id = ?
                """,
                (str(conversation_id), user_id),
            ).fetchone()

            if conversation_row is None:
                return None

            message_rows = connection.execute(
                """
                SELECT id, role, content, created_at
                FROM conversation_messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, id ASC
                """,
                (str(conversation_id),),
            ).fetchall()

        summary = self._conversation_summary_from_row(conversation_row)
        return ConversationDetail(
            **summary.model_dump(),
            messages=[
                ConversationMessage(
                    id=row["id"],
                    role=row["role"],
                    content=row["content"],
                    created_at=row["created_at"],
                )
                for row in message_rows
            ],
        )

    def add_message(
        self,
        conversation_id: UUID,
        role: Role,
        content: str,
        meta: dict[str, Any] | None = None,
    ) -> int:
        with connect(self._database_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO conversation_messages (conversation_id, role, content, meta)
                VALUES (?, ?, ?, ?)
                """,
                (
                    str(conversation_id),
                    role,
                    content,
                    json.dumps(meta, ensure_ascii=False) if meta else None,
                ),
            )
            message_id = cursor.lastrowid
            connection.execute(
                "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (str(conversation_id),),
            )
        return int(message_id or 0)

    def set_title_if_empty(self, conversation_id: UUID, title: str) -> None:
        with connect(self._database_path) as connection:
            connection.execute(
                "UPDATE conversations SET title = ? WHERE id = ? AND (title IS NULL OR title = '')",
                (title, str(conversation_id)),
            )

    # --- Rolling summary (short-term memory beyond the message window) ---

    def get_summary(self, conversation_id: UUID) -> str | None:
        with connect(self._database_path) as connection:
            row = connection.execute(
                "SELECT summary FROM conversations WHERE id = ?",
                (str(conversation_id),),
            ).fetchone()
        return row["summary"] if row else None

    def messages_to_summarize(self, conversation_id: UUID, keep_last: int) -> list[dict[str, Any]]:
        """Messages that are not yet in the summary and have scrolled out of
        the last `keep_last` messages the model sees verbatim."""
        with connect(self._database_path) as connection:
            row = connection.execute(
                "SELECT COALESCE(summary_upto_id, 0) AS upto FROM conversations WHERE id = ?",
                (str(conversation_id),),
            ).fetchone()
            if row is None:
                return []
            rows = connection.execute(
                """
                SELECT id, role, content FROM conversation_messages
                WHERE conversation_id = ? AND id > ?
                    AND id NOT IN (
                        SELECT id FROM conversation_messages
                        WHERE conversation_id = ? ORDER BY id DESC LIMIT ?
                    )
                ORDER BY id ASC
                """,
                (str(conversation_id), row["upto"], str(conversation_id), keep_last),
            ).fetchall()
        return [{"id": r["id"], "role": r["role"], "content": r["content"]} for r in rows]

    def set_summary(self, conversation_id: UUID, summary: str, upto_id: int) -> None:
        with connect(self._database_path) as connection:
            connection.execute(
                "UPDATE conversations SET summary = ?, summary_upto_id = ? WHERE id = ?",
                (summary, upto_id, str(conversation_id)),
            )

    def update_title(self, conversation_id: UUID, title: str | None, user_id: str) -> bool:
        with connect(self._database_path) as connection:
            cursor = connection.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND user_id = ?
                """,
                (title, str(conversation_id), user_id),
            )
            updated = cursor.rowcount > 0

        return updated

    def delete_conversation(self, conversation_id: UUID, user_id: str) -> bool:
        with connect(self._database_path) as connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                (str(conversation_id), user_id),
            )
            deleted = cursor.rowcount > 0

        return deleted

    def resolve_conversation_id(self, conversation_id: UUID | None, user_id: str) -> UUID:
        """Return a conversation id owned by `user_id`, creating it if needed.

        Raises ConversationAccessError when the id belongs to someone else, so a
        client can never read or append to another rider's conversation.
        """
        if conversation_id is None:
            return self.create_conversation(user_id)

        with connect(self._database_path) as connection:
            row = connection.execute(
                "SELECT user_id FROM conversations WHERE id = ?",
                (str(conversation_id),),
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO conversations (id, user_id) VALUES (?, ?)",
                    (str(conversation_id), user_id),
                )
            elif row["user_id"] != user_id:
                raise ConversationAccessError(str(conversation_id))

        return conversation_id

    def _initialize(self) -> None:
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        with connect(self._database_path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    summary TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations (id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_conversation_messages_conversation_id
                    ON conversation_messages (conversation_id, created_at);
                """
            )
            # Migrations for databases created by earlier versions.
            conversation_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(conversations)")
            }
            if "user_id" not in conversation_columns:
                connection.execute("ALTER TABLE conversations ADD COLUMN user_id TEXT")
            if "summary_upto_id" not in conversation_columns:
                connection.execute("ALTER TABLE conversations ADD COLUMN summary_upto_id INTEGER")
            message_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(conversation_messages)")
            }
            if "meta" not in message_columns:
                connection.execute("ALTER TABLE conversation_messages ADD COLUMN meta TEXT")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversations_user_id ON conversations (user_id)"
            )

    def _conversation_summary_from_row(self, row: sqlite3.Row) -> ConversationSummary:
        return ConversationSummary(
            id=UUID(row["id"]),
            title=row["title"],
            summary=row["summary"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
