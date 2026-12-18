"""Observability: per-turn traces, request ids, JSON logs, optional Sentry.

Every chat and confirm turn produces one trace: what the agent did (each LLM
round and the tools it called, with errors), how long it took, what it cost in
tokens and how it ended. A trace is written

- as one log line on the `carvaan.trace` logger (JSON in production, so the
  hosting provider's log explorer can filter on any field), and
- to SQLite (`agent_turn_traces`), where feedback is joined to it and
  scripts/export_feedback.py turns bad turns into new eval cases.

Message text and tool arguments are never put in a trace: the chat text is
already in the conversation history, and traces should stay safe to share with
whoever is debugging. Writing a trace never breaks a turn.
"""

import contextvars
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.services.db import connect

logger = logging.getLogger(__name__)
trace_logger = logging.getLogger("carvaan.trace")

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)

_MAX_ERROR_LENGTH = 300


# --- Logging -------------------------------------------------------------------------


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with the request id and any attached trace."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        request_id = getattr(record, "request_id", None) or request_id_var.get()
        if request_id:
            payload["request_id"] = request_id
        trace = getattr(record, "trace", None)
        if trace is not None:
            payload["trace"] = trace
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str, fmt: str) -> None:
    handler = logging.StreamHandler()
    if fmt == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())


def init_sentry(dsn: str | None, environment: str, traces_sample_rate: float, release: str) -> bool:
    """Enable Sentry when a DSN is configured. Errors logged at ERROR level and
    unhandled exceptions are reported; request bodies and PII are not sent."""
    if not dsn:
        return False
    try:
        import sentry_sdk
    except ImportError:
        logger.warning("SENTRY_DSN is set but sentry-sdk is not installed; error tracking is off.")
        return False
    sentry_sdk.init(
        dsn=dsn,
        environment=environment,
        release=release,
        traces_sample_rate=traces_sample_rate,
        send_default_pii=False,
        max_request_body_size="never",
    )
    return True


# --- Traces ------------------------------------------------------------------------


def _short_error(text: Any) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= _MAX_ERROR_LENGTH else text[: _MAX_ERROR_LENGTH - 1] + "…"


@dataclass
class TurnTrace:
    kind: str  # "chat" | "confirm"
    user_id: str
    session_id: str | None = None
    mode: str | None = None
    message_id: str | None = None
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    request_id: str | None = field(default_factory=request_id_var.get)
    started_at: float = field(default_factory=time.time)
    rounds: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    outcome: dict[str, Any] = field(default_factory=dict)
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    def add_round(self, llm_ms: float) -> dict[str, Any]:
        record: dict[str, Any] = {"llm_ms": round(llm_ms), "tools": []}
        self.rounds.append(record)
        return record

    @staticmethod
    def add_tool(round_record: dict[str, Any], name: str, ms: float, result: Any) -> None:
        entry: dict[str, Any] = {"name": name, "ms": round(ms)}
        if isinstance(result, dict) and result.get("error"):
            entry["error"] = _short_error(result["error"])
        elif isinstance(result, dict) and result.get("errors"):
            # update_trip_draft applies the valid fields and reports the rest.
            entry["field_errors"] = len(result["errors"])
        round_record["tools"].append(entry)

    def record_reply(self, reply: Any) -> None:
        pending = reply.pending_action or {}
        self.session_id = str(reply.session_id) if reply.session_id else self.session_id
        self.outcome.update(
            {
                "finish_reason": reply.finish_reason,
                "status_code": 200,
                "reply_chars": len(reply.reply or ""),
                "suggestions": len(reply.suggestions or []),
            }
        )
        if pending:
            self.outcome["pending_type"] = pending.get("type")
            self.outcome["confirm_token"] = bool(pending.get("confirm_token"))
            codes = [f"{w['severity']}:{w['code']}" for w in pending.get("warnings") or []]
            if codes:
                self.outcome["warnings"] = codes

    def record_error(self, message: str, status_code: int, error_type: str) -> None:
        self.outcome.update(
            {"finish_reason": "error", "status_code": status_code, "error_type": error_type, "error": _short_error(message)}
        )

    def to_record(self) -> dict[str, Any]:
        tools = [tool for rnd in self.rounds for tool in rnd["tools"]]
        return {
            "turn_id": self.turn_id,
            "kind": self.kind,
            "request_id": self.request_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "mode": self.mode,
            "message_id": self.message_id,
            "started_at": self.started_at,
            "latency_ms": round((time.perf_counter() - self._t0) * 1000),
            "llm_calls": len(self.rounds) + int(self.outcome.get("forced_final_answer", False)),
            "tool_calls": len(tools),
            "tool_errors": sum(1 for t in tools if "error" in t),
            "tools_by_round": [[t["name"] for t in rnd["tools"]] for rnd in self.rounds],
            "rounds": self.rounds,
            "usage": dict(self.usage),
            **self.outcome,
        }


class TraceStore:
    def __init__(self, database_path: str | Path, retention_days: int = 30) -> None:
        self._path = Path(database_path)
        self._retention_seconds = retention_days * 86400
        self._next_prune = 0.0
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with connect(self._path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_turn_traces (
                    turn_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    kind TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    session_id TEXT,
                    finish_reason TEXT,
                    status_code INTEGER,
                    latency_ms INTEGER,
                    llm_calls INTEGER,
                    tool_errors INTEGER,
                    prompt_tokens INTEGER,
                    cached_tokens INTEGER,
                    completion_tokens INTEGER,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_traces_user_time ON agent_turn_traces (user_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_traces_time ON agent_turn_traces (created_at);
                """
            )

    def save(self, trace: TurnTrace) -> dict[str, Any] | None:
        """Log and store the trace. Never raises."""
        try:
            record = trace.to_record()
            _log_trace(record)
            usage = record["usage"]
            now = time.time()
            with connect(self._path) as connection:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO agent_turn_traces (
                        turn_id, created_at, kind, user_id, session_id, finish_reason, status_code,
                        latency_ms, llm_calls, tool_errors, prompt_tokens, cached_tokens, completion_tokens, data
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["turn_id"],
                        record["started_at"],
                        record["kind"],
                        record["user_id"],
                        record["session_id"],
                        record.get("finish_reason"),
                        record.get("status_code"),
                        record["latency_ms"],
                        record["llm_calls"],
                        record["tool_errors"],
                        usage.get("prompt_tokens", 0),
                        usage.get("cached_tokens", 0),
                        usage.get("completion_tokens", 0),
                        json.dumps(record, ensure_ascii=False, default=str),
                    ),
                )
                if now >= self._next_prune:
                    connection.execute(
                        "DELETE FROM agent_turn_traces WHERE created_at < ?", (now - self._retention_seconds,)
                    )
                    self._next_prune = now + 3600
            return record
        except Exception:  # observability must never take a turn down
            logger.exception("Could not save the turn trace")
            return None

    def get(self, turn_id: str, user_id: str) -> dict[str, Any] | None:
        with connect(self._path) as connection:
            row = connection.execute(
                "SELECT data FROM agent_turn_traces WHERE turn_id = ? AND user_id = ?", (turn_id, user_id)
            ).fetchone()
        return json.loads(row["data"]) if row else None

    def recent(self, since: float, limit: int = 10_000) -> list[dict[str, Any]]:
        with connect(self._path) as connection:
            rows = connection.execute(
                "SELECT data FROM agent_turn_traces WHERE created_at >= ? ORDER BY created_at LIMIT ?",
                (since, limit),
            ).fetchall()
        return [json.loads(row["data"]) for row in rows]


def _log_trace(record: dict[str, Any]) -> None:
    status = record.get("status_code") or 200
    # 5xx turns are failures someone should look at (and go to Sentry via its
    # logging integration); 4xx (rate limit, busy, expired confirm) are expected.
    level = logging.ERROR if status >= 500 else logging.WARNING if status >= 400 else logging.INFO
    usage = record["usage"]
    summary = (
        f"agent_turn kind={record['kind']} finish={record.get('finish_reason')} status={status} "
        f"latency_ms={record['latency_ms']} llm_calls={record['llm_calls']} "
        f"tools={record['tools_by_round']} tool_errors={record['tool_errors']} "
        f"tokens={usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)} "
        f"cached={usage.get('cached_tokens', 0)} turn_id={record['turn_id']}"
    )
    if record.get("error"):
        summary += f" error={record.get('error_type')}: {record['error']}"
    trace_logger.log(level, summary, extra={"trace": record, "request_id": record.get("request_id")})
