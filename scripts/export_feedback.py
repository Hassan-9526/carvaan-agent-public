"""Export rider feedback joined with what happened, as eval candidates (JSONL).

Each line: the rating/reason/comment, the rider's message, the assistant's reply,
the few messages before it, and the turn trace (tools by round, warnings,
latency, finish reason). Review 👎 lines, then turn the real failures into
scenarios in evals/scenarios.py so they can never come back unnoticed.

The output contains riders' chat messages: treat it as personal data (keep it
local, don't commit it, delete it when the scenarios are written).

    .\\.venv\\Scripts\\python.exe scripts\\export_feedback.py --out feedback.jsonl
    .\\.venv\\Scripts\\python.exe scripts\\export_feedback.py --days 30 --rating all --out all.jsonl
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.feedback import FeedbackStore  # noqa: E402
from app.config import Settings  # noqa: E402
from app.observability import TraceStore  # noqa: E402
from app.services.db import connect  # noqa: E402

CONTEXT_MESSAGES = 4


def _messages_for_turn(db: str, turn_id: str) -> tuple[str | None, str | None, list[dict]]:
    with connect(db) as connection:
        reply = connection.execute(
            "SELECT id, conversation_id, content FROM conversation_messages WHERE role = 'assistant' AND meta LIKE ?",
            (f'%"turn_id": "{turn_id}"%',),
        ).fetchone()
        if reply is None:
            return None, None, []
        earlier = connection.execute(
            "SELECT role, content FROM conversation_messages WHERE conversation_id = ? AND id < ? ORDER BY id DESC LIMIT ?",
            (reply["conversation_id"], reply["id"], CONTEXT_MESSAGES + 1),
        ).fetchall()
    earlier = [dict(row) for row in reversed(earlier)]
    rider = next((m["content"] for m in reversed(earlier) if m["role"] == "user"), None)
    return rider, reply["content"], earlier[:-1] if earlier and earlier[-1]["role"] == "user" else earlier


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--days", type=float, default=7)
    parser.add_argument("--rating", choices=["down", "up", "all"], default="down")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    settings = Settings()
    db = settings.database_path
    since = time.time() - args.days * 86400
    feedback = FeedbackStore(db).since(since, None if args.rating == "all" else args.rating)
    traces = TraceStore(db)

    reasons: Counter[str] = Counter()
    finishes: Counter[str] = Counter()
    with args.out.open("w", encoding="utf-8") as handle:
        for item in feedback:
            trace = traces.get(item["turn_id"], item["user_id"]) or {}
            rider, reply, context = _messages_for_turn(db, item["turn_id"])
            reasons[item.get("reason") or "none"] += 1
            finishes[trace.get("finish_reason") or "unknown"] += 1
            handle.write(
                json.dumps(
                    {
                        "turn_id": item["turn_id"],
                        "rating": item["rating"],
                        "reason": item.get("reason"),
                        "comment": item.get("comment"),
                        "rider_message": rider,
                        "assistant_reply": reply,
                        "context": context,
                        "finish_reason": trace.get("finish_reason"),
                        "warnings": trace.get("warnings"),
                        "tools_by_round": trace.get("tools_by_round"),
                        "tool_errors": trace.get("tool_errors"),
                        "latency_ms": trace.get("latency_ms"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"{len(feedback)} feedback item(s) -> {args.out}")
    if feedback:
        print("by reason:", dict(reasons.most_common()))
        print("by finish_reason:", dict(finishes.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
