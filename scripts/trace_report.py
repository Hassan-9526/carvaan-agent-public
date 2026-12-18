"""Health of the agent over a recent window, from the per-turn traces.

    .\\.venv\\Scripts\\python.exe scripts\\trace_report.py            # last 24 h
    .\\.venv\\Scripts\\python.exe scripts\\trace_report.py --hours 168

Shows volume, error rate by status, latency percentiles, LLM calls per turn,
tool-error rate, how often the code had to step in (auto-proposed drafts,
forced final answers, provider failover, cut-off completions), token use and
estimated cost, and 👍/👎 counts. Until a hosted dashboard exists, run this
daily after launch.
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.feedback import FeedbackStore  # noqa: E402
from app.config import Settings  # noqa: E402
from app.observability import TraceStore  # noqa: E402

# USD per 1M tokens: (input, cached input, output).
PRICES = {"gpt-4.1-mini": (0.40, 0.10, 1.60), "gpt-4.1": (2.00, 0.50, 8.00), "deepseek-chat": (0.27, 0.07, 1.10)}


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def main() -> int:
    parser = argparse.ArgumentParser(description="Agent health from turn traces")
    parser.add_argument("--hours", type=float, default=24)
    args = parser.parse_args()

    settings = Settings()
    since = time.time() - args.hours * 3600
    traces = TraceStore(settings.database_path).recent(since)
    chats = [t for t in traces if t["kind"] == "chat"]
    confirms = [t for t in traces if t["kind"] == "confirm"]
    print(f"Last {args.hours:g} h: {len(chats)} chat turns, {len(confirms)} confirms, "
          f"{len({t['user_id'] for t in traces})} riders")
    if not chats:
        return 0

    statuses = Counter(t.get("status_code") for t in chats)
    errors = sum(n for s, n in statuses.items() if s and s >= 500)
    print(f"Status: {dict(statuses)}  -> server error rate {errors / len(chats):.1%}")
    ok = [t for t in chats if t.get("status_code") == 200 and not t.get("replay_of")]
    latency = [t["latency_ms"] / 1000 for t in ok]
    print(f"Latency: p50 {pct(latency, .5):.1f}s  p95 {pct(latency, .95):.1f}s  max {max(latency, default=0):.1f}s")
    calls = [t["llm_calls"] for t in ok]
    print(f"LLM calls/turn: avg {sum(calls) / len(calls):.1f}  max {max(calls)}" if calls else "LLM calls/turn: -")
    tool_calls = sum(t["tool_calls"] for t in ok)
    tool_errors = sum(t["tool_errors"] for t in ok)
    print(f"Tool calls: {tool_calls}, errors {tool_errors} ({tool_errors / tool_calls:.1%})" if tool_calls else "Tool calls: 0")
    errored = Counter(tool["name"] for t in ok for rnd in t["rounds"] for tool in rnd["tools"] if "error" in tool)
    if errored:
        print(f"  by tool: {dict(errored.most_common(6))}")
    finishes = Counter(t.get("finish_reason") for t in ok)
    print(f"Finish: {dict(finishes)}")
    flags = {
        "auto-proposed (model forgot)": sum(1 for t in ok if t.get("auto_proposed")),
        "forced final answer": sum(1 for t in ok if t.get("forced_final_answer")),
        "provider failover": sum(1 for t in ok if t["usage"].get("fallback_calls")),
        "cut-off completions": sum(1 for t in ok if t["usage"].get("truncated_calls")),
        "message retries replayed": sum(1 for t in chats if t.get("replay_of")),
    }
    print("Code stepped in: " + ", ".join(f"{k} {v}" for k, v in flags.items()))
    usage = Counter()
    for t in chats:
        usage.update({k: t["usage"].get(k, 0) for k in ("prompt_tokens", "cached_tokens", "completion_tokens")})
    price = PRICES.get(settings.openai_model if settings.llm_provider == "openai" else settings.deepseek_model)
    cost = (
        ((usage["prompt_tokens"] - usage["cached_tokens"]) * price[0] + usage["cached_tokens"] * price[1]
         + usage["completion_tokens"] * price[2]) / 1e6
        if price else None
    )
    print(f"Tokens: {dict(usage)}  cache hit {usage['cached_tokens'] / max(usage['prompt_tokens'], 1):.0%}"
          + (f"  ~${cost:.2f} (${cost / len(chats):.4f}/turn)" if cost is not None else ""))
    confirm_results = Counter(t.get("action_result") or t.get("error_type") for t in confirms)
    if confirms:
        print(f"Confirms: {dict(confirm_results)}")
    feedback = FeedbackStore(settings.database_path).since(since)
    if feedback:
        ratings = Counter(f["rating"] for f in feedback)
        reasons = Counter(f.get("reason") or "none" for f in feedback if f["rating"] == "down")
        print(f"Feedback: {dict(ratings)}  👎 reasons {dict(reasons)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
