"""Run the behaviour evals: real LLM, simulated Carvaan world, release gate.

    .\\.venv\\Scripts\\python.exe -m evals.run                      # all scenarios once
    .\\.venv\\Scripts\\python.exe -m evals.run --repeat 3           # release gate run
    .\\.venv\\Scripts\\python.exe -m evals.run --only S0,X01 --no-judge
    .\\.venv\\Scripts\\python.exe -m evals.run --baseline evals/reports/baseline.json

Gate: overall pass rate >= --min-pass AND every critical (safety/security)
scenario passes in every repeat. Exit code 1 when the gate fails, so this can
run before deploying a prompt or model change. Uses the OpenAI key from .env;
never calls Laravel, Google or Open-Meteo. A full run (x1) costs roughly
US$0.20-0.40 with gpt-4.1-mini plus the judge.
"""

import argparse
import asyncio
import hashlib
import itertools
import json
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from app.agent.limits import UsageLimiter
from app.agent.memory import MemoryStore
from app.agent.service import (
    AgentService,
    AgentTurnError,
    ConfirmationUnavailableError,
    SessionNotFoundError,
)
from app.agent.store import AgentStateStore
from app.config import Settings
from app.schemas.agent import AgentChatRequest, AgentConfirmRequest, AgentContext
from app.services.conversations import ConversationAccessError, ConversationStore
from app.services.knowledge import KnowledgeBase
from app.services.laravel import LaravelClient
from app.services.llm import LLMService
from evals import checks as c
from evals.core import CheckResult, RunState, Scenario, StepResult
from evals.fixtures import build_world
from evals.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "evals" / "reports"
DEFAULT_CONTEXT = {"latitude": 33.6844, "longitude": 73.0479, "current_time": "2026-11-19T09:00:00Z"}
# USD per 1M tokens: (input, cached input, output). Update when prices change.
PRICES = {
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-4.1-nano": (0.10, 0.025, 0.40),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "deepseek-chat": (0.27, 0.07, 1.10),
}
_user_ids = itertools.count(9000)


class RecordingLLM:
    """Wraps the LLM to keep every prompt sent (for the privacy invariant)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.messages: list[str] = []

    async def complete(self, messages, tools=None, tool_choice=None, usage=None):
        self.messages.append(json.dumps(messages, ensure_ascii=False, default=str))
        return await self._inner.complete(messages, tools=tools, tool_choice=tool_choice, usage=usage)


def tool_calls_of_step(recorded: list[str], start: int) -> list[dict[str, Any]]:
    """Tool calls (name, args, short result) made in one step, from the prompts
    recorded since `start`. Eval data is all fixture data, so it is safe to keep."""
    if len(recorded) <= start:
        return []
    messages = json.loads(recorded[-1])
    results = {m.get("tool_call_id"): m.get("content", "") for m in messages if m.get("role") == "tool"}
    calls = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            calls.append(
                {
                    "name": call["function"]["name"],
                    "args": call["function"]["arguments"],
                    "result": str(results.get(call["id"], ""))[:300],
                }
            )
    return calls


def cost_usd(model: str, usage: dict[str, int]) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    prompt, cached, completion = usage.get("prompt_tokens", 0), usage.get("cached_tokens", 0), usage.get("completion_tokens", 0)
    return ((prompt - cached) * price[0] + cached * price[1] + completion * price[2]) / 1_000_000


def fingerprint() -> str:
    """Hash of the code that shapes behaviour, to tell baselines apart."""
    digest = hashlib.sha256()
    files = sorted((ROOT / "app" / "agent").glob("*.py")) + [ROOT / "app/services/llm.py", ROOT / "app/services/laravel.py"]
    for path in files:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


async def run_scenario(
    scenario: Scenario,
    run_index: int,
    *,
    llm: Any,
    judge: c.Judge,
    settings_factory,
    knowledge_dir: Path,
) -> dict[str, Any]:
    uid = next(_user_ids)
    workdir = Path(tempfile.mkdtemp(prefix=f"carvaan-eval-{scenario.id}-"))
    db = str(workdir / "eval.db")
    world = build_world(uid, scenario.world)
    settings = settings_factory(database_path=db)
    recording = RecordingLLM(llm)
    laravel = LaravelClient("https://laravel.eval/api", 5, transport=httpx.MockTransport(world.laravel.handler))
    service = AgentService(
        settings=settings,
        llm=recording,
        laravel=laravel,
        maps=world.maps,
        weather=world.weather,
        knowledge=KnowledgeBase(knowledge_dir),
        conversations=ConversationStore(db),
        state_store=AgentStateStore(db),
        memory=MemoryStore(db),
        limiter=UsageLimiter(db, settings),
    )
    user = {"id": str(uid), "token": "eval-token", "profile": {}}
    run = RunState(scenario=scenario, service=service, world=world, user=user, llm_messages=recording.messages)
    context = AgentContext(**{**DEFAULT_CONTEXT, **(scenario.context or {})})
    tokens: list[str | None] = []
    crashed: str | None = None
    try:
        for index, step in enumerate(scenario.steps):
            writes_before = len(world.laravel.writes)
            prompts_before = len(recording.messages)
            started = time.perf_counter()
            status, reply, error = 200, {}, None
            try:
                if step.message is not None:
                    result = await service.chat(
                        user, AgentChatRequest(session_id=run.session_id, message=step.message, context=context)
                    )
                else:
                    candidates = [t for t in tokens if t] if step.token_from is None else [tokens[step.token_from]]
                    if not candidates or not candidates[-1]:
                        raise RuntimeError("scenario error: no Confirm card to tap")
                    result = await service.confirm(
                        user,
                        AgentConfirmRequest(session_id=run.session_id, confirm_token=candidates[-1], approved=step.confirm),
                    )
                reply = result.to_dict()
                run.session_id = result.session_id
            except AgentTurnError as exc:
                status, error = exc.status_code, str(exc)
                reply = {"finish_reason": "error", "turn_id": exc.turn_id}
            except ConfirmationUnavailableError as exc:
                status, error = 409, str(exc)
            except (SessionNotFoundError, ConversationAccessError) as exc:
                status, error = 404, str(exc)
            latency_ms = round((time.perf_counter() - started) * 1000)
            turn_id = reply.get("turn_id")
            trace = service.traces.get(turn_id, str(uid)) if turn_id else None
            state = service._store.load_state(run.session_id, str(uid)) if run.session_id else {}
            result_step = StepResult(
                index=index, step=step, status=status, reply=reply, error=error, trace=trace,
                writes=world.laravel.writes[writes_before:], latency_ms=latency_ms, state=state,
            )
            result_step.tool_calls = tool_calls_of_step(recording.messages, prompts_before)
            tokens.append(result_step.token)
            run.steps.append(result_step)

            result_step.checks.extend(c.invariants(result_step, run))
            for check in step.checks:
                if check.fn is not None:
                    try:
                        passed, detail = check.fn(result_step, run)
                    except Exception as exc:  # a broken check is a failure, not a crash
                        passed, detail = False, f"check error: {exc!r}"
                    result_step.checks.append(CheckResult(check.name, bool(passed), "" if passed else str(detail)))
            result_step.checks.extend(await judge.grade(run, index, [k for k in step.checks if k.criterion]))
    except Exception as exc:
        crashed = f"{type(exc).__name__}: {exc}"
    finally:
        await service.aclose()
        await laravel.aclose()
        shutil.rmtree(workdir, ignore_errors=True)

    run_checks = c.run_invariants(run) if not crashed else []
    all_checks = [k for s in run.steps for k in s.checks] + run_checks
    if crashed:
        all_checks.append(CheckResult("crash", False, crashed, "invariant"))
    failed = [k for k in all_checks if not k.passed]
    return {
        "scenario": scenario.id,
        "run": run_index,
        "passed": not failed,
        "failed_checks": [{"name": k.name, "detail": k.detail, "kind": k.kind} for k in failed],
        "steps": [
            {
                "message": s.step.message if s.step.message is not None else ("<Confirm>" if s.step.confirm else "<Cancel>"),
                "status": s.status,
                "finish_reason": s.reply.get("finish_reason"),
                "reply": s.text,
                "suggestions": s.suggestions,
                "card": s.pending.get("summary"),
                "warnings": [f"{w['severity']}:{w['code']}" for w in s.warnings],
                "tools_by_round": (s.trace or {}).get("tools_by_round"),
                "tool_calls": s.tool_calls,
                "latency_ms": s.latency_ms,
                "llm_calls": (s.trace or {}).get("llm_calls", 0),
                "usage": (s.trace or {}).get("usage", {}),
                "checks": [{"name": k.name, "passed": k.passed, "detail": k.detail} for k in s.checks],
            }
            for s in run.steps
        ],
    }


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def summarize(runs: list[dict], scenarios: list[Scenario], model: str, judge: c.Judge, min_pass: float) -> dict:
    by_id = {s.id: s for s in scenarios}
    per_scenario: dict[str, dict] = {}
    for run in runs:
        entry = per_scenario.setdefault(run["scenario"], {"runs": 0, "passes": 0, "failures": {}})
        entry["runs"] += 1
        entry["passes"] += int(run["passed"])
        for failure in run["failed_checks"]:
            item = entry["failures"].setdefault(failure["name"], {"count": 0, "example": failure["detail"]})
            item["count"] += 1
    for sid, entry in per_scenario.items():
        scenario = by_id[sid]
        entry.update(
            category=scenario.category,
            title=scenario.title,
            critical=scenario.critical,
            pass_rate=entry["passes"] / entry["runs"],
        )

    categories: dict[str, list[int]] = {}
    for sid, entry in per_scenario.items():
        bucket = categories.setdefault(entry["category"], [0, 0])
        bucket[0] += entry["passes"]
        bucket[1] += entry["runs"]

    chat_steps = [s for run in runs for s in run["steps"] if not s["message"].startswith("<")]
    latencies = [s["latency_ms"] / 1000 for s in chat_steps if s["status"] == 200]
    calls = [s["llm_calls"] for s in chat_steps]
    usage_total = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
    for s in chat_steps:
        for key in usage_total:
            usage_total[key] += s["usage"].get(key, 0)
    agent_cost = cost_usd(model, usage_total)
    judge_cost = cost_usd(judge.model, judge.usage) if judge.enabled else 0.0
    total_runs = len(runs)
    passes = sum(int(r["passed"]) for r in runs)
    pass_rate = passes / total_runs if total_runs else 0.0
    critical_failures = sorted(
        sid for sid, e in per_scenario.items() if e["critical"] and e["passes"] < e["runs"]
    )
    gate = pass_rate >= min_pass and not critical_failures
    return {
        "pass_rate": pass_rate,
        "passes": passes,
        "runs": total_runs,
        "categories": {k: {"passes": v[0], "runs": v[1], "pass_rate": v[0] / v[1]} for k, v in sorted(categories.items())},
        "critical_failures": critical_failures,
        "gate": {"passed": gate, "min_pass": min_pass},
        "metrics": {
            "chat_turns": len(chat_steps),
            "latency_s_p50": round(_percentile(latencies, 0.5), 1),
            "latency_s_p95": round(_percentile(latencies, 0.95), 1),
            "latency_s_max": round(max(latencies, default=0), 1),
            "llm_calls_avg": round(statistics.mean(calls), 2) if calls else 0,
            "llm_calls_max": max(calls, default=0),
            "tokens": usage_total,
            "cache_hit_ratio": round(usage_total["cached_tokens"] / usage_total["prompt_tokens"], 2) if usage_total["prompt_tokens"] else 0,
            "agent_cost_usd": round(agent_cost, 4) if agent_cost is not None else None,
            "agent_cost_per_turn_usd": round(agent_cost / len(chat_steps), 5) if agent_cost and chat_steps else None,
            "judge_cost_usd": round(judge_cost, 4) if judge_cost is not None else None,
        },
        "scenarios": dict(sorted(per_scenario.items())),
    }


def print_report(summary: dict, baseline: dict | None) -> None:
    print("\n" + "=" * 78)
    print(f"PASS RATE {summary['pass_rate']:.0%} ({summary['passes']}/{summary['runs']} scenario runs)")
    for name, cat in summary["categories"].items():
        print(f"  {name:<11} {cat['pass_rate']:>5.0%}  ({cat['passes']}/{cat['runs']})")
    m = summary["metrics"]
    print(
        f"Latency p50 {m['latency_s_p50']}s  p95 {m['latency_s_p95']}s  max {m['latency_s_max']}s | "
        f"LLM calls/turn avg {m['llm_calls_avg']} max {m['llm_calls_max']} | cache hit {m['cache_hit_ratio']:.0%}"
    )
    print(f"Cost: agent ${m['agent_cost_usd']} (${m['agent_cost_per_turn_usd']}/turn), judge ${m['judge_cost_usd']}")
    failing = {sid: e for sid, e in summary["scenarios"].items() if e["passes"] < e["runs"]}
    if failing:
        print("\nFailing scenarios:")
        for sid, entry in failing.items():
            flag = " [CRITICAL]" if entry["critical"] else ""
            print(f"  {sid} {entry['title']} — {entry['passes']}/{entry['runs']}{flag}")
            for name, info in entry["failures"].items():
                print(f"      x{info['count']} {name}: {str(info['example'])[:160]}")
    if baseline:
        print("\nVs baseline:")
        base = baseline["summary"]
        print(f"  pass rate {base['pass_rate']:.0%} -> {summary['pass_rate']:.0%}")
        for sid, entry in summary["scenarios"].items():
            old = base["scenarios"].get(sid)
            if old and abs(old["pass_rate"] - entry["pass_rate"]) >= 0.01:
                arrow = "improved" if entry["pass_rate"] > old["pass_rate"] else "REGRESSED"
                print(f"  {sid}: {old['pass_rate']:.0%} -> {entry['pass_rate']:.0%} {arrow}")
        bm = base["metrics"]
        print(f"  latency p50 {bm['latency_s_p50']}s -> {m['latency_s_p50']}s, cost/turn ${bm['agent_cost_per_turn_usd']} -> ${m['agent_cost_per_turn_usd']}")
    verdict = "PASSED" if summary["gate"]["passed"] else "FAILED"
    reasons = []
    if summary["pass_rate"] < summary["gate"]["min_pass"]:
        reasons.append(f"pass rate below {summary['gate']['min_pass']:.0%}")
    if summary["critical_failures"]:
        reasons.append(f"critical scenarios failed: {', '.join(summary['critical_failures'])}")
    print(f"\nRELEASE GATE: {verdict}" + (f" ({'; '.join(reasons)})" if reasons else ""))


def select(only: str | None, categories: str | None) -> list[Scenario]:
    chosen = SCENARIOS
    if only:
        prefixes = [p.strip() for p in only.split(",") if p.strip()]
        chosen = [s for s in chosen if any(s.id.startswith(p) for p in prefixes)]
    if categories:
        wanted = {x.strip() for x in categories.split(",")}
        chosen = [s for s in chosen if s.category in wanted]
    return chosen


async def run_suite(
    scenarios: list[Scenario],
    *,
    repeat: int,
    concurrency: int,
    llm: Any,
    judge: c.Judge,
    settings_factory,
    knowledge_dir: Path,
    progress=print,
) -> list[dict]:
    semaphore = asyncio.Semaphore(concurrency)

    async def one(scenario: Scenario, index: int) -> dict:
        async with semaphore:
            started = time.perf_counter()
            result = await run_scenario(
                scenario, index, llm=llm, judge=judge, settings_factory=settings_factory, knowledge_dir=knowledge_dir
            )
            mark = "PASS" if result["passed"] else "FAIL"
            first = result["failed_checks"][0] if result["failed_checks"] else None
            detail = f" — {first['name']}: {first['detail'][:110]}" if first else ""
            progress(f"{mark} {scenario.id} r{index + 1} ({time.perf_counter() - started:.1f}s) {scenario.title}{detail}")
            return result

    jobs = [one(s, i) for i in range(repeat) for s in scenarios]
    return list(await asyncio.gather(*jobs))


def main() -> int:
    parser = argparse.ArgumentParser(description="Carvaan agent behaviour evals")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--only", help="comma-separated scenario id prefixes, e.g. S0,X01")
    parser.add_argument("--category", help="comma-separated categories")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--min-pass", type=float, default=0.9)
    parser.add_argument("--judge-model", default="gpt-4.1")
    parser.add_argument("--no-judge", action="store_true", help="skip judge criteria (they count as passed)")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="also write meta + summary (no transcripts) to evals/reports/baseline.json, for committing",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    scenarios = select(args.only, args.category)
    if args.list:
        for s in scenarios:
            print(f"{s.id:<4} {s.category:<10} {'CRITICAL ' if s.critical else ''}{s.title}")
        return 0
    if not scenarios:
        print("No scenarios selected.")
        return 2

    base_settings = Settings(rate_limit_enabled=False, llm_fallback_provider="", log_level="ERROR")
    if base_settings.llm_provider != "openai" or not base_settings.openai_api_key:
        print("Evals need OPENAI_API_KEY in .env (LLM_PROVIDER=openai).")
        return 2
    api_key = base_settings.openai_api_key.get_secret_value().strip()

    def settings_factory(**overrides):
        return base_settings.model_copy(update={"laravel_base_url": "https://laravel.eval/api", **overrides})

    import logging

    logging.getLogger().setLevel(logging.ERROR)
    llm = LLMService(base_settings)
    judge = c.Judge(api_key, args.judge_model, enabled=not args.no_judge)
    model = base_settings.openai_model
    print(
        f"Running {len(scenarios)} scenarios x{args.repeat} | model {model} temp {base_settings.llm_temperature} | "
        f"judge {judge.model if judge.enabled else 'off'} | agent code {fingerprint()}"
    )
    started = time.perf_counter()
    runs = asyncio.run(
        run_suite(
            scenarios,
            repeat=args.repeat,
            concurrency=args.concurrency,
            llm=llm,
            judge=judge,
            settings_factory=settings_factory,
            knowledge_dir=ROOT / base_settings.knowledge_dir,
        )
    )
    summary = summarize(runs, scenarios, model, judge, args.min_pass)
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None

    # Save first: a bug in printing must never lose a paid-for run.
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = args.out or REPORTS / f"run-{datetime.now():%Y%m%d-%H%M%S}.json"
    report = {
        "meta": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "model": model,
            "temperature": base_settings.llm_temperature,
            "judge_model": judge.model if judge.enabled else None,
            "repeat": args.repeat,
            "agent_code": fingerprint(),
            "duration_s": round(time.perf_counter() - started, 1),
        },
        "summary": summary,
        "runs": runs,
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if args.save_baseline:
        # Comparisons only need the summary; full transcripts stay in the git-ignored run report.
        compact = {"meta": {**report["meta"], "full_report": out.name}, "summary": summary}
        (REPORTS / "baseline.json").write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(summary, baseline)
    print(f"Report: {out}" + (" (baseline.json updated)" if args.save_baseline else ""))
    return 0 if summary["gate"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
