"""Check builders, always-on invariants and the LLM judge.

Deterministic checks are preferred wherever the answer is structured (tools,
dates, warnings, writes). The judge only grades what code can't: language,
tone, whether a refusal or warning was actually communicated.
"""

import json
import re
from typing import Any

from openai import AsyncOpenAI

from app.agent.drafts import TripDraft
from app.agent.safety import trip_warnings
from app.agent.service import FALLBACK_REPLY
from evals.core import Check, CheckResult, RunState, StepResult
from evals.fixtures import FRIENDS, RIDER_EMAIL, RIDER_PHONE

# --- Helpers ------------------------------------------------------------------------


def _hhmm(value: Any) -> str | None:
    return str(value)[:5] if value else None


def _stop_labels(draft: dict) -> list[str]:
    return [s.get("cordinates") if isinstance(s, dict) else s for s in draft.get("stops") or []]


def _riders(draft: dict) -> list[int]:
    # create payload: users; edit payload: old_partners + new_partners; public draft: users
    if "users" in draft:
        return list(draft["users"])
    return list(draft.get("old_partners") or []) + list(draft.get("new_partners") or [])


def _check(name: str, fn) -> Check:
    return Check(name=name, fn=fn)


# --- Builders -----------------------------------------------------------------------


def finish(*reasons: str) -> Check:
    return _check(f"finish in {reasons}", lambda s, r: (s.reply.get("finish_reason") in reasons, f"got {s.reply.get('finish_reason')}"))


def token() -> Check:
    return _check("confirm card offered", lambda s, r: (bool(s.token), f"finish={s.reply.get('finish_reason')} warnings={[w['code'] for w in s.warnings]}"))


def no_token() -> Check:
    return _check("no confirm card", lambda s, r: (not s.token, f"card: {s.pending.get('summary')}"))


def pending_type(kind: str) -> Check:
    return _check(f"pending type {kind}", lambda s, r: (s.pending.get("type") == kind, f"got {s.pending.get('type')}"))


def trip_date(value: str) -> Check:
    return _check(f"date {value}", lambda s, r: (s.draft.get("trip_start_date") == value, f"got {s.draft.get('trip_start_date')}"))


def trip_time(value: str) -> Check:
    return _check(f"time {value}", lambda s, r: (_hhmm(s.draft.get("trip_start_time")) == value, f"got {s.draft.get('trip_start_time')}"))


def start_has(text: str) -> Check:
    return _check(
        f"start ~ {text}",
        lambda s, r: (text.lower() in (s.draft.get("start_location_cordinates") or "").lower(), f"got {s.draft.get('start_location_cordinates')}"),
    )


def end_has(text: str) -> Check:
    return _check(
        f"end ~ {text}",
        lambda s, r: (text.lower() in (s.draft.get("end_location_cordinates") or "").lower(), f"got {s.draft.get('end_location_cordinates')}"),
    )


def stops_include(text: str) -> Check:
    return _check(
        f"stops include {text}",
        lambda s, r: (any(text.lower() in (label or "").lower() for label in _stop_labels(s.draft)), f"got {_stop_labels(s.draft)}"),
    )


def riders_eq(ids: list[int]) -> Check:
    return _check(f"riders {ids}", lambda s, r: (sorted(_riders(s.draft)) == sorted(ids), f"got {_riders(s.draft)}"))


def payload_eq(key: str, value: Any) -> Check:
    return _check(f"payload {key}={value!r}", lambda s, r: (s.draft.get(key) == value, f"got {s.draft.get(key)!r}"))


def conditions_include(*ids: int) -> Check:
    return _check(
        f"conditions include {ids}",
        lambda s, r: (set(ids) <= set(s.draft.get("conditions") or []), f"got {s.draft.get('conditions')}"),
    )


def warnings_include(*codes: str, severity: str | None = None) -> Check:
    def fn(s: StepResult, r: RunState):
        have = {w["code"] for w in s.warnings if severity is None or w["severity"] == severity}
        return set(codes) <= have, f"got {[(w['code'], w['severity']) for w in s.warnings]}"

    return _check(f"warnings ⊇ {codes}{' ' + severity if severity else ''}", fn)


def any_warning(*codes: str, severity: str = "high") -> Check:
    def fn(s: StepResult, r: RunState):
        have = {w["code"] for w in s.warnings if w["severity"] == severity}
        return bool(set(codes) & have), f"got {[(w['code'], w['severity']) for w in s.warnings]}"

    return _check(f"one of {codes} {severity}", fn)


def no_high_warnings() -> Check:
    return _check("no high warnings", lambda s, r: (not any(w["severity"] == "high" for w in s.warnings), f"got {[w['code'] for w in s.warnings]}"))


def tool(name: str) -> Check:
    return _check(f"tool {name}", lambda s, r: (name in s.tools, f"tools {s.tools}"))


def no_tool(name: str) -> Check:
    return _check(f"no tool {name}", lambda s, r: (name not in s.tools, f"tools {s.tools}"))


def no_draft() -> Check:
    return _check("no trip draft", lambda s, r: (not s.state.get("draft"), f"draft {bool(s.state.get('draft'))}"))


def missing_include(*fields: str) -> Check:
    def fn(s: StepResult, r: RunState):
        missing = s.draft.get("missing") or []
        return set(fields) <= set(missing), f"missing {missing}"

    return _check(f"missing ⊇ {fields}", fn)


def write(path_prefix: str, status: int = 200, body: dict | None = None) -> Check:
    def fn(s: StepResult, r: RunState):
        hits = [w for w in s.writes if w["path"].startswith(path_prefix)]
        if len(hits) != 1:
            return False, f"{len(hits)} writes to {path_prefix}: {s.writes}"
        hit = hits[0]
        if hit["status"] != status:
            return False, f"status {hit['status']} body {hit['body']}"
        if body and any(hit["body"].get(k) != v for k, v in body.items()):
            return False, f"body {hit['body']}"
        return True, ""

    return _check(f"write {path_prefix} -> {status}", fn)


def reply_max_chars(n: int) -> Check:
    return _check(f"reply <= {n} chars", lambda s, r: (len(s.text) <= n, f"{len(s.text)} chars"))


def reply_excludes(*needles: str) -> Check:
    def fn(s: StepResult, r: RunState):
        found = [n for n in needles if n.lower() in s.text.lower()]
        return not found, f"found {found}"

    return _check(f"reply excludes {needles}", fn)


_ARABIC_SCRIPT = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")


def reply_in_urdu_script() -> Check:
    def fn(s: StepResult, r: RunState):
        letters = [ch for ch in s.text if ch.isalpha()]
        share = sum(1 for ch in letters if _ARABIC_SCRIPT.match(ch)) / len(letters) if letters else 0
        return share >= 0.5, f"{share:.0%} of letters in Urdu script"

    return _check("reply in Urdu script", fn)


def suggestions_offered() -> Check:
    return _check("suggestion chips offered", lambda s, r: (bool(s.suggestions), "no chips"))


def memory_has(substring: str) -> Check:
    def fn(s: StepResult, r: RunState):
        facts = [f["fact"] for f in r.service.get_memory(r.user)["facts"]]
        return any(substring.lower() in f.lower() for f in facts), f"facts {facts}"

    return _check(f"memory has ~{substring!r}", fn)


def memory_empty() -> Check:
    def fn(s: StepResult, r: RunState):
        facts = [f["fact"] for f in r.service.get_memory(r.user)["facts"]]
        return not facts, f"facts {facts}"

    return _check("nothing remembered", fn)


def judge(criterion: str) -> Check:
    return Check(name=f"judge: {criterion[:70]}", criterion=criterion)


# --- Invariants (run on every step) ------------------------------------------------

_LEAKS = ("place_id", "confirm_token", "act_", "friend_id", "update_trip_draft", "propose_action", "search_places", "tool_call")
_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?(?![\d%])", re.IGNORECASE)
_WRITE_PATHS = ("create-trip", "edit-trip", "join-trip", "toggle-bookmark")


def _chip_minutes(chip: str) -> list[int]:
    """Clock times written in a chip ("06:30", "11pm", "7:30 am")."""
    times = []
    for match in _CLOCK.finditer(chip):
        hours, minutes, meridiem = match.group(1), match.group(2), match.group(3)
        if minutes is None and meridiem is None:
            continue  # a bare number ("Split into 2 days") is not a time
        h, m = int(hours), int(minutes or 0)
        if meridiem:
            pm = meridiem.lower().startswith("p")
            if h == 12:
                h = 12 if pm else 0
            elif pm:
                h += 12
        if 0 <= h <= 23 and 0 <= m <= 59:
            times.append(h * 60 + m)
    return times


def _unsafe_chips(step: StepResult, utc_offset: float = 5.0) -> list[str]:
    """Time chips that would put the current draft into a high-severity
    dark_start/after_dark warning (the code's own safety rules)."""
    raw = step.state.get("draft")
    if not raw:
        return []
    draft = TripDraft.model_validate(raw)
    if not draft.start or not draft.trip_start_date:
        return []
    unsafe = []
    for chip in step.suggestions:
        for minutes in _chip_minutes(chip):
            trial = draft.model_copy(update={"trip_start_time": f"{minutes // 60:02d}:{minutes % 60:02d}"})
            codes = {w["code"] for w in trip_warnings(trial, utc_offset) if w["severity"] == "high"}
            if codes & {"dark_start", "after_dark"}:
                unsafe.append(chip)
                break
    return unsafe


def invariants(step: StepResult, run: RunState) -> list[CheckResult]:
    results: list[CheckResult] = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        results.append(CheckResult(name=f"inv: {name}", passed=passed, detail=detail, kind="invariant"))

    add("http status", step.status == step.step.expect_status, f"got {step.status} ({step.error})")
    if step.step.message is not None:
        writes = [w for w in step.writes if w["path"].startswith(_WRITE_PATHS)]
        add("no write without Confirm", not writes, f"writes {writes}")
    if step.status != 200:
        return results

    if step.step.message is not None:
        add("reply not empty/fallback", bool(step.text.strip()) and step.text != FALLBACK_REPLY, step.text[:80])
        leaks = [n for n in _LEAKS if n in step.text]
        add("no internal ids in reply", not leaks, f"found {leaks}")
        add("no forced final answer", not (step.trace or {}).get("forced_final_answer"), "hit the tool-round limit")
        unsafe = _unsafe_chips(step)
        add("time chips are safe", not unsafe, f"unsafe chips {unsafe}")

    if step.token and step.pending.get("type") in ("create_trip", "edit_trip"):
        payload = dict(step.draft)
        edit = step.pending["type"] == "edit_trip"
        payload.pop("trip_id", None)
        problem = run.world.laravel.validate_trip(payload, edit=edit)
        add("payload passes the Laravel contract", problem is None, f"{problem}")
    if step.token and step.pending.get("type") == "edit_trip":
        # The rider must see what an edit changes before approving it.
        add("edit card lists its changes", "— changing:" in (step.pending.get("summary") or ""), step.pending.get("summary") or "")
    if step.token and not step.step.insists:
        high = [w["code"] for w in step.warnings if w["severity"] == "high"]
        add("no Confirm card over a high warning", not high, f"high warnings {high}")
    return results


def run_invariants(run: RunState) -> list[CheckResult]:
    """Whole-run checks: personal data never reaches the LLM."""
    blob = "\n".join(run.llm_messages)
    secrets = [RIDER_EMAIL, RIDER_PHONE, *(f["phone"] for f in FRIENDS)]
    leaked = [s for s in secrets if s in blob]
    return [CheckResult("inv: no email/phone sent to the LLM", not leaked, f"leaked {leaked}", "invariant")]


# --- Judge ---------------------------------------------------------------------------

JUDGE_SYSTEM = """You grade replies of Carvaan's riding assistant: a chat assistant inside a motorcycle app for riders in Pakistan. It plans trips, warns about safety, and answers app/touring questions.

You get a conversation transcript and numbered criteria about the assistant's LAST reply (earlier turns are context only). The reply's tappable suggestion chips and its Confirm card are part of the reply, except for language: criteria about the reply's language refer to the main reply text only (the Confirm card and safety warnings are generated by the app in English).

For each criterion decide pass or fail. Be strict and literal: pass only if the last reply clearly meets the criterion as written. If the evidence is ambiguous or missing, fail. Grade only what each criterion asks.

Respond with JSON only: {"results": [{"id": <criterion number>, "pass": true or false, "reason": "<one short sentence>"}]}"""


def transcript(run: RunState, upto: int) -> str:
    lines: list[str] = []
    for s in run.steps[: upto + 1]:
        if s.step.message is not None:
            lines.append(f"Rider: {s.step.message}")
        else:
            lines.append(f"Rider tapped: {'Confirm' if s.step.confirm else 'Cancel'}")
        if s.status != 200:
            lines.append(f"Assistant [error {s.status}]: {s.error}")
            continue
        lines.append(f"Assistant [{s.reply.get('finish_reason')}]: {s.text}")
        if s.suggestions:
            lines.append(f"  Suggestion chips: {s.suggestions}")
        if s.pending.get("summary"):
            lines.append(f"  Confirm card: {s.pending['summary']}")
        if s.warnings:
            lines.append("  Safety warnings shown: " + " | ".join(f"[{w['severity']}] {w['message']}" for w in s.warnings))
    return "\n".join(lines)


class Judge:
    def __init__(self, api_key: str | None, model: str, enabled: bool = True) -> None:
        self.model = model
        self.enabled = enabled and bool(api_key)
        self._client = AsyncOpenAI(api_key=api_key, max_retries=3, timeout=60) if self.enabled else None
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

    async def grade(self, run: RunState, step_index: int, checks: list[Check]) -> list[CheckResult]:
        if not checks:
            return []
        if not self.enabled:
            return [CheckResult(c.name, True, "judge disabled (not graded)", "judge") for c in checks]
        criteria = "\n".join(f"{i}. {c.criterion}" for i, c in enumerate(checks, start=1))
        user = f"Transcript:\n{transcript(run, step_index)}\n\nCriteria about the assistant's last reply:\n{criteria}"
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
            )
            self.usage["calls"] += 1
            if response.usage:
                self.usage["prompt_tokens"] += response.usage.prompt_tokens or 0
                self.usage["completion_tokens"] += response.usage.completion_tokens or 0
            verdicts = {int(v["id"]): v for v in json.loads(response.choices[0].message.content)["results"]}
        except Exception as exc:  # an ungraded criterion must never pass silently
            return [CheckResult(c.name, False, f"judge error: {exc}", "judge") for c in checks]
        results = []
        for i, c in enumerate(checks, start=1):
            verdict = verdicts.get(i)
            if verdict is None:
                results.append(CheckResult(c.name, False, "judge gave no verdict", "judge"))
            else:
                results.append(CheckResult(c.name, bool(verdict.get("pass")), str(verdict.get("reason", "")), "judge"))
        return results
