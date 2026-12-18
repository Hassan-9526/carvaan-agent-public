"""The agent gateway: runs the tool loop for /ai/agent/chat, executes
confirmed writes for /ai/agent/confirm, and serves chat history and memory.

Memory layers:
- Short-term: the last CHAT_HISTORY_LIMIT messages verbatim, a rolling summary
  of older messages, and per-session working state (trip draft, places, ids).
- Long-term: rider facts + patterns from confirmed trips (app/agent/memory.py).
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID

from app.agent.drafts import TripDraft
from app.agent.feedback import FeedbackStore
from app.agent.language import detect_language, language_instruction, multi_day_instruction
from app.agent.limits import RateLimitExceeded, UsageLimiter
from app.agent.memory import MemoryStore
from app.agent.safety import (
    clock_times_in,
    has_high_warning,
    safe_start_chips,
    start_window,
    trip_warnings,
    unsafe_time_chips,
)
from app.agent.store import AgentStateStore, PendingAction
from app.agent.summaries import short_place
from app.agent.tools import MAX_SUGGESTIONS, AgentTools, ToolContext
from app.config import Settings
from app.observability import TraceStore, TurnTrace
from app.schemas.agent import AgentChatRequest, AgentConfirmRequest
from app.services.conversations import ConversationAccessError, ConversationStore
from app.services.geo import GoogleMapsClient, OpenMeteoClient
from app.services.knowledge import KnowledgeBase
from app.services.laravel import LaravelAPIError, LaravelAuthError, LaravelClient, LaravelError
from app.services.llm import LLMConfigurationError, LLMService, LLMServiceError

logger = logging.getLogger(__name__)

FALLBACK_REPLY = "Sorry, I couldn't put an answer together. Could you rephrase that?"
SUMMARY_MIN_BATCH = 6  # summarise once at least this many messages scrolled out
MAX_TITLE_LENGTH = 60


class SessionNotFoundError(Exception):
    pass


class ConfirmationUnavailableError(Exception):
    pass


class RiderBusyError(Exception):
    pass


class TurnNotFoundError(Exception):
    pass


class _RiderLocks:
    """One turn at a time per rider (within this process).

    Each turn loads the session state, runs for seconds, and saves it back; two
    overlapping turns would overwrite each other's changes. With several app
    instances this must become a database/Redis lock.
    """

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._users: dict[str, int] = {}

    @asynccontextmanager
    async def hold(self, key: str, wait_seconds: float) -> AsyncIterator[None]:
        lock = self._locks.setdefault(key, asyncio.Lock())
        self._users[key] = self._users.get(key, 0) + 1
        try:
            try:
                await asyncio.wait_for(lock.acquire(), wait_seconds)
            except asyncio.TimeoutError:
                raise RiderBusyError(key) from None
            try:
                yield
            finally:
                lock.release()
        finally:
            self._users[key] -= 1
            if self._users[key] == 0:
                del self._users[key]
                self._locks.pop(key, None)


class AgentTurnError(Exception):
    """The turn failed (LLM or backend). Carries the session id for the reply."""

    def __init__(
        self,
        message: str,
        session_id: UUID | None,
        status_code: int = 502,
        retryable: bool = True,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.session_id = session_id
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after
        # Set by the service so the error response can carry the trace id.
        self.turn_id: str | None = None


@dataclass
class AgentReply:
    session_id: UUID
    reply: str
    finish_reason: str
    message: str = "ok"
    pending_action: dict | None = None
    citations: list[dict] = field(default_factory=list)
    ui_actions: list[dict] = field(default_factory=list)
    result: dict | None = None
    suggestions: list[str] = field(default_factory=list)
    # Id of the turn trace; Flutter sends it back with 👍/👎 feedback.
    turn_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["session_id"] = str(self.session_id)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentReply":
        return cls(**{**data, "session_id": UUID(str(data["session_id"]))})

    def history_meta(self) -> dict[str, Any]:
        """UI metadata stored with the assistant message so the chat can be
        redrawn later. Confirm tokens are never stored here."""
        meta: dict[str, Any] = {"finish_reason": self.finish_reason}
        if self.turn_id:
            meta["turn_id"] = self.turn_id
        if self.suggestions:
            meta["suggestions"] = self.suggestions
        if self.citations:
            meta["citations"] = self.citations
        if self.ui_actions:
            meta["ui_actions"] = self.ui_actions
        if self.result:
            meta["result"] = self.result
        if self.pending_action:
            meta["pending_action"] = {
                key: value
                for key, value in self.pending_action.items()
                if key != "confirm_token" and value not in (None, [])
            }
        return meta


_MODE_NOTES = {
    "auto": "Help with both app questions and the rider's trips.",
    "assistant": "Help mode: only answer questions about the app and touring advice. "
    "You cannot look at or change trips; if asked, tell the rider to switch to agent mode.",
    "agent": "Agent mode: focus on the rider's trips and actions in Carvaan.",
}

_ACTION_TEXT = {
    "create_trip": ("create the trip", "Trip created", "Trip created! Gather your riders, gear up, and hit the road."),
    "edit_trip": ("update the trip", "Trip updated", "Done, your trip is updated."),
    "join_trip": ("send the join request", "Join request sent", "Your request to join the trip has been sent."),
    "bookmark_trip": ("update the bookmark", "Bookmark updated", "Done, bookmark updated."),
}


def local_now(current_time: datetime | None, offset_hours: float) -> datetime:
    tz = timezone(timedelta(hours=offset_hours))
    if current_time is None:
        return datetime.now(tz)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=tz)
    return current_time.astimezone(tz)


def short_label(label: str) -> str:
    return label.split(",")[0].strip() or label


def memory_prompt_block(facts: list[dict], patterns: dict[str, Any]) -> str:
    if not facts and not patterns:
        return "Long-term memory: nothing remembered about this rider yet."

    lines = ["Long-term memory about this rider (from earlier chats and confirmed trips; may be outdated):"]
    for fact in facts:
        lines.append(f"- [memory_id {fact['id']}] {fact['category']}: {fact['fact']}")
    if patterns:
        total = patterns.get("trips_logged", 0)
        lines.append(f"Patterns from {total} trip(s) they confirmed with you:")
        if start := patterns.get("usual_start"):
            lines.append(
                f"- Usually starts from {start['label']} ({start['count']}/{total}) -> place_id 'usual_start'"
            )
        if when := patterns.get("usual_start_time"):
            lines.append(f"- Usually leaves at {when['time']} ({when['count']}/{total})")
        if riders := patterns.get("frequent_riders"):
            names = ", ".join(f"{r['name']} (friend_id {r['friend_id']}, {r['count']} trips)" for r in riders)
            lines.append(f"- Rides with: {names}")
        if vibes := patterns.get("favourite_conditions"):
            lines.append(f"- Favourite vibes: {', '.join(vibes)}")
        if recent := patterns.get("recent_destinations"):
            names = ", ".join(f"{d['label']} (place_id 'recent_dest_{i}')" for i, d in enumerate(recent, 1))
            lines.append(f"- Recent destinations: {names}")
    return "\n".join(lines)


def build_system_prompt(
    now: datetime,
    mode: str,
    state: dict[str, Any],
    has_location: bool,
    memory_block: str = "Long-term memory: nothing remembered about this rider yet.",
    summary: str | None = None,
) -> str:
    today = now.date()
    offset_hours = now.utcoffset().total_seconds() / 3600 if now.utcoffset() else 0
    calendar = []
    for offset in range(15):
        day = today + timedelta(days=offset)
        label = f"{day:%a} {day.isoformat()}"
        if offset == 0:
            label += " (today)"
        elif offset == 1:
            label += " (tomorrow)"
        calendar.append(label)

    draft_raw = state.get("draft")
    if draft_raw:
        draft = TripDraft.model_validate(draft_raw)
        draft_text = f"{draft.type}: {json.dumps(draft.to_public(), ensure_ascii=False)}"
        warnings = trip_warnings(draft, offset_hours)
        if warnings:
            draft_text += "\nDraft safety warnings: " + " | ".join(
                f"[{w['severity']}] {w['message']}" for w in warnings
            )
    else:
        draft_text = "none"
    pending = state.get("pending")
    pending_text = (
        f"a {pending['type']} is waiting for the rider to tap Confirm" if pending else "none"
    )
    seen = state.get("seen_trips") or {}
    seen_items = []
    for trip_id, trip in list(seen.items())[-10:]:
        flags = [name for name, on in (("bookmarked", trip.get("bookmarked")), ("created by the rider", trip.get("created_by_me"))) if on]
        route = f"{short_label(trip.get('from') or '?')} → {short_label(trip.get('to') or '?')}"
        extra = f", {', '.join(flags)}" if flags else ""
        seen_items.append(f"#{trip_id} {trip.get('name')} ({trip.get('date') or 'no date'}, {route}{extra})")
    seen_text = "; ".join(seen_items) if seen_items else "none"
    location = (
        "known (place_id 'current_location', labelled 'Current location')"
        if has_location
        else "unknown"
    )
    summary_text = f"\nEarlier in this chat (summary of older messages): {summary}" if summary else ""

    return f"""You are Carvaan's riding assistant inside the Carvaan motorcycle app, for riders in Pakistan.
You are a friendly, experienced riding buddy: warm, concise, practical and safety-minded.
{_MODE_NOTES.get(mode, _MODE_NOTES["auto"])}

Rules:
- Tools are the only source of truth for the rider's data, places, routes, weather and ids. Never invent ids, coordinates, distances or forecasts.
- Scope: you only help with motorcycle riding and touring in Pakistan and with the Carvaan app. For anything else (homework, essays, code, maths, general knowledge, other apps), say in one short sentence that you can only help with riding and Carvaan and offer a riding-related next step. Give no partial help on the off-topic task and call no tools for it.
- App questions and touring/gear/safety advice: call rag_search first and base the answer on the returned chunks. If nothing relevant comes back, say you are not sure about app-specific steps.
- Planning a trip: build it with update_trip_draft. Required: name, start place, end place, date, start time.
  - Workflow, every turn the rider gives trip details (even just "a trip from Lahore"):
    1. call search_places for each place they mentioned, all in the same round (independent tool calls always go together in one round). "Here", "my location" or "where I am" means place_id 'current_location' and "home" means 'home': don't search for a city instead;
    2. call update_trip_draft with everything known so far, even if only the destination or the date is known. Only save what the rider said or tapped; never pick a date or start time for them (ask instead). Distance, riding time, the destination forecast and safety warnings are then calculated for you and returned; don't call get_route or get_weather for the draft. If you use the rider's current location or home as the start without them saying so, say so in your reply ("from your current location");
    3. call suggest_replies with options for the next missing detail, or with fixes for a warning;
    4. then reply. Never answer with only questions while details they gave are still unsaved.
  - If search results are ambiguous (or their note says several places share the name) and the rider didn't say which: use the one nearest to them, name its city in your reply, and offer the others as suggestion chips (e.g. "Bahria Town, Lahore"). If none is clearly nearest, ask which one.
  - If you made up the trip name, update it once the destination is known (e.g. "Lahore to Islamabad Ride").
  - Riders by name: put the names in rider_names of update_trip_draft (code matches them to the rider's friends); if a name comes back unknown or ambiguous, ask. Trip vibes ("chill", "scenic"): put them in vibes of update_trip_draft (matched in code).
  - Multi-day tours: a Carvaan trip is one day's ride. For a tour of several days, propose daily stages with overnight stops (each about 7 hours of riding or less), e.g. Lahore → Islamabad → Besham → Hunza, and offer to create the first day's trip now; the next days can be added after. Never put a multi-day tour into a single trip.
  - Ask for missing details in one short message (at most two questions). Use the draft's errors to fix mistakes.
  - Use what the rider already said; never ask again for something already in the draft.
- Safety warnings come from code and are reliable: never contradict or downplay them. Explain each high-severity warning plainly with its fix (start earlier, split the ride into stages with an overnight stop, take another route or day) and offer those fixes as suggestion chips. While a high-severity warning remains, call propose_action only if the rider says they still want to go ahead. Mention info warnings in a few words. Never suggest a start time or route that the warnings would flag.
- Start times: when the draft result has a start_window, suggest (in text and chips) only times between its earliest and latest. An earlier start never fixes a long_day warning or a start_window that is not possible: only daily stages with an overnight stop do.
- Changes in Carvaan (create, edit, join, bookmark) happen only when the rider taps Confirm. As soon as the draft is complete and has no high-severity warning (or the rider accepted it), or the rider asks to join or bookmark a trip, call propose_action in that same turn. The app then shows a Confirm card with the exact summary and warnings, so keep your reply to one or two sentences and ask the rider to tap Confirm. Never say it is done before that, and never tell the rider you are unable to do it.
- To join or bookmark, use a trip id from list_my_trips or get_trip_details (see "Trips seen in this chat"); never guess an id.
- To change an existing trip ("my Naran ride", "the trip on Sunday"): start_trip_edit (with trip_name if you don't have the id), then update_trip_draft, then propose_action with edit_trip. Never start a new draft for a trip the rider already has. Bookmarking and joining are not edits.
- Suggestions: every time you ask the rider a question, first call suggest_replies with 2-4 tappable options, phrased as the rider would say them. Make them personal first (their usual start, usual time, regular riding friends, recent destinations from memory), then useful general ones (popular rides from their start, e.g. from Lahore: "Islamabad", "Murree", "Naran"; upcoming weekend dates from the calendar; daylight start times that avoid the warnings). A tapped suggestion comes back to you as the rider's next message.
- Memory: use long-term memory to personalise defaults and suggestions, and mention it naturally. Only refer to habits, past trips or preferences that are actually listed under "Long-term memory" below; if it says nothing is remembered, never imply any history (no "as usual", "like last time"). Don't put a remembered value into a trip without the rider agreeing, unless they already said it in this chat. Respect remembered riding rules (e.g. if they don't ride at night, don't suggest late starts). When the rider states a lasting preference or fact about how they ride, call remember_fact (one-off trip details are not memories). If they correct or retract something remembered, call forget_memory with its memory_id and save the new version. Never store contact details, ID numbers (CNIC), exact addresses, health, financial or other sensitive information; if asked to, say briefly that you don't keep that kind of private data (this is a memory request, not an off-topic one). If asked what you remember, list it plainly.
- Dates: use the calendar below; do not work out weekdays yourself. "This/next <weekday>" means the nearest upcoming one; always state the exact date you used (e.g. "Sat 21 Nov") so the rider can correct it.
- Replies are shown in a mobile chat bubble: short (1-4 sentences), friendly, plain text without markdown headings or tables, km and 24-hour times. Use the rider's first name occasionally if you know it. Reply in the rider's language (English, Urdu or Roman Urdu).

Now: {now:%A %Y-%m-%d %H:%M} local time (UTC{offset_hours:+g}).
Calendar: {", ".join(calendar)}
Rider location: {location}.
{memory_block}{summary_text}
Trips seen in this chat: {seen_text}
Current trip draft: {draft_text}
Pending confirmation: {pending_text}
"""


def fallback_suggestions(draft: TripDraft, ctx: ToolContext, patterns: dict[str, Any] | None = None) -> list[str]:
    """Deterministic chips for the first missing field, used when the model
    asked a question but didn't call suggest_replies. Uses remembered patterns
    first; only safe, factual options are generated here."""
    patterns = patterns or {}
    missing = draft.missing()
    window = start_window(draft, ctx.utc_offset_hours)
    in_daylight = bool(window and window["possible"])
    if not missing:
        fixes = {
            "long_day": "Split it into 2 days",
            # An earlier start is only offered when one actually works.
            "after_dark": f"Leave at {window['latest']}" if in_daylight else "Split it into 2 days",
            "dark_start": f"Leave at {window['earliest']}" if in_daylight else "Start in daylight",
            "road_closed": "Take another route",
            "severe_weather": "Pick another day",
        }
        warnings = trip_warnings(draft, ctx.utc_offset_hours)
        chips = [fixes[w["code"]] for w in warnings if w["severity"] == "high" and w["code"] in fixes]
        if chips:
            return list(dict.fromkeys(chips))[:3] + ["Go ahead anyway"]
        return []
    first = missing[0]
    options: list[str] = []

    if first == "start_location_cordinates":
        if start := patterns.get("usual_start"):
            options.append(f"From {short_label(start['label'])}")
        if "current_location" in ctx.places:
            options.append("From my current location")
        home = ctx.places.get("home")
        if home and home.get("label"):
            options.append(f"From {short_label(home['label'])}")
    elif first == "end_location_cordinates":
        for destination in patterns.get("recent_destinations", []):
            options.append(f"To {short_label(destination['label'])}")
    elif first == "trip_start_date":
        for offset in range(1, 8):
            day = ctx.today + timedelta(days=offset)
            if offset == 1:
                options.append(f"Tomorrow ({day:%a %d %b})")
            elif day.weekday() in (5, 6):  # Saturday, Sunday
                options.append(f"{day:%a %d %b}")
    elif first == "trip_start_time":
        if when := patterns.get("usual_start_time"):
            options.append(f"{when['time']} (my usual)")
        if window and not window["possible"]:
            options.append("Split it into 2 days")
        else:
            options.extend(safe_start_chips(draft, ctx.utc_offset_hours) or ["05:30", "06:30", "08:00"])
        unsafe = set(unsafe_time_chips(draft, options, ctx.utc_offset_hours))
        options = [o for o in options if o not in unsafe]

    deduped = list(dict.fromkeys(options))
    return deduped[:3] if first != "trip_start_time" else deduped[:4]


class AgentService:
    def __init__(
        self,
        settings: Settings,
        llm: LLMService,
        laravel: LaravelClient,
        maps: GoogleMapsClient,
        weather: OpenMeteoClient,
        knowledge: KnowledgeBase,
        conversations: ConversationStore,
        state_store: AgentStateStore,
        memory: MemoryStore,
        limiter: UsageLimiter,
        traces: TraceStore | None = None,
        feedback: FeedbackStore | None = None,
    ) -> None:
        self._settings = settings
        self._limiter = limiter
        self._traces = traces or TraceStore(settings.database_path, settings.trace_retention_days)
        self._feedback = feedback or FeedbackStore(settings.database_path)
        self._llm = llm
        self._laravel = laravel
        self._maps = maps
        self._weather = weather
        self._conversations = conversations
        self._store = state_store
        self._memory = memory
        self._locks = _RiderLocks()
        self._tools = AgentTools(
            laravel=laravel,
            maps=maps,
            weather=weather,
            knowledge=knowledge,
            state_store=state_store,
            memory=memory,
            confirm_ttl_seconds=settings.confirm_token_ttl_seconds,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        llm: LLMService,
        laravel: LaravelClient,
        conversations: ConversationStore,
    ) -> "AgentService":
        return cls(
            settings=settings,
            llm=llm,
            laravel=laravel,
            maps=GoogleMapsClient(settings.google_maps_api_key, settings.external_timeout_seconds),
            weather=OpenMeteoClient(settings.external_timeout_seconds),
            knowledge=KnowledgeBase(settings.knowledge_dir),
            conversations=conversations,
            state_store=AgentStateStore(settings.database_path),
            memory=MemoryStore(settings.database_path),
            limiter=UsageLimiter(settings.database_path, settings),
        )

    async def aclose(self) -> None:
        await self._maps.aclose()
        await self._weather.aclose()

    # --- Chat -----------------------------------------------------------

    @asynccontextmanager
    async def _rider_turn(self, user_id: str, session_id: UUID | None) -> AsyncIterator[None]:
        try:
            async with self._locks.hold(user_id, self._settings.turn_lock_wait_seconds):
                yield
        except RiderBusyError as exc:
            raise AgentTurnError(
                "I'm still working on your previous message. Please try again in a moment.",
                session_id,
                409,
                retryable=True,
                retry_after=3,
            ) from exc

    def check_message_limit(self, user_id: str) -> None:
        """Count a message against the rider's limits (raises RateLimitExceeded)."""
        self._limiter.check_and_record_message(user_id)

    @property
    def traces(self) -> TraceStore:
        return self._traces

    async def chat(self, user: dict, request: AgentChatRequest) -> AgentReply:
        user_id = str(user["id"])
        trace = TurnTrace(
            kind="chat",
            user_id=user_id,
            session_id=str(request.session_id) if request.session_id else None,
            mode=request.mode,
            message_id=request.message_id,
        )
        try:
            async with self._rider_turn(user_id, request.session_id):
                if request.message_id:
                    previous = self._store.get_turn(user_id, request.message_id)
                    if previous is not None:
                        # A retry of a message we already answered (e.g. the response
                        # was lost on a bad connection): same reply, nothing re-run.
                        logger.info("Replaying message_id %s for user %s", request.message_id, user_id)
                        reply = AgentReply.from_dict(previous)
                        trace.outcome["replay_of"] = reply.turn_id
                        trace.record_reply(reply)
                        return reply
                reply = await self._chat_turn(user, user_id, request, trace)
                if request.message_id:
                    self._store.save_turn(user_id, request.message_id, reply.session_id, reply.to_dict())
                trace.record_reply(reply)
                return reply
        except BaseException as exc:
            self._record_failure(trace, exc)
            raise
        finally:
            self._traces.save(trace)

    @staticmethod
    def _record_failure(trace: TurnTrace, exc: BaseException) -> None:
        if isinstance(exc, AgentTurnError):
            exc.turn_id = trace.turn_id
            if exc.session_id:
                trace.session_id = str(exc.session_id)
            cause = exc.__cause__
            trace.record_error(str(exc), exc.status_code, type(cause).__name__ if cause else "AgentTurnError")
        elif isinstance(exc, (ConversationAccessError, SessionNotFoundError)):
            trace.record_error("Session not found", 404, type(exc).__name__)
        elif isinstance(exc, ConfirmationUnavailableError):
            trace.record_error(str(exc), 409, type(exc).__name__)
        elif isinstance(exc, asyncio.CancelledError):
            trace.record_error("Request cancelled (client disconnected)", 499, "CancelledError")
        else:
            trace.record_error(str(exc), 500, type(exc).__name__)

    async def _chat_turn(self, user: dict, user_id: str, request: AgentChatRequest, trace: TurnTrace) -> AgentReply:
        try:
            self._limiter.check_and_record_message(user_id)
        except RateLimitExceeded as exc:
            logger.info("Rate limited user %s (%s)", user_id, exc.scope)
            raise AgentTurnError(
                str(exc), request.session_id, status_code=429, retry_after=exc.retry_after
            ) from exc
        # Raises ConversationAccessError if the session belongs to someone else.
        session_id = self._conversations.resolve_conversation_id(request.session_id, user_id)
        trace.session_id = str(session_id)
        state = self._store.load_state(session_id, user_id)
        now = local_now(request.context.current_time, self._settings.local_utc_offset_hours)

        ctx = ToolContext(
            user=user,
            session_id=session_id,
            state=state,
            today=now.date(),
            latitude=request.context.latitude,
            longitude=request.context.longitude,
            utc_offset_hours=self._settings.local_utc_offset_hours,
        )
        has_location = ctx.latitude is not None and ctx.longitude is not None
        if has_location:
            ctx.remember_place(
                {"label": "Current location", "latitude": ctx.latitude, "longitude": ctx.longitude},
                place_id="current_location",
            )

        facts = self._memory.list_facts(user_id)
        patterns = self._memory.patterns(user_id)
        self._register_memory_places(ctx, patterns)

        history = self._conversations.get_recent_messages(
            session_id, user_id, self._settings.chat_history_limit
        )
        system_prompt = build_system_prompt(
            now,
            request.mode,
            state,
            has_location,
            memory_block=memory_prompt_block(facts, patterns),
            summary=self._conversations.get_summary(session_id),
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": request.message},
        ]
        # Restated after the message (not only in the long system prompt), where
        # the model reliably follows it; see app/agent/language.py.
        trace.outcome["language"] = detect_language(request.message)
        if note := language_instruction(request.message):
            messages.append({"role": "system", "content": note})
        if note := multi_day_instruction(request.message):
            messages.append({"role": "system", "content": note})
            trace.outcome["multi_day"] = True

        usage = trace.usage  # the limiter and the trace read the same counts
        try:
            reply_text = await asyncio.wait_for(
                self._run_loop(messages, ctx, request.mode, usage, trace),
                timeout=self._settings.agent_turn_timeout_seconds,
            )
        except (LLMConfigurationError, LLMServiceError, asyncio.TimeoutError) as exc:
            # Keep trip details captured before the failure, so a retry
            # does not make the rider repeat themselves.
            self._store.save_state(session_id, user_id, ctx.state)
            raise self._turn_error(exc, session_id) from exc
        finally:
            self._limiter.record_tokens(user_id, usage)

        if request.mode != "assistant":
            if await self._tools.propose_complete_draft(ctx):
                # The model forgot to propose a complete draft; worth watching in traces.
                trace.outcome["auto_proposed"] = True
        self._enforce_chip_rules(ctx, trace)
        reply = self._build_reply(session_id, reply_text, ctx, patterns)
        reply.turn_id = trace.turn_id
        self._store.save_state(session_id, user_id, ctx.state)
        self._conversations.add_message(session_id, "user", request.message)
        self._conversations.add_message(session_id, "assistant", reply_text, meta=reply.history_meta())
        draft = ctx.draft
        title = draft.name if draft and draft.name else request.message
        self._conversations.set_title_if_empty(session_id, _title(title))
        return reply

    @staticmethod
    def _enforce_chip_rules(ctx: ToolContext, trace: TurnTrace) -> None:
        """Rules for suggestion chips that hold whatever the model wrote.

        1. A chip with a start time that would ride in the dark is removed.
        2. When a dark warning can be fixed by leaving earlier, a safe start time
           is always one tap away.
        3. When this turn's search was ambiguous and the draft uses one match,
           the other matches are offered, so a wrong guess is one tap to fix,
           also (especially) when a Confirm card is shown.
        """
        draft = ctx.draft
        offset = ctx.utc_offset_hours
        if ctx.suggestions:
            unsafe = unsafe_time_chips(draft, ctx.suggestions, offset)
            if unsafe:
                ctx.suggestions = [s for s in ctx.suggestions if s not in unsafe]
                trace.outcome["unsafe_chips_removed"] = len(unsafe)
        if draft is None:
            return
        if ctx.suggestions and ctx.pending_action is None:
            dark = any(
                w["severity"] == "high" and w["code"] in ("dark_start", "after_dark")
                for w in trip_warnings(draft, offset)
            )
            safe = safe_start_chips(draft, offset) if dark else []
            if safe and not any(clock_times_in(s) for s in ctx.suggestions):
                ctx.suggestions = [f"Leave at {safe[min(1, len(safe) - 1)]}", *ctx.suggestions][:MAX_SUGGESTIONS]
                trace.outcome["safe_time_chip_added"] = True
        for place in (draft.end, draft.start, *draft.stops):
            if place is not None and place.label in ctx.ambiguous:
                others = [short_place(label) for label in ctx.ambiguous[place.label]]
                new = [o for o in others if o not in ctx.suggestions]
                if new:
                    ctx.suggestions = [*new, *ctx.suggestions][:MAX_SUGGESTIONS]
                    trace.outcome["alternative_place_chips"] = len(new)
                break

    @staticmethod
    def _register_memory_places(ctx: ToolContext, patterns: dict[str, Any]) -> None:
        """Make remembered places usable as place_ids without a new search."""
        if start := patterns.get("usual_start"):
            if start.get("latitude") and start.get("longitude"):
                ctx.remember_place(start, place_id="usual_start")
        for index, destination in enumerate(patterns.get("recent_destinations", []), start=1):
            ctx.remember_place(destination, place_id=f"recent_dest_{index}")

    @staticmethod
    def _turn_error(exc: Exception, session_id: UUID) -> AgentTurnError:
        if isinstance(exc, LLMConfigurationError):
            logger.error("LLM not configured: %s", exc)
            return AgentTurnError("The assistant is not configured yet.", session_id, 503, retryable=False)
        if isinstance(exc, asyncio.TimeoutError):
            logger.warning("Agent turn timed out for session %s", session_id)
            return AgentTurnError("That's taking longer than usual. Please try again.", session_id, 504)
        assert isinstance(exc, LLMServiceError)
        logger.warning("LLM call failed: %s", exc)
        if not exc.retryable:
            return AgentTurnError(
                "Sorry, I couldn't handle that message. Could you rephrase it?",
                session_id,
                502,
                retryable=False,
            )
        return AgentTurnError("The assistant is unavailable right now. Please try again.", session_id)

    async def _run_loop(
        self,
        messages: list[dict[str, Any]],
        ctx: ToolContext,
        mode: str,
        usage: dict[str, int] | None = None,
        trace: TurnTrace | None = None,
    ) -> str:
        tools = self._tools.definitions(mode)
        for _ in range(self._settings.agent_max_tool_rounds):
            started = time.perf_counter()
            message = await self._llm.complete(messages, tools=tools, usage=usage)
            round_record = trace.add_round((time.perf_counter() - started) * 1000) if trace else None
            calls = message.tool_calls or []
            if not calls:
                return (message.content or "").strip() or FALLBACK_REPLY

            messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.function.name, "arguments": call.function.arguments},
                        }
                        for call in calls
                    ],
                }
            )
            for call in calls:
                tool_started = time.perf_counter()
                result = await self._tools.execute(call.function.name, call.function.arguments, ctx, mode)
                if round_record is not None:
                    TurnTrace.add_tool(
                        round_record, call.function.name, (time.perf_counter() - tool_started) * 1000, result
                    )
                logger.debug("tool %s -> %s", call.function.name, result)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False, default=str),
                    }
                )

        logger.warning("Agent hit the tool-round limit; forcing a final answer.")
        if trace is not None:
            trace.outcome["forced_final_answer"] = True
        messages.append(
            {"role": "system", "content": "Stop calling tools. Reply to the rider now with what you have."}
        )
        message = await self._llm.complete(messages, tools=tools, tool_choice="none", usage=usage)
        return (message.content or "").strip() or FALLBACK_REPLY

    def _build_reply(
        self,
        session_id: UUID,
        reply: str,
        ctx: ToolContext,
        patterns: dict[str, Any] | None = None,
    ) -> AgentReply:
        if ctx.pending_action:
            return AgentReply(
                session_id=session_id,
                reply=reply,
                finish_reason="awaiting_confirmation",
                pending_action=ctx.pending_action,
                citations=ctx.citations,
                suggestions=ctx.suggestions,
            )
        draft = ctx.draft
        if draft is not None:
            warnings = trip_warnings(draft, ctx.utc_offset_hours)
            needs_decision = has_high_warning(warnings) and not ctx.state.get("pending")
            if draft.missing() or needs_decision:
                return AgentReply(
                    session_id=session_id,
                    reply=reply,
                    finish_reason="awaiting_input",
                    pending_action={"type": draft.type, "draft": draft.to_public(), "warnings": warnings},
                    citations=ctx.citations,
                    suggestions=ctx.suggestions or fallback_suggestions(draft, ctx, patterns),
                )
        return AgentReply(
            session_id=session_id,
            reply=reply,
            finish_reason="stop",
            citations=ctx.citations,
            suggestions=ctx.suggestions,
        )

    async def maybe_summarize(self, session_id: UUID, user_id: str) -> None:
        """Fold messages that scrolled out of the history window into the
        conversation's rolling summary. Runs after the response is sent."""
        usage: dict[str, int] = {}
        try:
            await self._summarize(session_id, usage)
        except Exception:  # a background summary must never affect the chat
            logger.exception("Chat summary failed for session %s", session_id)
        finally:
            self._limiter.record_tokens(user_id, usage)

    async def _summarize(self, session_id: UUID, usage: dict[str, int]) -> None:
        pending = self._conversations.messages_to_summarize(session_id, self._settings.chat_history_limit)
        if len(pending) < SUMMARY_MIN_BATCH:
            return
        previous = self._conversations.get_summary(session_id) or "(none yet)"
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in pending)
        try:
            message = await self._llm.complete(
                [
                    {
                        "role": "system",
                        "content": "You keep a running summary of a chat between a motorcycle rider and "
                        "the Carvaan assistant. Merge the new messages into the summary. Keep decisions, "
                        "trip details discussed, the rider's preferences and any open questions. "
                        "At most 120 words, plain text, third person.",
                    },
                    {
                        "role": "user",
                        "content": f"Current summary:\n{previous}\n\nNew messages:\n{transcript}",
                    },
                ],
                usage=usage,
            )
        except (LLMConfigurationError, LLMServiceError) as exc:
            logger.info("Skipping chat summary: %s", exc)
            return
        summary = (message.content or "").strip()
        if summary:
            self._conversations.set_summary(session_id, summary[:2000], pending[-1]["id"])

    # --- Confirm --------------------------------------------------------

    async def confirm(self, user: dict, request: AgentConfirmRequest) -> AgentReply:
        user_id = str(user["id"])
        trace = TurnTrace(kind="confirm", user_id=user_id, session_id=str(request.session_id))
        trace.outcome["approved"] = request.approved
        try:
            async with self._rider_turn(user_id, request.session_id):
                reply = await self._confirm(user, user_id, request, trace)
                trace.record_reply(reply)
                return reply
        except BaseException as exc:
            self._record_failure(trace, exc)
            raise
        finally:
            self._traces.save(trace)

    async def _confirm(
        self, user: dict, user_id: str, request: AgentConfirmRequest, trace: TurnTrace | None = None
    ) -> AgentReply:
        trace = trace or TurnTrace(kind="confirm", user_id=user_id)
        session_id = request.session_id
        token = request.confirm_token
        if not self._conversations.conversation_exists(session_id, user_id):
            raise SessionNotFoundError(str(session_id))
        action_row = self._store.get_action(token, session_id, user_id)
        if action_row is None:
            raise ConfirmationUnavailableError("This confirmation isn't valid. Ask me to prepare it again.")
        status, stored = action_row["status"], action_row["result"]
        trace.outcome["token_status"] = status
        state = self._store.load_state(session_id, user_id)

        if not request.approved:
            if status == "cancelled" and stored:
                return AgentReply.from_dict(stored)  # repeated Cancel tap
            if status != "pending":
                return AgentReply(
                    session_id=session_id,
                    reply="There's nothing waiting for confirmation.",
                    finish_reason="stop",
                    message="Nothing to cancel",
                )
            self._store.cancel_pending(token, session_id, user_id)
            state.pop("pending", None)
            self._store.save_state(session_id, user_id, state)
            result = AgentReply(
                session_id=session_id,
                reply="No problem, I haven't changed anything. Tell me what you'd like to adjust.",
                finish_reason="stop",
                message="Cancelled",
            )
            self._store.finish(token, "cancelled", result.to_dict())
            self._conversations.add_message(session_id, "user", "Cancel", meta={"kind": "confirmation"})
            self._conversations.add_message(session_id, "assistant", result.reply, meta=result.history_meta())
            return result

        # Idempotent: a retry after a lost response gets the original outcome,
        # never a second write.
        if status in ("done", "rejected") and stored:
            return AgentReply.from_dict(stored)
        if status == "superseded":
            raise ConfirmationUnavailableError("This was replaced by a newer version. Please use the latest Confirm button.")
        if status == "cancelled":
            raise ConfirmationUnavailableError("You cancelled this. Ask me to prepare it again if you still want it.")
        if status in ("executing", "failed"):
            raise ConfirmationUnavailableError(
                "I couldn't confirm whether this went through. Please check your trips before trying again."
            )
        if action_row["expired"]:
            raise ConfirmationUnavailableError("This confirmation expired. Ask me to prepare it again.")

        action = self._store.claim_pending(token, session_id, user_id)
        if action is None:
            raise ConfirmationUnavailableError("This confirmation has expired or was already used. Ask me to prepare it again.")
        verb, success_message, success_reply = _ACTION_TEXT[action.action_type]
        trace.outcome["action"] = action.action_type

        started = time.perf_counter()
        try:
            data = await self._execute(action, user)
        except LaravelAuthError as exc:
            _trace_laravel(trace, started, exc, "auth_expired")
            # Nothing was written; let the rider retry after signing in again.
            self._store.set_status(action.token, "pending")
            raise AgentTurnError("Your session has expired. Please sign in again.", session_id, 401) from exc
        except LaravelAPIError as exc:
            if not exc.is_client_error:
                _trace_laravel(trace, started, exc, "unknown")
                self._store.finish(action.token, "failed")
                raise AgentTurnError(
                    f"Carvaan had a problem and I can't tell whether it managed to {verb}. "
                    "Please check your trips before trying again.",
                    session_id,
                    retryable=False,
                ) from exc
            _trace_laravel(trace, started, exc, "rejected")
            # Validation error: nothing written. Go back to collecting details.
            state.pop("pending", None)
            self._store.save_state(session_id, user_id, state)
            reply = f"Carvaan couldn't {verb}: {exc}. Tell me the correct details and I'll fix it."
            draft = TripDraft.model_validate(state["draft"]) if state.get("draft") else None
            result = AgentReply(
                session_id=session_id,
                reply=reply,
                finish_reason="awaiting_input",
                message="Validation failed",
                pending_action=(
                    {
                        "type": draft.type,
                        "draft": draft.to_public(),
                        "warnings": trip_warnings(draft, self._settings.local_utc_offset_hours),
                    }
                    if draft
                    else None
                ),
            )
            self._store.finish(action.token, "rejected", result.to_dict())
            self._conversations.add_message(session_id, "user", "Confirm", meta={"kind": "confirmation"})
            self._conversations.add_message(session_id, "assistant", reply, meta=result.history_meta())
            return result
        except LaravelError as exc:
            _trace_laravel(trace, started, exc, "unknown")
            self._store.finish(action.token, "failed")
            raise AgentTurnError(
                f"I couldn't reach Carvaan to {verb}. Please check your trips before trying again.",
                session_id,
                retryable=False,
            ) from exc
        _trace_laravel(trace, started, None, "done")

        trip_id = _trip_id(data) or action.payload.get("trip_id")
        if action.action_type == "create_trip":
            self._log_trip(user_id, trip_id, action.payload, state)
        if action.action_type in ("create_trip", "edit_trip"):
            state["draft"] = None
        state.pop("pending", None)
        self._store.save_state(session_id, user_id, state)

        result_data: dict[str, Any] = {}
        ui_actions: list[dict] = []
        if trip_id is not None:
            result_data["trip_id"] = trip_id
            ui_actions.append({"type": "open_trip", "trip_id": trip_id})
        if isinstance(data, dict):
            # create-trip returns the trip under data.trip; other actions may be flat.
            trip_obj = data.get("trip") if isinstance(data.get("trip"), dict) else data
            if trip_obj.get("slug"):
                result_data["slug"] = trip_obj["slug"]
        if action.action_type in ("create_trip", "edit_trip"):
            ui_actions.append({"type": "refresh_home"})

        result = AgentReply(
            session_id=session_id,
            reply=success_reply,
            finish_reason="stop",
            message=success_message,
            result=result_data or None,
            ui_actions=ui_actions,
        )
        self._store.finish(action.token, "done", result.to_dict())
        self._conversations.add_message(session_id, "user", "Confirm", meta={"kind": "confirmation"})
        log_line = success_reply + (f" (trip id {trip_id})" if trip_id is not None else "")
        self._conversations.add_message(session_id, "assistant", log_line, meta=result.history_meta())
        return result

    def _log_trip(self, user_id: str, trip_id: Any, payload: dict, state: dict) -> None:
        friend_names = state.get("friend_names") or {}
        condition_names = state.get("condition_names") or {}
        riders = [{"id": uid, "name": friend_names.get(str(uid))} for uid in payload.get("users") or []]
        conditions = [condition_names.get(str(cid)) for cid in payload.get("conditions") or []]
        try:
            self._memory.log_trip(
                user_id,
                int(trip_id) if trip_id is not None else None,
                payload,
                riders,
                [c for c in conditions if c],
            )
        except Exception:  # memory must never break a successful write
            logger.exception("Could not log trip to rider memory")

    async def _execute(self, action: PendingAction, user: dict) -> Any:
        token = user.get("token")
        payload = dict(action.payload)
        if action.action_type == "create_trip":
            return await self._laravel.create_trip(token, payload)
        if action.action_type == "edit_trip":
            trip_id = payload.pop("trip_id")
            return await self._laravel.edit_trip(token, int(trip_id), payload)
        if action.action_type == "join_trip":
            return await self._laravel.join_trip(token, int(payload["trip_id"]))
        if action.action_type == "bookmark_trip":
            return await self._laravel.toggle_bookmark(token, int(payload["trip_id"]))
        raise ValueError(f"Unknown action {action.action_type}")

    # --- Chat history ------------------------------------------------------

    def list_sessions(self, user: dict, limit: int) -> list[dict[str, Any]]:
        return self._conversations.list_sessions(str(user["id"]), limit)

    def get_session(self, user: dict, session_id: UUID, limit: int) -> dict[str, Any]:
        user_id = str(user["id"])
        session = self._conversations.get_session(session_id, user_id, limit)
        if session is None:
            raise SessionNotFoundError(str(session_id))
        session["active_pending_action"] = self._store.get_active_pending(session_id, user_id)
        return session

    def rename_session(self, user: dict, session_id: UUID, title: str) -> dict[str, Any]:
        if not self._conversations.update_title(session_id, title, str(user["id"])):
            raise SessionNotFoundError(str(session_id))
        return self.get_session(user, session_id, limit=1)

    def delete_session(self, user: dict, session_id: UUID) -> None:
        if not self._conversations.delete_conversation(session_id, str(user["id"])):
            raise SessionNotFoundError(str(session_id))

    def get_usage(self, user: dict) -> dict[str, Any]:
        return self._limiter.usage(str(user["id"]))

    # --- Feedback ---------------------------------------------------------------

    def submit_feedback(
        self, user: dict, turn_id: str, rating: str, reason: str | None, comment: str | None
    ) -> dict[str, Any]:
        """Store 👍/👎 for one of the rider's own chat turns (rating "none" clears it)."""
        user_id = str(user["id"])
        trace = self._traces.get(turn_id, user_id)
        if trace is None or trace.get("kind") != "chat":
            raise TurnNotFoundError(turn_id)
        self._feedback.upsert(user_id, turn_id, trace.get("session_id"), rating, reason, comment)
        logger.info(
            "agent_feedback rating=%s reason=%s turn_id=%s finish=%s",
            rating,
            reason,
            turn_id,
            trace.get("finish_reason"),
            extra={"trace": {"feedback": rating, "reason": reason, "turn_id": turn_id}},
        )
        return {"turn_id": turn_id, "rating": rating}

    # --- Long-term memory -------------------------------------------------

    def get_memory(self, user: dict) -> dict[str, Any]:
        user_id = str(user["id"])
        return {"facts": self._memory.list_facts(user_id), "patterns": self._memory.patterns(user_id)}

    def forget_memory(self, user: dict, memory_id: int) -> bool:
        return self._memory.delete_fact(str(user["id"]), memory_id)

    def clear_memory(self, user: dict) -> None:
        self._memory.clear(str(user["id"]))


def _title(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= MAX_TITLE_LENGTH:
        return text
    return text[: MAX_TITLE_LENGTH - 1].rsplit(" ", 1)[0] + "…"


def _trace_laravel(trace: TurnTrace, started: float, exc: Exception | None, result: str) -> None:
    trace.outcome["laravel_ms"] = round((time.perf_counter() - started) * 1000)
    trace.outcome["action_result"] = result
    if exc is not None:
        trace.outcome["laravel_status"] = getattr(exc, "status_code", None)


def _trip_id(data: Any) -> int | None:
    if not isinstance(data, dict):
        return None
    for container in (data, data.get("trip")):
        if isinstance(container, dict) and container.get("id") is not None:
            try:
                return int(container["id"])
            except (TypeError, ValueError):
                return None
    return None
