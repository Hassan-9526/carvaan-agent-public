"""Request/response shapes for /ai/agent/* (docs/carvaan_agent_api.md §3)."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

AgentMode = Literal["auto", "assistant", "agent"]
FinishReason = Literal["stop", "awaiting_input", "awaiting_confirmation", "error"]


class AgentContext(BaseModel):
    # Flutter sends these as strings ("33.6844"); numbers are accepted too.
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    current_time: datetime | None = None


class AgentChatRequest(BaseModel):
    session_id: UUID | None = None
    message: str = Field(..., min_length=1, max_length=4000)
    # Client-generated id for this message (a UUID is ideal). Send the same id
    # when retrying after a timeout: the original reply is returned instead of
    # the message being processed twice.
    message_id: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._:-]+$")
    mode: AgentMode = "auto"
    context: AgentContext = Field(default_factory=AgentContext)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Message must not be blank.")
        return stripped


class AgentConfirmRequest(BaseModel):
    session_id: UUID
    confirm_token: str = Field(..., min_length=1, max_length=200)
    approved: bool


class Citation(BaseModel):
    doc_id: str
    title: str
    snippet: str


class TripWarning(BaseModel):
    code: str  # long_day, dark_start, after_dark, road_closed, severe_weather, freezing, rain, wind
    severity: Literal["high", "info"]
    message: str


class PendingActionOut(BaseModel):
    type: str
    confirm_token: str | None = None
    draft: dict[str, Any]
    # Exact, code-generated description of the change: show it on the Confirm card.
    summary: str | None = None
    warnings: list[TripWarning] = Field(default_factory=list)


class AgentData(BaseModel):
    session_id: UUID | None
    reply: str
    finish_reason: FinishReason
    pending_action: PendingActionOut | None = None
    citations: list[Citation] = Field(default_factory=list)
    ui_actions: list[dict[str, Any]] = Field(default_factory=list)
    # Tappable quick replies. When tapped, Flutter sends the text as the next
    # `message` in the same session.
    suggestions: list[str] = Field(default_factory=list)
    result: dict[str, Any] | None = None
    # Id of this turn; send it with 👍/👎 to POST /ai/agent/feedback, and quote
    # it in bug reports (it finds the server-side trace).
    turn_id: str | None = None


class AgentEnvelope(BaseModel):
    status: int = 1
    message: str = "ok"
    data: AgentData


# --- Chat history ----------------------------------------------------------


class SessionSummaryOut(BaseModel):
    session_id: UUID
    title: str | None
    preview: str
    message_count: int
    created_at: str
    updated_at: str


class SessionListData(BaseModel):
    sessions: list[SessionSummaryOut]


class SessionMessageOut(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: str
    # "confirmation" for the rider's Confirm/Cancel taps (render as a small status line).
    kind: str | None = None
    # Assistant messages only — same meaning as in the chat response.
    finish_reason: FinishReason | None = None
    suggestions: list[str] | None = None
    citations: list[Citation] | None = None
    ui_actions: list[dict[str, Any]] | None = None
    result: dict[str, Any] | None = None
    pending_action: PendingActionOut | None = None
    turn_id: str | None = None  # assistant messages: for 👍/👎 on redrawn chats


class SessionDetailData(BaseModel):
    session_id: UUID
    title: str | None
    created_at: str
    updated_at: str
    messages: list[SessionMessageOut]
    # The Confirm button that is still valid in this chat (show it again after
    # the app restarts). Null when nothing is waiting.
    active_pending_action: dict[str, Any] | None = None


FeedbackReason = Literal["wrong_info", "unsafe", "didnt_understand", "wrong_language", "too_slow", "other"]


class FeedbackRequest(BaseModel):
    turn_id: str = Field(..., pattern=r"^[0-9a-f]{32}$")
    # "none" removes earlier feedback (the rider un-taps the thumb).
    rating: Literal["up", "down", "none"]
    reason: FeedbackReason | None = None
    comment: str | None = Field(default=None, max_length=500)

    @field_validator("comment")
    @classmethod
    def blank_comment_is_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = " ".join(value.split())
        return stripped or None


class RenameSessionRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def title_must_have_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Title must not be blank.")
        return stripped


# --- Long-term memory --------------------------------------------------------


class MemoryFactOut(BaseModel):
    id: int
    category: str
    fact: str
    source: str
    created_at: str
    updated_at: str


class MemoryData(BaseModel):
    facts: list[MemoryFactOut]
    # Learned from confirmed trips: usual_start, usual_start_time,
    # frequent_riders, favourite_conditions, recent_destinations, trips_logged.
    patterns: dict[str, Any]


class SessionListEnvelope(BaseModel):
    status: int = 1
    message: str = "ok"
    data: SessionListData


class SessionDetailEnvelope(BaseModel):
    status: int = 1
    message: str = "ok"
    data: SessionDetailData


class MemoryEnvelope(BaseModel):
    status: int = 1
    message: str = "ok"
    data: MemoryData


class EmptyEnvelope(BaseModel):
    status: int = 1
    message: str = "ok"
    data: dict[str, Any] = Field(default_factory=dict)
