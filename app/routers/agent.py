from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from app.agent.service import (
    AgentReply,
    AgentService,
    AgentTurnError,
    ConfirmationUnavailableError,
    SessionNotFoundError,
    TurnNotFoundError,
)
from app.dependencies import get_current_user
from app.schemas.agent import (
    AgentChatRequest,
    AgentConfirmRequest,
    AgentData,
    AgentEnvelope,
    EmptyEnvelope,
    FeedbackRequest,
    MemoryData,
    MemoryEnvelope,
    RenameSessionRequest,
    SessionDetailData,
    SessionDetailEnvelope,
    SessionListData,
    SessionListEnvelope,
)
from app.services.conversations import ConversationAccessError

router = APIRouter(prefix="/ai/agent", tags=["Agent"])


def get_agent(request: Request) -> AgentService:
    return request.app.state.agent


def _session_not_found() -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")


# --- Chat & confirm -----------------------------------------------------------


@router.post("/chat", response_model=AgentEnvelope, response_model_exclude_none=True)
async def agent_chat(
    body: AgentChatRequest,
    background: BackgroundTasks,
    user: dict = Depends(get_current_user),
    agent: AgentService = Depends(get_agent),
):
    try:
        reply = await agent.chat(user, body)
    except ConversationAccessError as exc:
        raise _session_not_found() from exc
    except AgentTurnError as exc:
        return _turn_error(exc)
    # Keep long chats coherent without slowing this response down.
    background.add_task(agent.maybe_summarize, reply.session_id, str(user["id"]))
    return _envelope(reply)


@router.post("/confirm", response_model=AgentEnvelope, response_model_exclude_none=True)
async def agent_confirm(
    body: AgentConfirmRequest,
    user: dict = Depends(get_current_user),
    agent: AgentService = Depends(get_agent),
):
    try:
        reply = await agent.confirm(user, body)
    except SessionNotFoundError as exc:
        raise _session_not_found() from exc
    except ConfirmationUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except AgentTurnError as exc:
        return _turn_error(exc)
    return _envelope(reply)


# --- Chat history ---------------------------------------------------------------


@router.get("/sessions", response_model=SessionListEnvelope)
async def list_sessions(
    limit: int = Query(default=30, ge=1, le=100),
    user: dict = Depends(get_current_user),
    agent: AgentService = Depends(get_agent),
):
    return SessionListEnvelope(data=SessionListData(sessions=agent.list_sessions(user, limit)))


@router.get(
    "/sessions/{session_id}",
    response_model=SessionDetailEnvelope,
    response_model_exclude_none=True,
)
async def get_session(
    session_id: UUID,
    limit: int = Query(default=100, ge=1, le=500),
    user: dict = Depends(get_current_user),
    agent: AgentService = Depends(get_agent),
):
    try:
        session = agent.get_session(user, session_id, limit)
    except SessionNotFoundError as exc:
        raise _session_not_found() from exc
    return SessionDetailEnvelope(data=SessionDetailData(**session))


@router.patch("/sessions/{session_id}", response_model=EmptyEnvelope)
async def rename_session(
    session_id: UUID,
    body: RenameSessionRequest,
    user: dict = Depends(get_current_user),
    agent: AgentService = Depends(get_agent),
):
    try:
        agent.rename_session(user, session_id, body.title)
    except SessionNotFoundError as exc:
        raise _session_not_found() from exc
    return EmptyEnvelope(message="Chat renamed", data={"title": body.title})


@router.delete("/sessions/{session_id}", response_model=EmptyEnvelope)
async def delete_session(
    session_id: UUID,
    user: dict = Depends(get_current_user),
    agent: AgentService = Depends(get_agent),
):
    try:
        agent.delete_session(user, session_id)
    except SessionNotFoundError as exc:
        raise _session_not_found() from exc
    return EmptyEnvelope(message="Chat deleted")


# --- Long-term memory -----------------------------------------------------------


@router.get("/memory", response_model=MemoryEnvelope)
async def get_memory(
    user: dict = Depends(get_current_user),
    agent: AgentService = Depends(get_agent),
):
    return MemoryEnvelope(data=MemoryData(**agent.get_memory(user)))


@router.delete("/memory/{memory_id}", response_model=EmptyEnvelope)
async def forget_memory(
    memory_id: int,
    user: dict = Depends(get_current_user),
    agent: AgentService = Depends(get_agent),
):
    if not agent.forget_memory(user, memory_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found.")
    return EmptyEnvelope(message="Forgotten")


@router.delete("/memory", response_model=EmptyEnvelope)
async def clear_memory(
    user: dict = Depends(get_current_user),
    agent: AgentService = Depends(get_agent),
):
    agent.clear_memory(user)
    return EmptyEnvelope(message="Memory cleared")


@router.get("/usage", response_model=EmptyEnvelope)
async def get_usage(
    user: dict = Depends(get_current_user),
    agent: AgentService = Depends(get_agent),
):
    """The rider's own usage against their limits (e.g. to show messages left today)."""
    return EmptyEnvelope(data=agent.get_usage(user))


# --- Feedback -------------------------------------------------------------------------


@router.post("/feedback", response_model=EmptyEnvelope)
async def submit_feedback(
    body: FeedbackRequest,
    user: dict = Depends(get_current_user),
    agent: AgentService = Depends(get_agent),
):
    """👍/👎 on one assistant reply, identified by the reply's `turn_id`."""
    try:
        data = agent.submit_feedback(user, body.turn_id, body.rating, body.reason, body.comment)
    except TurnNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Reply not found.") from exc
    message = "Feedback removed" if body.rating == "none" else "Thanks for the feedback"
    return EmptyEnvelope(message=message, data=data)


# --- Helpers ------------------------------------------------------------------------


def _envelope(reply: AgentReply) -> AgentEnvelope:
    return AgentEnvelope(
        message=reply.message,
        data=AgentData(
            session_id=reply.session_id,
            reply=reply.reply,
            finish_reason=reply.finish_reason,  # type: ignore[arg-type]
            pending_action=reply.pending_action,  # type: ignore[arg-type]
            citations=reply.citations,  # type: ignore[arg-type]
            ui_actions=reply.ui_actions,
            suggestions=reply.suggestions,
            result=reply.result,
            turn_id=reply.turn_id,
        ),
    )


def _turn_error(exc: AgentTurnError) -> JSONResponse:
    """Error envelope that also carries finish_reason=error, per the contract."""
    message = str(exc)
    data: dict = {
        "session_id": str(exc.session_id) if exc.session_id else None,
        "reply": message,
        "finish_reason": "error",
        "ui_actions": [],
        "suggestions": [],
        # Show a Retry button (resend the same message) when true.
        "retryable": exc.retryable,
    }
    if exc.turn_id:
        data["turn_id"] = exc.turn_id  # lets support find the failed turn's trace
    headers = None
    if exc.retry_after is not None:
        data["retry_after_seconds"] = exc.retry_after
        headers = {"Retry-After": str(exc.retry_after)}
    return JSONResponse(
        status_code=exc.status_code,
        headers=headers,
        content={"status": 0, "message": message, "errors": {"error": message}, "data": data},
    )
