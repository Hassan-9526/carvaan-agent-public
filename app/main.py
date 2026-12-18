import logging
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agent.limits import RateLimitExceeded
from app.agent.service import AgentService
from app.config import get_settings
from app.dependencies import get_current_user, get_laravel_client
from app.observability import configure_logging, init_sentry, request_id_var
from app.routers.agent import router as agent_router
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.conversations import (
    ConversationDetail,
    ConversationSummary,
    UpdateConversationRequest,
)
from app.schemas.tours import TourPlanRequest, TourPlanResponse
from app.services.conversations import ConversationAccessError, ConversationStore
from app.services.llm import LLMConfigurationError, LLMService, LLMServiceError
from app.services.tour_planner import TourPlanFormatError, TourPlannerService


settings = get_settings()
APP_VERSION = "0.3.0"

configure_logging(settings.log_level, settings.resolved_log_format)
logger = logging.getLogger(__name__)
if init_sentry(
    settings.sentry_dsn.get_secret_value().strip() if settings.sentry_dsn else None,
    settings.environment,
    settings.sentry_traces_sample_rate,
    release=f"{settings.service_name}@{APP_VERSION}",
):
    logger.info("Sentry error tracking is on.")
llm_service = LLMService(settings)
conversation_store = ConversationStore(settings.database_path)
tour_planner = TourPlannerService(llm_service)
agent_service = AgentService.from_settings(
    settings,
    llm=llm_service,
    laravel=get_laravel_client(),
    conversations=conversation_store,
)

if not settings.laravel_base_url:
    logger.warning("LARAVEL_BASE_URL is not set: running WITHOUT authentication (dev mode).")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    await app.state.agent.aclose()
    await get_laravel_client().aclose()
    await llm_service.aclose()


app = FastAPI(
    title=settings.app_name,
    version=APP_VERSION,
    description="Agentic AI backend for the Carvaan motorcycle touring app.",
    lifespan=lifespan,
    # API docs are public by default only outside production.
    docs_url="/docs" if settings.docs_enabled else None,
    redoc_url="/redoc" if settings.docs_enabled else None,
    openapi_url="/openapi.json" if settings.docs_enabled else None,
)
app.state.agent = agent_service
app.include_router(agent_router)

_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{8,64}$")


@app.middleware("http")
async def _request_id(request: Request, call_next):
    """Tag every log line and trace of a request with one id, echoed back in
    X-Request-ID so a client bug report can be matched to server logs."""
    incoming = request.headers.get("x-request-id", "")
    request_id = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex
    token = request_id_var.set(request_id)
    try:
        response = await call_next(request)
    finally:
        request_id_var.reset(token)
    response.headers["X-Request-ID"] = request_id
    return response

_cors_origins = [o.strip() for o in settings.cors_allowed_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    # Credentials (Authorization header) require explicit origins — not wildcard.
    allow_credentials=(_cors_origins != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Error envelopes for the Flutter-facing /ai routes ------------------------
# Flutter reads `response.data['errors']['error']`, so /ai/* errors use the app's
# {"status": 0, "message": ..., "errors": {"error": ...}} shape. Other routes keep
# FastAPI's default {"detail": ...}.


def _is_ai_route(request: Request) -> bool:
    return request.url.path.startswith("/ai/")


def _error_envelope(status_code: int, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"status": 0, "message": message, "errors": {"error": message}},
        headers=headers,
    )


@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: StarletteHTTPException) -> Response:
    if not _is_ai_route(request):
        return await http_exception_handler(request, exc)
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return _error_envelope(exc.status_code, message, getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError) -> Response:
    if not _is_ai_route(request):
        return await request_validation_exception_handler(request, exc)
    errors = exc.errors()
    if errors:
        first = errors[0]
        location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        detail = f"{location}: {first.get('msg')}" if location else str(first.get("msg"))
    else:
        detail = "Invalid request."
    return JSONResponse(
        status_code=422,
        content={"status": 0, "message": "Validation failed", "errors": {"error": detail}},
    )


class HealthResponse(BaseModel):
    status: str
    service: str


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health() -> HealthResponse:
    return HealthResponse(status="ok", service=settings.service_name)


# --- Phase 2 endpoints (kept for the test UI; Flutter uses /ai/agent/*) -------
# Registered only when LEGACY_ENDPOINTS_ENABLED (default: everywhere except
# production), so production has no LLM endpoints outside the agent's limits.
legacy_router = APIRouter()


def _enforce_message_limit(user_id: str) -> None:
    try:
        app.state.agent.check_message_limit(user_id)
    except RateLimitExceeded as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc



@legacy_router.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(
    request: ChatRequest,
    current_user: dict = Depends(get_current_user),
) -> ChatResponse:
    user_id: str = current_user["id"]
    _enforce_message_limit(user_id)
    try:
        conversation_id = conversation_store.resolve_conversation_id(request.conversation_id, user_id)
    except ConversationAccessError as exc:
        raise _conversation_not_found() from exc
    previous_messages = conversation_store.get_recent_messages(
        conversation_id,
        user_id,
        settings.chat_history_limit,
    )
    messages = [*previous_messages, {"role": "user", "content": request.message}]

    try:
        response = await llm_service.generate_response(messages)
    except LLMConfigurationError as exc:
        raise _llm_configuration_exception(exc) from exc
    except LLMServiceError as exc:
        raise _llm_service_exception(exc) from exc

    conversation_store.add_message(conversation_id, "user", request.message)
    conversation_store.add_message(conversation_id, "assistant", response)

    return ChatResponse(conversation_id=conversation_id, response=response)


@legacy_router.post("/tours/plan", response_model=TourPlanResponse, tags=["Tours"])
async def plan_tour(
    request: TourPlanRequest,
    current_user: dict = Depends(get_current_user),
) -> TourPlanResponse:
    _enforce_message_limit(current_user["id"])
    try:
        return await tour_planner.create_plan(request)
    except LLMConfigurationError as exc:
        raise _llm_configuration_exception(exc) from exc
    except LLMServiceError as exc:
        raise _llm_service_exception(exc) from exc
    except TourPlanFormatError as exc:
        logger.warning("Tour planner returned invalid output: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Tour planner returned an invalid response.",
        ) from exc


@legacy_router.get(
    "/conversations",
    response_model=list[ConversationSummary],
    tags=["Conversations"],
)
async def list_conversations(
    current_user: dict = Depends(get_current_user),
) -> list[ConversationSummary]:
    return conversation_store.list_conversations(current_user["id"])


@legacy_router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetail,
    tags=["Conversations"],
)
async def get_conversation(
    conversation_id: UUID,
    current_user: dict = Depends(get_current_user),
) -> ConversationDetail:
    conversation = conversation_store.get_conversation(conversation_id, current_user["id"])
    if conversation is None:
        raise _conversation_not_found()

    return conversation


@legacy_router.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationDetail,
    tags=["Conversations"],
)
async def update_conversation(
    conversation_id: UUID,
    request: UpdateConversationRequest,
    current_user: dict = Depends(get_current_user),
) -> ConversationDetail:
    updated = conversation_store.update_title(conversation_id, request.title, current_user["id"])
    if not updated:
        raise _conversation_not_found()

    conversation = conversation_store.get_conversation(conversation_id, current_user["id"])
    if conversation is None:
        raise _conversation_not_found()

    return conversation


@legacy_router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Conversations"],
)
async def delete_conversation(
    conversation_id: UUID,
    current_user: dict = Depends(get_current_user),
) -> Response:
    deleted = conversation_store.delete_conversation(conversation_id, current_user["id"])
    if not deleted:
        raise _conversation_not_found()

    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _llm_configuration_exception(exc: LLMConfigurationError) -> HTTPException:
    logger.warning("LLM service is not configured: %s", exc)
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="LLM service is not configured.",
    )


def _llm_service_exception(exc: LLMServiceError) -> HTTPException:
    logger.warning("LLM service request failed: %s", exc)
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail="The AI service is unavailable right now. Please try again.",
    )


def _conversation_not_found() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Conversation not found.",
    )


if settings.legacy_enabled:
    app.include_router(legacy_router)
else:
    logger.info("Phase 2 endpoints (/chat, /tours/plan, /conversations) are disabled.")
