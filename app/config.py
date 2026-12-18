from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    service_name: str = "carvaan-agent"
    app_name: str = "Carvaan Agent"
    environment: str = "development"
    log_level: str = "INFO"
    # "json" = one JSON object per line (for the hosting log explorer); "auto"
    # means json in production, readable text elsewhere.
    log_format: Literal["auto", "text", "json"] = "auto"

    # Observability. Per-turn traces are kept this long in SQLite.
    trace_retention_days: int = Field(default=30, ge=1)
    # Error tracking (optional). Performance tracing is off unless a rate is set.
    sentry_dsn: SecretStr | None = None
    sentry_traces_sample_rate: float = Field(default=0.0, ge=0, le=1)

    # LLM — both providers go through the OpenAI-compatible SDK.
    llm_provider: Literal["openai", "deepseek"] = "openai"
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_model: str = "gpt-4.1-mini"
    deepseek_api_key: SecretStr | None = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    # Used automatically when the primary provider is down, rate-limited or
    # misconfigured. "" disables failover.
    llm_fallback_provider: Literal["", "openai", "deepseek"] = ""
    # Per request; the SDK retries transient errors with backoff before failover.
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2
    # Sampling. Low temperature keeps tool choice consistent (and evals
    # reproducible) while replies still read naturally. Set to an empty value
    # to omit the parameter (some reasoning models reject it).
    llm_temperature: float | None = Field(default=0.3, ge=0, le=2)
    # Per completion. Replies are 1-4 sentences, but tool-call arguments must
    # never be cut off, so this is generous. Empty value = provider default.
    llm_max_tokens: int | None = Field(default=1024, ge=64)

    # Google Maps Platform key used for place search and routes.
    google_maps_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "GOOGLE_MAPS_API_KEY",
            "GOOGLE_PLACES_API_KEY",
            "PLACES_API_KEY",
            "GOOGLE_API_KEY",
        ),
    )
    external_timeout_seconds: float = 10.0

    database_path: str = "data/carvaan-agent.db"
    chat_history_limit: int = 12
    knowledge_dir: str = "knowledge"

    laravel_base_url: str | None = None
    laravel_timeout_seconds: float = 15.0
    auth_cache_seconds: int = 120

    # Agent behaviour.
    agent_max_tool_rounds: int = 8
    # Hard limit for one chat turn (all LLM + tool calls), so riders never wait forever.
    agent_turn_timeout_seconds: float = 90.0
    # A rider's messages are processed one at a time; a second message waits
    # this long for the first to finish, then gets 409 "still working".
    turn_lock_wait_seconds: float = 30.0
    confirm_token_ttl_seconds: int = 900
    # Pakistan Standard Time (UTC+5, no daylight saving). Used to resolve
    # "today", "this Saturday" etc. in the rider's local time.
    local_utc_offset_hours: float = 5.0

    # Usage limits (rolling windows). Tokens = prompt + completion tokens of
    # every LLM call, including background summaries.
    rate_limit_enabled: bool = True
    user_messages_per_minute: int = 8
    user_messages_per_day: int = 150
    user_tokens_per_day: int = 1_000_000
    # Kill switch for total spend across all riders.
    global_tokens_per_day: int = 50_000_000

    # Exposure. None = on everywhere except ENVIRONMENT=production.
    legacy_endpoints_enabled: bool | None = None  # Phase 2 /chat, /tours/plan, /conversations
    api_docs_enabled: bool | None = None  # /docs, /redoc, /openapi.json

    # Auth abuse protection (failed token checks never hit Laravel repeatedly).
    auth_negative_cache_seconds: int = 60
    auth_failures_per_ip: int = 20  # per 10 minutes
    auth_failures_global_per_minute: int = 300

    # Comma-separated list of allowed CORS origins, or "*" for all.
    # Flutter mobile ignores CORS; Flutter Web needs the exact origin.
    cors_allowed_origins: str = "*"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("llm_temperature", "llm_max_tokens", mode="before")
    @classmethod
    def _blank_means_omit(cls, value):
        if isinstance(value, str) and value.strip().lower() in ("", "none", "null"):
            return None
        return value

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() == "production"

    @property
    def resolved_log_format(self) -> str:
        if self.log_format != "auto":
            return self.log_format
        return "json" if self.is_production else "text"

    @property
    def legacy_enabled(self) -> bool:
        if self.legacy_endpoints_enabled is not None:
            return self.legacy_endpoints_enabled
        return not self.is_production

    @property
    def docs_enabled(self) -> bool:
        if self.api_docs_enabled is not None:
            return self.api_docs_enabled
        return not self.is_production


@lru_cache
def get_settings() -> Settings:
    return Settings()
