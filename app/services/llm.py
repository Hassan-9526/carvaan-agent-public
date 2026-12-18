import logging
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
)

from app.config import Settings

logger = logging.getLogger(__name__)

ChatMessage = dict[str, Any]

CARVAAN_SYSTEM_PROMPT = (
    "You are Carvaan Agent, a practical motorcycle touring assistant for Pakistan. "
    "Prioritize rider safety, realistic daily distances, road conditions, fuel planning, "
    "weather awareness, bike limitations, local context, and clear tradeoffs."
)

_LABELS = {"openai": "OpenAI", "deepseek": "DeepSeek"}
# After a provider fails with a transient error, skip it for this long when a
# fallback is available (circuit breaker), so every call doesn't wait on it.
COOLDOWN_SECONDS = 60.0


class LLMConfigurationError(Exception):
    pass


class LLMServiceError(Exception):
    def __init__(self, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class LLMService:
    """Chat-completions client for OpenAI or DeepSeek (OpenAI-compatible API).

    Resilience: the SDK retries transient errors (connection, timeout, 429, 5xx)
    with backoff; if the primary provider still fails, the call is retried once
    on LLM_FALLBACK_PROVIDER. Requests the provider rejects as invalid are not
    retried — another provider would reject them too.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._clients: dict[str, AsyncOpenAI] = {}
        self._cooldown_until: dict[str, float] = {}

    @property
    def provider_label(self) -> str:
        return _LABELS[self._settings.llm_provider]

    @property
    def model(self) -> str:
        return self._model(self._settings.llm_provider)

    def _model(self, provider: str) -> str:
        if provider == "openai":
            return self._settings.openai_model
        return self._settings.deepseek_model

    def _credentials(self, provider: str) -> tuple[str, str | None] | None:
        settings = self._settings
        if provider == "openai":
            key, base_url = settings.openai_api_key, settings.openai_base_url
        else:
            key, base_url = settings.deepseek_api_key, settings.deepseek_base_url
        if key is None or not key.get_secret_value().strip():
            return None
        return key.get_secret_value().strip(), (base_url or None)

    def _providers(self) -> list[str]:
        """Providers to try, in order, that have a key configured."""
        primary = self._settings.llm_provider
        order = [primary]
        fallback = self._settings.llm_fallback_provider
        if fallback and fallback != primary:
            order.append(fallback)
        available = [p for p in order if self._credentials(p) is not None]
        if not available:
            env_name = "OPENAI_API_KEY" if primary == "openai" else "DEEPSEEK_API_KEY"
            raise LLMConfigurationError(f"{env_name} is missing.")
        if available[0] != primary:
            logger.warning("%s has no API key; using fallback %s.", _LABELS[primary], _LABELS[available[0]])
        # Providers in cooldown go last (still tried if everything else fails).
        now = time.monotonic()
        return sorted(available, key=lambda p: self._cooldown_until.get(p, 0.0) > now)

    def _client(self, provider: str) -> AsyncOpenAI:
        client = self._clients.get(provider)
        if client is None:
            credentials = self._credentials(provider)
            if credentials is None:
                raise LLMConfigurationError(f"No API key for {_LABELS[provider]}.")
            api_key, base_url = credentials
            client = AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=self._settings.llm_timeout_seconds,
                max_retries=self._settings.llm_max_retries,
            )
            self._clients[provider] = client
        return client

    @property
    def client(self) -> AsyncOpenAI:
        return self._client(self._providers()[0])

    async def generate_response(
        self,
        messages: list[ChatMessage],
        system_prompt: str = CARVAAN_SYSTEM_PROMPT,
    ) -> str:
        message = await self.complete([{"role": "system", "content": system_prompt}, *messages])
        if not message.content:
            raise LLMServiceError(f"{self.provider_label} returned an empty response.")
        return message.content

    async def complete(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        usage: dict[str, int] | None = None,
    ) -> Any:
        """Run one chat completion and return the assistant message object.

        If `usage` is given, the call's prompt/completion token counts are added
        to it (used for per-rider limits and cost tracking).
        """
        kwargs: dict[str, Any] = {"messages": messages}
        if self._settings.llm_temperature is not None:
            kwargs["temperature"] = self._settings.llm_temperature
        if self._settings.llm_max_tokens is not None:
            # `max_tokens` (not max_completion_tokens): DeepSeek only accepts this one.
            kwargs["max_tokens"] = self._settings.llm_max_tokens
        if tools:
            kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = tool_choice

        last_error: LLMServiceError | None = None
        providers = self._providers()
        for index, provider in enumerate(providers):
            label = _LABELS[provider]
            try:
                completion = await self._client(provider).chat.completions.create(
                    model=self._model(provider), **kwargs
                )
            except (AuthenticationError, PermissionDeniedError) as exc:
                logger.error("%s rejected the API key: %s", label, exc)
                last_error = LLMServiceError(f"{label} authentication failed.", retryable=False)
                continue
            except RateLimitError as exc:
                logger.warning("%s rate limit / quota reached: %s", label, exc)
                last_error = LLMServiceError(f"{label} rate limit reached.")
                self._cool_down(provider, providers)
                continue
            except (APIConnectionError, APITimeoutError) as exc:
                logger.warning("%s unreachable: %r", label, exc)
                last_error = LLMServiceError(f"Could not reach {label}.")
                self._cool_down(provider, providers)
                continue
            except BadRequestError as exc:
                # Our request was invalid (e.g. too long) — failover won't help.
                logger.error("%s rejected the request: %s", label, exc)
                raise LLMServiceError(f"{label} rejected the request: {exc.message}", retryable=False) from exc
            except APIError as exc:
                logger.warning("%s API error: %s", label, exc)
                last_error = LLMServiceError(f"{label} API returned an error.")
                self._cool_down(provider, providers)
                continue

            if not completion.choices:
                last_error = LLMServiceError(f"{label} returned no choices.")
                continue
            self._cooldown_until.pop(provider, None)
            choice = completion.choices[0]
            if getattr(choice, "finish_reason", None) == "length":
                # A cut-off tool call arrives as invalid JSON; the tool loop reports
                # that back to the model, which retries. Logged so it shows in traces.
                logger.warning("%s hit max_tokens=%s; the completion was cut off.", label, kwargs.get("max_tokens"))
                if usage is not None:
                    usage["truncated_calls"] = usage.get("truncated_calls", 0) + 1
            if index > 0:
                logger.warning("Primary LLM failed; answered by fallback %s.", label)
                if usage is not None:
                    usage["fallback_calls"] = usage.get("fallback_calls", 0) + 1
            if usage is not None and completion.usage is not None:
                usage["prompt_tokens"] = usage.get("prompt_tokens", 0) + (completion.usage.prompt_tokens or 0)
                usage["completion_tokens"] = usage.get("completion_tokens", 0) + (
                    completion.usage.completion_tokens or 0
                )
                details = getattr(completion.usage, "prompt_tokens_details", None)
                cached = getattr(details, "cached_tokens", 0) or 0
                if cached:
                    usage["cached_tokens"] = usage.get("cached_tokens", 0) + cached
            return choice.message

        assert last_error is not None
        raise last_error

    def _cool_down(self, provider: str, providers: list[str]) -> None:
        if len(providers) > 1:
            self._cooldown_until[provider] = time.monotonic() + COOLDOWN_SECONDS

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.close()
        self._clients.clear()
