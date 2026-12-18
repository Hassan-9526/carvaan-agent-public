import hashlib
import logging
import time
from collections import deque
from functools import lru_cache

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings, get_settings
from app.services.laravel import LaravelAuthError, LaravelClient, LaravelError

logger = logging.getLogger(__name__)

_security = HTTPBearer(auto_error=False)

_DEV_USER: dict = {"id": "dev-user", "token": None, "profile": {}}

# sha256(token) -> (expires_at_monotonic, user). Avoids a Laravel round-trip
# on every request; tokens are never stored in plain text.
_auth_cache: dict[str, tuple[float, dict]] = {}
# sha256(token) -> expires_at_monotonic for tokens Laravel rejected, so the same
# bad token can't make us call Laravel again and again.
_rejected_tokens: dict[str, float] = {}
# Recent failed checks per client IP and overall (monotonic timestamps).
_ip_failures: dict[str, deque[float]] = {}
_global_failures: deque[float] = deque()
_MAX_ENTRIES = 5000
_IP_WINDOW_SECONDS = 600
_GLOBAL_WINDOW_SECONDS = 60


@lru_cache
def get_laravel_client() -> LaravelClient:
    return LaravelClient.from_settings(get_settings())


def _client_ip(request: Request) -> str:
    # On Railway, uvicorn runs with --proxy-headers so request.client is the rider's IP.
    client = getattr(request, "client", None)
    return getattr(client, "host", None) or "unknown"


def _prune(window: deque[float], now: float, seconds: float) -> None:
    while window and window[0] <= now - seconds:
        window.popleft()


def _too_many_failures(ip: str, settings: Settings, now: float) -> int | None:
    """Seconds to wait if this IP (or everyone) failed auth too often, else None."""
    _prune(_global_failures, now, _GLOBAL_WINDOW_SECONDS)
    if len(_global_failures) >= settings.auth_failures_global_per_minute:
        return int(_global_failures[0] + _GLOBAL_WINDOW_SECONDS - now) + 1
    window = _ip_failures.get(ip)
    if window is not None:
        _prune(window, now, _IP_WINDOW_SECONDS)
        if len(window) >= settings.auth_failures_per_ip:
            return int(window[0] + _IP_WINDOW_SECONDS - now) + 1
    return None


def _record_failure(ip: str, now: float) -> None:
    _global_failures.append(now)
    if len(_ip_failures) >= _MAX_ENTRIES and ip not in _ip_failures:
        _ip_failures.clear()
    _ip_failures.setdefault(ip, deque()).append(now)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_security),
    settings: Settings = Depends(get_settings),
    laravel: LaravelClient = Depends(get_laravel_client),
) -> dict:
    """Validate the Flutter bearer token against Laravel and return the rider.

    Without LARAVEL_BASE_URL (local development) a placeholder dev user is
    returned. In production a missing LARAVEL_BASE_URL is a hard error, so a
    misconfigured deploy can never silently run without authentication.

    Abuse protection: valid tokens are cached for AUTH_CACHE_SECONDS, rejected
    tokens for AUTH_NEGATIVE_CACHE_SECONDS, and repeated failures from one IP
    (or a flood overall) are refused without calling Laravel.
    """
    if not settings.laravel_base_url:
        if settings.is_production:
            logger.error("LARAVEL_BASE_URL is not set in production; refusing requests.")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication is not configured.",
            )
        return dict(_DEV_USER)

    if credentials is None:
        raise _unauthorized("Authorization token required.")

    token = credentials.credentials
    cache_key = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = time.monotonic()
    cached = _auth_cache.get(cache_key)
    if cached and cached[0] > now:
        return cached[1]

    ip = _client_ip(request)
    rejected_until = _rejected_tokens.get(cache_key)
    if rejected_until and rejected_until > now:
        _record_failure(ip, now)
        raise _unauthorized("Invalid or expired token.")

    wait = _too_many_failures(ip, settings, now)
    if wait is not None:
        logger.warning("Refusing auth check for %s: too many recent failures.", ip)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed sign-in attempts. Please try again later.",
            headers={"Retry-After": str(wait)},
        )

    try:
        user = await laravel.get_authenticated_user(token)
    except LaravelAuthError as exc:
        _auth_cache.pop(cache_key, None)
        if len(_rejected_tokens) >= _MAX_ENTRIES:
            _rejected_tokens.clear()
        _rejected_tokens[cache_key] = now + settings.auth_negative_cache_seconds
        _record_failure(ip, now)
        raise _unauthorized(str(exc)) from exc
    except LaravelError as exc:
        logger.warning("Auth check against Laravel failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not verify your session right now. Please try again.",
        ) from exc

    if len(_auth_cache) >= _MAX_ENTRIES:
        for key in [k for k, (expires, _) in _auth_cache.items() if expires <= now]:
            _auth_cache.pop(key, None)
        if len(_auth_cache) >= _MAX_ENTRIES:
            _auth_cache.clear()
    _rejected_tokens.pop(cache_key, None)
    _auth_cache[cache_key] = (now + settings.auth_cache_seconds, user)
    return user


def reset_auth_state() -> None:
    """Clear all auth caches and counters (tests)."""
    _auth_cache.clear()
    _rejected_tokens.clear()
    _ip_failures.clear()
    _global_failures.clear()
