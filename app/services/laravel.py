"""Client for the existing Carvaan (Marshal) Laravel API.

Every call is made with the rider's own bearer token, so the agent can only
see and do what the rider could already do in the app.
"""

from typing import Any

import httpx

from app.config import Settings


class LaravelError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LaravelAuthError(LaravelError):
    """The token is missing, invalid or expired."""


class LaravelAPIError(LaravelError):
    """Laravel answered with an error envelope or an HTTP error status."""

    @property
    def is_client_error(self) -> bool:
        """True for validation-style errors (nothing was written)."""
        return self.status_code is None or self.status_code < 500


class LaravelClient:
    def __init__(
        self,
        base_url: str | None,
        timeout: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = (base_url or "").rstrip("/")
        self._client = httpx.AsyncClient(
            timeout=timeout,
            transport=transport,
            headers={"Accept": "application/json"},
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "LaravelClient":
        return cls(settings.laravel_base_url, settings.laravel_timeout_seconds)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def request(
        self,
        method: str,
        path: str,
        token: str | None,
        *,
        json: Any = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Call Laravel and return the envelope's `data` (or the whole body)."""
        if not self._base_url:
            raise LaravelError("The Carvaan backend is not configured (LARAVEL_BASE_URL).")
        if not token:
            raise LaravelAuthError("Not signed in.", 401)

        try:
            response = await self._client.request(
                method,
                f"{self._base_url}/{path.lstrip('/')}",
                headers={"Authorization": f"Bearer {token}"},
                json=json,
                params=params,
            )
        except httpx.TimeoutException as exc:
            raise LaravelError("The Carvaan backend timed out.") from exc
        except httpx.HTTPError as exc:
            raise LaravelError("Cannot reach the Carvaan backend.") from exc

        if response.status_code == 401:
            raise LaravelAuthError("Invalid or expired token.", 401)

        try:
            body = response.json()
        except ValueError:
            body = None

        # The app envelope's `status` is the HTTP status code (200 ok, 4xx/5xx
        # error); it always matches the HTTP line, so is_error already catches
        # failures. This is a belt-and-braces check for the same thing.
        status_field = body.get("status") if isinstance(body, dict) else None
        try:
            status_int = int(status_field) if status_field is not None else None
        except (TypeError, ValueError):
            status_int = None
        envelope_failed = status_int is not None and status_int >= 400
        if response.is_error or envelope_failed:
            message = _error_message(body) or f"Carvaan backend returned {response.status_code}."
            raise LaravelAPIError(message, response.status_code)
        if body is None:
            raise LaravelError("The Carvaan backend returned invalid JSON.", response.status_code)

        if isinstance(body, dict) and "data" in body:
            return body["data"]
        return body

    # --- Auth -------------------------------------------------------------

    async def get_authenticated_user(self, token: str) -> dict:
        """Validate the token via GET my-profile and return the rider identity.

        Raises LaravelAuthError for a bad token, LaravelError if Laravel is
        unreachable or misbehaving.
        """
        try:
            data = await self.request("GET", "my-profile", token)
        except LaravelAPIError as exc:
            if exc.status_code in (401, 403):
                raise LaravelAuthError("Invalid or expired token.", exc.status_code) from exc
            raise

        user_id = _extract_user_id(data)
        if not user_id:
            raise LaravelError("Could not read the user id from the Laravel profile response.")
        return {"id": user_id, "token": token, "profile": data if isinstance(data, dict) else {}}

    # --- Endpoints used by the agent (see docs/carvaan_agent_api.md §5) ----

    async def get_my_profile(self, token: str | None) -> Any:
        return await self.request("GET", "my-profile", token)

    async def home(self, token: str | None, latitude: float, longitude: float) -> Any:
        # latitude/longitude are validated `numeric`; send real numbers.
        return await self.request(
            "POST",
            "home",
            token,
            json={"latitude": latitude, "longitude": longitude},
        )

    async def trip_details(self, token: str | None, trip_id: int) -> Any:
        return await self.request("GET", "trip-details", token, params={"trip_id": trip_id})

    async def trip_conditions(self, token: str | None) -> Any:
        return await self.request("POST", "get-trip-conditions", token, json={})

    async def friends(self, token: str | None) -> Any:
        return await self.request("GET", "my-friends-list", token)

    async def create_trip(self, token: str | None, payload: dict) -> Any:
        return await self.request("POST", "create-trip", token, json=payload)

    async def edit_trip(self, token: str | None, trip_id: int, payload: dict) -> Any:
        return await self.request("POST", f"edit-trip/{trip_id}", token, json=payload)

    async def join_trip(self, token: str | None, trip_id: int) -> Any:
        return await self.request("POST", "join-trip", token, json={"trip_id": trip_id})

    async def toggle_bookmark(self, token: str | None, trip_id: int) -> Any:
        # Laravel expects {type: trip|post, type_id}. Response carries no state;
        # the new bookmark state is read back via trip-details.is_bookmarked.
        return await self.request(
            "POST", "toggle-bookmark", token, json={"type": "trip", "type_id": trip_id}
        )


def _error_message(body: object) -> str | None:
    """Read Laravel's error text from either the app envelope or Laravel defaults."""
    if not isinstance(body, dict):
        return None
    errors = body.get("errors")
    if isinstance(errors, dict):
        error = errors.get("error")
        if isinstance(error, str) and error:
            return error
        # Laravel's default validation shape: {"errors": {"field": ["message"]}}
        for value in errors.values():
            if isinstance(value, list) and value:
                return str(value[0])
            if isinstance(value, str) and value:
                return value
    message = body.get("message")
    return str(message) if message else None


def _extract_user_id(data: object) -> str | None:
    """Extract the user id from a flat, data-wrapped or user-wrapped response."""
    if not isinstance(data, dict):
        return None
    for container in (data, data.get("data"), data.get("user")):
        if isinstance(container, dict):
            for key in ("id", "user_id"):
                value = container.get(key)
                if value:
                    return str(value)
    return None
