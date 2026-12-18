# Carvaan Agent

An AI assistant and agent backend for a motorcycle touring app. It answers
in-app questions and **plans, edits and books trips** on the rider's behalf
using a tool-calling loop over the app's own data — with a confirm-before-write
safety model so the model never mutates backend data on its own.

Built with **Python · FastAPI · OpenAI tool calling**.

> This is a public, recruiter-facing extract of a production project. Backend
> URLs and deployment specifics have been replaced with placeholders.

## What it does

The mobile client talks to two endpoints (full contract:
[`docs/carvaan_agent_api.md`](docs/carvaan_agent_api.md)):

- `POST /ai/agent/chat` — answers help questions and plans/edits trips with the
  rider's own data, via a tool-calling loop.
- `POST /ai/agent/confirm` — executes a write (create/edit/join/bookmark a trip)
  that the rider explicitly confirmed.

**How a trip gets created — the safety model:**

1. The agent fills a **trip draft** across turns. When input is still needed it
   returns `finish_reason: awaiting_input` and lists what's missing.
2. Once the draft is complete it *proposes* the change
   (`awaiting_confirmation` + a single-use `confirm_token`). The exact backend
   request body is stored server-side — never built by the model at write time.
3. The rider taps Confirm → `/ai/agent/confirm` sends that stored body to the
   backend with the rider's own token. Tokens are single-use and expire.

The model can read and draft, but a write only happens on an explicit,
server-verified confirmation.

## Highlights

- **Tool-calling agent loop** with a bounded number of tool rounds per turn.
- **Provider failover** — primary LLM provider falls over to a secondary on
  outage/rate-limit, with a short cooldown on a failed provider.
- **Grounded answers** — help responses are searched over local knowledge
  articles (`knowledge/*.md`) rather than free-form generation.
- **Real integrations** — Google Places / Routes and Open-Meteo weather for
  trip planning.
- **Safety & limits** — per-user and global rolling rate/token limits, a spend
  kill switch, single-use confirm tokens.
- **Observability** — request tracing with configurable retention, optional
  Sentry error tracking.
- **An eval harness** (`evals/`) and a full test suite that never touches real
  services.

## Code layout

| Path | What |
|---|---|
| `app/agent/service.py` | Tool loop, system prompt, confirm handling |
| `app/agent/tools.py` | Tool definitions + execution |
| `app/agent/drafts.py` | Trip draft validation and the create-trip body |
| `app/agent/store.py` | Session state + confirm tokens (SQLite) |
| `app/services/laravel.py` | Backend API client |
| `app/services/geo.py` | Google Places/Routes, Open-Meteo weather |
| `app/services/knowledge.py` | Search over `knowledge/*.md` help articles |
| `evals/` | Eval harness and scenarios |
| `tests/` | Test suite (mocks all external services) |
| `test-ui/` | A small local UI for manual testing |

## Running it locally

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\python.exe -m pip install -r requirements.txt
./.venv/bin/python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set at least `OPENAI_API_KEY` and
`GOOGLE_MAPS_API_KEY` (enable **Places API (New)** and **Routes API** on the
Google key). Leave `LARAVEL_BASE_URL` blank to run in dev mode without auth.

```bash
# Run the API
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# Run the tests (no real services called)
python -m pytest -q
```

## Tech

FastAPI · Pydantic · OpenAI Python SDK · httpx · SQLite · pytest.
See [`requirements.txt`](requirements.txt).

## License

[MIT](LICENSE)
