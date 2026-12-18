# Carvaan Agent

An AI assistant and agent backend for a motorcycle touring app. It answers
in-app questions and **plans, edits and books motorcycle trips** on the rider's
behalf — running a tool-calling loop over the rider's own data, with a
**confirm-before-write** safety model so the model never mutates backend data on
its own.

**Python · FastAPI · OpenAI tool calling · SQLite**

> ⚠️ **Project status — active development.** This is a public, recruiter-facing
> extract of an in-progress production project. The engine (agent loop, tools,
> safety, memory, limits, tracing, tests) is built and working. Some content is
> still being authored, so a few folders look sparse on purpose — the help
> **knowledge base** (`knowledge/`) and the extended **docs** are being written
> as the app's features firm up. Backend URLs and deployment specifics have been
> replaced with placeholders for this public copy.

---

## What it does

The mobile client talks to two endpoints (API contract:
[`docs/carvaan_agent_api.md`](docs/carvaan_agent_api.md)):

- `POST /ai/agent/chat` — answers help questions and plans/edits trips using the
  rider's own data, via a tool-calling loop.
- `POST /ai/agent/confirm` — executes a write (create / edit / join / bookmark a
  trip) that the rider explicitly confirmed.

It runs in **two modes** from the same codebase:

| Mode | What it can do |
|---|---|
| **Assistant** | Answers app/touring questions grounded in help articles; suggests quick replies; remembers rider preferences. |
| **Agent** | Everything above **plus** reading the rider's trips/friends/profile and planning, editing, joining and bookmarking trips end to end. |

---

## Features

### 🤖 Agentic trip planning
- **Tool-calling loop** with a bounded number of tool rounds per turn.
- Builds a **trip draft** across multiple turns — asks only for what's still
  missing (`finish_reason: awaiting_input` lists the gaps).
- Reads the rider's **own data** (profile, existing trips, trip conditions,
  friends) so plans are personal, not generic.
- Real **Google Places / Routes** lookups and **Open-Meteo** weather for routing
  and conditions.

### 🔒 Confirm-before-write safety model
- The model can read and draft, but a write happens only on an **explicit,
  server-verified confirmation**.
- When a draft is complete the agent *proposes* the action
  (`awaiting_confirmation` + a **single-use, expiring `confirm_token`**). The
  exact backend request body is stored **server-side** — never rebuilt by the
  model at write time.
- The **Confirm card summary is built in code** from that stored request, so
  what the rider approves always matches what is sent — a prompt-injected trip
  name or a model mistake can't misdescribe the action.

### 🛡️ Deterministic rider-safety checks
Run in code on every draft change (so they hold regardless of what the model
says), and surfaced as warnings the model must explain:
- too much riding distance in one day,
- riding in the dark,
- roads typically closed in that season,
- severe forecast weather.

Route distance, riding time and weather are **computed in code, not by the
model** — keeping them correct (no stale forecast) and feeding the safety checks.

### 🧠 Long-term rider memory
- **Facts** the rider states (e.g. "I don't ride at night") saved via
  `remember_fact` / removed via `forget_memory`.
- A **trip log** written by code whenever a proposed trip is confirmed, from
  which patterns (usual start point, usual time, regular riding friends, recent
  destinations, favourite vibes) are **derived — never invented by the model**.
- Memory persists across chat sessions.

### 🌐 Language matching
Detects the language the rider wrote in and restates it to the model, so replies
reliably match the rider's language instead of drifting back to English.

### ⚙️ Reliability & operations
- **LLM provider failover** — primary provider (OpenAI) falls over to a
  secondary (DeepSeek) on outage / rate-limit, with a short cooldown on a failed
  provider.
- **Rate & cost limits** in rolling windows — messages/minute, messages/day and
  tokens/day per rider, plus a **global tokens/day kill switch** for total spend.
  Counts survive restarts (SQLite).
- **Observability** — per-request tracing with configurable retention and
  optional **Sentry** error tracking.

### ✅ Quality
- **Eval harness** (`evals/`) with scenarios and a committed baseline.
- **Rider feedback** (👍/👎) tied to the turn's trace; `scripts/export_feedback.py`
  turns 👎 turns into candidate eval scenarios.
- **Full test suite** that mocks every external service (no real API calls).
- A small **local test UI** (`test-ui/`) for manual exploration.

---

## Agent tool catalogue

| Tool | Purpose |
|---|---|
| `rag_search` | Search help/knowledge articles (assistant mode) |
| `get_my_profile`, `list_my_trips`, `get_trip_details`, `get_trip_conditions`, `list_friends` | Read the rider's own data |
| `search_places`, `get_route`, `get_weather` | Maps, routing and weather |
| `update_trip_draft`, `start_trip_edit`, `discard_trip_draft` | Manage the in-progress trip draft |
| `propose_action` | Propose a write (create/edit/join/bookmark) → confirm flow |
| `suggest_replies` | Offer the rider quick-reply chips |
| `remember_fact`, `forget_memory` | Manage long-term rider memory |

---

## Code layout

| Path | What |
|---|---|
| `app/agent/service.py` | Tool loop, system prompt, confirm handling |
| `app/agent/tools.py` | Tool definitions + execution, per-mode tool sets |
| `app/agent/drafts.py` | Trip draft validation and the create-trip body |
| `app/agent/enrichment.py` | Route + weather filled in code (not by the model) |
| `app/agent/safety.py` | Deterministic rider-safety checks |
| `app/agent/summaries.py` | Confirm-card summaries built from the stored request |
| `app/agent/memory.py` | Long-term rider memory (facts + trip log) |
| `app/agent/limits.py` | Rate limits and token/cost caps |
| `app/agent/language.py` | Reply-language detection |
| `app/agent/feedback.py` | 👍/👎 feedback tied to traces |
| `app/agent/store.py` | Session state + confirm tokens (SQLite) |
| `app/services/laravel.py` | Backend API client |
| `app/services/geo.py` | Google Places/Routes, Open-Meteo weather |
| `app/services/knowledge.py` | Search over `knowledge/*.md` help articles |
| `app/observability.py` | Request tracing |
| `evals/` | Eval harness and scenarios |
| `tests/` | Test suite (mocks all external services) |
| `test-ui/` | A small local UI for manual testing |

---

## Running it locally

```bash
python -m venv .venv
# Windows:
#   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
./.venv/bin/python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set at least `OPENAI_API_KEY` and
`GOOGLE_MAPS_API_KEY` (enable **Places API (New)** and **Routes API** on the
Google key). Leave `LARAVEL_BASE_URL` blank to run in dev mode without auth.

```bash
# Run the API
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# Run the tests (no real services are called)
python -m pytest -q
```

---

## Tech stack

FastAPI · Pydantic · OpenAI Python SDK · httpx · SQLite · pytest.
See [`requirements.txt`](requirements.txt).

## License

[MIT](LICENSE)
