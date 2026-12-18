# Carvaan Agent — test & demo UI

A local browser UI that uses the agent the way the Flutter app will: chat bubbles, tappable suggestion
chips, the trip-draft card, the **Confirm card** with code-built summary and safety warnings,
Confirm/Cancel, 👍/👎 per reply, Retry with the same `message_id`, chat history, memory and usage.
Every reply also shows its `turn_id` and `X-Request-ID` (find the trace with those), and a debug drawer
shows the last raw request/response. Never deployed. The old Phase 2 testers live at `/legacy`.

## Run it (two terminals, from the repo root)

### A. Demo world — no Laravel needed (recommended)
```powershell
# Terminal 1: the UI + a simulated Carvaan Laravel
.\.venv\Scripts\python.exe -m uvicorn server:app --port 8010 --app-dir test-ui

# Terminal 2: the agent, pointed at the simulated Laravel, with its own demo database
$env:LARAVEL_BASE_URL="http://127.0.0.1:8010/fake-laravel/api"; $env:DATABASE_PATH="data/demo.db"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```
Open <http://127.0.0.1:8010>, click **Use the demo-world token** (`eval-token`) and chat.

The simulated Laravel is the eval fixture world (`evals/fixtures.py`) and enforces the verified Laravel
contract, including what MySQL strict mode would reject: rider Hamza Khan (id 9001) in Islamabad, friends
Ali Raza, Sara Khan and Bilal Ahmed, trips "Naran Weekend Ride" (own, bookmarked, with Ali) and "Murree
Chai Run", dated relative to today. Places, routes and weather are **real** (Google + Open-Meteo, keys
from `.env`), and replies use **real OpenAI tokens**. Every write the agent sends after Confirm appears
under **Writes sent to Laravel**; **Reset** restores the starting trips and clears the writes.

### B. Dev mode — no auth, no Laravel
Start the backend without `LARAVEL_BASE_URL` and leave the token empty. Planning, chips, warnings and
memory work; Laravel tools (friends, trips) and Confirm return errors.

### C. Real Laravel
Start the backend with the real `LARAVEL_BASE_URL` and paste a **test account's** token. Confirm then
writes to the real Carvaan backend.

## What to try
The empty chat shows example prompts: a one-message trip, a group ride with Ali, Roman Urdu, a winter
Skardu ride (safety warnings, no Confirm card), "show my trips", unbookmarking and editing a trip.
Set **Time override** to replay a dated scenario from the evals (they run on Thu 19 Nov 2026 14:00).

## Settings
| Env var | Default | |
|---|---|---|
| `CARVAAN_BACKEND_URL` | `http://127.0.0.1:8000` | agent backend the UI proxies to |
| `CARVAAN_BACKEND_TIMEOUT_SECONDS` | `120` | proxy timeout |
| `CARVAAN_DEMO_USER_ID` | `9001` | rider id in the demo world |

The UI calls `/api/ai/agent/*` on its own server, which passes requests through to the backend
unchanged (status, body, `Authorization`, `X-Request-ID`, `Retry-After`). Tests: `tests/test_test_ui.py`.
