# Carvaan Agent — API Collection (Mock Contract)

> Status: **mock / manual contract**. The real AI backend does not exist yet.
> Build against this now; when the backend ships, only the base URL changes.
> Field names here match the existing Flutter models exactly (snake_case), so no model rewrites later.

---

## 1. What the agent is

Two jobs behind one gateway:

1. **RAG assistant** — answers questions *about the app* and helps the user plan (how to use Carvaan, touring advice, gear, routes).
2. **Agent** — a layer of abstraction over the user's own data. The user asks about their trips in natural language, and the agent can **create / edit trips** by running a multi-step tool loop, confirming before any write.

**Runtime model: server gateway.** Flutter calls ONE endpoint (`ai/agent/chat`). The tool loop and the Claude API key live on the backend — never on-device. Flutter only renders replies and reacts to `finish_reason` + `ui_actions`.

```
Flutter app ──POST ai/agent/chat──►  Agent Gateway (server)
                                      │  runs Claude tool-use loop
                                      │  calls RAG + the tools in §5
                                      ▼
                             Marshal API + AI services
```

---

## 2. Conventions

| Thing | Value |
|---|---|
| Existing app base | `https://your-backend.example.com/api/` |
| AI service base | `AI_BASE` (separate; point at a local mock for now) |
| Auth | `Authorization: Bearer <token>` (same token as the app) |
| Content-Type | `application/json` |

**Success envelope** (identical to the app's `ApiResponse`):
```json
{ "status": 1, "message": "ok", "data": { } }
```

**Error envelope** (matches the app's `response.data['errors']['error']` handling):
```json
{ "status": 0, "message": "Validation failed", "errors": { "error": "trip_start_time is required" } }
```

---

## 3. Agent Gateway — the only endpoint Flutter calls

### `POST ai/agent/chat`

**Request**
```json
{
  "session_id": "uuid-or-null-to-start-a-new-conversation",
  "message": "plan me a chill weekend ride to Naran next Saturday, 2 of us",
  "mode": "auto",
  "context": {
    "latitude": "33.6844",
    "longitude": "73.0479",
    "current_time": "2026-11-19T09:00:00Z"
  }
}
```
- `mode`: `auto` (agent decides), `assistant` (RAG/help only), `agent` (data + actions only).
- `session_id`: send `null` to begin; reuse the returned id for every follow-up so the loop keeps state.

**`finish_reason` is the field Flutter switches on:**

| `finish_reason` | Meaning | Flutter does |
|---|---|---|
| `stop` | Final answer ready | Render `reply` (+ `citations` if present) |
| `awaiting_input` | Agent needs more info | Render `reply`, keep the chat open |
| `awaiting_confirmation` | Agent wants to perform a write | Render `reply` + a Confirm button carrying `confirm_token` |
| `error` | Something failed | Show `reply` / error |

**Response A — RAG answer**
```json
{
  "status": 1, "message": "ok",
  "data": {
    "session_id": "b1f3-...",
    "reply": "Carvaan lets you plan group or solo rides. Tap the + Plan Trip tab to start...",
    "finish_reason": "stop",
    "citations": [
      { "doc_id": "help_plan_trip", "title": "Planning a trip", "snippet": "Tap the + tab..." }
    ],
    "ui_actions": []
  }
}
```

**Response B — agent still gathering info (the loop, surfaced)**
```json
{
  "status": 1, "message": "ok",
  "data": {
    "session_id": "b1f3-...",
    "reply": "Got it — a 2-person weekend ride to Naran. What time do you want to start on Saturday?",
    "finish_reason": "awaiting_input",
    "pending_action": {
      "type": "create_trip",
      "draft": {
        "name": "Naran Weekend Ride",
        "end_location_cordinates": "Naran, KPK",
        "trip_start_date": "2026-11-22",
        "trip_start_time": null,
        "start_location_cordinates": null,
        "missing": ["trip_start_time", "start_location_cordinates"]
      }
    },
    "ui_actions": []
  }
}
```

**Response C — agent ready to act, asking for confirmation**
```json
{
  "status": 1, "message": "ok",
  "data": {
    "session_id": "b1f3-...",
    "reply": "Here's your trip to Naran on Sat 22 Nov, 06:30, with Ali & Sara. Create it?",
    "finish_reason": "awaiting_confirmation",
    "pending_action": {
      "type": "create_trip",
      "confirm_token": "act_8842",
      "draft": { "...": "full create-trip body — see §5 B10" }
    },
    "ui_actions": []
  }
}
```

### `POST ai/agent/confirm`
```json
{ "session_id": "b1f3-...", "confirm_token": "act_8842", "approved": true }
```
**Response — action done**
```json
{
  "status": 1, "message": "Trip created",
  "data": {
    "session_id": "b1f3-...",
    "reply": "Trip created! 🚀 Gather your riders, gear up, and hit the road.",
    "finish_reason": "stop",
    "result": { "trip_id": 128, "slug": "naran-weekend-ride" },
    "ui_actions": [ { "type": "open_trip", "trip_id": 128 } ]
  }
}
```

**`ui_actions` the gateway can emit:** `open_trip` (`trip_id`), `open_profile` (`user_id`), `open_chat` (`room_id`), `refresh_home`.

### `suggestions` — tappable quick replies (every chat response)
`data.suggestions` is a list of 0–4 short strings (max 40 chars each). Show them as chips under the reply.
When the rider taps one, send its text **unchanged** as the next `message` with the same `session_id` —
the agent treats it exactly like typed text. Clear the chips when a new reply arrives.
```json
{ "status": 1, "message": "ok",
  "data": {
    "session_id": "b1f3-...",
    "reply": "Nice, starting from Lahore! Where do you want to ride to?",
    "finish_reason": "awaiting_input",
    "pending_action": { "type": "create_trip", "draft": { "start_location_cordinates": "Lahore, Punjab, Pakistan", "...": "...", "missing": ["end_location_cordinates", "trip_start_date", "trip_start_time"] } },
    "suggestions": ["Islamabad", "Murree", "Naran"],
    "ui_actions": []
  } }
```
Always an array (possibly empty); on `finish_reason: "error"` it is `[]`.

### Errors, Retry button and limits
Any failed chat turn returns the error envelope **plus** `data` with `finish_reason: "error"`:
```json
// HTTP 502 / 503 / 504 / 429
{ "status": 0, "message": "The assistant is unavailable right now. Please try again.",
  "errors": { "error": "The assistant is unavailable right now. Please try again." },
  "data": { "session_id": "b1f3-...", "reply": "The assistant is unavailable right now. Please try again.",
            "finish_reason": "error", "retryable": true, "retry_after_seconds": 12,
            "suggestions": [], "ui_actions": [] } }
```
| HTTP | Meaning | Flutter does |
|---|---|---|
| 502 | AI temporarily failed (`retryable: true`) or couldn't handle the message (`retryable: false`) | `retryable` → show **Retry**, which resends the same `message` + `session_id`; otherwise ask the rider to rephrase |
| 503 | Assistant not configured / auth service down | Show the message |
| 504 | Turn took too long (90 s cap) | Show **Retry** |
| 429 | Rate limited: too many messages per minute, the daily limit, or the service-wide daily cap | Disable sending for `retry_after_seconds` (also in the `Retry-After` header) and show the message |

Trip details the rider gave before a failure are kept, so a retry continues where it left off.

**Support ids.** Every chat response (success or error) carries `data.turn_id`, and every HTTP response
has an `X-Request-ID` header (Flutter may send its own `X-Request-ID`: 8–64 chars of `A-Z a-z 0-9 . _ : -`).
Show or log them in bug reports: they find the server-side trace of exactly that turn.

`GET ai/agent/usage` returns the rider's own usage, e.g. to show "x messages left today":
`{ "messages_last_24h": 12, "messages_limit_24h": 150, "tokens_last_24h": 140000, "tokens_limit_24h": 1000000 }`.

---

### Chat history — for the chat list and reopening a chat
All use the same envelope and bearer token; a rider only ever sees their own chats.

| Method & path | Purpose |
|---|---|
| `GET ai/agent/sessions?limit=30` | Chat list, newest first: `session_id`, `title`, `preview` (last message), `message_count`, `created_at`, `updated_at` |
| `GET ai/agent/sessions/{session_id}?limit=100` | Messages (oldest first) + `active_pending_action` |
| `PATCH ai/agent/sessions/{session_id}` `{ "title": "..." }` | Rename |
| `DELETE ai/agent/sessions/{session_id}` | Delete the chat (and its draft / pending confirmation) |

Titles are set automatically (the trip name, or the first message).

```json
// GET ai/agent/sessions/b1f3-...
{ "status": 1, "message": "ok",
  "data": {
    "session_id": "b1f3-...", "title": "Naran Weekend Ride",
    "created_at": "2026-11-19 09:00:00", "updated_at": "2026-11-19 09:02:10",
    "messages": [
      { "id": 1, "role": "user", "content": "plan a chill ride to Naran", "created_at": "..." },
      { "id": 2, "role": "assistant", "content": "Sat 21 Nov, nice! Where do you start from?",
        "created_at": "...", "finish_reason": "awaiting_input",
        "suggestions": ["From Islamabad", "From my current location"],
        "pending_action": { "type": "create_trip", "draft": { "...": "...", "missing": ["start_location_cordinates"] } } },
      { "id": 5, "role": "user", "content": "Confirm", "kind": "confirmation", "created_at": "..." },
      { "id": 6, "role": "assistant", "content": "Trip created! ...", "finish_reason": "stop",
        "result": { "trip_id": 128 }, "ui_actions": [ { "type": "open_trip", "trip_id": 128 } ] }
    ],
    "active_pending_action": null
  } }
```
Rendering notes:
- Assistant messages carry the same fields as the live chat response (`finish_reason`, `suggestions`, `citations`, `ui_actions`, `result`, `pending_action`, `turn_id`). Only show `suggestions` chips on the **last** assistant message.
- `kind: "confirmation"` marks the rider's Confirm/Cancel taps — render as a small status line, not a bubble.
- History never contains confirm tokens. If `active_pending_action` is non-null (`type`, `confirm_token`, `draft`, `expires_in_seconds`), show the Confirm button again under the last message — e.g. after the app was closed.

### Long-term memory — "What Carvaan remembers"
The agent remembers riders across chats: **facts** the rider tells it ("I don't ride at night", their bike, …) and **patterns** learned from trips they confirmed (usual start place and time, regular riding friends, favourite vibes, recent destinations). It uses them to personalise replies and suggestion chips. Contact details and other sensitive data are never stored.

| Method & path | Purpose |
|---|---|
| `GET ai/agent/memory` | `{ "facts": [ {id, category, fact, source, created_at, updated_at} ], "patterns": {...} }` |
| `DELETE ai/agent/memory/{id}` | Forget one fact |
| `DELETE ai/agent/memory` | Forget everything (facts and learned patterns) |

`category` is one of `preference`, `riding_rule`, `bike`, `companion`, `home_area`, `other`. Riders can also just say "forget that I …" in chat.

### Feedback — 👍/👎 on a reply
Show thumbs under assistant replies and send the reply's `turn_id` (from the chat response, or from the
message in chat history). This is how bad answers become new test cases, so it's worth a tap target.

```json
// POST ai/agent/feedback
{ "turn_id": "9f2c4e1a0b7d4c3e8a6f5d2b1c0e9f8a",   // 32 hex chars
  "rating": "down",                                // "up" | "down" | "none" (removes earlier feedback)
  "reason": "wrong_info",                          // optional: wrong_info | unsafe | didnt_understand |
                                                   //           wrong_language | too_slow | other
  "comment": "It picked the wrong Saturday" }      // optional, max 500 chars
```
```json
// 200
{ "status": 1, "message": "Thanks for the feedback", "data": { "turn_id": "9f2c…", "rating": "down" } }
```
Sending again changes the rating (the last one wins). `404` = not one of this rider's replies (or older
than 30 days). Only `turn_id`s of chat replies are accepted (not Confirm results).

---

## 4. The loop (how the gateway should behave)

1. User message → classify: knowledge question → `rag_search` → answer (`stop`).
2. Action intent ("plan a trip") → build a **trip draft**; call read tools to fill gaps: `get_my_profile`, `search_places`, `get_route`, `get_trip_conditions`, `list_friends`.
3. Required fields still missing → return `awaiting_input` with `draft.missing`. **No write yet.** Continue across user turns via `session_id`.
4. Draft complete → return `awaiting_confirmation` + `confirm_token`.
5. User confirms → call `create_trip` → return `result.trip_id` + `ui_actions`.

Rule: **read tools run freely; write tools (`create_trip`, `edit_trip`, `join_trip`) only after explicit confirmation.**

---

## 5. Tool catalogue (what the gateway calls internally)

Each tool below is a Claude tool-use definition on the server. ✅ = maps to an endpoint that already exists in the app. 🆕 = new AI-service endpoint to build.

### B1. `rag_search` 🆕 — app knowledge
Use when the user asks *about* the app / how-to / touring advice.
```json
// REQUEST  POST AI_BASE/rag/search
{ "query": "how do I invite friends to a trip", "top_k": 4 }
```
```json
// MOCK RESPONSE
{ "status": 1, "message": "ok",
  "data": { "chunks": [
    { "doc_id": "help_group_trip", "title": "Group trips", "score": 0.91,
      "text": "When creating a group trip you can add friends as riders, assign a Leader and a Backer..." },
    { "doc_id": "help_friends", "title": "Friends", "score": 0.77,
      "text": "Add friends from the Community tab, then they appear in the trip planner." }
  ] } }
```

### B2. `get_my_profile` ✅ → `GET my-profile`
Use to get the user's id / name / home coordinates.
```json
// MOCK RESPONSE
{ "status": 1, "message": "ok",
  "data": { "id": 42, "name": "Hassan", "email": "rider@example.com",
            "city": "Islamabad", "latitude": "33.6844", "longitude": "73.0479",
            "bike": "Yamaha YBR 125", "friends_count": 7 } }
```

### B3. `list_my_trips` ✅ → `POST home`
Use for "show my trips" / "what's my next ride". Returns `nearest_trips` + `all_trips`.
```json
// REQUEST
{ "latitude": "33.6844", "longitude": "73.0479" }
```
```json
// MOCK RESPONSE  (Trip shape = Trip.fromJson)
{ "status": 1, "message": "ok",
  "data": {
    "user_device": "fcm-token",
    "nearest_trips": [
      { "id": 128, "user_id": 42, "user_role": "group", "name": "Naran Weekend Ride",
        "slug": "naran-weekend-ride",
        "start_location_latitude": "33.6844", "start_location_longitude": "73.0479",
        "start_location_cordinates": "Islamabad",
        "end_location_latitude": "34.9086", "end_location_longitude": "73.6500",
        "end_location_cordinates": "Naran, KPK",
        "trip_start_date": "2026-11-22", "trip_start_time": "06:30",
        "total_distance": "270 km", "total_time": "7h 10m",
        "weather": "Cold, 4°C, clear", "is_bookmarked": "0", "is_blocked_user": 0,
        "user": { "id": 42, "name": "Hassan" },
        "pending_trip_partners_count": 1, "trip_chat_room_not_seen_count": 0,
        "room_id": 10, "trip_room_id": 11, "trip_chat_room_id": 12,
        "stops": [],
        "conditions": [ { "id": 3, "name": "Chill", "emoji": "😌", "color": "#34C759" } ] }
    ],
    "all_trips": []
  } }
```

### B4. `get_trip_details` ✅ → `GET trip-details?trip_id={id}`
```json
// MOCK RESPONSE  -> data = full Trip (fields as B3, plus partners_approved[], pending_trip_partners[], stops[])
{ "status": 1, "message": "ok",
  "data": { "id": 128, "name": "Naran Weekend Ride",
            "partners_approved": [
              { "id": 7, "trip_id": 128, "user_id": 55, "status": "approved",
                "admin_approved": "1", "user": { "id": 55, "name": "Ali Raza" } }
            ],
            "stops": [ { "id": 900, "trip_id": 128, "order_by": 1, "cordinates": "Balakot",
                         "latitude": "34.5500", "longitude": "73.3500" } ],
            "conditions": [ { "id": 2, "name": "Scenic", "emoji": "🌄", "color": "#007AFF" } ] } }
```

### B5. `get_trip_conditions` ✅ → `POST get-trip-conditions`
Use to get valid "vibe" tag ids **before** creating a trip (so the agent never invents an id).
```json
// MOCK RESPONSE  (matches TripConditionsModel)
{ "status": 1, "message": "ok",
  "data": { "conditions": [
    { "id": 1, "name": "Adventure", "emoji": "🏔️", "color": "#FF9500" },
    { "id": 2, "name": "Scenic",    "emoji": "🌄", "color": "#007AFF" },
    { "id": 3, "name": "Chill",     "emoji": "😌", "color": "#34C759" }
  ] } }
```

### B6. `search_places` 🆕 — geocode a place name → coords
Use when the user says "to Naran" and the agent needs lat/lng + a clean label for the `*_cordinates` fields.
```json
// REQUEST  POST AI_BASE/places/search
{ "query": "Naran" }
```
```json
// MOCK RESPONSE
{ "status": 1, "message": "ok",
  "data": { "results": [
    { "label": "Naran, KPK, Pakistan", "latitude": "34.9086", "longitude": "73.6500", "place_id": "gp_naran" }
  ] } }
```

### B7. `get_route` 🆕 — distance, time, suggested stops
Feeds `total_distance` / `total_time` on the trip.
```json
// REQUEST  POST AI_BASE/route
{ "start": { "lat": "33.6844", "lng": "73.0479" },
  "end":   { "lat": "34.9086", "lng": "73.6500" },
  "waypoints": [] }
```
```json
// MOCK RESPONSE
{ "status": 1, "message": "ok",
  "data": { "total_distance": "270 km", "total_time": "7h 10m",
            "polyline": "abc123...",
            "suggested_stops": [
              { "cordinates": "Balakot", "latitude": "34.5500", "longitude": "73.3500" }
            ] } }
```

### B8. `get_weather` 🆕 — weather for a place/date
Writes the `weather` string on the trip.
```json
// REQUEST  POST AI_BASE/weather
{ "latitude": "34.9086", "longitude": "73.6500", "date": "2026-11-22" }
```
```json
// MOCK RESPONSE
{ "status": 1, "message": "ok",
  "data": { "summary": "Cold, 4°C, clear skies", "temp_c": 4, "condition": "Clear", "wind_kmh": 12 } }
```

> **Live envelope (verified 2026-12-03).** Every endpoint below wraps its reply as
> `{ status, message, data, errors }` where **`status` is the HTTP status code** (200 =
> success, *not* `1`). On failure (HTTP 4xx/5xx) the reason is the string at
> `errors.error` and `message` is `null`. Validation failures are HTTP **422**.

### B9. `list_friends` ✅ → `GET my-friends-list`
Use for group trips to map names ("Ali and Sara") to friend ids. **GET, no body.** The
friend's user id is `friend_id` (the row `id` is the pivot id, not a user id); the name
is nested at `friend.name`.
```json
// RESPONSE
{ "status": 200, "message": "Friends list fetched successfully",
  "data": { "total_friends": 2, "friends": [
    { "id": 15, "friend_id": 55, "friend": { "id": 55, "name": "Ali Raza" }, "room_id": 5, "is_blocked_user": 0 },
    { "id": 16, "friend_id": 61, "friend": { "id": 61, "name": "Sara Khan" }, "room_id": null, "is_blocked_user": 0 }
  ] } }
```

### B10. `create_trip` ✅ → `POST create-trip`  ⭐ the multi-loop target
This is the exact body the app's `group_trip_controller` sends.

**Required** (the app validates these — agent must loop until all present):
`name`, `start_location_cordinates` (+ `start_location_latitude`, `start_location_longitude`),
`end_location_cordinates` (+ `end_location_latitude`, `end_location_longitude`),
`trip_start_date`, `trip_start_time`.

**Optional:** `total_distance`, `total_time`, `weather`, `image`, gear flags, `stops[]`, `users[]`, `trip_leader_id`, `trip_backer_id`, `conditions[]`.

**`user_role`** is `in:solo,group` (there is **no** `admin` value — use `group` whenever
there are co-riders, else `solo`).
**Formats:** `trip_start_date` = `YYYY-MM-DD`; `trip_start_time` and `total_time` go to MySQL
`time` columns, so send **`HH:mm:ss`**; `total_distance` is a `decimal` column, so send a plain
numeric string (e.g. `"270"`), not `"270 km"`. **`weather` is validated but not in the model's
`$fillable`, so Laravel silently drops it** — never read it back.
**Gear flags** (six real `enum('0','1')` columns, sent as `"1"` when ON). The agent's friendly
keys map to columns as: `tire_repair_kit`→`tire_repair_kit`, `first_aid_kit`→`first_aid_tool`,
`mechanic_tools`→`machanic_tools` *(misspelled column — send as-is)*, `tool_kit`→`tool_kit`,
`protective_gear`→`protective_gear`, `license_insurance`→`license_insurance`.
`trip_leader_id`/`trip_backer_id` are integer user ids that only set partner **designation**
(leader/backer); they are not stored as trip columns.

```json
// REQUEST  POST create-trip
{
  "user_role": "group",
  "name": "Naran Weekend Ride",
  "start_location_latitude": "33.6844",
  "start_location_longitude": "73.0479",
  "start_location_cordinates": "Islamabad",
  "end_location_latitude": "34.9086",
  "end_location_longitude": "73.6500",
  "end_location_cordinates": "Naran, KPK",
  "trip_start_date": "2026-11-22",
  "trip_start_time": "06:30:00",
  "total_distance": "270",
  "total_time": "07:10:00",
  "weather": "Cold, 4°C, clear",
  "tire_repair_kit": "1",
  "first_aid_tool": "1",
  "stops": [
    { "latitude": "34.5500", "longitude": "73.3500", "cordinates": "Balakot", "order_by": 1 }
  ],
  "users": [55, 61],
  "trip_leader_id": 42,
  "trip_backer_id": 55,
  "conditions": [2, 3]
}
```
```json
// SUCCESS  -> the created Trip is under data.trip (no `weather`, no leader/backer columns)
{ "status": 200, "message": "Trip created successfully",
  "data": { "trip": {
            "id": 128, "user_id": 42, "user_role": "group", "name": "Naran Weekend Ride",
            "slug": "naran-weekend-ride",
            "start_location_cordinates": "Islamabad", "end_location_cordinates": "Naran, KPK",
            "trip_start_date": "2026-11-22", "trip_start_time": "06:30:00",
            "total_distance": "270", "total_time": "07:10:00",
            "user_acceptance": "1", "admin_acceptance": "1" } } }
```
```json
// VALIDATION ERROR (HTTP 422) -> agent re-enters the loop and asks for the missing field
{ "status": 422, "message": null, "data": [],
  "errors": { "error": "The name field is required." } }
```

### B11. `edit_trip` ✅ → `POST edit-trip/{id}` (trip_id in the path, must be the owner)
Same fields as create, **except partners**: instead of `users`, send `old_partners` (the ids to
**keep** — any current partner not listed is removed) and `new_partners` (ids to add). `conditions`
and `stops` are fully replaced when sent. `user_role`/`name` are `sometimes|required`.

### B12. `join_trip` ✅ → `POST join-trip` · `bookmark_trip` ✅ → `POST toggle-bookmark`
Both are **write tools** (confirm first). `join-trip` body = `{ "trip_id": n }`; it creates a
*pending* partner (owner must approve) — owner joining own trip → **403**, already joined/requested
→ **409**. `toggle-bookmark` body = `{ "type": "trip", "type_id": n }`; it is a pure toggle whose
response carries **no state** (`data: []`), so the new bookmark state is read back from
`trip-details.is_bookmarked`.

---

## 6. Suggested Claude tool definitions (server side)

Register these as tools in the gateway's tool-use loop. Example for the key one:

```json
{
  "name": "create_trip",
  "description": "Create a motorcycle trip once all required fields are collected and the user has confirmed. Returns the created trip.",
  "input_schema": {
    "type": "object",
    "required": ["name","start_location_cordinates","start_location_latitude","start_location_longitude",
                 "end_location_cordinates","end_location_latitude","end_location_longitude",
                 "trip_start_date","trip_start_time"],
    "properties": {
      "user_role": { "type": "string", "enum": ["group","solo"] },
      "name": { "type": "string" },
      "start_location_latitude":  { "type": "string" },
      "start_location_longitude": { "type": "string" },
      "start_location_cordinates":{ "type": "string" },
      "end_location_latitude":  { "type": "string" },
      "end_location_longitude": { "type": "string" },
      "end_location_cordinates":{ "type": "string" },
      "trip_start_date": { "type": "string", "description": "YYYY-MM-DD" },
      "trip_start_time": { "type": "string", "description": "HH:mm" },
      "total_distance": { "type": "string" },
      "total_time": { "type": "string" },
      "weather": { "type": "string" },
      "stops": { "type": "array", "items": {
        "type": "object",
        "properties": { "latitude":{"type":"string"},"longitude":{"type":"string"},
                        "cordinates":{"type":"string"},"order_by":{"type":"integer"} } } },
      "users": { "type": "array", "items": { "type": "integer" } },
      "trip_leader_id": { "type": "string" },
      "trip_backer_id": { "type": "string" },
      "conditions": { "type": "array", "items": { "type": "integer" },
                      "description": "condition ids from get_trip_conditions" }
    }
  }
}
```

Read tools (`get_my_profile`, `list_my_trips`, `get_trip_details`, `get_trip_conditions`, `search_places`, `get_route`, `get_weather`, `list_friends`, `rag_search`) follow the same pattern with their request bodies from §5.

---

## 7. System prompt sketch for the gateway agent

```
You are Carvaan's riding assistant. You help users understand the app and plan motorcycle trips.
- For questions about the app or touring, call rag_search and answer from the returned chunks; cite them.
- To plan a trip, collect the required fields (name, start + end with coordinates, date, time).
  Use search_places to turn place names into coordinates, get_route for distance/time,
  get_trip_conditions for valid vibe ids, list_friends to resolve rider names.
- Never call create_trip, edit_trip, or join_trip until every required field is set AND the user has confirmed.
- If a write tool returns an error, read errors.error, tell the user plainly, and ask for the missing/invalid field.
- Keep coordinates and ids exactly as tools return them; never invent an id.
```

---

*When the real backend is ready: set `AI_BASE` to the live AI service, keep the Marshal base unchanged, and delete the mock responses. The request/response shapes above are the contract both sides build to.*
