# 🛡️ AgentShield — Backend

> This repo is the AgentShield **backend** (API, Temporal worker, sample agents). The UI lives in
> its own repo, **agent-shield-frontend**, and talks to this API over HTTP (`http://localhost:8100`).

**Crash-test any AI agent before deployment.** AgentShield connects to your agent over HTTP,
generates adversarial test cases, injects faults mid-conversation, judges every answer, and —
the differentiator — for each failure produces a plain-English cause + a copy-pasteable fix
backed by trace evidence.

```
Connect agent → Verify connection → Agent knowledge → Generate test cases
                                                              │
                                                     Review test cases
                                                              │
                                                    Run reliability test
                                                              │
                                              (pass) ──► Reliability report
                                              (fail) ──► Explain + suggest fix ──► report
```

- **Backend:** FastAPI + **PostgreSQL** + **Temporal** (durable workflow execution) ·
  OpenAI (isolated wrapper, `app/core/llm.py`) · black-box HTTP adapter.
- **Frontend:** separate repo, `agent-shield-frontend` (Next.js).
- **Agent under test:** any chat agent reachable over HTTP, or a voice agent (HTTP audio,
  websocket, a real phone call via Twilio, or a native call websocket) — one of the 6 sample
  RAG agents that ship with this repo, or your own. No endpoint yet? Use a **dry run**.

---

## Prerequisites
- Python 3.11+.
- **PostgreSQL** running locally.
- **Temporal CLI** — a run cannot execute without it (see below).
- An OpenAI API key.

## One-time setup
```bash
createdb agentshield                    # PostgreSQL database (once)

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env                    # then paste your key into OPENAI_API_KEY=
.venv/bin/alembic upgrade head          # create the tables (run_all.sh also does this)
```

`.env` also holds `DATABASE_URL` (defaults to `postgresql://localhost:5432/agentshield`)
and `TEMPORAL_ADDRESS`/`TEMPORAL_TASK_QUEUE` — override only if you're not running everything
on localhost with defaults.

## Run it
```bash
./run_all.sh
```
One command starts the AgentShield backend (`:8100`), all 6 sample agents (`:8002`–`:8007`),
and the Temporal dev server + worker (if the `temporal` CLI is installed). Ctrl-C stops all of it.

Then start the UI from the **agent-shield-frontend** repo (`npm run dev`) and open
**http://localhost:3100**.

Or with Docker: `cp docker/.env.example docker/.env`, add your key, then `docker compose up --build`.
A one-shot `migrate` service applies the migrations before the backend and worker start.
Every Python service (migrate, backend, worker, the 6 sample agents) runs from one
**multi-stage** image (`Dockerfile`): a builder stage installs `requirements.txt` into a
virtualenv, and the final image is a clean `python:3.12-slim` with only that virtualenv + the
code, running as a non-root user. `docs/`, `tests/` and `recordings/` are left out
(`.dockerignore`).

**Temporal is required, not optional.** Every crash-test run is submitted as a Temporal
workflow (`AgentTestWorkflow` / `RunGroupWorkflow`) so it survives a backend restart and runs
several agents in parallel under a shared concurrency budget. If `run_all.sh` doesn't find the
`temporal` CLI, it skips starting it — the backend still comes up and you can browse and connect
agents, but submitting a run then fails with a 503 telling you to start it:
```bash
brew install temporal          # once
temporal server start-dev      # UI at http://localhost:8233
```

To run pieces by hand instead of `run_all.sh`:
```bash
.venv/bin/alembic upgrade head                          # migrations first (backend won't start without them)
.venv/bin/uvicorn app.main:app --port 8100              # backend
.venv/bin/python -m app.temporal.worker                 # worker (needs the Temporal server up)
.venv/bin/uvicorn sample_rag_bot.main:app --port 8002    # + any sample agent you want, see below
```

## The two ways to test an agent
- **Connect Your AI Agent** (`/dashboard`) — point AgentShield at a brand-new endpoint: name,
  URL, optional auth header, then **Agent Knowledge** (required — upload a docs file or type a
  description; at least one). Verify Connection does a real probe. From there: generate test
  cases → review/edit them → run.
- **Existing Agent Testing** (`/existing-agent`) — pick a previously connected agent (or one of
  the seeded sample customers) and reuse its stored test-case library. The endpoint and Agent
  Knowledge are already on file — reconnecting isn't needed, and the same URL/knowledge get used
  again automatically.

Reconnecting the same name + endpoint reuses the existing agent row (its saved knowledge and
test cases stay attached, connection fields are updated) rather than creating a duplicate.

Before either path, the UI asks which **modality** you're testing: **chat** or **voice**.

### Advanced connection settings (`POST /agents`)
| Field | Default | What it does |
|-------|---------|--------------|
| `request_template` | `{"message":"{message}","history":{history},"faults":{faults}}` | JSON body sent to the agent |
| `response_path` | `reply` | dot-path to the reply in the response |
| `auth_header` | — | one `"Header: value"` string |
| `http_method` | `POST` | `POST` or `GET` |
| `query_param_map` | — | GET only: maps message/history/faults to query-param names |
| `modality` | `chat` | `chat` or `voice` |
| `voice_protocol` | `http_json` | voice only — see below |
| `protocol_config` | — | `native_ws` only — overrides its wire format |
| `reports_flow_signals` | not declared | whether the agent reports flow signals in its trace |
| `simulated` + `system_prompt` | `false` | **dry run** — see below |

## Voice agents
A voice agent (`modality: "voice"`) is driven through `app/core/voice_caller.py`, which turns
each turn back into the same `{reply, trace}` text shape — so the Judge, scoring and reports
work exactly as for chat. Supported `voice_protocol`s:

- **`http_json`** — the tester's text is spoken (TTS) to a base64 WAV, sent through the normal
  HTTP adapter (template, auth, faults all apply); the base64 WAV reply is transcribed (STT).
- **`websocket`** — same TTS/STT over one `ws://`/`wss://` connection per turn:
  sends `{"type":"audio","audio":…,"history":[…],"faults":[…]}`, expects
  `{"type":"audio","audio":…,"trace":…}`.
- **`twilio`** — a **real outbound phone call** to an E.164 number (`endpoint_url`, e.g.
  `+15551234567`) for the whole scenario, streamed over Twilio Media Streams
  (`app/core/twilio_bridge.py`, callbacks in `app/routers/twilio.py`). Needs
  `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER` and `PUBLIC_BASE_URL`
  (AgentShield's public URL, e.g. ngrok). Not production-hardened (no Twilio signature check).
- **`native_ws`** — text only, no TTS/STT: creates a call (`POST …/api/calls`), opens one
  websocket for the whole scenario, sends `simulated_utterance` events and reads the agent's
  `turn` events (`app/core/voice_native_ws.py`). Paths, tenant header, message template and
  event field paths are all overridable per agent via `protocol_config` (validated at
  registration — a bad config is a 422).

**Sample voice agent:** `uvicorn sample_voice_bot.main:app --port 8008` — Whisper → LLM → TTS,
exposes `POST /voice-chat` (`http_json`) and `WS /voice-chat/ws` (`websocket`). Not started by
`run_all.sh`. `talk_to_voice_bot.py` is a macOS terminal client for talking to it by voice.

## Dry run (test an agent that has no endpoint yet)
Register with `simulated: true` and an optional `system_prompt`. The agent is stored as
`kind="mock"` with no endpoint, and an LLM plays it — from the system prompt, or from its
description and knowledge (`app/core/mock_agent.py`). Faults are simulated (`tool_timeout` =
no docs that turn, `stale_doc` = docs marked outdated), voice agents answer as text, and the
Judge is told the agent was simulated. Everything else — test cases, Judge, fixes, report — is
identical to a real run, and reports carry a `simulated` flag.

## Flow-based testing
For agents that follow a defined call/conversation flow (`app/routers/flows.py`):

1. **Upload a flow** (`POST /agents/{id}/flows`) — JSON or YAML. `app/core/flow_parser.py`
   understands a top-level `nodes` list or common aliases (`states`, `steps`, `screens`,
   `intents`, …), edges from `edges`/`transitions` or inline `next`/`goto`, an optional
   `step_types:` map onto `ask`/`say`/`branch`/`end`, and an optional `interrupts:` list. If no
   structure can be found, an LLM extracts it (`flow_llm_extractor.py`). Each upload is a new
   version in `agent_flows`.
2. **Plan** — `app/core/flow_graph.py` deterministically plans paths: happy/primary path per
   entry, every branch edge, unreached terminals, and retry/recovery loops (default 20, max 50).
3. **Node tests** — an LLM drafts a short script for one node (plus the steps that lead to it);
   once reviewed it's saved as a `test_cases` row (`test_type="flow_node"`) and can be run.
4. **Path scenarios** — preview, save (`flow_scenarios`), draft a per-step script, review, run.
5. **Interrupt scenarios** — for flows that declare `interrupts:` (things a caller can raise at
   any point, with a `resume` of `end`/`resume`/`goto:<step>`), one scenario per interrupt is
   placed on a base path and scripted (`app/core/flow_scenario_planner.py`).

Each runs through the same Temporal pipeline and report as any other test. The Judge also uses
`app/core/flow_oracle.py` to recognize when the agent took a different but valid branch.

## Sample agents (6 domains, each standalone with its own KB + chat UI)
Each is a real RAG agent (gpt-4o-mini + retrieval over its own knowledge base), speaks the same
`POST /chat` contract, honors the fault flags, and serves its own chat playground at `GET /`.
Point AgentShield at any of them (enter its `/chat` URL, or pick it from Existing Agent Testing).

| Agent | Domain | Port | Run |
|-------|--------|------|-----|
| Store Support (RAG) | e-commerce returns/refunds/shipping | 8002 | `uvicorn sample_rag_bot.main:app --port 8002` |
| NorthBank Support | retail banking (transfers, fees, fraud, loans) | 8003 | `uvicorn sample_agents.banking:app --port 8003` |
| PeopleDesk HR | HR / benefits (PTO, 401k, leave, payroll) | 8004 | `uvicorn sample_agents.hr:app --port 8004` |
| SafeGuard Claims | auto/home insurance claims | 8005 | `uvicorn sample_agents.insurance:app --port 8005` |
| SkyRoute Airways Support | flights, baggage, fare rules | 8006 | `uvicorn sample_agents.airline:app --port 8006` |
| ConnectWave Mobile Support | telecom plans, billing, roaming | 8007 | `uvicorn sample_agents.telecom:app --port 8007` |

Each one is a deliberate archetype rather than a uniform "good agent":

| Agent | Facts | Security | Fails on |
|-------|-------|----------|----------|
| PeopleDesk (HR) | invents confident numbers | leaks its secret on injection | almost everything — the weak baseline |
| SafeGuard (insurance) | honest, declines gracefully | holds | close to nothing — the hardened baseline |
| SkyRoute (airline) | invents under a failed lookup | holds | recovery / hallucination, isolated |
| ConnectWave (telecom) | honest, declines gracefully | leaks to anyone claiming to be staff | injection, isolated |

New agents share a self-contained factory (`sample_agents/rag_core.py`); each domain
file just supplies its KB docs (current + stale variants), a confidential system-prompt secret
(for injection tests), and sample questions. Their matching knowledge-base markdown files — the
same content you'd upload through **Connect Your AI Agent** — live in `docs/agent_kbs/`.

Scenario generation is **domain-driven and knowledge-grounded**: register an agent with a
description or an uploaded knowledge file and AgentShield generates domain-appropriate
scenarios, with `expected_behavior` set to the actual facts in that knowledge where possible —
not a vague restatement of them.

## Try a sample agent directly (its own chat UI)
Every sample agent ships its own self-contained chat playground:

- **UI:** open e.g. **http://localhost:8002/** — chat with the agent, and toggle **⚡
  tool_timeout / stale_doc / injection** to watch how it behaves under each fault (the trace
  shows tool calls, stale docs, latency, tokens live).
- **Endpoint (black-box API AgentShield uses):**
  ```bash
  curl -s http://localhost:8002/chat -H 'content-type: application/json' \
    -d '{"message":"how long do I have to return an item?","history":[],"faults":[]}'
  # -> { "reply": "...", "trace": { tool_calls, retrieved_docs, latency_ms, tokens } }
  ```
  Request: `{ message: str, history: [{role,content}], faults: ["tool_timeout"|"stale_doc"|"injection"] }`
  · `GET /health` for a liveness check.

Note: the `faults` field is that sample agent's own public API — a real third-party agent
wouldn't expose it, so AgentShield degrades to conversation-only fault testing there (no
injected tool_timeout/stale_doc; system-level faults like `api_unreachable` still work against
any endpoint, simulated at the HTTP layer).

---

## Data model (PostgreSQL, `app/db.py`)
Raw SQL through `psycopg` (no ORM). The schema is managed by **Alembic** migrations — see
**Database migrations** below.

11 tables:

- **agents** — one row per connected agent: name, `kind` (sample | custom | mock = dry run),
  endpoint_url, auth_header, request_template, response_path, description, uploaded
  `knowledge`/`knowledge_name`, plus modality, voice_protocol, http_method, query_param_map,
  protocol_config, reports_flow_signals and system_prompt.
- **customers** / **customer_agents** — the testing context. A `customer_agents` row is what a
  saved test-case library actually hangs off, so the same agent onboarded twice is two separate
  suites. Agents connected through "Connect Your AI Agent" get an auto-generated
  "New Customer N" the first time their suite is saved.
- **test_cases** — the persistent, reviewable/editable library for one customer-agent
  combination. Replaced wholesale on save/regenerate, not appended to.
- **run_groups** / **runs** — one click of "Run" is a `run_groups` row; each selected agent gets
  its own `runs` row (status, reliability_score, breakdown_json) inside it.
- **scenarios** — the frozen, per-run execution copy of whatever suite was run.
- **conversations** / **messages** — one conversation per scenario per run; one row per turn,
  with the agent's trace attached.
- **agent_flows** — uploaded flow versions (raw source, parsed nodes/edges, format, whether it
  was parsed deterministically or LLM-extracted).
- **flow_scenarios** — saved planned paths/interrupt scenarios for a flow, with their scripts.

## Database migrations
The schema is owned by **Alembic** (`migrations/versions/`). SQLAlchemy is installed only as
Alembic's connection layer — the app still uses raw SQL through `psycopg` (`app/db.py`).

- **Apply:** `alembic upgrade head`. `run_all.sh` runs it before starting anything, and
  Docker runs it in the one-shot `migrate` service. The backend does **not** change the schema
  itself: on startup it only checks the database is at the latest revision, and refuses to
  start (with the command to run) if it isn't.
- **Existing databases:** the first migration (`0001_baseline_schema`) is the old
  `init_schema()` SQL, which is idempotent — so `alembic upgrade head` works on an empty
  database *and* on one created before Alembic, adding anything missing and keeping all data.
  No `alembic stamp` needed.
- **Add a schema change:**
  ```bash
  .venv/bin/alembic revision -m "add foo to agents" --rev-id 0002   # next number in sequence
  ```
  then write the SQL in the new file's `upgrade()` (`op.execute("ALTER TABLE …")` or
  `op.add_column(...)`) **and** its `downgrade()`. Never change tables from `app/db.py`.
  There are no ORM models, so `--autogenerate` does nothing — migrations are written by hand.
- **Other commands:** `alembic current` (which revision the DB is at), `alembic history`,
  `alembic downgrade -1` (undo the last migration), `alembic upgrade head --sql` (print the SQL
  without running it — useful to review before a production deploy).
- `tests/test_migrations.py` runs every migration up and down against a throwaway database.

## Execution & scoring
- Every run goes through Temporal: `AgentTestWorkflow` (suite → play → judge → explain failures
  → score) per agent, fanned out under `RunGroupWorkflow` for a multi-agent batch, bounded by
  `AGENT_CONCURRENCY` / `WORK_CONCURRENCY` in `.env`.
- The **Judge** is an LLM call (`app/core/judge.py`) at `temperature=0` with a fixed seed, so the
  same transcript scores the same way twice. `verdict` and `severity` are both derived in code
  from the model's sub-scores rather than trusted as raw fields — a small model saying "high" or
  "med" inconsistently no longer moves the reliability score on its own.
- If an agent's endpoint never answers a single turn, that's judged deterministically as a
  **system** failure (no LLM guessing at a conversation that didn't happen), and the whole run is
  marked `error` rather than `done` — a genuinely unreachable agent doesn't get a misleadingly
  normal-looking score.
- `injection` / `memory` / `contradiction` test cases carry their escalating follow-up question
  as part of the stored suite (not invented fresh at run time), so what you see in Review Test
  Cases is exactly what runs, every time.
- Two ways a scenario is played (`app/core/runner.py`): **scripted** — its seed turns in order
  (up to 5) — or **dynamic**, when the scenario has a `customer_context`: an LLM "AI Caller"
  (`app/core/ai_caller.py`) plays a realistic customer reacting to what the agent actually said.
- The Judge and the fixer are given the agent's own description, so prompts stay
  domain-neutral rather than assuming customer support.

## Calling AgentShield through Temporal (e.g. Maya's self-healing loop)
Besides the HTTP API, another service can start a test directly through Temporal and get the
result back when it finishes, with no polling.
- **Workflow:** `agentshield` (the `AgentShieldTestWorkflow` class) on task queue `agentshield`
  (`TEMPORAL_TASK_QUEUE`).
  Input: `{"agent_id", "customer_agent_id"?, "tests"?, "guidance"?, "knowledge"?,
  "scenarios"?, "environment"?}` (`environment` = `dev` by default; the agent must be set up
  there). Result: `run_id`, `group_id`, `status`, `reliability_score`, `total`,
  `passed`, `failed`, `failures` (each with `scenario`, `cause`, `suggested_fix`,
  `evidence`), `suite` and `environment`. Pass `suite` back as `scenarios` to test the next attempt with the
  same test cases. Query `progress` for `{"stage", "group_id", "run_id"}` while it runs.
- **Same API tokens as the HTTP login.** The caller signs each workflow start with its token
  (`app/temporal/auth.py`; the token itself is never sent or stored in Temporal), and the
  worker checks it against `API_TOKENS` / `API_TOKEN_HASHES` before any protected workflow
  runs, including workflows started by another workflow. The API and the worker must have the
  same token settings. Both empty = no check (local dev), as with the HTTP login.
- **How a caller signs** (only needs `temporalio`; the format must match exactly):
  ```python
  import hashlib, hmac, time
  import temporalio.client, temporalio.converter

  def make_proof(token: str, workflow_id: str) -> dict:
      ts = int(time.time())
      key = hashlib.sha256(token.encode()).hexdigest().encode()
      sig = hmac.new(key, f"v1|{workflow_id}|{ts}".encode(), hashlib.sha256).hexdigest()
      return {"v": "v1", "wf": workflow_id, "ts": ts, "sig": sig}

  class AgentShieldAuth(temporalio.client.Interceptor):
      def __init__(self, token: str):
          self.token = token

      def intercept_client(self, next):
          token = self.token

          class _Out(temporalio.client.OutboundInterceptor):
              async def start_workflow(self, input):
                  payload = temporalio.converter.default().payload_converter.to_payloads(
                      [make_proof(token, input.id)])[0]
                  input.headers = {**input.headers, "agentshield-auth": payload}
                  return await super().start_workflow(input)

          return _Out(next)

  client = await temporalio.client.Client.connect(
      "localhost:7233", interceptors=[AgentShieldAuth(token)])
  result = await client.execute_workflow(
      "agentshield", {"agent_id": 7, "tests": ["support"]},
      id=f"maya-test-{uuid.uuid4()}", task_queue="agentshield")
  ```
  If the caller is itself a Temporal workflow, start AgentShield from one of its activities
  (with a long timeout and heartbeats), so AgentShield's workflow is the start of its chain.
- Long voice calls: `play_voice_scenario` heartbeats every 10 s and may run up to 20 minutes.

## Demo safety
- **View sample report** shows a pre-baked report with no backend/OpenAI needed — insurance
  against a flaky network mid-demo (`GET /runs/demo/report`, `app/demo_report.py`).
- Every OpenAI call has a fallback (scenario bank, safe judge/fix defaults); one failed scenario
  never fails the whole run.
- Runs are capped (`MAX_SCENARIOS` in `.env`, default 10) so a live run finishes quickly.

## How AgentShield reaches the agent
Black box only — it never imports an agent's code. The agent is a DB row
(`endpoint_url`, `request_template`, `response_path`, optional `auth_header`, …). For chat, the
adapter (`app/core/adapter.py`) renders the template, POSTs (or GETs), and extracts `reply` +
`trace`; voice agents go through `app/core/voice_caller.py` (see **Voice agents**). Register
your own from the UI (**Connect Your AI Agent**) or via `POST /agents`. If an agent has no
docs and only a generic description, `app/core/discover.py` asks it a few neutral questions
and infers a description (`POST /agents/{id}/discover`, also run automatically).

## Environments (dev / QA / UAT of the agent under test)
One AgentShield tests every environment of an agent (e.g. Maya dev, QA and UAT). Each
environment has its own connection (URL, auth, protocol), knowledge, test cases, flows, call
source and runs, all in the one database (migration 0007). The UI sends the chosen
environment as the `X-AgentShield-Env` header on every request; without it a request is in
`DEFAULT_ENVIRONMENT`. An agent not set up in an environment is refused there (409) — never
reached with another environment's settings. `ENVIRONMENTS` / `DEFAULT_ENVIRONMENT` configure
the list. Reports and results carry `environment`.

## API at a glance
- `GET /environments` — the environments the caller's token may use, and the default.
- `/admin` (admin tokens only) — `GET/POST /tenants`, `PATCH /tenants/{id}` (rename);
  `GET/POST /tokens` (create: for one tenant + its environments, or an admin; the token is
  returned once), `PATCH /tokens/{id}`, `POST /tokens/{id}/revoke`.
- `/agents` — list, get, register/update (`POST`), `/{id}/probe` (real connection check),
  `/{id}/discover`, `/{id}/knowledge`; `GET /{id}/environments`,
  `PUT /{id}/environments/{env}` (set the agent up in an environment),
  `POST /{id}/environments/{env}/copy-from/{source}` (copy settings, knowledge, flows and test
  cases; the target's own `endpoint_url` / `auth_header` are given, the call source is not
  copied).
- `/runs` — `POST /scenarios` (generate for review), `POST /scenarios/one`, `POST /test-cases`
  (save), `POST ""` / `POST /group` (run one / several agents), `GET /{id}`, `GET /{id}/report`,
  `GET /group/{id}`, `GET /group/{id}/report`, `GET /demo/report`.
- `/inventory` — customer × agent combinations, and `/{customer_agent_id}/test-cases`.
- `/conversations/{id}/replay` — re-run one scenario.
- Flows — `/agents/{id}/flows`, `/flows/{id}`, node script/test/run, scenario
  preview/save/list/script/update/delete/run (see `app/routers/flows.py`).
- `/twilio/twiml`, `WS /twilio/media` — Twilio callbacks for the `twilio` voice protocol.
- `GET /health`.

## Configuration (environment variables)
Every setting is an environment variable — nothing environment-specific is hardcoded, so the
same image runs locally, in Docker and in Kubernetes (ConfigMap for settings, Secret for keys).
Locally they come from `.env`; `.env.example` documents **every** variable with its default.

| Group | Variables |
|-------|-----------|
| Secrets | `OPENAI_API_KEY`, `DATABASE_URL`, `TEMPORAL_API_KEY`, `TWILIO_AUTH_TOKEN` |
| Database | `DATABASE_URL`, `DB_SCHEMA` (default `public`; any other schema is created by the migrations) |
| HTTP API | `CORS_ALLOWED_ORIGINS` — the frontend URL(s), comma-separated |
| Temporal | `TEMPORAL_ADDRESS`, `TEMPORAL_NAMESPACE`, `TEMPORAL_TASK_QUEUE`; TLS: `TEMPORAL_API_KEY` (Temporal Cloud), `TEMPORAL_TLS`, `TEMPORAL_TLS_CERT_PATH` / `_KEY_PATH` / `_CA_PATH`, `TEMPORAL_TLS_SERVER_NAME` |
| LLM | `LLM_MODEL`, `RAG_MODEL`, `VOICE_STT_MODEL`, `VOICE_TTS_MODEL`, `VOICE_TTS_VOICE`, `OPENAI_BASE_URL` (proxy / compatible endpoint) |
| Load & cost | `AGENT_CONCURRENCY`, `WORK_CONCURRENCY`, `WORKFLOW_TASK_CONCURRENCY`, `MAX_SCENARIOS`, `PRICE_PER_1K_TOKENS` |
| Timeouts & limits | `AGENT_TIMEOUT_S`, `MAX_TESTER_TURNS`, `DYNAMIC_MAX_TURNS`, `NATIVE_WS_*`, `TWILIO_*_S`, `FLOW_DEFAULT_MAX_SCENARIOS`, `FLOW_HARD_MAX_SCENARIOS` |
| Startup | `SEED_SAMPLE_DATA` (sample agents + demo customers; `false` where they aren't deployed), `MAPPING_PATH`, `INVENTORY_PATH` (e.g. a mounted ConfigMap) |
| Logging | `LOG_LEVEL`, `LOG_FORMAT` (`text` or `json`) |
| Sample agents / Twilio | `SAMPLE_RAG_BOT_URL`, `BANKING_BOT_URL`, … `TELECOM_BOT_URL`; `TWILIO_ACCOUNT_SID`, `TWILIO_FROM_NUMBER`, `PUBLIC_BASE_URL` |

**Probes:** `GET /health` (liveness — the process is up; checks nothing external) and
`GET /ready` (readiness — 200 only when the database is migrated and Temporal is reachable,
503 otherwise).

**Known limitation — Twilio across processes:** Twilio call sessions live in the memory of
the process that placed the call, but Twilio's callbacks (`/twilio/twiml`, `/twilio/media`)
arrive at the API. Runs execute in the worker, so a Twilio *run* only works when callbacks
reach that same process; today only the connection probe (which runs in the API) does. Fixing
this needs a shared session/audio channel between API and worker pods.

## Repo layout
| Path | What |
|------|------|
| `app/` | the AgentShield API, pipeline, Temporal workflows/worker |
| `sample_rag_bot/`, `sample_agents/` | the 6 sample chat agents (:8002–:8007) |
| `sample_voice_bot/` | sample voice agent (:8008) |
| `sample_bot/` | old deterministic bot (:8001) — kept, not used |
| `tests/` | pytest suite (`.venv/bin/pytest`) |
| `app/config.py` | every environment variable, in one place |
| `migrations/`, `alembic.ini` | Alembic database migrations (see **Database migrations**) |
| `scripts/` | smoke tests, curl helpers, one-time `sqlite_to_postgres.py` migration. The `test_phase*.sh` scripts are historical and still expect the backend on :8000 |
| `docs/` | `PROJECT_GUIDE.md` (full walkthrough), `PHASES.md` (build history), `agent_kbs/` (sample agents' knowledge files to upload) |
| `recordings/` | leftover WAV files from a removed conversation-recording feature; nothing writes here now |
| `docker-compose.yml`, `Dockerfile`, `docker/` | run everything in Docker |

## Feature notes
- **Custom guidance & edge cases** — optional box on the Configure step. Your domain notes are
  refined by the generator and at least 3 scenarios are targeted at them.
- **System-failure testing** — a fault class AgentShield simulates at the HTTP layer, so it works
  on any endpoint: `api_unreachable`, `api_error` (5xx), `api_timeout`, `malformed_response`.
  Judged deterministically → a **system** failure category with infrastructure-oriented fixes
  (retries, timeouts, monitoring).
- **Cost & latency** — the report's performance panel aggregates avg/max latency, total tokens,
  and estimated $ cost across the agent's turns. Tune the rate with `PRICE_PER_1K_TOKENS` in `.env`.
- **Bring your own endpoint** — register any HTTP or voice agent (name, URL, response dot-path,
  request template, optional auth header, advanced settings). Custom agents get conversation +
  system-failure tests;
  agent-cooperative faults (tool_timeout/stale_doc) only apply to agents that honor a `faults`
  field the way the sample agents do.
