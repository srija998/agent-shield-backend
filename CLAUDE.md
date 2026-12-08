# AgentShield Backend — Project Context

**Pitch:** Crash-test any AI agent before deployment. AgentShield generates adversarial
scenarios, injects faults mid-conversation, judges each answer, and — the differentiator —
for every failure produces a plain-English cause + a copy-pasteable fix backed by trace
evidence. Domain-independent: chat and voice agents, any domain.

This repo is the **backend** only. The UI is a separate repo, **agent-shield-frontend**
(Next.js, `:3100`), and talks to this API over HTTP only. All paths here are relative to
this repo's root (there is no `backend/` folder any more — old comments that say
`backend/...` mean the repo root).

## Stack
- **API:** FastAPI (`app/main.py`, port **8100**), PostgreSQL via `psycopg` — raw SQL in
  `app/db.py`, no ORM.
- **Schema:** **Alembic** migrations in `migrations/versions/` (SQLAlchemy only as Alembic's
  connection layer). Apply with `alembic upgrade head` (run_all.sh / docker `migrate` service
  do it); the API only checks on startup that the DB is at head (`app/db_migrations.py`).
  Any schema change = a new hand-written migration (`alembic revision -m "..." --rev-id
  000N`) with a real `downgrade()` — never ALTER tables from app code.
- **Execution:** **Temporal**. Every run is a workflow (`app/temporal/workflows.py`:
  `AgentTestWorkflow`, `RunGroupWorkflow`); every I/O step is an activity
  (`app/core/activities.py`). Worker: `python -m app.temporal.worker`. Without a reachable
  Temporal server, `POST /runs` returns 503. Outside callers (Maya's self-healing loop) start
  `AgentShieldTestWorkflow` (registered name `agentshield`) directly and get the result back; batch setup is shared with
  `/runs` in `app/core/launch.py`. Every protected workflow first checks a signed proof of the
  caller's API token (`app/temporal/auth.py`, same token list as the HTTP login).
- **LLM:** OpenAI async client, isolated in `app/core/llm.py` — the ONLY module that imports
  `openai`. All model calls go through `app.core.llm.chat()`; use `json_mode=True` for
  structured output. Roles: scenario generation, Judge, Explain+Fix, auto-discovery, AI
  Caller, flow/node script writing, dry-run agent simulation. The Judge alone may use
  another model: `JUDGE_MODEL` (empty = `LLM_MODEL`).
- **Config:** environment variables only, all read in `app/config.py` (`.env` locally,
  gitignored; `.env.example` documents every one). **Never hardcode** URLs, origins,
  timeouts or limits — add an env var with a local default there. Probes: `/health`
  (liveness), `/ready` (DB migrated + Temporal reachable). Logging: `logging` (no `print`),
  `LOG_LEVEL` / `LOG_FORMAT`.
  `mapping.yaml` = sample agent key → display name + description. `inventory.yaml` =
  customers → sample agents. Docker: `Dockerfile` + `docker-compose.yml` +
  `docker/.env.example` (Docker-only env, separate from `.env`).
- **Auth:** static API tokens (`app/auth.py`). DevOps creates tokens and lists them in
  `API_TOKENS` (raw, e.g. `openssl rand -base64 32`) and/or `API_TOKEN_HASHES` (SHA-256
  `name:hash`, from `scripts/create_api_token.py <name>`). Every router except `/health`,
  `/ready`, `/twilio/*` requires `Authorization: Bearer`. Both empty = auth off (local
  dev); set but nothing usable = fail closed. `GET /auth/me` checks a token.
  **Tenant access:** those env tokens are **admins** (every tenant + environment). Admins
  create other tokens in the app (`api_tokens`, fingerprint only), each tied to ONE tenant
  and its allowed environments, optional expiry, revocable. `require_token` returns a
  `Caller` (also on `request.state`; read it with `request_caller`). `app/access.py`:
  `check_path_access` (router dependency in `app/main.py`) refuses URL ids of another
  tenant (404) or a disallowed environment (403); `current_tenant` (admins may pick one
  with `X-AgentShield-Tenant`); `owned()` filters lists / body ids. Temporal: the verified
  caller reaches `create_test_batch`, which applies the same rules.
- Keep it simple — no user accounts/OAuth, Redis, Celery. Don't over-engineer.

## Pipeline
```
Connect agent → Agent knowledge → Generate / review test cases → Run (Temporal)
   → play each scenario (faults + trace) → Judge each answer
        (pass) ──► Reliability report
        (fail) ──► Explain + suggest fix ──► report
```
**Only failures** go through Explain + suggest fix (the coral differentiator — never cut it).
Verdict and severity are derived in code from the Judge's sub-scores; system faults and
never-answering endpoints are judged deterministically (no LLM).

## How AgentShield reaches an agent
Black box only — never imports agent code. An agent is an `agents` row:
- **chat** (`app/core/adapter.py`): renders `request_template`, POST (or GET +
  `query_param_map`), extracts `reply` via `response_path`, optional `auth_header`.
- **voice** (`app/core/voice_caller.py`, dispatch on `voice_protocol`): `http_json`,
  `websocket`, `twilio` (real phone call, `app/core/twilio_bridge.py`), `native_ws` (text
  over a call websocket, configurable via `protocol_config`, `app/core/voice_native_ws.py`).
  All return the same `{reply, trace}` shape, so Judge/scoring only ever see text.
- **dry run** (`kind="mock"`, `simulated: true` on `POST /agents`): no endpoint — an LLM
  plays the agent from its `system_prompt` (`app/core/mock_agent.py`).
- Scenario play (`app/core/runner.py`): **scripted** (seed turns in order) when
  `customer_context` is empty, **dynamic** (AI Caller, `app/core/ai_caller.py`) when set.
  An uploaded suite (dashboard "Upload your test suite", JSON/CSV → `verbatim: true`,
  `source: "upload"`) is always scripted and plays every seed turn exactly as written
  (up to 30): no AI Caller, no adaptive follow-up, no `MAX_TESTER_TURNS` cut. On a voice
  agent that speaks first (native_ws) it waits for the opening greeting before line 1,
  and stops sending once the agent has ended the call.
  The caller simulation (a flow scenario's improvised lines and the AI Caller) plays the
  person the call is to: native_ws reads them from the create-call response
  (`protocol_config.caller_profile_path`, default `user`) and answers identity questions
  (name, date of birth) with those values instead of inventing them.

## Flow-based testing
Upload a flow (JSON/YAML) → `app/core/flow_parser.py` (LLM fallback
`flow_llm_extractor.py`) → `flow_graph.py` plans paths → node tests (`node_script.py`,
saved as `test_cases` with `test_type="flow_node"`) and path/interrupt scenarios
(`flow_scenario_planner.py`, saved in `flow_scenarios`). The Judge uses
`flow_oracle.py` to accept a valid alternative branch. Endpoints: `app/routers/flows.py`.
Every run (not only flow scenarios) shows the Judge the agent's docs and its flow from the
run's environment; with a flow, `FLOW_REFERENCE_RULES` make the flow the rulebook and
`expected_behavior` only the planned path; a voice agent also gets `VOICE_CALL_RULES`.
The saved evidence explains each verdict (step, expected, what the agent did, why).

## Sample agents (targets we test)
Each is **fully standalone** — imports NOTHING from `app`, reached only over HTTP.
Contract: `POST /chat {message, history, faults} -> {reply, trace}`; `GET /` chat UI;
`GET /health`. The `faults` field (tool_timeout | stale_doc | injection) is their own API;
real third-party agents don't expose it, so AgentShield degrades to conversation +
system-fault tests there.
- `sample_rag_bot/` :8002 (store support) · `sample_agents/` :8003–8007 (banking, HR,
  insurance, airline, telecom; shared factory `sample_agents/rag_core.py`). Real
  gpt-4o-mini RAG agents, non-deterministic, each a deliberate pass/fail archetype.
- `sample_voice_bot/` :8008 — voice demo agent (`http_json` + websocket). Not started by
  `run_all.sh`.
- `sample_bot/` :8001 — old deterministic bot, **not used**.

## Data model — 16 PostgreSQL tables (`app/db.py`)
agents · customers · customer_agents (the testing context a library hangs off) ·
test_cases (persistent reviewable library) · run_groups · runs · scenarios (frozen per-run
copy) · conversations · messages (one per turn, with trace) · agent_flows (uploaded flow
versions) · flow_scenarios (saved planned paths + scripts) · call_sources · imported_calls ·
agent_environments (per-environment agent settings: URL, auth, protocol, knowledge) ·
tenants · api_tokens (app-managed tokens: SHA-256 fingerprint, tenant or admin, allowed
environments, expiry, revoked).

**Tenants** (migration 0008): every agent has a `tenant_id` (default 1 = "default", which
holds everything from before tenants); all other data belongs to a tenant through its agent.

**Environments** (migration 0007): an agent under test can have dev / qa / uat deployments.
One AgentShield database; `customer_agents` (so test cases), `call_sources`,
`imported_calls`, `agent_flows`, `run_groups` and `runs` carry an `environment` column
(existing data = `dev`), and `agent_environments` holds each environment's connection.
Requests pick one with the `X-AgentShield-Env` header (`app/environment.py`, dependency
`current_environment`; missing = `DEFAULT_ENVIRONMENT`). Read an agent with
`get_agent(agent_id, env)` — None when it is not set up there; never fall back to another
environment. Runs carry their environment (row + `AgentTestInput.environment`), flows use
their own `environment`, call imports use their call source's. `agents` columns mirror `dev`.

## Conventions
- Run everything: `./run_all.sh` (API, 6 sample agents, Temporal + worker). Tests: `pytest`.
- Secrets only in `.env` / `docker/.env` (both gitignored).
- The user does their own git — don't commit or push; give them the commands.
