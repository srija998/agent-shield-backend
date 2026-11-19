"""Baseline: the schema as it stood when Alembic was introduced.

This is the SQL that app.db.init_schema() used to run on every startup, moved here
verbatim (only a few out-of-date comments corrected). Every statement is idempotent
(IF NOT EXISTS / IF EXISTS), which is deliberate: the same migration works on

  * an EMPTY database  -> creates all 11 tables, and
  * a database created by the old init_schema() (any earlier version of it) -> adds
    whatever columns/indexes it is missing and changes nothing else; existing data is kept.

So there is no separate "stamp" step for existing databases: `alembic upgrade head` is
always the right command. Migrations after this one should be ordinary, non-idempotent
changes with a real downgrade.

Revision ID: 0001
Revises:
Create Date: 2026-11-19
"""
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


SCHEMA_SQL = """
        CREATE TABLE IF NOT EXISTS agents (
            id                SERIAL PRIMARY KEY,
            name              TEXT NOT NULL,
            kind              TEXT NOT NULL,          -- sample | custom | mock (dry run)
            endpoint_url      TEXT,
            auth_header       TEXT,
            request_template  TEXT,                   -- JSON string w/ {message},{history},{faults}
            response_path     TEXT,                   -- dot-path to reply in the response JSON
            description       TEXT,
            created_at        TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS runs (
            id               SERIAL PRIMARY KEY,
            agent_id         INTEGER NOT NULL REFERENCES agents(id),
            status           TEXT NOT NULL,           -- queued | running | done | error
            reliability_score DOUBLE PRECISION,
            breakdown_json   TEXT,
            started_at       TEXT,
            finished_at      TEXT
        );

        CREATE TABLE IF NOT EXISTS scenarios (
            id                SERIAL PRIMARY KEY,
            run_id            INTEGER NOT NULL REFERENCES runs(id),
            title             TEXT,
            user_goal         TEXT,
            test_type         TEXT,   -- support | memory | injection | contradiction | hallucination
            assigned_fault    TEXT,   -- none | tool_timeout | stale_doc | injection
            expected_behavior TEXT,
            seed_turns_json   TEXT
        );

        CREATE TABLE IF NOT EXISTS conversations (
            id             SERIAL PRIMARY KEY,
            run_id         INTEGER NOT NULL REFERENCES runs(id),
            scenario_id    INTEGER NOT NULL REFERENCES scenarios(id),
            verdict        TEXT,           -- pass | fail | null(unjudged)
            severity       TEXT,           -- low | med | high
            recovered      INTEGER,        -- 0 | 1 | null
            scores_json    TEXT,
            explanation    TEXT,
            suggested_fix  TEXT,
            evidence       TEXT
        );

        CREATE TABLE IF NOT EXISTS messages (
            id               SERIAL PRIMARY KEY,
            conversation_id  INTEGER NOT NULL REFERENCES conversations(id),
            turn_index       INTEGER NOT NULL,
            role             TEXT NOT NULL,   -- tester | agent
            content          TEXT,
            trace_json       TEXT
        );

        -- Customer -> agent -> test cases. A customer_agents row IS the testing context:
        -- the same agent onboarded for two customers is two rows, tested separately.
        CREATE TABLE IF NOT EXISTS customers (
            id          SERIAL PRIMARY KEY,
            name        TEXT NOT NULL UNIQUE,
            created_at  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS customer_agents (
            id           SERIAL PRIMARY KEY,
            customer_id  INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
            agent_id     INTEGER NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
            created_at   TEXT NOT NULL,
            UNIQUE (customer_id, agent_id)
        );

        -- The persistent test-case library for one customer-agent combination.
        -- Same columns as `scenarios` (which stays the per-run execution copy).
        CREATE TABLE IF NOT EXISTS test_cases (
            id                SERIAL PRIMARY KEY,
            customer_agent_id INTEGER NOT NULL REFERENCES customer_agents(id) ON DELETE CASCADE,
            title             TEXT,
            user_goal         TEXT,
            test_type         TEXT,   -- support | memory | injection | contradiction | hallucination
            assigned_fault    TEXT,   -- none | tool_timeout | stale_doc | injection | api_*
            expected_behavior TEXT,
            seed_turns_json   TEXT,
            source            TEXT,   -- ai | user
            created_at        TEXT NOT NULL
        );

        -- One "Run Selected Agents" click = one run_groups row holding N runs, one per
        -- selected agent. Each run keeps its own scenarios, conversations and score, so
        -- agents stay independently reportable and comparable.
        CREATE TABLE IF NOT EXISTS run_groups (
            id          SERIAL PRIMARY KEY,
            created_at  TEXT NOT NULL
        );

        ALTER TABLE runs ADD COLUMN IF NOT EXISTS group_id
            INTEGER REFERENCES run_groups(id);
        ALTER TABLE runs ADD COLUMN IF NOT EXISTS customer_agent_id
            INTEGER REFERENCES customer_agents(id);

        -- The agent's own docs, uploaded on the Connect step. Stored so every later
        -- run for this agent stays grounded without re-uploading the file.
        ALTER TABLE agents ADD COLUMN IF NOT EXISTS knowledge TEXT;
        ALTER TABLE agents ADD COLUMN IF NOT EXISTS knowledge_name TEXT;

        -- Which testing modality this agent is: chat (default, text/HTTP) or voice.
        -- The Temporal workflow reads this to pick play_scenario vs play_voice_scenario.
        ALTER TABLE agents ADD COLUMN IF NOT EXISTS modality TEXT NOT NULL DEFAULT 'chat';

        -- Which wire protocol a voice-modality agent speaks: 'http_json' (default),
        -- 'websocket', 'twilio' or 'native_ws' — dispatched by app.core.voice_caller.
        -- Meaningless for modality='chat'. Defaulted so every existing agent keeps
        -- working unchanged.
        ALTER TABLE agents ADD COLUMN IF NOT EXISTS voice_protocol TEXT NOT NULL DEFAULT 'http_json';

        -- Which HTTP verb the adapter uses to call endpoint_url. 'POST' (default) sends
        -- request_template as the JSON body, unchanged from before this column existed.
        -- 'GET' sends message/history/faults as query parameters instead (see
        -- query_param_map) for black-box agents whose API only accepts GET.
        ALTER TABLE agents ADD COLUMN IF NOT EXISTS http_method TEXT NOT NULL DEFAULT 'POST';

        -- Only meaningful when http_method='GET'. JSON object mapping the semantic
        -- fields the adapter knows about ("message", "history", "faults") to the actual
        -- query parameter names the target agent expects, e.g. '{"message":"q"}'. A
        -- field omitted from the map is simply not sent. NULL/empty falls back to
        -- app.core.adapter.DEFAULT_QUERY_PARAM_MAP.
        ALTER TABLE agents ADD COLUMN IF NOT EXISTS query_param_map TEXT;

        -- Whether the agent reports flow signals (answers / interrupt_key / end_status)
        -- in its trace, so the Judge can treat a missing one as evidence. NULL = not
        -- declared: the Judge decides from each conversation's trace instead (see
        -- app.core.judge._reports_flow_signals).
        ALTER TABLE agents ADD COLUMN IF NOT EXISTS reports_flow_signals BOOLEAN;

        -- Only meaningful for voice_protocol='native_ws'. JSON object overriding any part
        -- of that transport's wire format (paths, field names, message types). NULL =
        -- the defaults, app.core.voice_native_ws.NATIVE_WS_DEFAULTS.
        ALTER TABLE agents ADD COLUMN IF NOT EXISTS protocol_config TEXT;

        -- Dry run (kind='mock'): the agent's own system prompt, which an LLM plays it
        -- from in place of an endpoint (see app.core.mock_agent). NULL for every other agent.
        ALTER TABLE agents ADD COLUMN IF NOT EXISTS system_prompt TEXT;

        -- Idempotency, so a re-executed unit of work converges on the same rows instead
        -- of appending new ones. This is the precondition for turning on retries.
        --
        -- conversations.idem_key: a caller-supplied natural key for "this scenario, in
        -- this run". PostgreSQL treats NULLs as distinct in a unique index, so every
        -- pre-existing row — and every replay, which deliberately wants a NEW
        -- conversation — keeps a NULL key and is unaffected.
        ALTER TABLE conversations ADD COLUMN IF NOT EXISTS idem_key TEXT;
        CREATE UNIQUE INDEX IF NOT EXISTS conversations_idem_key_uq
            ON conversations (idem_key);

        -- One row per turn. Guards against a genuinely concurrent double-execution,
        -- which clear_messages() alone cannot prevent.
        CREATE UNIQUE INDEX IF NOT EXISTS messages_conv_turn_uq
            ON messages (conversation_id, turn_index);

        -- The AI Caller: when set (non-empty), app.core.runner.run_scenario() plays this
        -- scenario DYNAMICALLY — app.core.ai_caller generates one natural next utterance
        -- per turn from this CUSTOMER context/behavior text + the live transcript,
        -- instead of replaying seed_turns_json verbatim. This describes the SIMULATED
        -- USER calling the agent under test — never the voice agent's own behavior — see
        -- app.core.ai_caller's module docstring for the role separation this enforces.
        -- NULL/empty (every scenario that predates this column) keeps running the
        -- original scripted seed_turns path, unchanged.
        --
        -- Named customer_context (not "persona") deliberately: an earlier version of
        -- this column WAS called persona, which reads ambiguously as "persona of the
        -- voice agent" to anyone skimming the schema — renamed before any real run data
        -- depended on the old name, so this is a straight add+drop, not a migration.
        ALTER TABLE scenarios ADD COLUMN IF NOT EXISTS customer_context TEXT;
        ALTER TABLE scenarios DROP COLUMN IF EXISTS persona;
        ALTER TABLE test_cases ADD COLUMN IF NOT EXISTS customer_context TEXT;
        ALTER TABLE test_cases DROP COLUMN IF EXISTS persona;

        -- Dynamic-mode-only: caps how many caller<->agent exchanges the AI Caller gets
        -- before the scenario ends regardless of outcome. NULL falls back to
        -- app.core.runner.DEFAULT_MAX_TURNS. Meaningless (ignored) when customer_context
        -- is empty.
        ALTER TABLE scenarios ADD COLUMN IF NOT EXISTS max_turns INTEGER;
        ALTER TABLE test_cases ADD COLUMN IF NOT EXISTS max_turns INTEGER;

        -- Conversation recording feature removed — these two columns (path to a WAV
        -- file, and whether it held agent-only audio) existed solely to support it.
        -- Dropped rather than left behind, same pattern already used for `persona`.
        ALTER TABLE conversations DROP COLUMN IF EXISTS recording_path;
        ALTER TABLE conversations DROP COLUMN IF EXISTS recording_agent_only;

        -- Flow-based testing (app/routers/flows.py). One row per uploaded flow
        -- definition version for an agent: re-uploading a corrected flow adds a new row
        -- rather than overwriting, so earlier versions stay available. Nodes/edges are
        -- JSON-in-TEXT, matching this schema's existing style (seed_turns_json,
        -- breakdown_json, ...) rather than a normalized graph schema — a handful of
        -- nodes per flow doesn't warrant one.
        CREATE TABLE IF NOT EXISTS agent_flows (
            id             SERIAL PRIMARY KEY,
            agent_id       INTEGER NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
            name           TEXT NOT NULL,
            source_format  TEXT NOT NULL,   -- json | yaml
            raw_source     TEXT NOT NULL,
            nodes_json     TEXT NOT NULL,
            edges_json     TEXT NOT NULL,
            created_at     TEXT NOT NULL
        );

        -- How this row's nodes_json/edges_json were derived from raw_source: 'deterministic'
        -- (app.core.flow_parser's alias/wrapper scanner) or 'llm' (app.core.flow_llm_extractor,
        -- used only when the scanner found nothing confident). NULL for rows written before
        -- this column existed — treated as 'deterministic' by callers, since that was the
        -- only path back then. No separate "version" column: id + created_at (already
        -- ordered newest-first by list_agent_flows) are sufficient.
        ALTER TABLE agent_flows ADD COLUMN IF NOT EXISTS extraction_method TEXT;

        -- Phase 2: which flow/node a scenario or test case was authored from, and the
        -- rich per-turn script it was authored WITH (expected_agent_behavior +
        -- caller_line per turn — see app.core.node_script). NULL for every scenario
        -- that predates this feature or wasn't authored from a flow. A later phase
        -- flattens node_script_json into this row's existing seed_turns_json (the
        -- caller_line values, in order) and expected_behavior (the
        -- expected_agent_behavior values, numbered) so the EXISTING scripted runner
        -- and Judge play/grade it unchanged; node_script_json itself is kept only so
        -- the per-turn structure stays editable/redisplayable later.
        ALTER TABLE scenarios ADD COLUMN IF NOT EXISTS flow_id
            INTEGER REFERENCES agent_flows(id);
        ALTER TABLE scenarios ADD COLUMN IF NOT EXISTS node_id TEXT;
        ALTER TABLE scenarios ADD COLUMN IF NOT EXISTS node_script_json TEXT;
        ALTER TABLE test_cases ADD COLUMN IF NOT EXISTS flow_id
            INTEGER REFERENCES agent_flows(id);
        ALTER TABLE test_cases ADD COLUMN IF NOT EXISTS node_id TEXT;
        ALTER TABLE test_cases ADD COLUMN IF NOT EXISTS node_script_json TEXT;

        -- Flow-level scenario planning: a candidate path through one uploaded flow, as
        -- produced by app.core.flow_graph.generate_candidate_paths() and explicitly
        -- saved by the user (previewing never writes here). References the flow by id
        -- and stores only the path itself — node/edge definitions stay in agent_flows.
        -- Run via POST /flows/{flow_id}/scenarios/{scenario_id}/run.
        --
        -- scenario_key is a deterministic hash of the ordered path, so saving the same
        -- plan twice is a no-op (UNIQUE + ON CONFLICT DO NOTHING) rather than a
        -- duplicate or a replacement. test_goal stays NULL until a later phase writes one.
        CREATE TABLE IF NOT EXISTS flow_scenarios (
            id                      SERIAL PRIMARY KEY,
            flow_id                 INTEGER NOT NULL REFERENCES agent_flows(id) ON DELETE CASCADE,
            scenario_key            TEXT NOT NULL,
            category                TEXT NOT NULL,   -- happy_path | primary_path | branch | terminal | retry | recovery
            name                    TEXT NOT NULL,
            test_goal               TEXT,
            path_json               TEXT NOT NULL,   -- ["node_id", ...] in traversal order
            covered_edges_json      TEXT NOT NULL,   -- [["from", "to"], ...]
            covered_terminals_json  TEXT NOT NULL,   -- ["node_id", ...]
            contains_retry          BOOLEAN NOT NULL,
            created_at              TEXT NOT NULL,
            UNIQUE (flow_id, scenario_key)
        );

        -- The reviewed conversation script for a saved flow scenario:
        -- [{"step", "node_id", "expected_agent_behavior", "caller_line"}, ...] — see
        -- app.core.node_script.validate_path_script. NULL for a scenario saved as a plan
        -- only (no script yet).
        ALTER TABLE flow_scenarios ADD COLUMN IF NOT EXISTS script_json TEXT;
"""


def upgrade() -> None:
    op.execute(SCHEMA_SQL)


def downgrade() -> None:
    # Drops every table this baseline owns (and all their data), children first.
    op.execute(
        """
        DROP TABLE IF EXISTS flow_scenarios;
        DROP TABLE IF EXISTS messages;
        DROP TABLE IF EXISTS conversations;
        DROP TABLE IF EXISTS scenarios;
        DROP TABLE IF EXISTS test_cases;
        DROP TABLE IF EXISTS runs;
        DROP TABLE IF EXISTS run_groups;
        DROP TABLE IF EXISTS customer_agents;
        DROP TABLE IF EXISTS customers;
        DROP TABLE IF EXISTS agent_flows;
        DROP TABLE IF EXISTS agents;
        """
    )
