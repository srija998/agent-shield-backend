"""Environments: test an agent's dev, QA and UAT deployments from one AgentShield.

An agent under test (e.g. Maya) runs in several environments, each at its own address,
with its own token, its own knowledge and its own recorded calls. AgentShield keeps ONE
database and labels everything it stores per agent with the environment it belongs to:

  * agent_environments       one row per agent per environment: the settings that differ
                             between environments (how to reach the agent, and what it
                             knows). Unique on (agent_id, environment).
  * environment column       on customer_agents (so each environment has its own test-case
                             library), call_sources, imported_calls, agent_flows, run_groups
                             and runs. The unique keys of customer_agents, call_sources and
                             imported_calls now include the environment.

Everything that already exists becomes 'dev': each agent's current settings are copied
into its 'dev' row and every existing row is labelled 'dev'. The agents table keeps its
own copy of those columns for now, so downgrading loses nothing.

Downgrade refuses to run while anything is stored for an environment other than 'dev',
because the old unique keys cannot hold two environments' rows for the same agent.

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-26
"""
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

# Tables that get an `environment` column, labelled 'dev' for every existing row.
LABELLED_TABLES = (
    "customer_agents", "call_sources", "imported_calls", "agent_flows", "run_groups", "runs",
)

# The settings that can differ between an agent's environments, copied from `agents`.
ENV_SETTINGS = (
    "endpoint_url", "auth_header", "request_template", "response_path", "http_method",
    "query_param_map", "voice_protocol", "protocol_config", "knowledge", "knowledge_name",
    "system_prompt",
)


def upgrade() -> None:
    cols = ", ".join(ENV_SETTINGS)
    op.execute(
        f"""
        CREATE TABLE agent_environments (
            id                SERIAL PRIMARY KEY,
            agent_id          INTEGER NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
            environment       TEXT NOT NULL,
            endpoint_url      TEXT,
            auth_header       TEXT,
            request_template  TEXT,
            response_path     TEXT,
            http_method       TEXT NOT NULL DEFAULT 'POST',
            query_param_map   TEXT,
            voice_protocol    TEXT NOT NULL DEFAULT 'http_json',
            protocol_config   TEXT,
            knowledge         TEXT,
            knowledge_name    TEXT,
            system_prompt     TEXT,
            created_at        TEXT NOT NULL,
            updated_at        TEXT NOT NULL,
            UNIQUE (agent_id, environment)
        );

        INSERT INTO agent_environments (agent_id, environment, {cols}, created_at, updated_at)
        SELECT id, 'dev', {cols}, created_at, created_at FROM agents;
        """
    )
    for table in LABELLED_TABLES:
        op.execute(f"ALTER TABLE {table} ADD COLUMN environment TEXT NOT NULL DEFAULT 'dev'")

    op.execute(
        """
        ALTER TABLE customer_agents DROP CONSTRAINT customer_agents_customer_id_agent_id_key;
        ALTER TABLE customer_agents ADD CONSTRAINT customer_agents_customer_agent_env_key
            UNIQUE (customer_id, agent_id, environment);

        ALTER TABLE call_sources DROP CONSTRAINT call_sources_agent_id_key;
        ALTER TABLE call_sources ADD CONSTRAINT call_sources_agent_env_key
            UNIQUE (agent_id, environment);

        ALTER TABLE imported_calls DROP CONSTRAINT imported_calls_agent_id_external_id_key;
        ALTER TABLE imported_calls ADD CONSTRAINT imported_calls_agent_env_external_key
            UNIQUE (agent_id, environment, external_id);

        CREATE INDEX runs_agent_environment ON runs (agent_id, environment);
        CREATE INDEX agent_flows_agent_environment ON agent_flows (agent_id, environment);
        """
    )


def downgrade() -> None:
    checks = " UNION ALL ".join(
        f"SELECT '{t}' WHERE EXISTS (SELECT 1 FROM {t} WHERE environment <> 'dev')"
        for t in (*LABELLED_TABLES, "agent_environments")
    )
    op.execute(
        f"""
        DO $$
        DECLARE t TEXT;
        BEGIN
            SELECT string_agg(x, ', ') INTO t FROM ({checks}) AS found(x);
            IF t IS NOT NULL THEN
                RAISE EXCEPTION 'Cannot downgrade 0007: non-dev environment data in %', t;
            END IF;
        END $$;
        """
    )
    op.execute(
        """
        DROP INDEX agent_flows_agent_environment;
        DROP INDEX runs_agent_environment;

        ALTER TABLE imported_calls DROP CONSTRAINT imported_calls_agent_env_external_key;
        ALTER TABLE imported_calls ADD CONSTRAINT imported_calls_agent_id_external_id_key
            UNIQUE (agent_id, external_id);

        ALTER TABLE call_sources DROP CONSTRAINT call_sources_agent_env_key;
        ALTER TABLE call_sources ADD CONSTRAINT call_sources_agent_id_key UNIQUE (agent_id);

        ALTER TABLE customer_agents DROP CONSTRAINT customer_agents_customer_agent_env_key;
        ALTER TABLE customer_agents ADD CONSTRAINT customer_agents_customer_id_agent_id_key
            UNIQUE (customer_id, agent_id);
        """
    )
    for table in LABELLED_TABLES:
        op.execute(f"ALTER TABLE {table} DROP COLUMN environment")
    op.execute("DROP TABLE agent_environments")
