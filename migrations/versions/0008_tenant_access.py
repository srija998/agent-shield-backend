"""Tenant access: tenants, API tokens managed in the app, and each agent's tenant.

  * tenants          the clients AgentShield is used for (e.g. client_a). The first one,
                     "default" (id 1), gets every agent that already exists.
  * api_tokens       tokens an admin creates in the app instead of DevOps editing
                     API_TOKENS. Only the SHA-256 fingerprint is stored (same as
                     API_TOKEN_HASHES). A token is either an admin (every tenant and every
                     environment, can manage tokens) or belongs to ONE tenant and lists the
                     environments it may test in. Tokens in API_TOKENS / API_TOKEN_HASHES
                     stay valid as admins.
  * agents.tenant_id everything else (test cases, flows, call sources, runs, reports) hangs
                     off an agent, so the agent's tenant is the tenant of all of it.

Timestamps are ISO-8601 UTC text, like every other table.

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-26
"""
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE tenants (
            id          SERIAL PRIMARY KEY,
            name        TEXT NOT NULL UNIQUE,
            created_at  TEXT NOT NULL
        );
        INSERT INTO tenants (name, created_at)
        VALUES ('default', to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'));

        CREATE TABLE api_tokens (
            id            SERIAL PRIMARY KEY,
            name          TEXT NOT NULL,
            token_hash    TEXT NOT NULL UNIQUE,          -- SHA-256 hex; never the token
            tenant_id     INTEGER REFERENCES tenants(id),
            is_admin      BOOLEAN NOT NULL DEFAULT false,
            environments  TEXT[] NOT NULL DEFAULT '{}',  -- e.g. {dev,qa}; admins: all
            expires_at    TEXT,                          -- NULL = never
            last_used_at  TEXT,
            revoked_at    TEXT,                          -- set = refused from then on
            created_at    TEXT NOT NULL,
            -- A non-admin token always belongs to exactly one tenant.
            CHECK (is_admin OR tenant_id IS NOT NULL)
        );
        CREATE INDEX api_tokens_tenant ON api_tokens (tenant_id);

        -- DEFAULT 1 = "default": created first in this brand-new table, so always id 1.
        -- An agent added without a tenant (seeding, old scripts) lands there.
        ALTER TABLE agents ADD COLUMN tenant_id INTEGER NOT NULL DEFAULT 1 REFERENCES tenants(id);
        CREATE INDEX agents_tenant ON agents (tenant_id);
        """
    )


def downgrade() -> None:
    # Without tenant_id, agents of different tenants could no longer be told apart.
    op.execute(
        """
        DO $$
        BEGIN
            IF (SELECT count(DISTINCT tenant_id) FROM agents) > 1 THEN
                RAISE EXCEPTION 'Cannot downgrade 0008: agents belong to more than one tenant';
            END IF;
        END $$;
        """
    )
    op.execute(
        """
        DROP INDEX agents_tenant;
        ALTER TABLE agents DROP COLUMN tenant_id;
        DROP TABLE api_tokens;
        DROP TABLE tenants;
        """
    )
