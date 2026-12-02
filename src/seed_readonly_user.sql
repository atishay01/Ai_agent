-- =====================================================================
-- Read-only role for the LangChain SQL agent and the dashboard.
--
-- The agent and dashboard connect with this role instead of the admin
-- ``postgres`` user. Even if the application-level SQL guardrail had a
-- bug tomorrow, the database itself would refuse any write — defence
-- in depth.
--
-- This script is idempotent and order-independent: it can run before
-- the ETL (Docker does this at first database start-up) or after it.
--
--   * Objects that already exist (tables AND the mart_* views) get
--     SELECT immediately.
--   * Objects created later by the role running this script (the ETL
--     admin) get SELECT automatically via default privileges.
--
-- Usage (plain psql — note: pass the password WITHOUT extra quotes,
-- psql quotes it for you via :'agent_password'):
--
--   psql -U postgres -d olist_db \
--        -v agent_password='change_me_to_a_strong_value' \
--        -f src/seed_readonly_user.sql
--
-- The role's password must match ``PG_PASSWORD_AGENT`` in your .env.
-- With docker compose this runs automatically on first start-up
-- (see docker/initdb/10-agent-role.sh).
-- =====================================================================

-- Re-create the role cleanly so the script is safe to run repeatedly.
-- DROP OWNED BY revokes every privilege and default privilege the role
-- holds in this database; without it DROP ROLE fails on the second run.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'olist_agent') THEN
        DROP OWNED BY olist_agent;
        DROP ROLE olist_agent;
    END IF;
END
$$;

CREATE ROLE olist_agent
    WITH LOGIN PASSWORD :'agent_password'
         NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION
         CONNECTION LIMIT 20;

-- Database-level guard rails, independent of table privileges:
--   * every transaction opened by this role is read-only;
--   * runaway queries (a bad LLM-written cross join, say) are killed.
ALTER ROLE olist_agent SET default_transaction_read_only = on;
ALTER ROLE olist_agent SET statement_timeout = '30s';

-- Schema-level: just enough to see what's there.
GRANT USAGE ON SCHEMA public TO olist_agent;
REVOKE CREATE ON SCHEMA public FROM olist_agent;

-- SELECT on everything that exists now (base tables and mart_* views).
GRANT SELECT ON ALL TABLES IN SCHEMA public TO olist_agent;

-- ...and on everything the current role creates from now on, so an ETL
-- re-run (which drops and recreates tables and views) never locks the
-- agent out.
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT ON TABLES TO olist_agent;

-- Sanity-check: list what the role can do (empty before the ETL has run).
\echo
\echo 'Privileges granted to olist_agent:'
SELECT grantee, table_name, privilege_type
FROM information_schema.role_table_grants
WHERE grantee = 'olist_agent'
ORDER BY table_name, privilege_type;
