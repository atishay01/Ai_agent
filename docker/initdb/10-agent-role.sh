#!/bin/sh
# Runs once, on first start of an empty Postgres volume (the official
# image executes everything in /docker-entrypoint-initdb.d).
#
# Creates the read-only ``olist_agent`` role *before* the ETL loads any
# data. The seed script sets default privileges, so every table and
# mart_* view the ETL creates afterwards is readable by that role.
#
# To (re-)run it against an existing volume:
#   docker compose exec db sh /docker-entrypoint-initdb.d/10-agent-role.sh
set -eu

if [ -z "${PG_PASSWORD_AGENT:-}" ]; then
    echo "10-agent-role: PG_PASSWORD_AGENT is empty - not creating the read-only role" >&2
else
    psql -v ON_ERROR_STOP=1 \
         -v agent_password="$PG_PASSWORD_AGENT" \
         --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
         -f /seed/seed_readonly_user.sql
fi
