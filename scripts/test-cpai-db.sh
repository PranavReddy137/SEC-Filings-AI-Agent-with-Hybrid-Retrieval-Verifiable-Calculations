#!/bin/sh
set -eu
socket=$PWD/.local/cpai-db
endpoint=$socket/.s.PGSQL.5432
local_psql=$PWD/.local/cpai-pg/install/bin/psql
if [ -x "$local_psql" ] && [ ! -L "$local_psql" ]; then
    psql=$local_psql
else
    psql=$(command -v psql || true)
fi
if [ -z "$psql" ] || [ -L .local ] || [ -L "$socket" ] ||
    [ -L "$endpoint" ] || [ ! -S "$endpoint" ]; then
    echo "PENDING: requires psql and a project-owned socket in .local/cpai-db" >&2
    exit 78
fi
case "$(uname -s)" in
    Darwin) socket_access=$(stat -f '%u:%Lp' "$socket");;
    *) socket_access=$(stat -c '%u:%a' "$socket");;
esac
if [ "$socket_access" != "$(id -u):700" ]; then
    echo "Database socket directory must be owned by the current user with mode 0700" >&2
    exit 78
fi
query() {
    env -i PATH=/usr/bin:/bin PGCONNECT_TIMEOUT=2 PGPASSFILE=/dev/null/cpai-disabled \
        PGOPTIONS='-c lock_timeout=2000 -c statement_timeout=10000' \
        "$psql" -X -w -q -A -t -h "$socket" -p 5432 -U cpai_migrator -d cpai_m1a_test \
        -v ON_ERROR_STOP=1 "$@"
}
versions=$(query -c "SELECT current_setting('server_version') || ' | pgvector ' || extversion
    FROM pg_extension WHERE extname = 'vector'
      AND current_setting('server_version_num')::integer >= 150000
      AND current_setting('listen_addresses') = ''")
[ -n "$versions" ] || { echo "Requires PostgreSQL 15+, pgvector and disabled TCP"; exit 78; }
printf 'PostgreSQL %s\n' "$versions"
[ "$(query -c "SELECT public.vector_dims('[1,2,3]'::public.vector)")" = 3 ]
query -f tests/cpai-db.sql
if [ "$(query -c "SELECT to_regnamespace('cpai') IS NULL")" = t ]; then
    query -1 -f migrations/001_cpai_financial.sql -f migrations/002_cpai_fixture.sql
elif [ "$(query -c "SELECT max(version) FROM cpai.schema_version")" = 1 ]; then
    query -1 -f migrations/002_cpai_fixture.sql
fi
if [ "$(query -c 'SELECT max(version) FROM cpai.schema_version')" = 2 ]; then
    query -1 -f migrations/003_cpai_sec.sql
fi
if [ "$(query -c 'SELECT max(version) FROM cpai.schema_version')" = 3 ]; then
    query -1 -f migrations/004_cpai_sec_data_kind.sql
fi
if [ "$(query -c 'SELECT max(version) FROM cpai.schema_version')" = 4 ]; then
    query -1 -f migrations/005_cpai_sec_expansion.sql
fi
[ "$(query -c 'SELECT max(version) FROM cpai.schema_version')" = 5 ]
tmp=$(mktemp -d "$PWD/.local/pytest-db.XXXXXXXX")
CPAI_TEST_POSTGRES=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --offline --frozen pytest -q \
    --basetemp="$tmp" tests/test_postgres.py tests/test_sec_postgres.py
