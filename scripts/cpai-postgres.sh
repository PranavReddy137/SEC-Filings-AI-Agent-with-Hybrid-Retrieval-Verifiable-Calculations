#!/bin/sh
# Explicit, project-local PostgreSQL development runtime. Only fetch uses network.
set -eu
umask 077
root=$(pwd -P)
[ -f "$root/scripts/context.sha256" ] && [ -f "$root/fixtures/cpai-financial-v1/manifest.json" ]
state=$root/.local/cpai-pg
socket=$root/.local/cpai-db
cluster=$state/cluster
prefix=$state/install
pgsha=9d5cd8633043b75740d5d59749c6b7365e6aeb53c47098b1a5e80bb18f87881a
vecsha=cac0b10c360f05b2d521200105ba3697e773d4cd3731f5a915a7e37ebe0bea85
for path in "$root/.local" "$state" "$socket" "$cluster" "$prefix"; do
    [ ! -L "$path" ] || exit 78
done
case "$root" in *"'"*|*"\\"*) echo "Unsupported quoted project path" >&2; exit 78;; esac

download() {
    url=$1 dest=$2 limit=$3
    [ ! -e "$dest" ] && [ ! -L "$dest" ] || return 0
    part=$(mktemp "$state/download.XXXXXXXX")
    if env -i PATH=/usr/bin:/bin /usr/bin/curl -q --fail --silent --show-error --proto '=https' \
        --max-time 90 --max-filesize "$limit" --retry 0 --output "$part" "$url"; then
        mv "$part" "$dest"
    else
        rm -f "$part"
        return 1
    fi
}

case "${1:-}" in
fetch)
    mkdir -p "$state"
    download https://ftp.postgresql.org/pub/source/v16.16/postgresql-16.16.tar.bz2 \
        "$state/postgresql-16.16.tar.bz2" 32000000
    printf '%s  %s\n' "$pgsha" "$state/postgresql-16.16.tar.bz2" | shasum -a 256 -c
    download https://codeload.github.com/pgvector/pgvector/tar.gz/refs/tags/v0.8.7 \
        "$state/pgvector-0.8.7.tar.gz" 2000000
    printf '%s  %s\n' "$vecsha" "$state/pgvector-0.8.7.tar.gz" | shasum -a 256 -c
    ;;
build)
    [ "$(uname -m)" = arm64 ] || exit 78
    printf '%s  %s\n' "$pgsha" "$state/postgresql-16.16.tar.bz2" | shasum -a 256 -c
    printf '%s  %s\n' "$vecsha" "$state/pgvector-0.8.7.tar.gz" | shasum -a 256 -c
    [ -x "$root/.venv/bin/python" ]
    "$root/.venv/bin/python" -I scripts/cpai-postgres-build.py "$state"
    ;;
start)
    [ -x "$prefix/bin/postgres" ] || exit 78
    [ "${#socket}" -lt 85 ] || { echo "Project socket path is too long for macOS" >&2; exit 78; }
    mkdir -m 700 -p "$socket"
    chmod 700 "$socket"
    if [ ! -f "$state/provisioned" ]; then
        [ ! -e "$cluster" ] || { echo "Incomplete cluster. Inspect locally before retrying." >&2; exit 78; }
        "$prefix/bin/initdb" -D "$cluster" -U cpai_bootstrap --locale=C --encoding=UTF8 \
            --auth-local=trust --auth-host=reject --no-instructions >"$state/initdb.log"
        cat >>"$cluster/postgresql.conf" <<EOF
listen_addresses = ''
unix_socket_directories = '$socket'
unix_socket_permissions = 0700
shared_buffers = 64MB
max_connections = 12
dynamic_shared_memory_type = mmap
port = 5432
EOF
        printf 'local postgres cpai_bootstrap trust\nlocal all all reject\n' >"$cluster/pg_hba.conf"
        "$prefix/bin/pg_ctl" -D "$cluster" -l "$state/postgres.log" -w -t 20 start
        if ! env -i PATH=/usr/bin:/bin PGPASSFILE=/dev/null/cpai-disabled PGCONNECT_TIMEOUT=2 "$prefix/bin/psql" \
            -X -w -h "$socket" -U cpai_bootstrap -d postgres -v ON_ERROR_STOP=1 <<'SQL'
CREATE ROLE cpai_migrator LOGIN NOINHERIT;
CREATE ROLE cpai_writer NOLOGIN;
CREATE ROLE cpai_reader NOLOGIN;
CREATE ROLE cpai_ingest LOGIN;
CREATE ROLE cpai_query LOGIN;
GRANT cpai_writer, cpai_reader TO cpai_migrator;
GRANT cpai_writer TO cpai_ingest;
GRANT cpai_reader TO cpai_query;
CREATE DATABASE cpai_m1a_test OWNER cpai_migrator;
REVOKE ALL ON DATABASE cpai_m1a_test FROM PUBLIC;
GRANT CONNECT ON DATABASE cpai_m1a_test TO cpai_ingest, cpai_query;
SQL
        then
            "$prefix/bin/pg_ctl" -D "$cluster" -m fast -w -t 20 stop
            exit 1
        fi
        printf 'local cpai_m1a_test cpai_bootstrap,cpai_migrator trust\nlocal all all reject\n' >"$cluster/pg_hba.conf"
        "$prefix/bin/pg_ctl" -D "$cluster" reload
        # Wait for HBA reload using the one bounded bootstrap session.
        sleep 1
        if ! env -i PATH=/usr/bin:/bin PGPASSFILE=/dev/null/cpai-disabled PGCONNECT_TIMEOUT=2 "$prefix/bin/psql" \
            -X -w -h "$socket" -U cpai_bootstrap -d cpai_m1a_test -v ON_ERROR_STOP=1 <<'SQL'
CREATE EXTENSION vector;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
ALTER ROLE cpai_bootstrap NOLOGIN;
SQL
        then
            "$prefix/bin/pg_ctl" -D "$cluster" -m fast -w -t 20 stop
            exit 1
        fi
        printf 'local cpai_m1a_test cpai_migrator,cpai_ingest,cpai_query trust\nlocal all all reject\n' >"$cluster/pg_hba.conf"
        "$prefix/bin/pg_ctl" -D "$cluster" reload
        touch "$state/provisioned"
    else
        "$prefix/bin/pg_ctl" -D "$cluster" -l "$state/postgres.log" -w -t 20 start
    fi
    ;;
stop)
    "$prefix/bin/pg_ctl" -D "$cluster" -m fast -w -t 20 stop
    ;;
*) echo "Usage: sh scripts/cpai-postgres.sh {fetch|build|start|stop}" >&2; exit 2;;
esac
