#!/bin/sh
# Execute only within a bounded private PostgreSQL session approved by the owner.
set -eu
umask 077
exec .venv/bin/python scripts/cpai-m2-session.py "$@"
