#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python; fi
if [[ ! -f web/.next/BUILD_ID ]]; then (cd web && npm run build); fi
"$python_bin" -m uvicorn app:app --host 127.0.0.1 --port 8123 --no-access-log --limit-concurrency 24 &
api_pid=$!
web_pid=''
cleanup() {
    kill "$api_pid" 2>/dev/null || true
    if [[ -n "$web_pid" ]]; then kill "$web_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 0' INT TERM
cd web
./node_modules/.bin/next start -H 0.0.0.0 -p 8501 &
web_pid=$!
wait -n "$api_pid" "$web_pid"
