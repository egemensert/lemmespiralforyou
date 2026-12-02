#!/bin/bash
# Double-click to start the heart-rate monitor (macOS), then open http://localhost:8006.
# The first time it sets up Python and the packages (a minute or two). Close this window to stop it.
cd "$(dirname "$0")" || exit 1
PORT=8006
URL="http://localhost:$PORT"
export PIP_DISABLE_PIP_VERSION_CHECK=1

if lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
  echo "The monitor is already running: opening $URL"
  open "$URL"; exit 0
fi

if [ ! -x .venv/bin/python ]; then
  PY=$(command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3)
  if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
    echo "Python 3.11 or newer is needed. Install it from https://www.python.org/downloads/ and try again."
    read -n 1 -s -r -p "Press any key to close."; exit 1
  fi
  echo "First run: setting up Python…"
  "$PY" -m venv .venv || { read -n 1 -s -r -p "Setup failed. Press any key to close."; exit 1; }
fi
if [ ! -f .venv/.lab-installed ] || [ requirements-lab.txt -nt .venv/.lab-installed ] || [ requirements.txt -nt .venv/.lab-installed ]; then
  echo "Installing packages…"
  .venv/bin/pip install -q -r requirements-lab.txt && touch .venv/.lab-installed \
    || { read -n 1 -s -r -p "Installing failed. Press any key to close."; exit 1; }
fi
if [ ! -f .env ]; then
  echo "No .env file: copy .env.example to .env and fill in SUPABASE_URL, DATABASE_PASSWORD and HR_SOURCE=armband."
  read -n 1 -s -r -p "Press any key to close."; exit 1
fi

echo "Starting the heart-rate monitor at $URL (close this window to stop it)."
( for i in $(seq 1 40); do sleep 0.5; curl -s -o /dev/null "$URL/api/state" && { open "$URL"; break; }; done ) &
exec .venv/bin/uvicorn monitor:app --port $PORT
