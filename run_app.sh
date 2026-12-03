#!/usr/bin/env bash
# One-click launcher for macOS / Linux
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is required. Install it from https://www.python.org/downloads/ then run this file again."
  exit 1
fi

if [ ! -d .venv ]; then
  echo "First-time setup: creating a private environment (2-5 minutes)..."
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  python -m pip install --upgrade pip >/dev/null
  pip install -r requirements.txt
else
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

echo "Starting the app... your browser will open automatically."
streamlit run app.py
