#!/usr/bin/env bash
# One-command setup + reproduce + serve (Linux/macOS). Windows: see run.bat
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -q -r requirements.txt
cd backend
if [ ! -f ../data/models/bundle.json ]; then python -m camtrap reproduce; python -m camtrap negative-tests; python -m camtrap report; fi
echo "Dashboard: http://127.0.0.1:8000"
python -m camtrap serve --host 127.0.0.1 --port "${PORT:-8000}"
