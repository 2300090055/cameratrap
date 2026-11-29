@echo off
cd /d %~dp0
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
pip install -q -r requirements.txt
cd backend
if not exist ..\data\models\bundle.json (
  python -m camtrap reproduce
  python -m camtrap negative-tests
  python -m camtrap report
)
echo Dashboard: http://127.0.0.1:8000
python -m camtrap serve --host 127.0.0.1 --port 8000
