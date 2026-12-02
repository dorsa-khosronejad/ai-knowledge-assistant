#!/usr/bin/env bash
# Starts the API (port 8000) and the Streamlit UI (port 8501). Stop both with Ctrl+C.
set -e
cd "$(dirname "$0")"

python -m uvicorn app.api:app --port 8000 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT
sleep 2

python -m streamlit run streamlit_app.py
