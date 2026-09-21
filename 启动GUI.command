#!/bin/bash
cd "$(dirname "$0")" || exit 1

if [ -x "venv/bin/python3" ]; then
    PYTHON="venv/bin/python3"
else
    PYTHON="python3"
    echo "[STTTS] venv not found — using system python3."
    echo "[STTTS] Run auto_install.sh (or: pip3 install -r requirements.txt) for the full setup."
fi

exec "$PYTHON" gui.py
