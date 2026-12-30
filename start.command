#!/bin/bash
# Double-click this file on a Mac (or run: bash start.command). Keep the window open while you use the page.
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is needed: install it from https://www.python.org/downloads/ and double-click this file again."
  read -r -p "Press Enter to close." _; exit 1
fi
[ -d .venv ] || { echo "First start: setting up..."; python3 -m venv .venv || exit 1; }
. .venv/bin/activate
pip install -q --disable-pip-version-check -r requirements.txt || { read -r -p "Setup failed. Press Enter to close." _; exit 1; }
python ui.py
