#!/usr/bin/env bash
# Linux / macOS launcher: ./run_all.sh  (or bash run_all.sh)
set -e
cd "$(dirname "$0")"
python3 run_all.py "$@"
