#!/bin/bash
set -eu
exec "$HOME/.local/share/damascus/env/bin/python" -u "$(dirname "$0")/worker.py" "$@"
