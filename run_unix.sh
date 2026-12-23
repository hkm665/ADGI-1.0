#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
python3 -m adgi.cli examples/jug_3l5l.json
