#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
python3 -m adgi.induce examples/increment_observations.json --output artifacts/induced_operator.json
python3 -m adgi.cli examples/counter_problem.json --operator-library artifacts/induced_operator.json --history artifacts/induction_demo.jsonl
