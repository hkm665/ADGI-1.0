#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
echo "[1/10] Integrated validation matrix"
python3 -m adgi.system_validation --project-root . --output artifacts/alpha88_validation_matrix.json

echo "[2/10] Full unit test suite"
python3 -m unittest discover -s tests -q

echo "[3/10] ACS 0.4 report"
python3 scripts/run_acs04.py

echo "[4/10] ACS 0.5 report"
python3 scripts/run_acs05.py

echo "[5/10] ACS 0.6 report"
python3 scripts/run_acs06.py

echo "[6/10] alpha.83 report"
python3 scripts/run_alpha83.py

echo "[7/10] alpha.84 report"
python3 scripts/run_alpha84.py

echo "[8/10] alpha.85 report"
python3 scripts/run_alpha85.py

echo "[9/10] alpha.86 report"
python3 scripts/run_alpha86.py

echo "[9b/10] alpha.86 totals reconcile against row records"
python3 scripts/reconcile_alpha86.py

echo "[10/11] alpha.87 report"
python3 scripts/run_alpha87.py

echo "[10c/11] alpha.88 report"
python3 scripts/run_alpha88.py

echo "[10b/11] Python compile check"
python3 -m compileall -q adgi tests scripts

echo "All ADGI validation steps passed."