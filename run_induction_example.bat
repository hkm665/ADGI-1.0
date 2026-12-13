@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -m adgi.induce examples/increment_observations.json --output artifacts/induced_operator.json
if errorlevel 1 pause & exit /b 1
python -m adgi.cli examples/counter_problem.json --operator-library artifacts/induced_operator.json --history artifacts/induction_demo.jsonl
pause
