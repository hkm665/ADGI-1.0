@echo off
chcp 65001 >nul
cd /d "%~dp0"
python --version
if errorlevel 1 (
  echo Python 3.10+ was not found. Install Python and enable PATH.
  pause
  exit /b 1
)
python -m adgi.runtime examples/workflows/alpha39_integrated_workflow.json --state artifacts/cognitive_state.json --output artifacts/runtime_report.json
if errorlevel 1 pause
