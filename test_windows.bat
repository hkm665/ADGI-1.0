@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/3] Integrated validation matrix
python -m adgi.system_validation --project-root . --output artifacts/alpha67_validation_matrix.json
if errorlevel 1 goto failed
echo [2/3] Full unit test suite
python -m unittest discover -s tests -v
if errorlevel 1 goto failed
echo [3/3] Python compile check
python -m compileall -q adgi tests scripts
if errorlevel 1 goto failed
echo All ADGI validation steps passed.
pause
exit /b 0
:failed
echo Validation failed. Review the error output above.
pause
exit /b 1
