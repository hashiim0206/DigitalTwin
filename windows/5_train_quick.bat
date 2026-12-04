@echo off
REM Trains both RL agents with the quick setting (about 20 min each, shown with
REM progress and time remaining), then evaluates them against the observed signal.
REM For results use --fast (about 3 h per agent): edit QUICK below to --fast.
set QUICK=--quick
cd /d "%~dp0.."
call venv\Scripts\activate.bat || (echo Run 1_setup.bat first & pause & exit /b 1)
REM Use the project's own SUMO (installed in venv), not another SUMO install
set PYTHONPATH=
for /f "delims=" %%i in ('python -c "import sumo; print(sumo.SUMO_HOME)" 2^>nul') do set SUMO_HOME=%%i
python src\control\train.py %QUICK% || goto :error
python src\control\train_baseline.py %QUICK% || goto :error
python src\control\evaluate.py %QUICK% || goto :error
echo.
echo Done. Results: results\evaluation_metrics.csv (also in the dashboard).
pause
exit /b 0
:error
echo Training stopped with an error. See above.
pause
exit /b 1
