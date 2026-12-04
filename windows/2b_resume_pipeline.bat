@echo off
REM Continues the pipeline: skips steps whose output already exists.
REM (2_run_pipeline.bat runs everything from the start.)
cd /d "%~dp0.."
call venv\Scripts\activate.bat || (echo Run 1_setup.bat first & pause & exit /b 1)
REM Use the project's own SUMO (installed in venv), not another SUMO install
set PYTHONPATH=
for /f "delims=" %%i in ('python -c "import sumo; print(sumo.SUMO_HOME)" 2^>nul') do set SUMO_HOME=%%i
python run_pipeline.py --resume %*
if errorlevel 1 (echo. & echo Pipeline stopped with an error. See above. & pause & exit /b 1)
echo.
echo Checking the environment...
pytest tests -q
echo.
echo Done. Next: 3_view_in_sumo.bat and 4_dashboard.bat
pause
