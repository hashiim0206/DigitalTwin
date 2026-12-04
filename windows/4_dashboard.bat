@echo off
REM Opens the dashboard in the browser (port 8501, or the next free port if 8501 is taken).
cd /d "%~dp0.."
call venv\Scripts\activate.bat || (echo Run 1_setup.bat first & pause & exit /b 1)
set PYTHONPATH=
for /f "delims=" %%i in ('python -c "import sumo; print(sumo.SUMO_HOME)" 2^>nul') do set SUMO_HOME=%%i
python src\launch_dashboard.py
pause
