@echo off
REM Opens the dashboard at http://localhost:8501 (close this window to stop it).
cd /d "%~dp0.."
call venv\Scripts\activate.bat || (echo Run 1_setup.bat first & pause & exit /b 1)
REM Use the project's own SUMO (installed in venv), not another SUMO install
set PYTHONPATH=
for /f "delims=" %%i in ('python -c "import sumo; print(sumo.SUMO_HOME)" 2^>nul') do set SUMO_HOME=%%i
streamlit run src\app.py
pause
