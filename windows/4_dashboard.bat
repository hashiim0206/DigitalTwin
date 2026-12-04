@echo off
REM Opens the dashboard at http://localhost:8501 (close this window to stop it).
cd /d "%~dp0.."
call venv\Scripts\activate.bat || (echo Run 1_setup.bat first & pause & exit /b 1)
streamlit run src\app.py
pause
