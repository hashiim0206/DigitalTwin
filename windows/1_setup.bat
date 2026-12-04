@echo off
REM One-time setup: creates a Python environment in .\venv and installs everything,
REM including SUMO (eclipse-sumo). Takes about 10 minutes.
cd /d "%~dp0.."
set PY=python
where python >nul 2>nul || set PY=%USERPROFILE%\anaconda3\python.exe
if not exist venv (
    echo Creating Python environment...
    "%PY%" -m venv venv || goto :error
)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :error
echo.
echo Setup complete. Next: double-click 2_run_pipeline.bat
pause
exit /b 0
:error
echo.
echo Setup failed. See the messages above.
pause
exit /b 1
