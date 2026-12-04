@echo off
REM Opens the digital twin in the SUMO GUI (controlled through TraCI) over the
REM video background. Add --free-run for pure simulation.
cd /d "%~dp0.."
call venv\Scripts\activate.bat || (echo Run 1_setup.bat first & pause & exit /b 1)
python src\view_in_sumo.py %*
pause
