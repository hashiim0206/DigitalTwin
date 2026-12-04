@echo off
REM Builds the digital twin from data\input.mp4 and writes every result
REM (outputs\, results\, configs\intersection.net.xml, configs\observed_signal.yaml).
REM Takes about 15 to 25 minutes on a laptop CPU.
cd /d "%~dp0.."
call venv\Scripts\activate.bat || (echo Run 1_setup.bat first & pause & exit /b 1)
REM Use the project's own SUMO (installed in venv), not another SUMO install
set PYTHONPATH=
for /f "delims=" %%i in ('python -c "import sumo; print(sumo.SUMO_HOME)" 2^>nul') do set SUMO_HOME=%%i
python run_pipeline.py %*
if errorlevel 1 (echo. & echo Pipeline stopped with an error. See above. & pause & exit /b 1)
echo.
echo Checking the environment...
pytest tests -q
echo.
echo Done. Next: 3_view_in_sumo.bat and 4_dashboard.bat
pause
