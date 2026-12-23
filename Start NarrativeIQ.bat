@echo off
title NarrativeIQ
echo ============================================
echo   NarrativeIQ - starting up, please wait...
echo   A browser tab will open automatically.
echo   Keep this black window OPEN while using
echo   the app. Close it to stop the app.
echo ============================================
cd /d "%~dp0"
python -m streamlit run dashboard\app.py --server.port 8501
pause
