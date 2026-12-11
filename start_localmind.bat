@echo off
title LocalMind - Private Offline LLM Assistant
cd /d "%~dp0"
echo ============================================================
echo   Starting LocalMind: Private Offline LLM Assistant
echo   URL: http://127.0.0.1:8501
echo   Press Ctrl+C in this window to stop the app.
echo ============================================================
".venv\Scripts\streamlit.exe" run app.py
pause
