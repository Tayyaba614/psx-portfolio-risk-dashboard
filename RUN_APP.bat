
@echo off
title Portfolio Risk Management Simulator

cd /d "%~dp0"

echo Starting Portfolio Risk Management Dashboard...
echo.

python -m streamlit run app.py

pause
