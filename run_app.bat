@echo off
REM ============================================================
REM  NSE S/R Analyzer - one-click launcher for Windows
REM  Double-click this file. First run installs everything
REM  automatically; every later run just opens the app.
REM ============================================================
cd /d "%~dp0"
title NSE S/R Analyzer

where python >nul 2>nul
if errorlevel 1 (
    echo.
    echo  Python is not installed. Installing a free copy now...
    echo  If a window pops up, keep clicking Next/Install.
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
)

if not exist .venv (
    echo.
    echo  First-time setup: creating a private environment (2-5 minutes)...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)

echo.
echo  Starting the app... your browser will open automatically.
echo  Close this window to stop the app.
echo.
streamlit run app.py
pause
