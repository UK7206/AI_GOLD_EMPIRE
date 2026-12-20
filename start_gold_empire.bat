@echo off
setlocal
chcp 65001 >nul
title AI GOLD EMPIRE (100-Model Mega City | XAUUSDm M1)
cd /d "%~dp0"

if not exist "logs" mkdir "logs"

set "PY_CMD="
if exist "venv\Scripts\python.exe" (
    set "PY_CMD=venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=python"
    ) else (
        where py >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -3"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python not found! Install Python 3.10+ and check "Add Python to PATH".
    pause
    exit /b 1
)

echo ============================================================
echo   AI GOLD EMPIRE (100-Model Hierarchy) - VPS LAUNCHER
echo   Directory: %CD%
echo   Python   : %PY_CMD%
echo ============================================================

"%PY_CMD%" -c "import MetaTrader5, pandas, numpy, sklearn, xgboost, lightgbm, pytz, requests" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing dependencies from requirements.txt...
    "%PY_CMD%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
)

if "%1"=="--dry-check" (
    "%PY_CMD%" main_bot.py --dry-check
    exit /b %errorlevel%
)

"%PY_CMD%" main_bot.py
if errorlevel 1 (
    echo [ERROR] Bot exited with code %errorlevel%.
    pause
)
endlocal
