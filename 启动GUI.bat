@echo off
cd /d "%~dp0"
where pythonw >nul 2>&1
if %errorlevel% equ 0 (
    start "" pythonw gui.py
    exit /b 0
)
python gui.py
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] STTTS Studio exited with code %errorlevel%
    pause
)
