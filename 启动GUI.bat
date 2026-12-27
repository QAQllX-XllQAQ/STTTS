@echo off
chcp 65001 >nul
setlocal
set "STTTS_DIR=%~dp0"
cd /d "%STTTS_DIR%"

set "STTTS_PY="
if exist "%STTTS_DIR%venv\Scripts\pythonw.exe" (
    set "STTTS_PY=%STTTS_DIR%venv\Scripts\pythonw.exe"
) else (
    for /f "delims=" %%I in ('where pythonw 2^>nul') do if not defined STTTS_PY set "STTTS_PY=%%I"
)
if not defined STTTS_PY (
    for /f "delims=" %%I in ('where python 2^>nul') do if not defined STTTS_PY set "STTTS_PY=%%I"
)
if not defined STTTS_PY (
    echo [ERROR] Python not found in PATH.
    pause
    exit /b 1
)

net session >nul 2>&1
if %errorlevel% equ 0 (
    start "" "%STTTS_PY%" "%STTTS_DIR%gui.py"
    exit /b 0
)

powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -Command "Start-Process -FilePath $env:STTTS_PY -ArgumentList ([char]34 + (Join-Path $env:STTTS_DIR 'gui.py') + [char]34) -WorkingDirectory $env:STTTS_DIR -Verb RunAs"
exit /b %errorlevel%
