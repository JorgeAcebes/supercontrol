@echo off
setlocal
cd /d "%~dp0"
uv run supercontrol
if errorlevel 1 (
    echo.
    echo SuperControl se cerro con un error. Pulsa una tecla para salir.
    pause >nul
)
