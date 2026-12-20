@echo off
setlocal
set "APP_DIR=%~dp0"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"
set "AUTO_ANONYMIZER_APP_ROOT=%APP_DIR%"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_DATASETS_OFFLINE=1"
set "DO_NOT_TRACK=1"
set "ANONYMIZED_TELEMETRY=False"
set "PYTHONUTF8=1"
set "PATH=%APP_DIR%\runtime;%APP_DIR%\runtime\DLLs;%APP_DIR%\site-packages\PySide6;%APP_DIR%\site-packages\shiboken6;%PATH%"
start "" /D "%APP_DIR%" "%APP_DIR%\runtime\pythonw.exe" -s -m app.main
