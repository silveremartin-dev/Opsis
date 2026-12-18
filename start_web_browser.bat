@echo off
setlocal enabledelayedexpansion
title Opsis Studio - Monocular Video-to-3D Object Extractor
cd /d "%~dp0"

set "PYTHON_EXE="
if exist "%LOCALAPPDATA%\Programs\Python\Python314\python.exe" (
    set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
)
if not defined PYTHON_EXE (
    for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
        if exist "%%D\python.exe" set "PYTHON_EXE=%%D\python.exe"
    )
)
if not defined PYTHON_EXE (
    py -3 --version >nul 2>&1
    if !errorlevel! == 0 set "PYTHON_EXE=py -3"
)
if not defined PYTHON_EXE (
    where python >nul 2>&1
    if !errorlevel! == 0 set "PYTHON_EXE=python"
)

set PYTHONUNBUFFERED=1
if "!PYTHON_EXE!"=="py -3" (
    py -3 -u src\studio\run.py 8065
) else if "!PYTHON_EXE!"=="python" (
    python -u src\studio\run.py 8065
) else (
    "!PYTHON_EXE!" -u src\studio\run.py 8065
)
