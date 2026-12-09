@echo off
setlocal
cd /d "%~dp0"
title BrainTumor - MRI demo

echo Project folder: %CD%
echo First run installs dependencies. Internet is required.
echo.

if exist ".venv\Scripts\python.exe" goto check_venv
py -3.12 -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
if not errorlevel 1 goto create_with_launcher
python -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
if errorlevel 1 goto missing_python
python -m venv .venv
if errorlevel 1 goto failed
goto check_venv

:create_with_launcher
py -3.12 -m venv .venv
if errorlevel 1 goto failed

:check_venv
".venv\Scripts\python.exe" -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
if errorlevel 1 goto wrong_python
".venv\Scripts\python.exe" launch_demo.py
if errorlevel 1 goto failed
echo Demo stopped.
pause
exit /b 0

:missing_python
echo Python 3.12 x64 is required. Install it from https://www.python.org/downloads/windows/
echo Then double-click this batch file again.
pause
exit /b 1

:wrong_python
echo The existing .venv does not use Python 3.12.
echo Rename the .venv folder, then run this file again.
pause
exit /b 1

:failed
echo.
echo Setup or demo failed. See the error above and run-demo.log if present.
pause
exit /b 1
