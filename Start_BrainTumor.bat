@echo off
setlocal
set "MRI_BOOTSTRAP_ROOT=%~dp0"
set "MRI_PROJECT_ROOT=%~dp0BrainTumor-main"

if exist "%~dp0run_demo.bat" goto current_folder
if exist "%MRI_PROJECT_ROOT%\run_demo.bat" goto downloaded_folder
if exist "%MRI_PROJECT_ROOT%" goto folder_exists

echo Downloading BrainTumor next to this batch file...
powershell -NoProfile -Command "$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $archive=Join-Path $env:MRI_BOOTSTRAP_ROOT 'BrainTumor-source.zip'; Invoke-WebRequest -UseBasicParsing -Uri 'https://codeload.github.com/17thedevv/BrainTumor/zip/refs/heads/main' -OutFile $archive; Expand-Archive -LiteralPath $archive -DestinationPath $env:MRI_BOOTSTRAP_ROOT;"
if errorlevel 1 goto failed
if not exist "%MRI_PROJECT_ROOT%\run_demo.bat" goto failed

:downloaded_folder
echo Repository folder: %MRI_PROJECT_ROOT%
call "%MRI_PROJECT_ROOT%\run_demo.bat"
exit /b %errorlevel%

:current_folder
call "%~dp0run_demo.bat"
exit /b %errorlevel%

:folder_exists
echo Folder already exists but is incomplete: %MRI_PROJECT_ROOT%
echo Rename that folder, then try again. Your existing files are preserved.
pause
exit /b 1

:failed
echo Could not download or extract the repo. Check your connection and the error above.
pause
exit /b 1
