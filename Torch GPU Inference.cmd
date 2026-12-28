@echo off
setlocal
powershell.exe -NoLogo -NoProfile -File "%~dp0tools\Start.ps1" %*
if errorlevel 1 pause
