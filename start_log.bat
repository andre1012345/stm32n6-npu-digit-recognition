@echo off
REM ==========================================================================
REM  Opens PuTTY on the ST-LINK serial port (115200) with the session log already set.
REM  Usage:   start_log.bat <name>        e.g.  start_log.bat B4_session_3
REM  Log:     Doc\logs\<YYYY-MM-DD>_<name>.log   (refuses to overwrite an existing log)
REM ==========================================================================
setlocal
if "%~1"=="" ( echo Usage: start_log.bat ^<name^>   e.g. start_log.bat B4_session_3 & pause & exit /b 1 )
for /f %%D in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set "DAY=%%D"
set "LOG=%~dp0Doc\logs\%DAY%_%~1.log"
if exist "%LOG%" ( echo %LOG% already exists: choose another name. & pause & exit /b 1 )
set "COM="
for /f %%C in ('powershell -NoProfile -Command "(Get-CimInstance Win32_PnPEntity | Where-Object Name -match 'STLink.*\(COM\d+\)' | Select-Object -First 1).Name -replace '.*\((COM\d+)\).*','$1'"') do set "COM=%%C"
if "%COM%"=="" ( echo ST-LINK serial port not found: is the board connected? & pause & exit /b 1 )
set "PUTTY=C:\Program Files\PuTTY\putty.exe"
echo Port: %COM%   Log: %LOG%
start "" "%PUTTY%" -serial %COM% -sercfg 115200,8,n,1,N -sessionlog "%LOG%"
