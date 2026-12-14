@echo off
REM ==========================================================================
REM  Puts a compiled model into ..\..\Model\, the folder the firmware is built from.
REM  Usage:  install_model.bat [baseline ^| shadow_trained]       (default: baseline)
REM  Copies ..\models\<name>\npu\ (made by compile_npu.bat); the weights .raw become network_atonbuf.xSPI2.bin.
REM  In git, Model\ holds the baseline model: to go back to it, run  install_model.bat baseline
REM  (or  git checkout -- Model  from the repository root).
REM  Afterwards: rebuild the firmware in STM32CubeIDE, then  .\flash.ps1 -Weights  (board in DEV mode).
REM ==========================================================================
setlocal
set "NAME=%~1"
if "%NAME%"=="" set "NAME=baseline"
set "SRC=%~dp0..\models\%NAME%\npu"
set "DST=%~dp0..\..\Model"
for %%F in (network.c network.h network_ecblobs.h stai_network.c stai_network.h network_atonbuf.xSPI2.raw) do (
  if not exist "%SRC%\%%F" ( echo Missing %SRC%\%%F - run compile_npu.bat %NAME% first & pause & exit /b 1 )
)
for %%F in (network.c network.h network_ecblobs.h stai_network.c stai_network.h) do copy /y "%SRC%\%%F" "%DST%\%%F" >nul
copy /y "%SRC%\network_atonbuf.xSPI2.raw" "%DST%\network_atonbuf.xSPI2.bin" >nul
echo Installed the %NAME% model into Model\
echo Now: rebuild in STM32CubeIDE, then .\flash.ps1 -Weights
pause
