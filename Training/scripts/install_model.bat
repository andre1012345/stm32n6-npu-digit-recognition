@echo off
REM ==========================================================================
REM  Puts a compiled model into ..\..\Model\, the folder the firmware is built from.
REM  Usually called by select_model.bat in the repository root.
REM  Usage:  install_model.bat [baseline ^| shadow_trained ^| feature_extractor]   (default: baseline)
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
  if not exist "%SRC%\%%F" ( echo Missing %SRC%\%%F - run compile_npu.bat %NAME% first & (if not defined NOPAUSE pause) & exit /b 1 )
)
for %%F in (network.c network.h network_ecblobs.h stai_network.c stai_network.h) do copy /y "%SRC%\%%F" "%DST%\%%F" >nul
copy /y "%SRC%\network_atonbuf.xSPI2.raw" "%DST%\network_atonbuf.xSPI2.bin" >nul
REM last_layer.h exists only for feature_extractor (last layer on the CPU); remove it for the other models
if exist "%SRC%\..\last_layer.h" ( copy /y "%SRC%\..\last_layer.h" "%DST%\last_layer.h" >nul ) else ( if exist "%DST%\last_layer.h" del "%DST%\last_layer.h" )
echo Installed the %NAME% model into Model\
if not defined NOPAUSE (
  echo Now: rebuild in STM32CubeIDE, then .\flash.ps1 -Weights
  pause
)
