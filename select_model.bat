@echo off
REM ==========================================================================
REM  Chooses the network that the firmware runs.
REM    select_model.bat                 shows the models and asks which one
REM    select_model.bat <name>          installs it directly
REM  It copies Training\models\<name>\npu\ into Model\ (Training\scripts\install_model.bat).
REM  Then: rebuild in STM32CubeIDE and flash with the weights (board in DEV mode):
REM    powershell -ExecutionPolicy Bypass -File .\flash.ps1 -Weights
REM ==========================================================================
setlocal
cd /d "%~dp0"
set "NAME=%~1"
if not "%NAME%"=="" goto install

echo.
echo  Installed now:
findstr /c:"STAI_NETWORK_ORIGIN_MODEL_NAME " Model\stai_network.h
echo.
echo  1  baseline           the network of the thesis: camera tests and benchmark (Chapters 4-6)
echo  2  shadow_trained     trained also on synthetic shadows (Section 7.2)
echo  3  feature_extractor  last layer on the CPU, trained on the board with the keys t, r, b (Section 7.3)
echo.
set /p "CHOICE=Model [1-3]: "
if "%CHOICE%"=="1" set "NAME=baseline"
if "%CHOICE%"=="2" set "NAME=shadow_trained"
if "%CHOICE%"=="3" set "NAME=feature_extractor"
if "%NAME%"=="" ( echo No model chosen. & exit /b 1 )

:install
set "NOPAUSE=1"
call Training\scripts\install_model.bat %NAME%
if errorlevel 1 exit /b 1
echo.
echo  Next: rebuild in STM32CubeIDE, then
echo    powershell -ExecutionPolicy Bypass -File .\flash.ps1 -Weights
if /i "%NAME%"=="feature_extractor" echo  (with this model TEST_MODE in Application\Inc\app_settings.h must be 0)
