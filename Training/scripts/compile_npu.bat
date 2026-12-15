@echo off
REM ==========================================================================
REM  Compiles a model for the NPU with the LOCAL ST Edge AI Core 4.0
REM  (same version as Middlewares/stedgeai-lib, so the generated code matches the runtime).
REM  Usage:  compile_npu.bat [baseline ^| shadow_trained ^| feature_extractor]   (default: baseline)
REM  Input:  ..\models\<name>\ (the int8 ONNX model)
REM  Output: ..\models\<name>\npu\   and the log ..\models\<name>\npu\generate_log.txt
REM  Options: st_config\neuralart.json (the ones the ST Developer Cloud used), memory pool st_config\stm32n6.mpool
REM  Next step: install_model.bat <name>
REM ==========================================================================
setlocal
set "NAME=%~1"
if "%NAME%"=="" set "NAME=baseline"
set "DIR=%~dp0..\models\%NAME%"
set "MODEL=%DIR%\model_int8.onnx"
if not exist "%MODEL%" set "MODEL=%DIR%\mnist_cnn_32x32_int8.onnx"
if not exist "%MODEL%" ( echo No int8 model in %DIR% & pause & exit /b 1 )
set "OUT=%DIR%\npu"
set "STAI=C:\Dev\Tools\ST\STEdgeAI\4.0"

set "EXE="
for /f "delims=" %%F in ('dir /s /b "%STAI%\stedgeai.exe" 2^>nul') do if not defined EXE set "EXE=%%F"
if not defined EXE ( echo stedgeai.exe not found in %STAI% & pause & exit /b 1 )

cd /d "%~dp0st_config"
echo Model:  %MODEL%
echo Output: %OUT%
if not exist "%OUT%" mkdir "%OUT%"
echo n| "%EXE%" generate --model "%MODEL%" --target stm32n6 --st-neural-art dc_equivalent@neuralart.json --name network --output "%OUT%" --workspace "%~dp0ws" > "%OUT%\generate_log.txt" 2>&1
type "%OUT%\generate_log.txt"
if not exist "%OUT%\network.c" ( echo COMPILATION FAILED & pause & exit /b 1 )
echo.
echo ===== DONE. Next: install_model.bat %NAME% =====
pause
exit /b 0
