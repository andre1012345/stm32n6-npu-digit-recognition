@echo off
REM ==========================================================================
REM  CPU vs NPU (thesis section 5.3): the baseline int8 model on the CPU only (Cortex-M55), NPU bypassed.
REM  Official ST Edge AI 4.0 flow (Projects\...\CM55_Validation\README.txt):
REM    1) generate for the CPU   2) cm55_loader (builds, writes the weights, loads)
REM    3) validate on the board with the 500 benchmark images (st_config\val_500.npz)
REM  Results and logs: ..\results\cpu_vs_npu\
REM  Before: board in DEV mode (BOOT1 to the right), PuTTY CLOSED.
REM  After: put the NPU weights back with  .\flash.ps1 -Weights
REM ==========================================================================
setlocal
set "STAI=C:\Dev\Tools\ST\STEdgeAI\4.0"
set "MODEL=%~dp0..\models\baseline\mnist_cnn_32x32_int8.onnx"
set "RES=%~dp0..\results\cpu_vs_npu"
set "CFG=%~dp0st_config"
set "EXE="
for /f "delims=" %%F in ('dir /s /b "%STAI%\stedgeai.exe" 2^>nul') do if not defined EXE set "EXE=%%F"
if not defined EXE ( echo stedgeai.exe not found & pause & exit /b 1 )
cd /d "%CFG%"
set "SCRIPTS=%STAI%\scripts\N6_scripts"
set "PY="
if exist "%USERPROFILE%\.venv\Scripts\python.exe" set "PY=%USERPROFILE%\.venv\Scripts\python.exe"
if not defined PY ( where py >nul 2>&1 && set "PY=py -3" )
if not defined PY ( where python >nul 2>&1 && set "PY=python" )
if not defined PY ( echo Python not found & pause & exit /b 1 )

echo ===== 1/3 GENERATE (CPU) =====
echo n| "%EXE%" generate -m "%MODEL%" --target stm32n6 --c-api legacy --binary --address 0x71000000 --memory-pool cpu_mempool.json --name network --output "%RES%\out" --workspace "%~dp0ws" > "%RES%\log_1_generate.txt" 2>&1
type "%RES%\log_1_generate.txt" | findstr /i "error macc weights activations ram"
if not exist "%RES%\out\network.c" ( echo GENERATE FAILED: see log_1_generate.txt & pause & exit /b 1 )

echo ===== 2/3 CM55 LOADER (build, flash weights, load) =====
pushd "%SCRIPTS%"
%PY% cm55_loader.py --config "%CFG%\cpu_tools.json" --cm55-loader-config "%CFG%\cpu_loader.json" > "%RES%\log_2_loader.txt" 2>&1
set "RC=%ERRORLEVEL%"
popd
type "%RES%\log_2_loader.txt" | findstr /i "error success fail"
if not "%RC%"=="0" ( echo LOADER FAILED: see log_2_loader.txt & pause & exit /b 1 )

echo ===== 3/3 VALIDATE on the board (500 images) =====
echo n| "%EXE%" validate -m "%MODEL%" --target stm32n6 --mode target --desc serial:921600 --c-api legacy --memory-pool cpu_mempool.json -vi val_500.npz --classifier --name network --output "%RES%\out" --workspace "%~dp0ws" > "%RES%\log_3_validate.txt" 2>&1
type "%RES%\log_3_validate.txt"
echo.
echo ===== DONE =====
pause
exit /b 0
