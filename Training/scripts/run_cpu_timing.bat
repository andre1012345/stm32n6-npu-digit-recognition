@echo off
REM CPU vs NPU: repeats only the validation (step 3) without per-layer instrumentation, for a clean timing.
REM The validation firmware and the CPU weights must still be loaded (do not run flash.ps1 in between).
REM Results and log: ..\results\cpu_vs_npu\out_ioonly\, log_4_validate_ioonly.txt
setlocal
set "STAI=C:\Dev\Tools\ST\STEdgeAI\4.0"
set "MODEL=%~dp0..\models\baseline\mnist_cnn_32x32_int8.onnx"
set "RES=%~dp0..\results\cpu_vs_npu"
set "CFG=%~dp0st_config"
set "EXE="
for /f "delims=" %%F in ('dir /s /b "%STAI%\stedgeai.exe" 2^>nul') do if not defined EXE set "EXE=%%F"
if not defined EXE ( echo stedgeai.exe not found & pause & exit /b 1 )
cd /d "%CFG%"
echo n| "%EXE%" validate -m "%MODEL%" --target stm32n6 --mode target --desc serial:921600 --c-api legacy --memory-pool cpu_mempool.json -vi val_500.npz --classifier --io-only --name network --output "%RES%\out_ioonly" --workspace "%~dp0ws" > "%RES%\log_4_validate_ioonly.txt" 2>&1
findstr /i "duration cycles acc=" "%RES%\log_4_validate_ioonly.txt"
pause
