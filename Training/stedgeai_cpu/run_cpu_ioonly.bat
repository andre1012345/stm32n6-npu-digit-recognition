@echo off
REM Ripete solo la validazione (passo 3) senza strumentazione per layer: tempo "pulito".
REM Il firmware di validazione e i pesi CPU devono essere ancora caricati (non aver lanciato flash.ps1 nel frattempo).
setlocal
cd /d "%~dp0"
set "STAI=C:\Dev\Tools\ST\STEdgeAI\4.0"
set "MODEL=..\model_2026-12_adjusted\mnist_cnn_32x32_int8.onnx"
set "EXE="
for /f "delims=" %%F in ('dir /s /b "%STAI%\stedgeai.exe" 2^>nul') do if not defined EXE set "EXE=%%F"
echo n| "%EXE%" validate -m "%MODEL%" --target stm32n6 --mode target --desc serial:921600 --c-api legacy --memory-pool mypool_N6.json -vi val_500.npz --classifier --io-only --name network --output out_ioonly --workspace ws > log_4_validate_ioonly.txt 2>&1
findstr /i "duration cycles acc=" log_4_validate_ioonly.txt
echo ===== FINITO: scrivi "fatto" a Claude =====
pause
