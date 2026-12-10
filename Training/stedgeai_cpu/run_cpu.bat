@echo off
REM ==========================================================================
REM  Passo 1 - Bypass della NPU: stesso modello int8 sulla sola CPU (Cortex-M55)
REM  Flusso ufficiale ST Edge AI 4.0 (Projects\...\CM55_Validation\README.txt):
REM    1) generate per la CPU   2) cm55_loader (compila, scrive i pesi, carica)
REM    3) validate sulla scheda con le 500 immagini del benchmark
REM  Prima di lanciare: scheda in DEV mode (BOOT1 a destra) e PuTTY CHIUSO.
REM  Dopo: rimettere i pesi della NPU con  .\flash.ps1 -Weights
REM ==========================================================================
setlocal
cd /d "%~dp0"
set "STAI=C:\Dev\Tools\ST\STEdgeAI\4.0"
set "SCRIPTS=%STAI%\scripts\N6_scripts"
set "MODEL=..\model_2026-12_adjusted\mnist_cnn_32x32_int8.onnx"

set "EXE="
for /f "delims=" %%F in ('dir /s /b "%STAI%\stedgeai.exe" 2^>nul') do if not defined EXE set "EXE=%%F"
if not defined EXE ( echo stedgeai.exe non trovato & pause & exit /b 1 )

set "PY="
if exist "%USERPROFILE%\.venv\Scripts\python.exe" set "PY=%USERPROFILE%\.venv\Scripts\python.exe"
if not defined PY ( where py >nul 2>&1 && set "PY=py -3" )
if not defined PY ( where python >nul 2>&1 && set "PY=python" )
if not defined PY ( echo Python non trovato & pause & exit /b 1 )
echo Python: %PY%

echo ===== 1/3 GENERATE (CPU) =====
echo n| "%EXE%" generate -m "%MODEL%" --target stm32n6 --c-api legacy --binary --address 0x71000000 --memory-pool mypool_N6.json --name network --output out --workspace ws > log_1_generate.txt 2>&1
type log_1_generate.txt | findstr /i "error macc weights activations ram"
if not exist out\network.c ( echo GENERATE FALLITO: vedi log_1_generate.txt & pause & exit /b 1 )

echo ===== 2/3 CM55 LOADER (compila, flash pesi, carica) =====
pushd "%SCRIPTS%"
%PY% cm55_loader.py --config "%~dp0config.json" --cm55-loader-config "%~dp0config_cm55l.json" > "%~dp0log_2_loader.txt" 2>&1
set "RC=%ERRORLEVEL%"
popd
type log_2_loader.txt | findstr /i "error success fail"
if not "%RC%"=="0" ( echo LOADER FALLITO: vedi log_2_loader.txt & pause & exit /b 1 )

echo ===== 3/3 VALIDATE sulla scheda (500 immagini) =====
echo n| "%EXE%" validate -m "%MODEL%" --target stm32n6 --mode target --desc serial:921600 --c-api legacy --memory-pool mypool_N6.json -vi val_500.npz --classifier --name network --output out --workspace ws > log_3_validate.txt 2>&1
type log_3_validate.txt
echo.
echo ===== FINITO: scrivi "fatto" a Claude =====
pause
exit /b 0
