@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

rem =====================================================
rem Edit parameters below
rem =====================================================

set "SCRIPT_DIR=%~dp0"

rem Auto-detect exe/model/input location:
rem 1) If this bat is copied into build\Release, use local files
rem 2) Otherwise (in cpp-demo), use project-relative files
if exist "%SCRIPT_DIR%mss_openvino_fast.exe" (
    set "EXE=%SCRIPT_DIR%mss_openvino_fast.exe"
    set "MODEL_XML=%SCRIPT_DIR%BS-Rofo-SW-Fixed_fp16.xml"
    set "INPUT_WAV=%SCRIPT_DIR%test.wav"
    set "OUTPUT_DIR=%SCRIPT_DIR%out-audio"
) else (
    set "EXE=%SCRIPT_DIR%build\Release\mss_openvino_fast.exe"
    set "MODEL_XML=%SCRIPT_DIR%..\models\BS-Rofo-SW-Fixed_fp16.xml"
    set "INPUT_WAV=%SCRIPT_DIR%..\test.wav"
    set "OUTPUT_DIR=%SCRIPT_DIR%build\Release\out-audio"
)

set "DEVICE=CPU"
set "PERFORMANCE_HINT=THROUGHPUT"
set "NUM_THREADS=0"
set "NUM_STREAMS=AUTO"
set "WORKERS=0"
set "FFTW_THREADS=1"
set "NUM_OVERLAP=1"

rem 0 = off, 1 = on
set "USE_NORMALIZE=0"
set "NO_PROGRESS=0"
set "HOLD_CONSOLE=1"

rem =====================================================
rem Run
rem =====================================================

if not exist "%EXE%" (
    echo [ERROR] EXE not found: "%EXE%"
    exit /b 1
)

if not exist "%MODEL_XML%" (
    echo [ERROR] Model not found: "%MODEL_XML%"
    exit /b 1
)

if not exist "%INPUT_WAV%" (
    echo [ERROR] Input wav not found: "%INPUT_WAV%"
    exit /b 1
)

set "EXTRA_FLAGS="
if "%USE_NORMALIZE%"=="1" set "EXTRA_FLAGS=!EXTRA_FLAGS! --normalize"
if "%NO_PROGRESS%"=="1" set "EXTRA_FLAGS=!EXTRA_FLAGS! --no_progress"
if "%HOLD_CONSOLE%"=="1" set "EXTRA_FLAGS=!EXTRA_FLAGS! --hold_console"

echo [INFO] EXE        : "%EXE%"
echo [INFO] MODEL_XML  : "%MODEL_XML%"
echo [INFO] INPUT_WAV  : "%INPUT_WAV%"
echo [INFO] OUTPUT_DIR : "%OUTPUT_DIR%"
echo [INFO] PARAMS     : device=%DEVICE%, hint=%PERFORMANCE_HINT%, threads=%NUM_THREADS%, streams=%NUM_STREAMS%, workers=%WORKERS%, fftw_threads=%FFTW_THREADS%, overlap=%NUM_OVERLAP%
echo.

"%EXE%" ^
  --model_xml "%MODEL_XML%" ^
  --input_wav "%INPUT_WAV%" ^
  --output_dir "%OUTPUT_DIR%" ^
  --device %DEVICE% ^
  --performance_hint %PERFORMANCE_HINT% ^
  --num_threads %NUM_THREADS% ^
  --num_streams %NUM_STREAMS% ^
  --workers %WORKERS% ^
  --fftw_threads %FFTW_THREADS% ^
  --num_overlap %NUM_OVERLAP% ^
  %EXTRA_FLAGS%

set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo [ERROR] Inference failed, exit code=%RC%
)

endlocal & exit /b %RC%
