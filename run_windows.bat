@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set VENV_DIR=venv
set MARKER=%VENV_DIR%\installed.ok

REM ============================================================
REM 0. Проверка Python и ffmpeg
REM ============================================================
where python >nul 2>nul
if errorlevel 1 (
    echo [OSHIBKA] Python не найден в PATH.
    echo Установи Python 3.10 или 3.11 с python.org, отметь "Add to PATH" при установке.
    pause
    exit /b 1
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo [OSHIBKA] ffmpeg не найден в PATH.
    echo Установи ffmpeg (например: choco install ffmpeg) и перезапусти этот файл.
    pause
    exit /b 1
)

REM ============================================================
REM 1. Создание venv, если его нет
REM ============================================================
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo [SETUP] Создаю виртуальное окружение...
    python -m venv %VENV_DIR%
)

call "%VENV_DIR%\Scripts\activate.bat"

REM ============================================================
REM 2. Если установка уже была сделана ранее - пропускаем всё
REM ============================================================
if exist "%MARKER%" (
    goto :check_env_token
)

echo.
echo ============================================================
echo   ПЕРВАЯ УСТАНОВКА. Это займёт от 10 до 30 минут.
echo ============================================================
echo.

python -m pip install --upgrade pip

REM ------------------------------------------------------------
REM 3. Определение версии CUDA через nvidia-smi
REM ------------------------------------------------------------
set CUDA_INDEX=cpu
set GPU_FOUND=0

where nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo [ВНИМАНИЕ] nvidia-smi не найден - похоже, нет NVIDIA GPU или не установлен драйвер.
    echo Установка продолжится в режиме CPU ^(будет медленно^).
    goto :install_torch
)

set LINE=
for /f "tokens=*" %%L in ('nvidia-smi ^| findstr /C:"CUDA Version"') do (
    set LINE=%%L
)

set CUDA_VER=
if not "!LINE!"=="" (
    for /f "tokens=1,2 delims= " %%A in ("!LINE:*CUDA Version:=!") do set CUDA_VER=%%A
)

if "!CUDA_VER!"=="" (
    echo [ВНИМАНИЕ] Не удалось определить версию CUDA автоматически.
    echo Будет установлена сборка cu128 ^(подходит для большинства современных драйверов^).
    set CUDA_INDEX=cu128
    set GPU_FOUND=1
    goto :install_torch
)

set GPU_FOUND=1
echo Обнаружена CUDA версии: !CUDA_VER!

for /f "tokens=1,2 delims=." %%A in ("!CUDA_VER!") do (
    set CUDA_MAJOR=%%A
    set CUDA_MINOR=%%B
)

if !CUDA_MAJOR! GEQ 13 (
    set CUDA_INDEX=cu130
) else if !CUDA_MAJOR! EQU 12 (
    if !CUDA_MINOR! GEQ 8 (
        set CUDA_INDEX=cu128
    ) else if !CUDA_MINOR! GEQ 6 (
        set CUDA_INDEX=cu126
    ) else (
        set CUDA_INDEX=cu121
    )
) else (
    echo [ВНИМАНИЕ] Версия CUDA старая или не распознана, ставим cu121 как безопасный вариант.
    set CUDA_INDEX=cu121
)

echo Будет использован индекс PyTorch: !CUDA_INDEX!

:install_torch
echo.
echo [SETUP] Устанавливаю PyTorch (!CUDA_INDEX!)...
if "!CUDA_INDEX!"=="cpu" (
    pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0
) else (
    pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/!CUDA_INDEX!
)

if errorlevel 1 (
    echo [ВНИМАНИЕ] Установка torch с индексом !CUDA_INDEX! не удалась.
    echo Пробую резервный вариант cu121...
    pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu121
)

echo.
echo [SETUP] Устанавливаю остальные зависимости (gradio, whisperx)...
pip install -r requirements.txt

if errorlevel 1 (
    echo [OSHIBKA] Установка зависимостей не удалась. Смотри текст ошибки выше.
    pause
    exit /b 1
)

echo ok > "%MARKER%"
echo.
echo ============================================================
echo   Установка завершена.
echo ============================================================
echo.

:check_env_token
REM ============================================================
REM 4. Проверка/запрос HuggingFace токена
REM ============================================================
if not exist ".env" (
    echo.
    echo Для работы диаризации нужен токен HuggingFace.
    echo Получить: https://huggingface.co/settings/tokens
    echo Также нужно принять условия использования на страницах:
    echo   https://huggingface.co/pyannote/speaker-diarization-community-1
    echo   https://huggingface.co/pyannote/segmentation-3.0
    echo.
    set /p HF_INPUT="Вставь HuggingFace токен и нажми Enter: "
    echo HF_TOKEN=!HF_INPUT! > .env
    echo Токен сохранён в .env
)

REM ============================================================
REM 5. Проверка CUDA на этапе запуска (информативно)
REM ============================================================
python -c "import torch; print('CUDA доступна:', torch.cuda.is_available())" 2>nul

REM ============================================================
REM 6. Запуск приложения
REM ============================================================
echo.
echo Запускаю приложение...
python app.py

pause
