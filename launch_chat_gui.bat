@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at ".venv\Scripts\python.exe".
    echo Run setup first:
    echo   python -m venv .venv
    echo   .\.venv\Scripts\Activate.ps1
    echo   pip install torch numpy tokenizers datasets tqdm psutil
    pause
    exit /b 1
)

if not exist "data\tokenizer.json" (
    echo [ERROR] Missing "data\tokenizer.json". Run "python prepare_data.py" first.
    pause
    exit /b 1
)

if not exist "checkpoints\best.pt" (
    if not exist "checkpoints\latest.pt" (
        echo [ERROR] No checkpoints found in "checkpoints\". Run "python train.py" first.
        pause
        exit /b 1
    )
)

echo Starting SLM-Local Chat GUI...
".venv\Scripts\python.exe" chat_gui.py %*
if errorlevel 1 (
    echo.
    echo SLM-Local Chat GUI exited with an error.
    pause
    exit /b 1
)
