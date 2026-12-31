@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"
if exist "%SCRIPT_DIR%.venv\Scripts\python.exe" (
    "%SCRIPT_DIR%.venv\Scripts\python.exe" "%SCRIPT_DIR%examples\live_llm_chat_gui.py"
    exit /b
)

set "CONDA_EXE=%USERPROFILE%\miniconda3\Scripts\conda.exe"
if not exist "%CONDA_EXE%" set "CONDA_EXE=conda"

"%CONDA_EXE%" run -n tiktoklive310 python "%SCRIPT_DIR%examples\live_llm_chat_gui.py"

pause
