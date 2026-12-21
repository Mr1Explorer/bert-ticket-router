@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if defined TICKET_PYTHON goto run
set "TICKET_PYTHON=%CD%\.venv\Scripts\python.exe"
if exist "%TICKET_PYTHON%" goto check
if not exist "runs\bundle\policy.json" if not defined ROUTER_BUNDLE (
    echo No model bundle. See README.md, or run python -m experiments.verify
    goto failed
)
echo Setting up the local Python environment...
where py >nul 2>nul
if errorlevel 1 (
    python -m venv .venv
) else (
    py -3.12 -m venv .venv
)
if errorlevel 1 goto failed
:check
"%TICKET_PYTHON%" -c "import fastapi,numpy,onnxruntime,tokenizers,uvicorn" >nul 2>nul
if not errorlevel 1 goto run
"%TICKET_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
:run
"%TICKET_PYTHON%" run.py %*
if not errorlevel 1 exit /b 0
:failed
echo Check README.md for setup instructions.
pause
exit /b 1
