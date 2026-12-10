@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   VeriClaim - Windows Launcher (No .venv / App Control Safe)
echo ============================================================
echo.

REM Detect signed system Python 3.13 or 3.12 (avoiding .venv / uv shims blocked by Error 4551)
set "PY_CMD="

for %%V in ("py -3.13" "py -3.12" "python") do (
    %%~V -c "import sys; raise SystemExit(0 if (3,12) <= sys.version_info[:2] < (3,14) else 1)" >nul 2>&1
    if !errorlevel! equ 0 (
        set "PY_CMD=%%~V"
        goto :found_python
    )
)

echo [ERROR] Python 3.12 or 3.13 was not detected.
echo         VeriClaim requires Python ^>=3.12 and ^<3.14 (Python 3.14 is not supported yet).
echo.
echo Install signed Python 3.12 from Microsoft Store or run in PowerShell:
echo   winget install Python.Python.3.12
echo Then re-run this script.
pause
exit /b 1

:found_python
echo [OK] Using interpreter: %PY_CMD%
%PY_CMD% --version

if not exist "models\yolo11s_seg\model.onnx" (
    echo [ERROR] Missing models\yolo11s_seg\model.onnx. Please clone BRANCH_Nexora-Ai completely.
    pause
    exit /b 1
)
echo [OK] Local YOLO11s-seg ONNX model found.

REM Check if dependencies are already installed in user site-packages
%PY_CMD% -c "import vericlaim, onnxruntime, fastapi, uvicorn, cv2, pypdf" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [STEP] Installing VeriClaim dependencies into signed user site-packages...
    %PY_CMD% -m pip install --user --no-warn-script-location -e .
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
)
echo [OK] Python dependencies ready.

if not exist "results\vericlaim.sqlite3" (
    echo.
    echo [STEP] Initializing offline synthetic demo claims in SQLite...
    %PY_CMD% -m vericlaim run-demo --offline >nul
    %PY_CMD% -m vericlaim run-synthetic --offline --write-example >nul
)
echo [OK] Demo SQLite store ready.

echo.
echo ============================================================
echo   Starting VeriClaim at http://127.0.0.1:8000/
echo   Press Ctrl+C in this window to stop the server cleanly.
echo ============================================================
echo.

REM Open default browser after brief delay so FastAPI has bound port 8000
start "" /b cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000/"
%PY_CMD% -m uvicorn vericlaim.api.app:app --host 127.0.0.1 --port 8000
endlocal
