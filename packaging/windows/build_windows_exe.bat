@echo off
chcp 65001 >nul
setlocal
set "SCRIPT_DIR=%~dp0"
set "PROJECT_ROOT=%SCRIPT_DIR%..\.."
cd /d "%PROJECT_ROOT%"

echo [1/3] Creating local Windows venv (.venv_win)...
if not exist "%PROJECT_ROOT%\env\.venv_win\Scripts\python.exe" (
    python -m venv "%PROJECT_ROOT%\env\.venv_win"
)

echo [2/3] Installing runtime + PyInstaller dependencies...
"%PROJECT_ROOT%\env\.venv_win\Scripts\python.exe" -m pip install --upgrade pip
"%PROJECT_ROOT%\env\.venv_win\Scripts\python.exe" -m pip install -r "%SCRIPT_DIR%requirements_win_runtime.txt"

echo [3/3] Building standalone Windows EXE with PyInstaller...
"%PROJECT_ROOT%\env\.venv_win\Scripts\python.exe" -m PyInstaller ^
    --noconfirm --clean ^
    --workpath "%SCRIPT_DIR%build_exe" ^
    --distpath "%SCRIPT_DIR%dist_exe" ^
    "%SCRIPT_DIR%FaceHandVision_win.spec"

echo.
echo [DONE] Standalone Windows EXE generated at:
echo   %SCRIPT_DIR%dist_exe\FaceHandVision\FaceHandVision.exe
pause
