@echo off
rem Builds the Windows version of Black Board.
rem
rem Run it from anywhere:  scripts\build_exe.bat
rem To skip the test run:  scripts\build_exe.bat skiptests
rem
rem The finished program is the folder dist\BlackBoard (start it with
rem dist\BlackBoard\BlackBoard.exe) and a zip of it, dist\BlackBoard-Windows.zip.

setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo Could not find .venv. Create it first, then install the requirements:
    echo     python -m venv .venv
    echo     .venv\Scripts\activate
    echo     pip install -r requirements-dev.txt
    exit /b 1
)
call ".venv\Scripts\activate.bat"

if /i not "%~1"=="skiptests" (
    echo Running the tests...
    python -m pytest -q
    if errorlevel 1 (
        echo The tests failed, so nothing was built.
        exit /b 1
    )
)

rem A copy of Black Board that is still open locks its files and the old build can't be deleted,
rem so close it first
taskkill /f /im BlackBoard.exe >nul 2>&1

rem Start clean so files from an old build can't end up in the new one
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
if exist BlackBoard.spec del BlackBoard.spec
if exist dist (
    echo Could not delete the old dist folder. Close Black Board and any window showing
    echo that folder, then run this again.
    exit /b 1
)

echo Building...
python -m PyInstaller --noconfirm --clean --windowed --name BlackBoard app.py
if errorlevel 1 (
    echo The build failed.
    exit /b 1
)

echo Zipping...
powershell -NoProfile -Command "Compress-Archive -Path 'dist\BlackBoard' -DestinationPath 'dist\BlackBoard-Windows.zip' -Force"
if errorlevel 1 (
    echo The zip failed.
    exit /b 1
)

echo.
echo Done. The build is in dist\BlackBoard and the zip is dist\BlackBoard-Windows.zip
endlocal