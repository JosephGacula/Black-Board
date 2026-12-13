@echo off
rem Builds the Windows version of Black Board.
rem
rem Run it from anywhere:  scripts\build_exe.bat
rem To skip the test run:  scripts\build_exe.bat skiptests
rem
rem The finished program is the folder dist\Black Board (start it with
rem "dist\Black Board\Black Board.exe") and a zip of it, dist\Black-Board-Windows.zip.

setlocal
cd /d "%~dp0.."

rem The name of the program. It is used for the folder, the exe and the zip.
set "APP_NAME=Black Board"
set "ZIP_NAME=Black-Board-Windows.zip"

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
taskkill /f /im "%APP_NAME%.exe" >nul 2>&1

rem Start clean so files from an old build can't end up in the new one
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
if exist "%APP_NAME%.spec" del "%APP_NAME%.spec"
if exist dist (
    echo Could not delete the old dist folder. Close Black Board and any window showing
    echo that folder, then run this again.
    exit /b 1
)

echo Building...
python -m PyInstaller --noconfirm --clean --windowed --name "%APP_NAME%" app.py
if errorlevel 1 (
    echo The build failed.
    exit /b 1
)

echo Zipping...
powershell -NoProfile -Command "Compress-Archive -Path 'dist\%APP_NAME%' -DestinationPath 'dist\%ZIP_NAME%' -Force"
if errorlevel 1 (
    echo The zip failed.
    exit /b 1
)

echo.
echo Done. The build is in "dist\%APP_NAME%" and the zip is dist\%ZIP_NAME%
endlocal