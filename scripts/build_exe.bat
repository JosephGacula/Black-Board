@echo off
rem Builds the Windows version of Black Board.
rem
rem Run it from anywhere:  scripts\build_exe.bat
rem To skip the test run:  scripts\build_exe.bat skiptests
rem
rem The finished program is the folder dist\Black Board (start it with
rem "dist\Black Board\Black Board.exe") and a zip of it, dist\Black-Board-Windows.zip.
rem
rem It needs a copy of ffprobe to bundle, so users do not have to install FFmpeg. Before the
rem first build, put these two files in a folder called bin in the project folder:
rem     bin\ffprobe.exe          (from the bin folder of an FFmpeg download)
rem     bin\FFmpeg-LICENSE.txt   (the LICENSE file from the same download)
rem The bin folder is kept out of git because ffprobe.exe is large.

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

if not exist "bin\ffprobe.exe" (
    echo Could not find bin\ffprobe.exe. Put ffprobe.exe from an FFmpeg download in a folder
    echo called bin in the project folder, then run this again.
    exit /b 1
)
if not exist "bin\FFmpeg-LICENSE.txt" (
    echo Could not find bin\FFmpeg-LICENSE.txt. Put the LICENSE file from the same FFmpeg
    echo download in the bin folder under that name, then run this again.
    exit /b 1
)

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
python -m PyInstaller --noconfirm --clean --windowed --name "%APP_NAME%" --add-binary "bin\ffprobe.exe;." app.py
if errorlevel 1 (
    echo The build failed.
    exit /b 1
)

copy /y "bin\FFmpeg-LICENSE.txt" "dist\%APP_NAME%\FFmpeg-LICENSE.txt" >nul

if not exist "dist\%APP_NAME%\_internal\ffprobe.exe" (
    echo ffprobe.exe is missing from the build, so it was not bundled. Nothing was zipped.
    exit /b 1
)

echo Zipping...
set "TRIES=0"
:zip
if exist "dist\%ZIP_NAME%" del "dist\%ZIP_NAME%"
powershell -NoProfile -Command "$ErrorActionPreference='Stop'; Compress-Archive -Path 'dist\%APP_NAME%' -DestinationPath 'dist\%ZIP_NAME%' -Force"
if not errorlevel 1 goto zipped
set /a TRIES+=1
if %TRIES% geq 4 (
    echo The zip failed. A file may be locked by a program that is open or by antivirus.
    echo Close Black Board and any window showing the dist folder, then run this again.
    exit /b 1
)
echo A file was locked, trying the zip again in 5 seconds...
timeout /t 5 /nobreak >nul
goto zip
:zipped

echo.
echo Done. The build is in "dist\%APP_NAME%" and the zip is dist\%ZIP_NAME%
endlocal