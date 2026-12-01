@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo Image Filter GUI - Windows Setup
echo ==========================================
echo.

if not exist "C:\msys64\ucrt64\bin\g++.exe" (
    echo ERROR: MSYS2 UCRT64 compiler not found.
    echo Install MSYS2 from:
    echo https://www.msys2.org/
    pause
    exit /b 1
)

where git >nul 2>&1
if errorlevel 1 (
    echo ERROR: Git was not found.
    pause
    exit /b 1
)

if not exist "C:\msys64\ucrt64\bin\glfw3.dll" (
    echo ERROR: GLFW was not found.
    echo Run: pacman -S mingw-w64-ucrt-x86_64-glfw
    pause
    exit /b 1
)

if not exist "external\imgui\imgui.cpp" (
    echo Downloading Dear ImGui...
    if exist "external\imgui" rmdir /s /q "external\imgui"
    git clone https://github.com/ocornut/imgui.git external/imgui
    if errorlevel 1 goto error
)

if not exist "external\implot\implot.cpp" (
    echo Downloading ImPlot...
    if exist "external\implot" rmdir /s /q "external\implot"
    git clone https://github.com/epezent/implot.git external/implot
    if errorlevel 1 goto error
)

echo.
echo Setup completed successfully!
echo Run: make -f Makefile.gui.win
echo.
pause
exit /b 0

:error
echo ERROR: Failed to download GUI dependencies.
pause
exit /b 1
