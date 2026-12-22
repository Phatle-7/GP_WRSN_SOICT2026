@echo off
setlocal
cd /d "%~dp0"

if not exist bin mkdir bin

set "CXX=g++"
set "FLAGS=-std=c++17 -O2 -Wall -Wextra -Isrc"
set "COMMON=src\Global.cpp src\WRSN_Env.cpp src\BaselinePolicy.cpp"

echo [1/3] Building bin\trgp.exe ...
%CXX% %FLAGS% -o bin\trgp.exe src\main_trgp.cpp src\GP_Core.cpp src\INMA_Policy.cpp %COMMON%
if errorlevel 1 exit /b 1

echo [2/3] Building bin\comparison.exe ...
%CXX% %FLAGS% -o bin\comparison.exe src\main_comparison.cpp src\HeuristicPolicy.cpp %COMMON%
if errorlevel 1 exit /b 1

echo [3/3] Building bin\inma.exe ...
%CXX% %FLAGS% -o bin\inma.exe src\main_inma.cpp src\GP_Core.cpp src\INMA_Policy.cpp %COMMON%
if errorlevel 1 exit /b 1

echo Build OK: bin\trgp.exe, bin\comparison.exe, bin\inma.exe
endlocal
