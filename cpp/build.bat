@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where cmake >nul 2>nul
if errorlevel 1 (
  echo [错误] 未找到 cmake，请先安装 CMake 并加入 PATH。
  exit /b 1
)

echo ==== 配置 ====
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b 1

echo ==== 编译 ====
cmake --build build
if errorlevel 1 exit /b 1

echo ==== 生成可移植运行包 dist\ ====
cmake --install build --prefix dist
if errorlevel 1 exit /b 1

echo.
echo 完成：可移植运行包在 dist\ 目录，可整目录拷贝到其他电脑直接运行 wfrun.exe。
