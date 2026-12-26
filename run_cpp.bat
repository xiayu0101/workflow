@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0cpp"
if not exist "dist\wfserve.exe" (
  echo [setup] 未找到 cpp\dist\wfserve.exe，开始构建...
  call build.bat || exit /b 1
)
cd /d "%~dp0cpp\dist"
if not exist "models" echo [warn] 未找到 cpp\dist\models，请按 docs\MODELS.md 放置模型。
if not exist "libs\onnxruntime.dll" echo [warn] 未找到 cpp\dist\libs\onnxruntime.dll，检测/分割节点需要它。
echo 启动 C++ 后端: http://127.0.0.1:8001/
wfserve.exe --port 8001 --autostart
