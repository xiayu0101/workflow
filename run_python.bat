@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0python"
if not exist ".venv\Scripts\python.exe" (
  echo [setup] 创建虚拟环境并安装依赖...
  python -m venv .venv || exit /b 1
  .venv\Scripts\python -m pip install -r requirements.txt || exit /b 1
)
if not exist "models" echo [warn] 未找到 python\models，请按 docs\MODELS.md 放置模型。
echo 启动 Python 后端: http://127.0.0.1:8000/
.venv\Scripts\python run.py --port 8000
