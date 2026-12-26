#!/usr/bin/env bash
# 一键启动 Python 后端（首次自动建 venv 并安装依赖）
set -euo pipefail
cd "$(dirname "$0")/python"
if [ ! -x ".venv/bin/python" ]; then
  echo "[setup] 创建虚拟环境并安装依赖..."
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
fi
[ -d models ] || echo "[warn] 未找到 python/models，请按 docs/MODELS.md 放置模型。"
echo "启动 Python 后端: http://127.0.0.1:8000/"
exec .venv/bin/python run.py --port 8000
