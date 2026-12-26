#!/usr/bin/env bash
# 一键启动 C++ 后端（首次自动构建并安装 dist/）
set -euo pipefail
cd "$(dirname "$0")/cpp"
if [ ! -x "dist/wfserve" ]; then
  echo "[setup] 未找到 cpp/dist/wfserve，开始构建..."
  ./build.sh
fi
cd dist
[ -d models ] || echo "[warn] 未找到 cpp/dist/models，请按 docs/MODELS.md 放置模型。"
if [ ! -e "libs/libonnxruntime.so" ] && [ -z "${LD_LIBRARY_PATH:-}" ]; then
  echo "[warn] 未找到 cpp/dist/libs/libonnxruntime.so，检测/分割节点需要它（见 docs/MODELS.md）。"
fi
echo "启动 C++ 后端: http://127.0.0.1:8001/"
exec ./wfserve --port 8001 --autostart
