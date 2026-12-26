#!/usr/bin/env bash
# Linux 构建脚本：cmake + make → dist/ 可移植运行目录
set -euo pipefail
cd "$(dirname "$0")"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc 2>/dev/null || echo 4)"
cmake --install build --prefix dist
echo
echo "完成：可移植运行包在 dist/（wfrun / wfserve / plugins / web / config）"
echo "运行：dist/wfserve --port 8001 --autostart  然后浏览器打开 http://127.0.0.1:8001/"
