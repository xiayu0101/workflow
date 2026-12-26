#!/usr/bin/env bash
# 运行示例流水线（合成图 → 灰度 → 阈值 → 统计）
set -euo pipefail
cd "$(dirname "$0")"
[ -x wfrun ] || { echo "未找到 wfrun，请先执行 build.sh 并进入 dist/ 运行"; exit 1; }
mkdir -p output
echo "===== 1) 列出插件与节点参数 ====="
./wfrun list
echo
echo "===== 2) 运行 config/demo.json ====="
./wfrun run config/demo.json
echo
echo "===== 3) 运行 config/record.json（并输出 PPM 到 output/） ====="
./wfrun run config/record.json
