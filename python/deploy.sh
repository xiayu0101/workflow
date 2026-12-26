#!/usr/bin/env bash
# WF one-shot deploy (Linux / macOS): checks prerequisites, initializes config, starts service.
set -euo pipefail
cd "$(dirname "$0")"

command -v docker >/dev/null 2>&1 || { echo "[ERROR] Docker not found. Install Docker first."; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "[ERROR] Docker Compose v2 is required."; exit 1; }

if [ ! -f workflow.json ]; then
  cp workflow.example.json workflow.json
  echo "[init] workflow.json created from workflow.example.json"
fi
mkdir -p configs

PORT="${WF_PORT:-8000}"
echo "[1/1] Building image and starting service on port ${PORT}..."
docker compose up -d --build

echo
echo "Done -> http://localhost:${PORT}/"
echo "Logs: docker compose logs -f"
echo "Stop: docker compose down"
