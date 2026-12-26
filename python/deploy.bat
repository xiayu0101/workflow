@echo off
setlocal
cd /d "%~dp0"

where docker >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Docker not found. Install Docker Desktop first.
  exit /b 1
)
if not exist workflow.json (
  copy /y workflow.example.json workflow.json >nul
  echo [init] workflow.json created from workflow.example.json
)
if not exist configs mkdir configs

echo [1/1] Building image and starting service...
docker compose up -d --build
if errorlevel 1 (
  echo [ERROR] Deploy failed.
  exit /b 1
)
echo.
echo Done -^> http://localhost:8000/
echo Logs: docker compose logs -f
echo Stop: docker compose down
