@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "output" mkdir "output"
echo ===== 1) 列出插件与节点参数 =====
wfrun.exe list
echo.
echo ===== 2) 运行 config\demo.json =====
wfrun.exe run config\demo.json
echo.
echo ===== 3) 运行 config\record.json（并输出 PPM 到 output\） =====
wfrun.exe run config\record.json
pause
