@echo off
setlocal
cd /d "%~dp0"
set PYTHONPATH=.
set PORT=%~1
if "%PORT%"=="" set PORT=8777

if not exist ".venv\Scripts\python.exe" (
  echo [x] 缺少虚拟环境 .venv
  echo     请先执行: python -m venv .venv
  echo              .venv\Scripts\python.exe -m pip install -r requirements.txt
  exit /b 1
)

echo 服务启动于 http://127.0.0.1:%PORT%  (Ctrl+C 退出)
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port %PORT%
