#!/usr/bin/env bash
# Linux / macOS 启动脚本：./run.sh [端口] [监听地址]
set -euo pipefail

cd "$(dirname "$0")"
PORT="${1:-8777}"
BIND="${2:-127.0.0.1}"

PYTHON=".venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  echo "缺少虚拟环境 .venv，请先执行：" >&2
  echo "  python3 -m venv .venv" >&2
  echo "  .venv/bin/python -m pip install -r requirements.txt" >&2
  exit 1
fi

echo "服务启动于 http://${BIND}:${PORT}  (Ctrl+C 退出)"
PYTHONPATH=. exec "$PYTHON" -m uvicorn backend.main:app --host "$BIND" --port "$PORT"
