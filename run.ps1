param(
    [int]$Port = 8777,
    [string]$Bind = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$env:PYTHONPATH = "."

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error "缺少虚拟环境 .venv，请先执行：python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements.txt"
}

Write-Host "服务启动于 http://${Bind}:${Port}  (Ctrl+C 退出)" -ForegroundColor Cyan
& $python -m uvicorn backend.main:app --host $Bind --port $Port
