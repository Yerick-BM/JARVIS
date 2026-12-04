$ErrorActionPreference = "Stop"
$JarvisDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $JarvisDir

Write-Host "=== Iniciando J.A.R.V.I.S. Local Neural Core ===" -ForegroundColor Cyan

# 1. Verificar o iniciar Ollama en segundo plano
$ollamaUp = $false
try {
    $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2
    $ollamaUp = $true
} catch {
    $ollamaUp = $false
}

if (-not $ollamaUp) {
    Write-Host "[1/2] Iniciando servidor Ollama local..." -ForegroundColor Yellow
    Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 3
} else {
    Write-Host "[1/2] Ollama ya esta activo en http://127.0.0.1:11434" -ForegroundColor Green
}

# 2. Iniciar servidor FastAPI + WebSocket + UI 3D
Write-Host "[2/2] Iniciando interfaz J.A.R.V.I.S. en http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process "http://127.0.0.1:8000"
& "$JarvisDir\.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
