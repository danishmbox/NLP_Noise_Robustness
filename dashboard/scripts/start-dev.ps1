# Starts FastAPI model-server (8000) and Express backend (4000) for local Windows development
$ErrorActionPreference = "Stop"

$ScriptsDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DashboardDir = Split-Path -Parent $ScriptsDir
$ModelServerDir = Join-Path $DashboardDir "model-server"
$BackendDir = Join-Path $DashboardDir "backend"

$VenvPython = Join-Path $ModelServerDir ".venv311\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    $VenvPython = Join-Path $ModelServerDir ".venv\Scripts\python.exe"
}
if (-not (Test-Path $VenvPython)) {
    $VenvPython = "python"
}

Write-Host "=== Starting NLP_Noise_Robustness Dashboard Services ===" -ForegroundColor Cyan

# Check if ports are already listening to avoid duplicate processes
$Port8000 = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
$Port4000 = Get-NetTCPConnection -LocalPort 4000 -State Listen -ErrorAction SilentlyContinue

if ($Port8000) {
    Write-Host "Port 8000 is already in use; skipping duplicate model-server launch." -ForegroundColor Yellow
} else {
    Write-Host "Starting FastAPI model-server on http://localhost:8000 ..."
    Start-Process -FilePath $VenvPython -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1" -WorkingDirectory $ModelServerDir
}

if ($Port4000) {
    Write-Host "Port 4000 is already in use; skipping duplicate backend launch." -ForegroundColor Yellow
} else {
    Write-Host "Starting Express API gateway on http://localhost:4000 ..."
    Start-Process -FilePath "node" -ArgumentList "src/server.js" -WorkingDirectory $BackendDir
}

Start-Sleep -Seconds 3
try {
    $Health = Invoke-RestMethod -Uri "http://localhost:4000/api/v1/health" -TimeoutSec 5
    Write-Host "Health Check OK:" -ForegroundColor Green
    $Health | ConvertTo-Json -Depth 4
} catch {
    Write-Host "Gateway health check pending or model-server still starting: $($_.Exception.Message)" -ForegroundColor Yellow
}
