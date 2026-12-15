# Runs automated FastAPI pytest suite and Node.js Express test suite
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

Write-Host "=== Running Model Server Tests (pytest) ===" -ForegroundColor Cyan
Push-Location $ModelServerDir
try {
    & $VenvPython -m pytest tests/ -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

Write-Host "`n=== Running Express Backend Tests (node --test) ===" -ForegroundColor Cyan
Push-Location $BackendDir
try {
    npm test
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

Write-Host "`nAll automated backend & model-server tests passed!" -ForegroundColor Green
