# Setup script for Windows PowerShell (does not download model weights)
$ErrorActionPreference = "Stop"

$ScriptsDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DashboardDir = Split-Path -Parent $ScriptsDir
$ModelServerDir = Join-Path $DashboardDir "model-server"
$BackendDir = Join-Path $DashboardDir "backend"

Write-Host "=== NLP_Noise_Robustness Dashboard Setup ===" -ForegroundColor Cyan

# 1. Model server Python 3.11 venv (falls back to default python if py -3.11 unavailable)
Push-Location $ModelServerDir
try {
    if (-not (Test-Path ".venv311")) {
        Write-Host "[1/4] Creating Python virtual environment in dashboard/model-server/.venv311..."
        $Py311 = Get-Command py -ErrorAction SilentlyContinue
        if ($Py311) {
            & py -3.11 -m venv .venv311
            if ($LASTEXITCODE -ne 0) { python -m venv .venv311 }
        } else {
            python -m venv .venv311
        }
    }
    $VenvPython = Join-Path $ModelServerDir ".venv311\Scripts\python.exe"
    Write-Host "[2/4] Installing FastAPI model-server CPU PyTorch & inference dependencies..."
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0,<3.0.0"
    & $VenvPython -m pip install -r requirements-dev.txt
    if (-not (Test-Path ".env")) {
        Copy-Item ".env.example" ".env"
        Write-Host "Created model-server/.env from .env.example (configure HF_TOKEN before live HF inference)." -ForegroundColor Yellow
    }
} finally {
    Pop-Location
}

# 2. Express backend npm dependencies
Push-Location $BackendDir
try {
    Write-Host "[3/4] Installing Node.js Express backend dependencies..."
    npm install
    if (-not (Test-Path ".env")) {
        Copy-Item ".env.example" ".env"
        Write-Host "Created backend/.env from .env.example." -ForegroundColor Yellow
    }
} finally {
    Pop-Location
}

Write-Host "[4/4] Setup complete!" -ForegroundColor Green
Write-Host "Next:"
Write-Host "  1. Configure HF_TOKEN in dashboard/model-server/.env (if using private HF models)"
Write-Host "  2. Verify HF access: .\dashboard\model-server\.venv311\Scripts\python.exe dashboard\model-server\scripts\verify_hf_repo.py"
Write-Host "  3. Start dev servers: .\dashboard\scripts\start-dev.ps1"
