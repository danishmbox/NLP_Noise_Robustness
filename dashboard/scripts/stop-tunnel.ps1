# Stops Cloudflare Quick Tunnel, Express gateway, and FastAPI model server started by start-tunnel.ps1
$ErrorActionPreference = "Continue"

$ScriptsDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DashboardDir = Split-Path -Parent $ScriptsDir
$PidFile = Join-Path $DashboardDir "tmp\tunnel-pids.json"

if (Test-Path $PidFile) {
    $info = Get-Content $PidFile -Raw | ConvertFrom-Json
    foreach ($prop in @("cloudflared_pid", "backend_pid", "model_server_pid")) {
        $procId = $info.$prop
        if ($procId) {
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
            Write-Host "Stopped $prop ($procId)"
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    Write-Host "Temporary deployment stopped cleanly." -ForegroundColor Green
} else {
    Write-Host "No active tunnel-pids.json found." -ForegroundColor Yellow
}
