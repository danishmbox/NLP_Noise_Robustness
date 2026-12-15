# Starts FastAPI (127.0.0.1:8000), single-origin Express (127.0.0.1:4000), and Cloudflare Quick Tunnel
param(
    [switch]$RebuildFrontend,
    [switch]$DisableDemoAuth
)

$ErrorActionPreference = "Stop"

$ScriptsDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DashboardDir = Split-Path -Parent $ScriptsDir
$ModelServerDir = Join-Path $DashboardDir "model-server"
$BackendDir = Join-Path $DashboardDir "backend"
$FrontendDir = Join-Path $DashboardDir "frontend"
$TmpDir = Join-Path $DashboardDir "tmp"
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

# Ensure cloudflared is available (winget installs to Program Files or AppData)
$CfCmd = Get-Command cloudflared -ErrorAction SilentlyContinue
if (-not $CfCmd) {
    $Candidate = "C:\Program Files (x86)\cloudflared\cloudflared.exe"
    if (-not (Test-Path $Candidate)) { $Candidate = "C:\Program Files\cloudflared\cloudflared.exe" }
    if (Test-Path $Candidate) { $CfExe = $Candidate } else { throw "cloudflared not found. Install Cloudflare.cloudflared first." }
} else {
    $CfExe = $CfCmd.Source
}

$VenvPython = Join-Path $ModelServerDir ".venv311\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) { throw "Python 3.11 venv not found at $VenvPython" }

# 1. Build frontend with relative /api/v1 if needed
$DistIndex = Join-Path $FrontendDir "dist\index.html"
if ($RebuildFrontend -or -not (Test-Path $DistIndex)) {
    Write-Host "[1/5] Building React frontend with VITE_API_BASE_URL=/api/v1 ..." -ForegroundColor Cyan
    Push-Location $FrontendDir
    try {
        $prevBase = $env:VITE_API_BASE_URL
        $env:VITE_API_BASE_URL = "/api/v1"
        npm run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed." }
    } finally {
        $env:VITE_API_BASE_URL = $prevBase
        Pop-Location
    }
}

# 2. Ensure internal server-to-server MODEL_SERVER_API_KEY and optional PUBLIC_API_KEY exist in .env (never printed)
function Set-EnvKeyIfMissing([string]$FilePath, [string]$Key, [string]$Value) {
    $raw = if (Test-Path $FilePath) { Get-Content $FilePath -Raw } else { "" }
    if ($raw -match "(?m)^$Key=(.+)$" -and $Matches[1].Trim().Length -gt 0) {
        return $Matches[1].Trim()
    }
    if ($raw -match "(?m)^$Key=\s*$") {
        $raw = $raw -replace "(?m)^$Key=\s*$", "$Key=$Value"
    } else {
        $raw = $raw.TrimEnd() + "`r`n$Key=$Value`r`n"
    }
    Set-Content -Path $FilePath -Value $raw -NoNewline
    return $Value
}

$MsEnv = Join-Path $ModelServerDir ".env"
$BeEnv = Join-Path $BackendDir ".env"
if (-not (Test-Path $MsEnv)) { Copy-Item (Join-Path $ModelServerDir ".env.example") $MsEnv }
if (-not (Test-Path $BeEnv)) { Copy-Item (Join-Path $BackendDir ".env.example") $BeEnv }

$GeneratedInternalKey = & $VenvPython -c "import secrets; print(secrets.token_urlsafe(32))"
$InternalKey = Set-EnvKeyIfMissing $MsEnv "MODEL_SERVER_API_KEY" $GeneratedInternalKey
$null = Set-EnvKeyIfMissing $BeEnv "MODEL_SERVER_API_KEY" $InternalKey

$DemoKey = ""
if (-not $DisableDemoAuth) {
    $GeneratedDemoKey = & $VenvPython -c "import secrets; print('demo-' + secrets.token_hex(6))"
    $DemoKey = Set-EnvKeyIfMissing $BeEnv "PUBLIC_API_KEY" $GeneratedDemoKey
}

# 3. Start FastAPI strictly on 127.0.0.1:8000 (private, never exposed by tunnel)
Write-Host "[2/5] Starting private FastAPI model server on 127.0.0.1:8000 ..." -ForegroundColor Cyan
$MsOut = Join-Path $TmpDir "model-server.log"
$MsErr = Join-Path $TmpDir "model-server.err.log"
$env:APP_ENV = "production"
$env:HOST = "127.0.0.1"
$env:PORT = "8000"
$env:MODEL_SERVER_API_KEY = $InternalKey
$MsProc = Start-Process -FilePath $VenvPython -ArgumentList "-m","uvicorn","app.main:app","--host","127.0.0.1","--port","8000","--workers","1" -WorkingDirectory $ModelServerDir -RedirectStandardOutput $MsOut -RedirectStandardError $MsErr -PassThru -WindowStyle Hidden

for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    try {
        $h = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2
        if ($h.status -eq "ok") { break }
    } catch {}
}

# 4. Start Express single-origin server on 127.0.0.1:4000
Write-Host "[3/5] Starting secured single-origin Express gateway on 127.0.0.1:4000 ..." -ForegroundColor Cyan
$BeOut = Join-Path $TmpDir "backend.log"
$BeErr = Join-Path $TmpDir "backend.err.log"
$env:NODE_ENV = "production"
$env:HOST = "127.0.0.1"
$env:PORT = "4000"
$env:MODEL_SERVER_URL = "http://127.0.0.1:8000"
$env:MODEL_SERVER_API_KEY = $InternalKey
$env:PUBLIC_API_KEY = $DemoKey
$env:SERVE_FRONTEND = "true"
$env:TRUST_PROXY = "1"
$env:RATE_LIMIT_MAX_REQUESTS = "60"
$env:INFERENCE_RATE_LIMIT_MAX_REQUESTS = "15"
$BeProc = Start-Process -FilePath "node" -ArgumentList "src/server.js" -WorkingDirectory $BackendDir -RedirectStandardOutput $BeOut -RedirectStandardError $BeErr -PassThru -WindowStyle Hidden

$LocalReady = $false
for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Seconds 1
    try {
        $gh = Invoke-RestMethod -Uri "http://127.0.0.1:4000/api/v1/health" -TimeoutSec 10
        if ($gh.status -eq "ok" -and $gh.model_server.inference_readiness -eq "ready") {
            $LocalReady = $true
            break
        }
    } catch {}
}
if (-not $LocalReady) {
    Stop-Process -Id $BeProc.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $MsProc.Id -Force -ErrorAction SilentlyContinue
    throw "Local combined application failed health/readiness check on port 4000."
}

# 5. Start Cloudflare Quick Tunnel targeting http://127.0.0.1:4000
Write-Host "[4/5] Starting Cloudflare Quick Tunnel -> http://127.0.0.1:4000 ..." -ForegroundColor Cyan
$CfOut = Join-Path $TmpDir "cloudflared.out.log"
$CfErr = Join-Path $TmpDir "cloudflared.log"
if (Test-Path $CfErr) { Remove-Item $CfErr -Force }
$CfProc = Start-Process -FilePath $CfExe -ArgumentList "tunnel","--url","http://127.0.0.1:4000","--no-autoupdate" -WorkingDirectory $DashboardDir -RedirectStandardOutput $CfOut -RedirectStandardError $CfErr -PassThru -WindowStyle Hidden

$PublicUrl = $null
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path $CfErr) {
        $logText = Get-Content $CfErr -Raw -ErrorAction SilentlyContinue
        $matches = [regex]::Matches($logText, "https://([a-z0-9-]+)\.trycloudflare\.com")
        foreach ($m in $matches) {
            if ($m.Groups[1].Value -ne "api") {
                $PublicUrl = $m.Value
                break
            }
        }
        if ($PublicUrl) { break }
    }
    if ($CfProc.HasExited) {
        break
    }
}

if (-not $PublicUrl) {
    $cfLogTail = if (Test-Path $CfErr) { (Get-Content $CfErr -Tail 10) -join "`n" } else { "No cloudflared log produced." }
    Stop-Process -Id $CfProc.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $BeProc.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $MsProc.Id -Force -ErrorAction SilentlyContinue
    throw "Cloudflare Quick Tunnel failed to obtain a *.trycloudflare.com URL. Verify outbound TLS access to api.trycloudflare.com is not blocked by your network/ISP/firewall.`n$cfLogTail"
}

@{
    model_server_pid = $MsProc.Id
    backend_pid = $BeProc.Id
    cloudflared_pid = $CfProc.Id
    public_url = $PublicUrl
    started_at = (Get-Date).ToString("o")
} | ConvertTo-Json | Set-Content -Path (Join-Path $TmpDir "tunnel-pids.json")

Write-Host "[5/5] Temporary Deployment Active!" -ForegroundColor Green
Write-Host "  Public URL : $PublicUrl"
Write-Host "  Local URL  : http://127.0.0.1:4000"
Write-Host "  Demo Auth  : $(if ($DemoKey) { 'Enabled (check PUBLIC_API_KEY in dashboard/backend/.env)' } else { 'Disabled' })"
Write-Host "  Stop with  : .\dashboard\scripts\stop-tunnel.ps1"
