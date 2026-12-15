# Stages a clean Hugging Face Docker Space directory (without secrets, venvs, or local caches)
param(
    [string]$OutputDir = ".\tmp\hf-space-bundle"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Target = if ([System.IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path $RepoRoot $OutputDir }

if (Test-Path $Target) { Remove-Item -Recurse -Force $Target }
New-Item -ItemType Directory -Path $Target | Out-Null

# Copy required research directories
Copy-Item -Recurse (Join-Path $RepoRoot "src") (Join-Path $Target "src")
Copy-Item -Recurse (Join-Path $RepoRoot "configs") (Join-Path $Target "configs")
New-Item -ItemType Directory -Path (Join-Path $Target "results") | Out-Null
Copy-Item -Recurse (Join-Path $RepoRoot "results\validation") (Join-Path $Target "results\validation")
Copy-Item -Recurse (Join-Path $RepoRoot "results\robustness") (Join-Path $Target "results\robustness")
Copy-Item -Recurse (Join-Path $RepoRoot "reports") (Join-Path $Target "reports")

# Copy model-server code excluding .env, .venv*, model-cache, __pycache__, .pytest_cache
$MsTarget = Join-Path $Target "dashboard\model-server"
New-Item -ItemType Directory -Path $MsTarget -Force | Out-Null
robocopy (Join-Path $RepoRoot "dashboard\model-server") $MsTarget /E /XD .venv .venv311 model-cache __pycache__ .pytest_cache /XF .env .env.* *.pyc | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed with exit code $LASTEXITCODE" }

# Copy Space Dockerfile and YAML README header
Copy-Item (Join-Path $RepoRoot "dashboard\deployment\huggingface-space\Dockerfile") (Join-Path $Target "Dockerfile")
@"
---
title: NLP Noise Robustness Model Server
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

FastAPI inference server for NLP_Noise_Robustness.
"@ | Set-Content -Path (Join-Path $Target "README.md") -Encoding utf8

Write-Host "Prepared clean Hugging Face Space bundle at: $Target" -ForegroundColor Green
Write-Host "Next: push this directory to your HF Docker Space repo (https://huggingface.co/spaces/<user>/<space>) and configure HF_TOKEN + MODEL_SERVER_API_KEY in Space Secrets."
