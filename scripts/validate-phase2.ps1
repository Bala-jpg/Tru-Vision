$ErrorActionPreference = 'Stop'

Write-Host 'Building the extension...'
npm run build

$distManifest = Join-Path $PSScriptRoot '..\extension\dist\manifest.json'
if (-not (Test-Path $distManifest)) {
  throw "Built manifest not found: $distManifest"
}

$manifest = Get-Content $distManifest -Raw | ConvertFrom-Json
if ($manifest.manifest_version -ne 3) {
  throw 'Built extension is not Manifest V3.'
}
if (-not ($manifest.permissions -contains 'offscreen')) {
  throw 'Built manifest is missing the offscreen permission.'
}
if (-not ($manifest.permissions -contains 'tabCapture')) {
  throw 'Built manifest is missing the tabCapture permission.'
}

$backendDirectory = Join-Path $PSScriptRoot '..\backend'
$python = Join-Path $backendDirectory '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
  throw "Python 3.10 virtual environment not found: $python"
}

$port = 8001
$backend = Start-Process `
  -FilePath $python `
  -ArgumentList '-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', $port `
  -WorkingDirectory $backendDirectory `
  -PassThru

try {
  $healthy = $false
  for ($attempt = 0; $attempt -lt 20; $attempt++) {
    Start-Sleep -Milliseconds 500
    try {
      $response = Invoke-WebRequest -Uri "http://127.0.0.1:$port/health" -UseBasicParsing -TimeoutSec 2
      if ($response.StatusCode -eq 200) {
        $healthy = $true
        break
      }
    } catch {
      # The server may still be starting.
    }
  }
  if (-not $healthy) {
    throw 'Backend health endpoint did not return HTTP 200.'
  }

  @'
import asyncio
import websockets

async def main():
    for path in ("sign", "speech"):
        async with websockets.connect(f"ws://127.0.0.1:8001/ws/{path}"):
            print(f"/ws/{path}: connected")

asyncio.run(main())
'@ | & $python -
  if ($LASTEXITCODE -ne 0) {
    throw 'WebSocket handshake validation failed.'
  }
} finally {
  if ($backend -and -not $backend.HasExited) {
    Stop-Process -Id $backend.Id -Force
  }
}

Write-Host 'Phase 2 automated validation passed.'
Write-Host 'Manual Chrome validation remains: reload extension, click Test audio playback, and test popup toggles.'
