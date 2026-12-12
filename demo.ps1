[CmdletBinding()]
param([switch]$Simulate,[switch]$NoBrowser,[switch]$Quiet,[int]$Port=0,
      [string]$RobotPort,[string]$WroomPort,[string]$S3Port)
$ErrorActionPreference="Stop"
Push-Location $PSScriptRoot
try {
    $paired = !$Port
    if ($paired) { $Port=if($Simulate){8767}else{8765} }
    if (!(Test-Path .venv\Scripts\python.exe) -or !(Test-Path frontend\dist\index.html)) { & .\setup.ps1 }
    if ($RobotPort) { $env:ROBOT_PORT=$RobotPort }
    if ($WroomPort) { $env:WROOM_PORT=$WroomPort }
    if ($S3Port) { $env:S3_PORT=$S3Port }
    $url="http://127.0.0.1:$Port"
    $mode=if($Simulate){"simulation"}else{"hardware"}
    $serverArgs=@("-m","damascus.server","--port",$Port)
    if ($paired) { $serverArgs+="--paired" }
    if ($Simulate) { $serverArgs+="--simulate" }
    if ($Quiet) { $serverArgs+="--quiet" }
    $existing=$null
    try { $existing=Invoke-RestMethod -Uri "$url/api/status" -TimeoutSec 1 } catch {}
    if ($existing) {
        if ($existing.app -ne "damascus") { throw "Port $Port is already in use." }
        Write-Host "Already running in $($existing.mode) mode at $url. Use Sim / Real on the page to change modes."
        if (!$NoBrowser) { Start-Process $url }
        return
    }
    # Do not replace the UI underneath an active controller. On a fresh
    # launch make sure the console and motion protocol are the same version.
    $built = (Get-Item -LiteralPath frontend\dist\index.html).LastWriteTimeUtc
    $changed = Get-ChildItem -LiteralPath frontend\src -Recurse -File |
        Where-Object { $_.LastWriteTimeUtc -gt $built } | Select-Object -First 1
    if ($changed) {
        Write-Host "Building the updated PAUL console..."
        npm.cmd run build --prefix frontend
        if ($LASTEXITCODE) {throw "Frontend build failed"}
    }
    Write-Host "PAUL $mode  $url"
    if (!$NoBrowser) {
        $open=Start-Job -ArgumentList $url,$mode -ScriptBlock {
            param($url,$mode)
            foreach($i in 1..75) {
                try {
                    $reply=Invoke-RestMethod -Uri "$url/api/status" -TimeoutSec 1
                    if ($reply.mode -eq $mode) {Start-Process $url; return}
                } catch {}
                Start-Sleep -Milliseconds 250
            }
        }
    }
    & .\.venv\Scripts\python.exe @serverArgs
    if ($LASTEXITCODE) {throw "Damascus server stopped with exit code $LASTEXITCODE"}
} finally {
    if ($open) {Remove-Job -Job $open -Force}
    Pop-Location
}
