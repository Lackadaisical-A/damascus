[CmdletBinding()]
param([switch]$SkipPolicy, [string]$Distribution="Ubuntu-24.04")
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Path .runtime -Force | Out-Null
    if (!(Test-Path uv.lock)) {throw "Missing Windows dependency lock."}
    $free = (Get-Item $PSScriptRoot).PSDrive.Free / 1GB
    if ($free -lt 2) {throw "Less than 2 GiB free. Make space before setup."}
    uv sync --python 3.12 --frozen
    if ($LASTEXITCODE) {throw "Windows dependencies failed"}
    npm.cmd ci --prefix frontend --no-audit --no-fund --ignore-scripts
    if ($LASTEXITCODE) {throw "Frontend dependencies failed"}
    npm.cmd run build --prefix frontend
    if ($LASTEXITCODE) {throw "Frontend build failed"}
    npm.cmd test --prefix frontend
    if ($LASTEXITCODE) {throw "Frontend tests failed"}
    if (!$SkipPolicy) {
        if ($free -lt 12) {
            wsl.exe -d $Distribution --exec /bin/bash -c 'test -f ~/.local/share/damascus/ip/checkpoints/model.pt'
            if ($LASTEXITCODE) {throw "Make 12 GiB free for the local Linux model environment."}
        }
        wsl.exe -d $Distribution --exec /bin/bash policy/setup.sh
        if ($LASTEXITCODE) {throw "Instant Policy setup or CUDA check failed"}
    }
    & .\.venv\Scripts\python.exe -m pytest -q
    if ($LASTEXITCODE) {throw "Tests failed"}
} finally { Pop-Location }
