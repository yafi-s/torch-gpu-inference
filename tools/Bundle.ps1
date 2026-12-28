# Build local release files entirely from a committed revision.
param([string]$OutputDir = '')
. (Join-Path $PSScriptRoot 'Environment.ps1')
Push-Location -LiteralPath $RootDir
try {
    $Commit = (git rev-parse --verify HEAD).Trim()
    if ($LASTEXITCODE -or $Commit -notmatch '^[a-f0-9]{40}$') { throw 'Select a Git checkout.' }
    $Branch = (git branch --show-current).Trim()
    if ($Branch -ne 'main') { throw 'Make the main release from the main branch.' }
    if (-not $OutputDir) { $OutputDir = Join-Path $RootDir ('dist\' + $Commit.Substring(0, 10)) }
    if (Test-Path -LiteralPath $OutputDir) { throw 'Choose a new output folder to preserve the previous package.' }
    $OutputDir = (New-Item -ItemType Directory -Path $OutputDir -Force).FullName
    $Source = Join-Path $OutputDir 'Torch-GPU-Inference.zip'
    $History = Join-Path $OutputDir 'Torch-GPU-Inference.bundle'
    $Extract = Join-Path $DataRoot ('runs\archive-test-' + [guid]::NewGuid())
    Invoke-CheckedCommand 'git' @('archive','--format=zip','--prefix=Torch GPU Inference/','-o',$Source,$Commit)
    Invoke-CheckedCommand 'git' @('bundle','create',$History,'main')
    Invoke-CheckedCommand 'git' @('bundle','verify',$History)
    $Refs = git bundle list-heads $History
    if ($LASTEXITCODE -or $Refs -notcontains "$Commit refs/heads/main") {
        throw 'The archive and history point to different revisions.'
    }
    Invoke-CheckedCommand $PythonExe @('-m','zipfile','-t',$Source)
    Invoke-CheckedCommand $PythonExe @('-m','zipfile','-e',$Source,$Extract)
    $Export = Join-Path $Extract 'Torch GPU Inference'
    Push-Location -LiteralPath $Export
    try {
        Invoke-CheckedCommand $PythonExe @('-S','-m','bench.verify')
        Invoke-CheckedCommand $PythonExe @('-S','tools/explorer.py','--check')
        Invoke-CheckedCommand $PythonExe @('-m','pip','wheel','--no-index','--no-build-isolation','--no-deps','--progress-bar','off','--wheel-dir',$OutputDir,'.')
        Copy-Item -LiteralPath 'output\pdf\Torch-GPU-Inference.pdf' -Destination $OutputDir
        Copy-Item -LiteralPath 'LICENSE' -Destination $OutputDir
    } finally {
        Pop-Location
    }
    $Commit | Set-Content -LiteralPath (Join-Path $OutputDir 'REVISION.txt') -Encoding Ascii
    $Digests = foreach ($File in (Get-ChildItem -LiteralPath $OutputDir -File | Sort-Object Name)) {
        $Hash = (Get-FileHash -LiteralPath $File.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "$Hash  $($File.Name)"
    }
    $Digests | Set-Content -LiteralPath (Join-Path $OutputDir 'SHA256SUMS.txt') -Encoding Ascii
    Write-Host "Packaged source, history, wheel and report in $OutputDir"
} finally {
    Pop-Location
}
