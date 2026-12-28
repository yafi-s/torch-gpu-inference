param(
    [switch]$TestRuntime,
    [switch]$RequireCheckpoints,
    [string]$ChromiumPath
)
. (Join-Path $PSScriptRoot 'Environment.ps1')
Push-Location -LiteralPath $RootDir
$PreviousTemp = $env:TEMP
$PreviousTmp = $env:TMP
try {
    $CheckPython = $PythonExe
    if (-not (Test-Path -LiteralPath $PythonExe)) {
        if ($TestRuntime -or $RequireCheckpoints -or $ChromiumPath) {
            throw 'Run tools\Setup.ps1 -Models both -Research first.'
        }
        Invoke-CheckedCommand 'py' @('-3.12','-m','bench.verify')
        Invoke-CheckedCommand 'py' @('-3.12','tools/explorer.py','--check')
        return
    }
    Invoke-CheckedCommand $CheckPython @('-m','bench.verify')
    Invoke-CheckedCommand $CheckPython @('tools/explorer.py','--check')
    if ($TestRuntime -or $RequireCheckpoints) {
        Invoke-CheckedCommand 'cargo' @('fmt','--check')
        Invoke-CheckedCommand 'cargo' @('test','--locked','--offline')
        Invoke-CheckedCommand 'cargo' @('clippy','--locked','--offline','--all-targets','--','-D','warnings')
        Invoke-CheckedCommand 'cargo' @('build','--release','--locked','--offline')
        Invoke-CheckedCommand 'node' @('--test','tests_gpu/dashboard.test.mjs')
        Invoke-CheckedCommand $CheckPython @('-m','torch_gpu','doctor')
        Invoke-CheckedCommand $CheckPython @('-m','bench.verify','--bootstrap')
        if ($RequireCheckpoints) {
            $env:TORCH_GPU_SMALL_DIR = Join-Path $ModelRoot 'Qwen2.5-0.5B-Instruct'
            $env:QWEN_AWQ_DIR = Join-Path $ModelRoot 'Qwen2.5-7B-Instruct-AWQ'
            foreach ($Folder in @($env:TORCH_GPU_SMALL_DIR,$env:QWEN_AWQ_DIR)) {
                if (-not (Test-Path -LiteralPath (Join-Path $Folder 'config.json'))) {
                    throw "Missing local test checkpoint $Folder"
                }
            }
        }
        # Isolate pytest scratch from other sessions using the same Windows account.
        $env:TEMP = (New-Item -ItemType Directory -Force -Path (Join-Path $DataRoot ('runs\pytest-' + [guid]::NewGuid()))).FullName
        $env:TMP = $env:TEMP
        Invoke-CheckedCommand $CheckPython @('-m','pytest','-q','tests_gpu','bench/upstream_attention_test.py','-rs','--import-mode=importlib')
    }
    if ($ChromiumPath) {
        $Screens = Join-Path $DataRoot ('runs\explorer-' + [guid]::NewGuid())
        Invoke-CheckedCommand $CheckPython @('tools/check_offline.py','--chromium',$ChromiumPath,'--dest',$Screens)
        Write-Host "Offline browser checks are in $Screens"
    }
} finally {
    $env:TEMP = $PreviousTemp
    $env:TMP = $PreviousTmp
    Pop-Location
}
