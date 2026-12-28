# Apply settings only to this script host and its children.
$ErrorActionPreference = 'Stop'
$RootDir = Split-Path -Parent $PSScriptRoot
$LocalOptions = Join-Path $RootDir '.torch-local.json'
$DataRoot = $RootDir
if (Test-Path -LiteralPath $LocalOptions) {
    $Settings = Get-Content -Raw -LiteralPath $LocalOptions | ConvertFrom-Json
    if ($Settings.affinity) {
        $Requested = [Convert]::ToInt64($Settings.affinity,16)
        $HostProcess = [System.Diagnostics.Process]::GetCurrentProcess()
        $Mask = $Requested -band $HostProcess.ProcessorAffinity.ToInt64()
        if ($Mask -le 0) { throw 'No allowed processors' }
        $HostProcess.ProcessorAffinity = [IntPtr]$Mask
        if ($HostProcess.ProcessorAffinity.ToInt64() -ne $Mask) { throw 'Affinity check failed' }
    }
    if ($Settings.data_root) { $DataRoot = $Settings.data_root }
    if ($Settings.kernel_cache) { $env:TORCH_GPU_KERNEL_CACHE = $Settings.kernel_cache }
    if ($Settings.rustup_home) { $env:RUSTUP_HOME = $Settings.rustup_home }
    if ($Settings.cargo_home) {
        $env:CARGO_HOME = $Settings.cargo_home
        $env:Path = (Join-Path $env:CARGO_HOME 'bin') + ';' + $env:Path
    }
}
$EnvDir = Join-Path $DataRoot 'env'
$PythonExe = Join-Path $EnvDir 'Scripts\python.exe'
$ModelRoot = Join-Path $DataRoot 'models'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '2'
$env:CARGO_BUILD_JOBS = '2'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:PYTHONUTF8 = '1'
function Invoke-CheckedCommand {
    param([string]$Executable,[string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable exited with code $LASTEXITCODE" }
}
