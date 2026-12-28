param(
    [ValidateSet('7b','14b','small','both','none')][string]$Models = 'small',
    [switch]$Research
)
. (Join-Path $PSScriptRoot 'Environment.ps1')
Push-Location -LiteralPath $RootDir
try {
    if (-not (Test-Path -LiteralPath $PythonExe)) {
        Invoke-CheckedCommand 'py' @('-3.12','-m','venv',$EnvDir)
    }
    $Packages = if ($Research) { 'requirements-lab.txt' } else { 'requirements.txt' }
    Invoke-CheckedCommand $PythonExe @('-m','pip','install','-r',$Packages)
    Invoke-CheckedCommand $PythonExe @('-m','pip','install','torch==2.11.0+cu128','--index-url','https://download.pytorch.org/whl/cu128')
    Invoke-CheckedCommand $PythonExe @('-m','pip','check')
    Invoke-CheckedCommand 'cargo' @('build','--release','--locked')
    if ($Models -ne 'none') {
        $Names = if ($Models -eq 'both') { @('small','7b') } else { @($Models) }
        Invoke-CheckedCommand $PythonExe (@('tools/fetch.py','--root',$ModelRoot)+$Names)
    }
} finally {
    Pop-Location
}
