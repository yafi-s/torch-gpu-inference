param(
    [ValidateSet('7b','14b','small','auto')][string]$Model = 'auto',
    [ValidateSet('fp16','int8','int4','mixed')][string]$KV = 'int8',
    [int]$KvMiB = 0,
    [ValidateSet('auto','fp16','int4','refine','gather','bounded','windowed')][string]$Head = 'auto',
    [switch]$CompactMetadata,
    [int]$ResidentLayers = -1,
    [int]$Port = 8123,
    [int]$Pages = 256,
    [int]$Context = 4096,
    [int]$Slots = 8,
    [int]$HostMiB = 0,
    [int]$Lookahead = 0,
    [ValidateSet('full','elastic','adaptive')][string]$Reservation = 'full',
    [ValidateSet('sdpa','tiled')][string]$PromptAttention = 'sdpa',
    [ValidateSet('pinned','checkpoint')][string]$VocabSource = 'pinned',
    [ValidateSet('fp16_64','fp32','hybrid','stable','reference')][string]$PrefillMath = 'fp16_64',
    [switch]$PackPrompts,
    [switch]$CacheKernels,
    [switch]$NoBrowser,
    [switch]$Check,
    [switch]$Plan,
    [switch]$Fit
)
. (Join-Path $PSScriptRoot 'Environment.ps1')
if ($CacheKernels) { $env:TORCH_GPU_KERNEL_CACHE = Join-Path $DataRoot 'kernel-cache' }
Push-Location -LiteralPath $RootDir
try {
    $Large = Join-Path $ModelRoot 'Qwen2.5-7B-Instruct-AWQ'
    $Small = Join-Path $ModelRoot 'Qwen2.5-0.5B-Instruct'
    if ($Model -eq 'auto') {
        $Model = if (Test-Path -LiteralPath (Join-Path $Large 'model-00002-of-00002.safetensors')) {
            '7b'
        } elseif (Test-Path -LiteralPath (Join-Path $Small 'model.safetensors')) {
            'small'
        } elseif (Test-Path -LiteralPath (Join-Path $ModelRoot 'Qwen2.5-14B-Instruct-AWQ\model-00003-of-00003.safetensors')) {
            '14b'
        } else { 'small' }
    }
    $ModelDir = if ($Model -eq '7b') { $Large } elseif ($Model -eq '14b') {
        Join-Path $ModelRoot 'Qwen2.5-14B-Instruct-AWQ'
    } else { $Small }
    $RequiredPaths = @($PythonExe,'target\release\kv_weave.dll')
    if (-not $Check) { $RequiredPaths += $ModelDir }
    foreach ($Required in $RequiredPaths) {
        if (-not (Test-Path -LiteralPath $Required)) {
            throw "Missing $Required. Run tools\Setup.ps1 -Models $Model first."
        }
    }
    if ($Check) {
        Write-Host ('CPU mask 0x' + [System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity.ToInt64().ToString('X'))
        Invoke-CheckedCommand $PythonExe @('-m','torch_gpu','doctor')
    } else {
        $Command = if ($Plan) { 'plan' } else { 'serve' }
        $LaunchArgs = @('-u','-m','torch_gpu',$Command,'--model',$ModelDir,'--kv',$KV,'--head',$Head,
            '--pages',$Pages,'--batch',$Slots,'--context',$Context,'--host-mib',$HostMiB,
            '--lookahead',$Lookahead,'--prefill-math',$PrefillMath,'--reservation',$Reservation,
            '--prompt-attention',$PromptAttention,'--vocab-source',$VocabSource,'--warm')
        if ($PackPrompts) { $LaunchArgs += '--pack-prompts' }
        if ($Fit) { $LaunchArgs += '--fit' }
        if ($CompactMetadata) { $LaunchArgs += '--compact-metadata' }
        if ($ResidentLayers -ge 0) { $LaunchArgs += @('--resident-layers',$ResidentLayers) }
        if ($Model -eq '14b' -or $ResidentLayers -ge 0 -or $Head -eq 'windowed' -or $Fit) { $LaunchArgs += @('--scratch',$DataRoot) }
        if ($KvMiB -gt 0) { $LaunchArgs += @('--kv-mib',$KvMiB) }
        if (-not $Plan) {
            Write-Host "Torch GPU Inference    http://127.0.0.1:$Port/    $Model  $KV KV"
            $LaunchArgs += @('--port',$Port)
            if (-not $NoBrowser) { $LaunchArgs += '--browser' }
            Write-Host 'The model loads once. Press Ctrl+C here to stop the server.'
        }
        Invoke-CheckedCommand $PythonExe $LaunchArgs
    }
} finally {
    Pop-Location
}
