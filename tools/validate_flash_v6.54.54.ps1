# KAI-Engine v6.54.54 — diagnostic-only Flash Attention validation.
# PowerShell 5.1+, Java 25 and a CLASSPATH pointing to already-built KAI-Engine.
# Does not change application or JVM configuration outside child processes.
param(
    [Parameter(Mandatory=$true)][string] $ClassPath,
    [string] $Java = "java",
    [string] $Model = "",
    [string] $ReportDir = "",
    [switch] $RunGpu
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not $ReportDir) { $ReportDir = Join-Path $PSScriptRoot 'flash54-results' }
New-Item -ItemType Directory -Path $ReportDir -Force | Out-Null
$items = New-Object System.Collections.Generic.List[object]
$failed = $false

function Invoke-Probe([string] $Name, [string] $Class, [string[]] $JvmArgs, [string[]] $TestArgs) {
    $log = Join-Path $ReportDir ($Name + '.log')
    $arguments = @('--enable-native-access=ALL-UNNAMED') + $JvmArgs + @('-cp', $ClassPath, $Class) + $TestArgs
    Write-Host "[FLASH54] START $Name"
    $previousErrorPreference = $ErrorActionPreference
    # Some native probes intentionally produce stderr; capture it as evidence.
    $ErrorActionPreference = 'Continue'
    try {
        & $Java @arguments 2>&1 | Out-File -FilePath $log -Encoding UTF8
        $exit = $LASTEXITCODE
    } finally { $ErrorActionPreference = $previousErrorPreference }
    $content = Get-Content -LiteralPath $log -Raw -ErrorAction SilentlyContinue
    if ($null -eq $content) { $content = '' }
    $ok = ($exit -eq 0) -and ($content -match '(?m)PASS')
    $script:items.Add([pscustomobject]@{ Name=$Name; ExitCode=$exit; Passed=$ok; Log=$log })
    if (-not $ok) {
        $script:failed = $true
        Write-Host "[FLASH54] FAIL $Name exit=$exit; inspect $log" -ForegroundColor Red
    } else {
        Write-Host "[FLASH54] PASS $Name" -ForegroundColor Green
    }
}

$cpu = @(
    'cl.mc3d.kai.llama.KAICudaFlashPolicySelfTest',
    'cl.mc3d.kai.llama.KAICudaFlashSplitKvMathSelfTest',
    'cl.mc3d.kai.llama.KAICudaFlashWarpMathSelfTest',
    'cl.mc3d.kai.llama.KAICudaAttentionReferenceSelfTest',
    'cl.mc3d.kai.llama.KAICudaFp16BatchSizingSelfTest',
    'cl.mc3d.kai.llama.KAICudaFp16KvPolicySelfTest',
    'cl.mc3d.kai.llama.KAICudaVisionPrefillBoundarySelfTest',
    'cl.mc3d.kai.llama.KAICudaFlashSequenceSelfTest',
    'cl.mc3d.kai.KAILocalMultimodalRequestSelfTest'
)
foreach ($cls in $cpu) {
    $name = $cls.Substring($cls.LastIndexOf('.') + 1)
    Invoke-Probe $name $cls @('-Dkai.cuda.flash.enabled=false') @()
}

if ($RunGpu) {
    Invoke-Probe 'FlashWarpKernel' 'cl.mc3d.kai.llama.KAICudaFlashWarpProbe' `
        @('-Dkai.cuda.flash.probe.enabled=true') @()
    Invoke-Probe 'FlashSplitKvDecode' 'cl.mc3d.kai.llama.KAICudaFlashSplitKvGpuProbe' `
        @('-Dkai.cuda.flash.split.probe.enabled=true') @()
    Invoke-Probe 'FlashPhysicalSequence' 'cl.mc3d.kai.llama.KAICudaFlashSequenceGpuProbe' `
        @('-Dkai.cuda.flash.sequenceProbe.enabled=true') @()
} else {
    Write-Host '[FLASH54] SKIP physical CUDA probes (-RunGpu not supplied)'
}

if ($Model) {
    if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) {
        throw "GGUF model not found: $Model"
    }
    # Separate JVMs are mandatory; Flash selection occurs before new KV state creation.
    Invoke-Probe 'TextModelMatrix' 'cl.mc3d.kai.llama.KAISharedLlamaFlashE2eProbe' `
        @('-Dkai.cuda.flash.enabled=false') @($Model)
    Invoke-Probe 'TextModelFlashOptIn' 'cl.mc3d.kai.llama.KAISharedLlamaFlashE2eProbe' `
        @('-Dkai.cuda.flash.enabled=true') @($Model)
} else {
    Write-Host '[FLASH54] SKIP real text GGUF: specify -Model'
}

$result = [pscustomobject]@{
    Version='v6.54.54'
    Timestamp=(Get-Date).ToString('o')
    Host=$env:COMPUTERNAME
    GpuRequested=[bool]$RunGpu
    RealTextModelRequested=[bool]$Model
    NativePtxCertification=$(if ($RunGpu) {'PROBES_IN_REPORT'} else {'NOT_RUN'})
    FlashSelection='FROM_INFERENCE_LOGS_ONLY_NOT_ASSUMED'
    MultimodalImageInference='NOT_RUN_USE_KAI_APPLICATION'
    MultimodalVideoInference='NOT_RUN_USE_KAI_APPLICATION'
    Overall= $(if ($failed) {'FAIL'} else {'COMPLETED_WITH_UNVERIFIED_ITEMS'})
    Checks=@($items.ToArray())
}
$result | ConvertTo-Json -Depth 6 | Out-File (Join-Path $ReportDir 'flash54-report.json') -Encoding UTF8
Write-Host '[FLASH54] Real Qwen3-VL image and video inference are NOT covered by this tool.'
Write-Host "[FLASH54] Reports: $ReportDir"
if ($failed) { exit 1 }
exit 0
