# KAI-Engine v6.54.78: portable graph/DeltaNet/fused-layout/memory tests.
# Optional REAL GGUF probe uses already compiled Java 25 project classes.
param(
  [string]$JavaHome = $env:JAVA_HOME,
  [string]$CompiledClassPath = '',
  [string]$RealGGUF = '',
  [string]$Prompt = 'Hola',
  [int]$Tokens = 1
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$target = Join-Path $root 'build/hybrid-regression-v6.54.78'
New-Item -ItemType Directory -Path $target -Force | Out-Null
if ($JavaHome -and (Test-Path (Join-Path $JavaHome 'bin/javac.exe'))) {
    $javac = Join-Path $JavaHome 'bin/javac.exe'
    $java = Join-Path $JavaHome 'bin/java.exe'
} else {
    $javac = 'javac'; $java = 'java'
}
$llama = Join-Path $root 'cl/mc3d/kai/llama'
$kai = Join-Path $root 'cl/mc3d/kai'
$runtime = Join-Path $llama 'runtime'
$graphSources = @(Get-ChildItem -LiteralPath $runtime -Filter '*.java' | ForEach-Object FullName)
& $javac -encoding UTF-8 -d $target @graphSources
if ($LASTEXITCODE -ne 0) { throw 'GRAPH_COMPILATION_FAILED' }
& $java -cp $target cl.mc3d.kai.llama.runtime.KAIEngineGraphRegressionSuite
if ($LASTEXITCODE -ne 0) { throw 'GRAPH_REGRESSION_FAILED' }
$pureSources = @(
    (Join-Path $llama 'KAIQwen35GatedDeltaCore.java'),
    (Join-Path $llama 'KAIQwen35DeltaLayer.java'),
    (Join-Path $llama 'KAIQwen35DeltaLayerSelfTest.java'),
    (Join-Path $llama 'KAIQwen35FusedProjections.java'),
    (Join-Path $llama 'KAIQwen35FusedProjectionsSelfTest.java'),
    (Join-Path $kai 'KAIModelPlacement.java'),
    (Join-Path $kai 'KAIRamInfo.java'),
    (Join-Path $llama 'KAIResourceExhaustedException.java'),
    (Join-Path $llama 'KAILlamaMemoryPlanner.java'),
    (Join-Path $llama 'KAIHybridMemoryPlannerSelfTest.java')
)
& $javac -encoding UTF-8 -cp $target -d $target @pureSources
if ($LASTEXITCODE -ne 0) { throw 'HYBRID_PORTABLE_COMPILATION_FAILED' }
foreach ($class in @('KAIQwen35DeltaLayerSelfTest', 'KAIQwen35FusedProjectionsSelfTest', 'KAIHybridMemoryPlannerSelfTest')) {
    & $java -cp $target ("cl.mc3d.kai.llama." + $class)
    if ($LASTEXITCODE -ne 0) { throw ("HYBRID_PORTABLE_FAILED " + $class) }
}
Write-Host 'PASS: graph, recurrent math, fused projections and fixed recurrent memory planning.'
Write-Host 'Real Qwen3.5 GGUF + Java 25 + IQ4_XS numerical parity NOT YET CERTIFIED.'
if ($RealGGUF) {
    if (-not (Test-Path -LiteralPath $RealGGUF -PathType Leaf)) { throw 'REAL_GGUF_NOT_FOUND' }
    if (-not $CompiledClassPath) { throw 'CompiledClassPath is required for a real GGUF probe' }
    & $java --enable-native-access=ALL-UNNAMED -cp $CompiledClassPath `
        cl.mc3d.kai.llama.KAIQwen35RuntimeGGUFProbe $RealGGUF $Prompt $Tokens
    if ($LASTEXITCODE -ne 0) { throw 'QWEN35_REAL_GGUF_RUNTIME_PROBE_FAILED' }
    Write-Host 'Probe executed. Compare token IDs/logits with llama.cpp before certification.'
}
