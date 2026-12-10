# KAI-Engine v6.54.75: portable graph regressions only.
# Run from any working directory with Java 25 available. No model, CUDA,
# legacy Qwen3-VL or multimodal inference certification is inferred here.
param(
  [string]$JavaHome = $env:JAVA_HOME
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$source = Join-Path $root 'src/cl/mc3d/kai/llama/runtime'
$target = Join-Path $root 'build/graph-regression-v6.54.75'
New-Item -ItemType Directory -Path $target -Force | Out-Null
if ($JavaHome -and (Test-Path (Join-Path $JavaHome 'bin/javac.exe'))) {
  $javac = Join-Path $JavaHome 'bin/javac.exe'
  $java = Join-Path $JavaHome 'bin/java.exe'
} else {
  $javac = 'javac'
  $java = 'java'
}
$files = @(Get-ChildItem -LiteralPath $source -Filter '*.java' | ForEach-Object FullName)
& $javac -encoding UTF-8 -d $target @files
if ($LASTEXITCODE -ne 0) { throw 'KAI-GRAPH-PORTABLE-COMPILE-FAILED' }
& $java -cp $target cl.mc3d.kai.llama.runtime.KAIEngineGraphRegressionSuite
if ($LASTEXITCODE -ne 0) { throw 'KAI-GRAPH-PORTABLE-REGRESSION-FAILED' }
Write-Host 'PASS portable graph regressions. REAL_GGUF_NOT_TESTED CUDA_NOT_TESTED MMPROJ_NOT_TESTED'
