# KAI-Engine v6.54.80 — portable metadata-array/M-RoPE validation.
# This does not certify full GGUF inference, CUDA, mmproj or Java 25 integration.
param([string]$JavaHome = $env:JAVA_HOME)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$llama = Join-Path $root 'cl/mc3d/kai/llama'
$runtime = Join-Path $llama 'runtime'
$target = Join-Path $root 'build/mrope-regression-v6.54.80'
New-Item -ItemType Directory -Path $target -Force | Out-Null
if ($JavaHome -and (Test-Path (Join-Path $JavaHome 'bin/javac.exe'))) {
  $javac = Join-Path $JavaHome 'bin/javac.exe'
  $java = Join-Path $JavaHome 'bin/java.exe'
} else { $javac = 'javac'; $java = 'java' }
$pure = @(
  (Join-Path $llama 'KAIQwen35Mrope.java'),
  (Join-Path $llama 'KAIQwen35RopeSchedule.java'),
  (Join-Path $llama 'KAIQwen35MropeSelfTest.java')
)
& $javac -encoding UTF-8 -d $target @pure
if ($LASTEXITCODE -ne 0) { throw 'MROPE_JAVAC_FAILED' }
& $java -cp $target cl.mc3d.kai.llama.KAIQwen35MropeSelfTest
if ($LASTEXITCODE -ne 0) { throw 'MROPE_REGRESSION_FAILED' }
$graph = @(Get-ChildItem -LiteralPath $runtime -Filter '*.java' | ForEach-Object FullName)
& $javac -encoding UTF-8 -d $target @graph
if ($LASTEXITCODE -ne 0) { throw 'GRAPH_JAVAC_FAILED' }
& $java -cp $target cl.mc3d.kai.llama.runtime.KAIEngineGraphRegressionSuite
if ($LASTEXITCODE -ne 0) { throw 'GRAPH_REGRESSION_FAILED' }
& $java -cp $target cl.mc3d.kai.llama.runtime.KAIExecutionBackendCoverageSelfTest
if ($LASTEXITCODE -ne 0) { throw 'BACKEND_AUDIT_FAILED' }
Write-Host 'KAI-Engine v6.54.80 M-RoPE + portable graph regression PASS (not real GGUF/Java25/CUDA certification)'
