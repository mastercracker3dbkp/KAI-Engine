# KAI-Engine v6.54.79: portable M-RoPE, projector header, CPU/GPU capability,
# image/video patch and graph regression. This is NOT real GGUF/CUDA certification.
param(
  [string]$JavaHome = $env:JAVA_HOME,
  [string]$CompiledClassPath = '',
  [string]$RealGGUF = '',
  [string]$Prompt = 'Hola'
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$llama=Join-Path $root 'cl/mc3d/kai/llama'
$runtime=Join-Path $llama 'runtime'
$target=Join-Path $root 'build/multimodal-regression-v6.54.79'
New-Item -ItemType Directory -Path $target -Force | Out-Null
if($JavaHome -and (Test-Path (Join-Path $JavaHome 'bin/javac.exe'))){
  $javac=Join-Path $JavaHome 'bin/javac.exe';$java=Join-Path $JavaHome 'bin/java.exe'
}else{$javac='javac';$java='java'}
$graphSources=@(Get-ChildItem -LiteralPath $runtime -Filter '*.java' | ForEach-Object FullName)
& $javac -encoding UTF-8 -d $target @graphSources
if($LASTEXITCODE -ne 0){throw 'GRAPH_COMPILATION_FAILED'}
& $java -cp $target cl.mc3d.kai.llama.runtime.KAIEngineGraphRegressionSuite
if($LASTEXITCODE -ne 0){throw 'GRAPH_REGRESSION_FAILED'}
& $java -cp $target cl.mc3d.kai.llama.runtime.KAIExecutionBackendCoverageSelfTest
if($LASTEXITCODE -ne 0){throw 'GRAPH_BACKEND_AUDIT_FAILED'}
$pure=@(
  (Join-Path $llama 'KAIQwen35Mrope.java'),
  (Join-Path $llama 'KAIQwen35RopeSchedule.java'),
  (Join-Path $llama 'KAIQwen35MropeSelfTest.java'),
  (Join-Path $llama 'KAIQwen35HybridProfile.java'),
  (Join-Path $llama 'KAIQwen35VisionPreflight.java'),
  (Join-Path $llama 'KAIQwen35ImagePatchProcessor.java'),
  (Join-Path $llama 'KAIQwen35ImagePatchSelfTest.java'),
  (Join-Path $llama 'KAIQwen35VideoPatchSelfTest.java')
)
& $javac -encoding UTF-8 -cp $target -d $target @pure
if($LASTEXITCODE -ne 0){throw 'MULTIMODAL_PORTABLE_COMPILATION_FAILED'}
foreach($test in @('KAIQwen35MropeSelfTest','KAIQwen35ImagePatchSelfTest','KAIQwen35VideoPatchSelfTest')){
  & $java -Djava.awt.headless=true -cp $target ("cl.mc3d.kai.llama."+$test)
  if($LASTEXITCODE -ne 0){throw "MULTIMODAL_PORTABLE_FAILED $test"}
}
if($CompiledClassPath){
  $cp="$target;$CompiledClassPath"
  $projectorSources=@((Join-Path $llama 'KAIQwen35ProjectorGGUF.java'), (Join-Path $llama 'KAIQwen35ProjectorGGUFSelfTest.java'))
  & $javac -encoding UTF-8 -cp $cp -d $target @projectorSources
  if($LASTEXITCODE -ne 0){throw 'PROJECTOR_HEADER_COMPILATION_FAILED'}
  & $java -cp $cp cl.mc3d.kai.llama.KAIQwen35ProjectorGGUFSelfTest
  if($LASTEXITCODE -ne 0){throw 'PROJECTOR_HEADER_REGRESSION_FAILED'}
}
if($RealGGUF){
  if(-not $CompiledClassPath){throw 'CompiledClassPath Java25 is required for real GGUF probe'}
  if(-not (Test-Path -LiteralPath $RealGGUF -PathType Leaf)){throw 'REAL_GGUF_NOT_FOUND'}
  & $java --enable-native-access=ALL-UNNAMED -cp $CompiledClassPath cl.mc3d.kai.llama.KAIQwen35RuntimeGGUFProbe $RealGGUF $Prompt 1
  if($LASTEXITCODE -ne 0){throw 'REAL_GGUF_EXPERIMENTAL_PROBE_FAILED'}
}
Write-Host 'Portable regression PASS. Real IQ4_XS numerical parity, vision mmproj, CUDA and Qwen3-VL production regression require Java25/real models.'
