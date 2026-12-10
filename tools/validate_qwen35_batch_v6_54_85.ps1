param(
  [string]$ModelPath = "",
  [string]$MmprojPath = "",
  [string]$PhotoPath = "",
  [string]$CompiledClassPath = "",
  [string]$EngineProject = "",
  [string[]]$DependentProjects = @()
)
$ErrorActionPreference = "Stop"
$src=(Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$llama=Join-Path $src "cl\mc3d\kai\llama"
$tmp=Join-Path ([IO.Path]::GetTempPath()) ("kai-qwen35-85-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
try {
  $pure=@(
    "runtime\KAIExecutionGraph.java","runtime\KAIExecutionSession.java",
    "runtime\KAIExecutionGraphExecutor.java","runtime\KAIBackendKernelBinding.java",
    "runtime\KAIExecutionLayerMajorSelfTest.java",
    "runtime\KAIExecutionBatchKernelDispatchSelfTest.java",
    "KAIQwen35GatedDeltaCore.java","KAIQwen35DeltaLayer.java",
    "KAIQwen35GatedAttentionCpu.java","KAIQwen35HybridBlock.java",
    "KAIQwen35FusedProjections.java","KAIQwen35Mrope.java",
    "KAIQwen35RopeSchedule.java","KAIMropeTemporalCoordinates.java",
    "KAIQwen35BatchedOperatorsSelfTest.java","KAIQwen35RopeBatchSelfTest.java",
    "KAIQwen35VideoBatchGeometrySelfTest.java",
    "KAIQwen35GatedDeltaCoreSelfTest.java","KAIQwen35GGUFHeadLayoutSelfTest.java",
    "KAIQwen35DeltaLayerSelfTest.java","KAIQwen35GatedAttentionSelfTest.java",
    "KAIQwen35HybridBlockSelfTest.java","KAIQwen35MropeSelfTest.java",
    "KAIQwen35HybridProfile.java","KAIQwen35VisionPreflight.java",
    "KAIQwen35VisionPreflightSelfTest.java","KAIQwen35ImagePatchProcessor.java",
    "KAIQwen35ImagePatchSelfTest.java"
  ) | ForEach-Object { Join-Path $llama $_ }
  & javac -encoding UTF-8 -d $tmp @pure
  if($LASTEXITCODE -ne 0){ throw "Qwen3.5 portable javac FAILED" }
  $tests=@(
    "runtime.KAIExecutionLayerMajorSelfTest",
    "runtime.KAIExecutionBatchKernelDispatchSelfTest",
    "KAIQwen35BatchedOperatorsSelfTest",
    "KAIQwen35RopeBatchSelfTest",
    "KAIQwen35VideoBatchGeometrySelfTest",
    "KAIQwen35GatedDeltaCoreSelfTest",
    "KAIQwen35GGUFHeadLayoutSelfTest",
    "KAIQwen35DeltaLayerSelfTest",
    "KAIQwen35GatedAttentionSelfTest",
    "KAIQwen35HybridBlockSelfTest",
    "KAIQwen35MropeSelfTest",
    "KAIQwen35VisionPreflightSelfTest",
    "KAIQwen35ImagePatchSelfTest"
  )
  foreach($name in $tests){
    & java -Djava.awt.headless=true -cp $tmp ("cl.mc3d.kai.llama."+$name)
    if($LASTEXITCODE -ne 0){ throw "Portable regression FAILED: $name" }
  }
  Write-Host "Portable math, head layout, batch, image geometry and hybrid state: PASS"
  if($EngineProject -ne ""){
    if(-not (Test-Path -LiteralPath $EngineProject)){ throw "Engine project missing" }
    & ant -f $EngineProject clean jar
    if($LASTEXITCODE -ne 0){ throw "KAI-Engine integral clean jar FAILED" }
    foreach($project in $DependentProjects){
      if(-not(Test-Path -LiteralPath $project)){ throw "Dependent project missing: $project" }
      & ant -f $project clean jar
      if($LASTEXITCODE -ne 0){ throw "Dependent module build FAILED: $project" }
    }
  } elseif($DependentProjects.Count -gt 0) {
    throw "Build KAI-Engine first: supply -EngineProject when using -DependentProjects"
  }
  if($ModelPath -ne "") {
    if(-not(Test-Path -LiteralPath $ModelPath)){ throw "Model GGUF file missing" }
    if($CompiledClassPath -eq ""){ throw "Supply -CompiledClassPath for real GGUF probe" }
    & java --enable-native-access=ALL-UNNAMED -cp $CompiledClassPath `
      cl.mc3d.kai.llama.KAIQwen35RuntimeGGUFProbe $ModelPath "Hola" 1
    if($LASTEXITCODE -ne 0){ throw "REAL GGUF text first-token probe FAILED" }
    if($MmprojPath -ne ""){
      if(-not(Test-Path -LiteralPath $MmprojPath)){ throw "mmproj file missing" }
      & java --enable-native-access=ALL-UNNAMED -cp $CompiledClassPath `
        cl.mc3d.kai.llama.KAIQwen35VisionPreflightProbe $ModelPath $MmprojPath
      if($LASTEXITCODE -ne 0){ throw "REAL mmproj metadata preflight FAILED" }
      if($PhotoPath -ne ""){
        & java --enable-native-access=ALL-UNNAMED -Djava.awt.headless=true -cp $CompiledClassPath `
          cl.mc3d.kai.llama.KAIQwen35ImagePatchProbe $ModelPath $MmprojPath $PhotoPath
        if($LASTEXITCODE -ne 0){ throw "REAL photo preprocessing FAILED" }
      }
    }
    Write-Host "Real GGUF first token executed: compare model token IDs and logits with llama.cpp."
  } else {
    Write-Host "Real 9B GGUF logits, CUDA execution, full video and dependent-module compilation NOT certified."
  }
} finally {
  if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp -Recurse -Force}
}
