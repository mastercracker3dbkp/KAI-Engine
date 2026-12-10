param(
  [string]$ModelPath = "",
  [string]$ProjectClassPath = "",
  [string]$Prompt = "Hola",
  [ValidateRange(1,8)][int]$Tokens = 1
)
$ErrorActionPreference = "Stop"
$src = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$llama = Join-Path $src "cl\mc3d\kai\llama"
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("kai-qwen35-84-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
try {
    $pure = @(
      (Join-Path $llama "KAIQwen35GatedDeltaCore.java"),
      (Join-Path $llama "KAIQwen35GatedDeltaCoreSelfTest.java"),
      (Join-Path $llama "KAIQwen35GGUFHeadLayoutSelfTest.java"),
      (Join-Path $llama "KAIQwen35DeltaLayer.java"),
      (Join-Path $llama "KAIQwen35DeltaLayerSelfTest.java"),
      (Join-Path $llama "KAIQwen35Mrope.java"),
      (Join-Path $llama "KAIQwen35RopeSchedule.java"),
      (Join-Path $llama "KAIQwen35MropeSelfTest.java"),
      (Join-Path $llama "runtime\KAIExecutionGraph.java"),
      (Join-Path $llama "runtime\KAIExecutionSession.java"),
      (Join-Path $llama "KAIQwen35GatedAttentionCpu.java"),
      (Join-Path $llama "KAIQwen35GatedAttentionSelfTest.java")
    )
    & javac -encoding UTF-8 -d $tmp @pure
    if ($LASTEXITCODE -ne 0) { throw "QWEN35 Java compilation failed" }
    foreach($name in @(
      "KAIQwen35GatedDeltaCoreSelfTest",
      "KAIQwen35GGUFHeadLayoutSelfTest",
      "KAIQwen35DeltaLayerSelfTest",
      "KAIQwen35MropeSelfTest",
      "KAIQwen35GatedAttentionSelfTest")) {
       & java -cp $tmp ("cl.mc3d.kai.llama." + $name)
       if($LASTEXITCODE -ne 0) { throw "FAIL in $name" }
    }
    if($ModelPath -ne "") {
      if(-not (Test-Path -LiteralPath $ModelPath)) { throw "GGUF file missing: $ModelPath" }
      if($ProjectClassPath -eq "") { throw "For real GGUF probing provide -ProjectClassPath with compiled KAI-Engine and its dependencies" }
      & java --enable-native-access=ALL-UNNAMED -cp $ProjectClassPath `
          cl.mc3d.kai.llama.KAIQwen35RuntimeGGUFProbe $ModelPath $Prompt "$Tokens"
      if($LASTEXITCODE -ne 0) { throw "Real GGUF probe FAILED; check logged causal exception" }
    } else {
      Write-Host "Portable reference tests passed. Real GGUF token/logit comparison NOT performed."
    }
} finally {
    if(Test-Path $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
}
