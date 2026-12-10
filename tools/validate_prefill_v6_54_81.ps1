# KAI-Engine v6.54.81: isolated portable prefill tests; not real GGUF/CUDA certification.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$build = Join-Path $root 'build/prefill-v6.54.81'
$pkg = Join-Path $build 'stubs/cl/mc3d/kai/llama'
New-Item -ItemType Directory -Force -Path $pkg | Out-Null
$utf8 = New-Object System.Text.UTF8Encoding($false)
# Isolated compile-only substitutes; never overwrite any production source.
$src = @'
package cl.mc3d.kai.llama;
public interface KAILlama {
    int decode(KAILlamaContext context, KAILlamaBatch batch);
    void batchFree(KAILlamaBatch batch);
}
'@
[System.IO.File]::WriteAllText((Join-Path $pkg 'KAILlama.java'), $src, $utf8)
$src = @'
package cl.mc3d.kai.llama;
public final class KAILlamaContext {
    public int batchSize() { return 512; }
    public int contextSize() { return 4096; }
    public long position() { return 0L; }
    public int maxSequences() { return 1; }
    public KAILlamaModel model() { return null; }
}
'@
[System.IO.File]::WriteAllText((Join-Path $pkg 'KAILlamaContext.java'), $src, $utf8)
$src = @'
package cl.mc3d.kai.llama;
public final class KAILlamaModel {
    public KAILlamaVocab vocab() { return null; }
    public String architecture() { return "qwen35"; }
}
'@
[System.IO.File]::WriteAllText((Join-Path $pkg 'KAILlamaModel.java'), $src, $utf8)
$src = @'
package cl.mc3d.kai.llama;
public final class KAILlamaVocab { public int size() { return 256000; } }
'@
[System.IO.File]::WriteAllText((Join-Path $pkg 'KAILlamaVocab.java'), $src, $utf8)
$files = @(
    (Join-Path $pkg 'KAILlama.java'),
    (Join-Path $pkg 'KAILlamaContext.java'),
    (Join-Path $pkg 'KAILlamaModel.java'),
    (Join-Path $pkg 'KAILlamaVocab.java'),
    (Join-Path $root 'cl/mc3d/kai/llama/KAILlamaBatch.java'),
    (Join-Path $root 'cl/mc3d/kai/llama/KAIPrefillBatchScheduler.java'),
    (Join-Path $root 'cl/mc3d/kai/llama/KAIPrefillBatchSchedulerSelfTest.java')
)
& javac -encoding UTF-8 -d $build $files
if ($LASTEXITCODE -ne 0) { throw 'javac failed' }
& java -cp $build cl.mc3d.kai.llama.KAIPrefillBatchSchedulerSelfTest
if ($LASTEXITCODE -ne 0) { throw 'prefill regression failed' }
Write-Host 'KAI-Engine v6.54.81 portable prefill regression PASS. Real GGUF/Java25/CUDA pending.'
