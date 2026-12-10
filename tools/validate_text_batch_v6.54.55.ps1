param(
    [Parameter(Mandatory=$true)][string]$Baseline,
    [Parameter(Mandatory=$true)][string]$Candidate
)
$ErrorActionPreference = 'Stop'
function Read-Prefills([string]$path) {
    $content = Get-Content -LiteralPath $path -Encoding UTF8
    $result = New-Object System.Collections.Generic.List[object]
    $current = $null
    $textBatches = 0
    $textPass = 0
    $fallback = 0
    foreach ($line in $content) {
        if ($line -match '\[KAI-PREFILL\].*stage=BEGIN batch=(\d+) layers=(\d+)') {
            $current = @{ batch = [int]$Matches[1]; layers=[int]$Matches[2]; completed=0; ms=0 }
        }
        if ($line -match 'stage=ATTENTION_PATH .*mode=CUDA_TEXT_BATCHN') { $textBatches++ }
        if ($line -match '\[KAI-CUDA-TEXT-PREFILL-BATCH-CERT\].*RESULT=PASS selected=true') { $textPass++ }
        if ($line -match '\[KAI-CUDA-TEXT-PREFILL-BATCH\].*stage=FALLBACK') { $fallback++ }
        if ($null -ne $current -and $line -match '\[KAI-PREFILL\].*stage=LAYER_END layer=(\d+) layers=(\d+) batch=(\d+) elapsedMs=([0-9.]+) totalElapsedMs=([0-9.]+)') {
            if ([int]$Matches[3] -eq $current.batch -and [int]$Matches[2] -eq $current.layers) {
                $current.completed++
                $current.ms = [double]::Parse($Matches[5], [Globalization.CultureInfo]::InvariantCulture)
                if ([int]$Matches[1] -eq ($current.layers - 1)) {
                    $result.Add([pscustomobject]@{ Batch=$current.batch; Layers=$current.completed; Seconds=[math]::Round($current.ms/1000,3) })
                    $current=$null
                }
            }
        }
    }
    return [pscustomobject]@{Runs=@($result.ToArray());TextBatches=$textBatches;Certified=$textPass;Fallbacks=$fallback}
}
$a=Read-Prefills $Baseline
$b=Read-Prefills $Candidate
Write-Host 'Baseline prefill (s):'; $a.Runs | Format-Table -AutoSize
Write-Host 'Candidate prefill (s):'; $b.Runs | Format-Table -AutoSize
Write-Host "Candidate CUDA_TEXT_BATCHN layers=$($b.TextBatches), certifications=$($b.Certified), fallbacks=$($b.Fallbacks)"
for ($i=0; $i -lt [math]::Min($a.Runs.Count, $b.Runs.Count); $i++) {
    if ($a.Runs[$i].Batch -eq $b.Runs[$i].Batch -and $a.Runs[$i].Layers -eq $b.Runs[$i].Layers -and $b.Runs[$i].Seconds -gt 0) {
        $ratio=$a.Runs[$i].Seconds/$b.Runs[$i].Seconds
        Write-Host ("Lote {0} tokens: {1:N3}x (baseline {2:N3}s / candidate {3:N3}s)" -f $a.Runs[$i].Batch,$ratio,$a.Runs[$i].Seconds,$b.Runs[$i].Seconds)
    } else {
        Write-Warning "La secuencia de lotes no coincide para índice $i. No extrapolar speedup."
    }
}
