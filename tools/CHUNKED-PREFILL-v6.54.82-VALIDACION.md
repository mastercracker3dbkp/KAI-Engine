# KAI-Engine v6.54.82 — Validación de liberación de sub-batches

## Síntoma reportado

```text
[KAI-PREFILL-CHUNKS] stage=BEGIN entries=2251 capacity=512 chunks=5
[KAI-PREFILL-CHUNKS] stage=FAILED type=IndexOutOfBoundsException reason=Invalid batch index: 511, tokenCount=0
```

## Diagnóstico

`KAILlamaRuntime.decode()` delega los sublotes al decoder y ejecuta `runtime.batchFree(piece)` en un `finally`. Después del retorno, el `KAIPrefillBatchScheduler.executeChunks()` v6.54.81 inspeccionaba `piece.position(length - 1)` para informar el progreso. El slice ya se había limpiado, por lo que el log lanzaba una excepción aunque el decoder pudiera haber completado el lote.

## Corrección

El scheduler calcula `nextPhysicalPosition` usando `source.position(offset + length - 1) + 1` **antes** de ceder la ejecución. La variable local se usa posteriormente en el log. Esto mantiene la liberación inmediata y el mismo contexto híbrido; no consulta un slice liberado.

## Regresión

`KAIPrefillBatchSchedulerSelfTest` incorpora un runtime falso cuya `batchFree()` limpia los sublotes y verifica: 512+512+512+512+203; cinco liberaciones; que el batch original permanece intacto; continuidad de las 2.251 posiciones; y tres logits solicitados. El caso fallaba reproduciblemente antes del parche y pasa después.

```powershell
powershell -ExecutionPolicy Bypass -File src/tools/validate_prefill_v6_54_82.ps1
```

No se ha probado inferencia GGUF real, Java25 integral o CUDA. La siguiente prueba de extremo a extremo debe mostrar cinco líneas `stage=CHUNK` y una `stage=COMPLETE` si los operadores numéricos no reportan otros errores. La salida de tokens requiere una prueba adicional, independiente de este fix.
