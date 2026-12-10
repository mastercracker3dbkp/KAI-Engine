# KAI-Engine v6.54.81 — prefill incremental de contexto compartido

**Base:** v6.54.80. **Aplicación compatible sin modificaciones:** KAI v6.152.164.

## Alcance

- `KAILlamaRuntime.decode()` divide automáticamente lotes superiores a `context.batchSize()` **únicamente** cuando el estado de arquitectura implementa `KAIPrefillBatchScheduler.Continuation`. Es opt-in y genérico: la ruta Transformer/Qwen3-VL no se modifica.
- `KAILlamaBatch.slice()` copia exactamente ID de tokens o embeddings, posiciones físicas, cuatro posiciones M-RoPE, todos los IDs de secuencia, indicadores de logits y la marca de M-RoPE personalizado de la entrada completa. Los sublotes son independientes del original.
- `KAIPrefillBatchScheduler.validate()` inspecciona el lote completo antes de ejecutar ningún token para impedir un error tardío de coordenadas, posiciones, IDs, contexto o embeddings no finitos que mutara parcialmente el estado recurrente.
- `KAIQwen35HybridInferenceEngine` continúa en la misma sesión de estados DeltaNet + KV-cache; permite chunks sin solicitud de logits y acumula las filas efectivamente solicitadas hasta completar el prompt. Si falla cualquier chunk, invalida la sesión y descarta logits parciales.
- Para el caso observado, 2.251 entradas se procesan como **512 + 512 + 512 + 512 + 203**, con contexto de 4.096 y n_batch=512, sin cambiar el proyector ni las posiciones.
- El probe de texto real no aumenta artificiosamente `n_batch` en función de la longitud del prompt.

## Prueba portátil

```powershell
powershell -ExecutionPolicy Bypass -File src/tools/validate_prefill_v6_54_81.ps1
```

Este script usa Java 21+ y stubs temporales **solo para compilar el scheduler aislado**, no para KAI-Engine productivo. Comprueba 2.251 entradas, continuidad de cinco lotes, igualdad bit a bit de embeddings y posiciones, flags de logits incluso intermedios, independencia de las copias, secuencias múltiples y errores de validación tardía.

## Pruebas reales pendientes

Después de Clean & Build con GraalVM Java 25, ejecutar primero un texto de 1 token con el GGUF real y comparar logits/token contra llama.cpp. Luego probar la carga multimedia real con KAI v6.152.164. Los sublotes no garantizan corrección numérica del decoder, del proyector ni CUDA híbrido: sigue `CPU_GRAPH_REFERENCE` hasta certificación por operador y comparación cuantitativa externa. Si se produce un fallo a medio prefill, se invalida el estado de la sesión y **debe iniciarse otra sesión**.
