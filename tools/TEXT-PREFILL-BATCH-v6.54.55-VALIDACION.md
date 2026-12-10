# KAI-Engine v6.54.55 — validación de prefill textual BatchN

**Estado:** experimental, sin certificación PTX ni inferencia NVIDIA en el entorno de elaboración. **No sustituye la BASE estable.** Base inmediata: v6.54.54; KAI v6.152.126 sin modificaciones.

## Cambio puntual

`KAILlamaTransformerBlock.forwardBatch` puede utilizar el nuevo camino `KAICudaPrefillAttentionStage2.executeTextBatchHost` para prefill textual estándar cuando el runtime Stage2 CUDA ya está certificado. Antes se emitía una operación de atención por token, con sincronizaciones y transferencias repetidas. El nuevo camino reutiliza el workspace GPU de microbatches y la entrega de activaciones residente; **no** convierte el texto a la semántica de M-RoPE. Genera tablas cos/sin ordinarias y conserva el emparejamiento `w.ropeNeox()` del modelo. Ni Qwen3-VL M-RoPE, ni la ruta de decode, ni Matrix/Flash/Split-KV han sido cambiados.

La prueba numérica inicial compara **primer y último token** con un oráculo CPU de GQA causal, incluyendo K rotada; debe pasar la tolerancia F32 o FP16 existente. Una falla de geometría, PTX, resultado, memoria o ejecución **deshabilita la ruta nueva** en la JVM y retorna al Stage2 token a token. Las Q/K/V originales están intactas en host hasta el momento de comprometer el batch; el KV host de cabezas anchas se conserva en la ruta nueva.

## Opt-in para Windows / GraalVM Java 25

1. Ejecutar KAI en nueva JVM con los parámetros anteriores y `-Dkai.cuda.flash.enabled=true -Dkai.cuda.prefill.textGqa.batch.enabled=false`, con suspensión automática de Windows desactivada. Registrar log completo del mismo caso, modelos y configuración.
2. Cerrar JVM. Repetir con `-Dkai.cuda.flash.enabled=true -Dkai.cuda.prefill.textGqa.batch.enabled=true`, sin cambiar otros parámetros.
3. Buscar `KAI-CUDA-TEXT-PREFILL-BATCH-CERT` (`RESULT=PASS selected=true`) y `mode=CUDA_TEXT_BATCHN`; en rechazo debe aparecer `mode=CUDA_TOKEN_STAGE2` o CPU seguro. Si aparecen fallos, conservar el log y regresar al modo `false`.
4. Comparar `KAI-PREFILL stage=LAYER_END ... totalElapsedMs`, latencia del primer token, throughput de decode, RAM/VRAM, texto final, ausencia de corrupción de KV, y cualquier error CUDA. Repetir para descartar variación de carga/temperatura.
5. `powershell -ExecutionPolicy Bypass -File src/tools/validate_text_batch_v6.54.55.ps1 -Baseline ruta-control.log -Candidate ruta-test.log` imprime los tiempos de prefill completo encontrados por lote.

## Límites y seguridad

- Opt-in por defecto `false`. MinTokens: `kai.cuda.prefill.textGqa.batch.minTokens` (por defecto 32, entre 8 y 128); no cambia prompts cortos.
- Solo alcanza prefill de texto que ya pasa las puertas CUDA Stage2. El prefill visual M-RoPE y decode conservan su código y selección.
- No se ofrece promesa de speedup hasta probar en la RTX 4060. Se verifica corrección numérica en un prefijo y un extremo del lote, no equivalencia bit a bit de todos los tokens.
- En Java 21 no está disponible la compilación nativa del proyecto. El autocheck portátil de RoPE no demuestra operación CUDA. Repetir compilación real con GraalVM 25, driver y modelos.
- Full GPU Decoder general, nuevos kernels fusionados, Paged KV, Continuous Batching y Speculative Decoding **no se implementan en v6.54.55**. Requieren entregas independientes con certificación real y no deben simularse con toggles.
