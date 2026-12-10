# KAI-Engine v6.54.58 — certificación estricta de Attention Wide sobre KV FP16 real

## Base

- Inmediata y no modificada: KAI-Engine v6.54.57.
- Histórica congelada para ZIP incremental acumulativo: KAI-Engine v6.54.48.
- Aplicación: KAI v6.152.126, sin modificaciones.

## Defecto observado

En un prompt textual de 2.152 tokens, la ruta de prefill CUDA_TEXT_BATCHN terminó en ~37,78 s con KV FP16 y Flash Split-KV seleccionado; al comenzar el decode, FIRST_USE_GATE rechazó la capa 7 (`maxAbs=0.00474470854`) porque comparaba la salida GPU calculada sobre KV FP16 con la referencia CPU sobre KV FP32. El fallo numérico desactivaba globalmente CUDA Attention para todo Wide en la JVM, dejando QK/V enteramente en CPU.

## Cambios v6.54.58

1. **Sin alterar el prefill, RoPE, kernels PTX ni formato KV:** primera comparación CPU FP32 exactamente como en v6.54.57, con los mismos umbrales `maxAbs <= 5e-4 || maxRel <= 5e-3`, ambos finitos.
2. Solo cuando falla esa comparación, el runtime exige un estado **GPU FP16 real y coherente** (mismo `KAILlamaBlockKVCache`, posiciones, host mirror completo, geometría).
3. Se calcula **CUDA Matrix de forma independiente en la misma pareja de buffers FP16 KV** que usó Flash/Split-KV, sin tocar la salida o el KV de producción. Flash y Matrix deben coincidir dentro del **umbral original**.
4. Se leen K y V **desde la memoria de GPU** en formato FP16, se desempaquetan y se contrastan íntegramente con el host FP32 mediante un límite matemático: medio ULP FP16 por elemento más el mismo margen base `5e-4` para variación de prefill. Nunca se sustituye el KV real por una reconstrucción exclusivamente host.
5. El oráculo CPU FP16 (`KAICudaAttentionReference.attentionFp16Online`) usa exactamente las filas extraídas de GPU y la Q rotada descargada desde GPU. El resultado debe coincidir con Flash dentro del **mismo umbral original**.
6. **PASS_FP16_DEVICE_CERTIFIED** solo cuando pasan absolutamente todas las condiciones. Si falla alguna, el resultado CPU FP32 sigue siendo autoridad y la capa/weights rechazada se conserva en `WIDE_CUDA_REJECTED` (WeakHashMap), sin invalidar otras capas; el umbral no se relaja.
7. Excepción o error de driver CUDA: **no** se trata como simple error de precisión. Deshabilita el contexto de producción compartido mediante el fail-closed existente (`disableSharedProductionAfterFailure`).
8. No se añaden parámetros nuevos ni requisitos para RUN. Respeta el desactivador histórico global. El trazador v6.54.56 sigue operativo.

## Pruebas automatizadas portables

```
javac -d out src/cl/mc3d/kai/llama/KAIWideAttentionPrecisionGate.java src/cl/mc3d/kai/llama/KAIWideAttentionPrecisionGateSelfTest.java
java -cp out cl.mc3d.kai.llama.KAIWideAttentionPrecisionGateSelfTest
```

Verifica condiciones del umbral anterior, FP16 ULP, NaN/Inf, rechazo por falta de estado FP16, drift de host, diferencia Split/Matrix y fallo del oráculo; **28 verificaciones**.

## Prueba física necesaria — GPU NVIDIA RTX 4060 y GraalVM Java 25

- Ejecutar la misma entrada textual de ~2.152 tokens en LLM/Multimodal, con las mismas propiedades de v6.54.57. Confirmar `CUDA_TEXT_BATCHN`, `stage2Reuse=true`, `kvFormat=FP16 flashDecode=SPLIT_KV`.
- En primera capa donde difiera FP32 verificar el nuevo log `[KAI-QWEN3-WIDE-FP16-GATE]`, donde `matrixMaxAbs`, `oracleMaxAbs` y `kvMaxAbs` son estadísticas distintas; exigir `result=PASS` y `FIRST_USE_GATE result=PASS_FP16_DEVICE_CERTIFIED` antes de aprobar uso de CUDA.
- Si `REJECT`, comprobar que la capa vuelve a CPU y que no aparece la propiedad global `kai.qwen3.wide.cudaAttention.disabled` causada únicamente por el rechazo numérico. La ruta de otras capas sigue certificándose.
- Probar además un prompt corto y Qwen3-VL multimodal para detectar regresiones. No promover a BASE sin prueba física.
- Los nuevos controles usan lecturas completas de KV FP16 **solo cuando falla la primera comparación FP32 y una única vez por capa**. Esto puede añadir tiempo y memoria temporal durante el primer token, pero no durante cada token posterior de las capas certificadas.

## Reversión

Restaurar los ZIP íntegros de v6.54.57. No reescribir las BASE v6.54.48/v6.54.57. La salida de **solo cambios** de v6.54.58 siempre está referida a v6.54.48 y tiene raíz `src/`.
