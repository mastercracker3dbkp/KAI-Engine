# KAI-Engine v6.54.56 — diagnóstico prefill/decode Qwen3 Wide

Esta entrega **solo agrega observabilidad** al gate de la capa que falló en v6.54.55. **No modifica las tolerancias, el cálculo numérico, las rutas Flash/Split-KV ni el fallback.**

## JVM para reproducir el incidente

Conservar los parámetros originales de NetBeans (AspectJ, `--add-*`, Java 25, etc.). Agregar:

```
-Dkai.cuda.flash.enabled=true
-Dkai.cuda.prefill.textGqa.batch.enabled=true
-Dkai.qwen3.wide.trace.enabled=true
-Dkai.qwen3.wide.trace.layer=6
```

El filtro `layer=6` es el recomendado para evitar introducir overhead. Para diagnosticar otras capas: `layer=0`, `layer=5` o `layer=-1` (todas; más costoso). Cada ejecución debe empezar con una JVM nueva; **no** eliminar manualmente la bandera de fallback dentro de una sesión.

Ejecutar el mismo video `seguridad1.mp4` con el mismo Planner, guardar la consola completa en un TXT. Buscar los registros **`[KAI-QWEN3-WIDE-TRACE]`** y el gate **`[KAI-QWEN3-WIDE-CUDA] stage=FIRST_USE_GATE`**.

## Cómo interpretar

1. `stage=PREFILL_HOST_KV`: K/V del primer, central y último token de la capa; compara espejo host (K rotada por CUDA) vs reconstrucción independiente CPU (bias, RMSNorm y RoPE). En FP16 puede haber diferencias de cuantización.
2. `stage=KV_PREFIX_PROVENANCE`: indica si la caché GPU ya estaba en posición (`GPU_STATE_REUSED`) o se reconstruyó desde el host (`HOST_MIRROR_BOOTSTRAP`). `stage=KV_PREFIX_SAMPLE`: antes del primer decode, compara posiciones 0, media y última de la capa, cabezas KV 0/media/última; GPU FP16 descomprimido vs espejo CPU F32. Si aquí aparece el salto, investigar continuidad del KV o redondeo FP16.
3. `stage=DECODE_DEVICE_ROPE`: compara rotación de Q y K en CUDA vs la CPU que usa el gate. Un error relevante aquí puede identificar RoPE/NeoX o precision del kernel.
4. `stage=FIRST_USE_GATE component=GPU_ATTENTION_VS_CPU`: registra la peor cabeza/dimensión, RMS y número de componentes por encima de `5e-4` y `1e-3`. `maxRel` puede ser alto cerca de cero; comparar también `maxAbs`, `rmsAbs`, `above5e4` y errores de Q/K.
5. `stage=DECODE_HOST_KV`: verifica que el K recién añadido al espejo host coincide con la K devuelta por CUDA.
6. `stage=DECODE_GPU_BACKEND`: indica FP16/FP32 y backend (MATRIX/SPLIT_KV/FLASH) elegido por GPU.

**Comparación control:** ejecutar otra JVM con `-Dkai.cuda.prefill.textGqa.batch.enabled=false`, manteniendo el resto igual. De ese modo se discrimina si el origen se asocia a la nueva ruta BatchN o es independiente.

## Limitaciones

- No se guarda ningún valor individual del tensor, solo errores agregados y coordenadas; el registro puede incluir otras líneas de la aplicación y debe tratarse como confidencial si contiene datos del negocio.
- La instrumentación de GPU introduce copias D2H y sincronizaciones extra **solo en la primera observación de la capa filtrada**: no usar esta ejecución para benchmarks finos.
- La diferencia CPU vs GPU es esperable en cierta medida cuando KV es FP16. **No modificar el gate ni asumir la causa hasta comparar todas las etapas.**
- `FIRST_USE_GATE=FAIL_CPU_FALLBACK` seguirá deshabilitando la ruta wide CUDA globalmente, tal como en v6.54.55. Esta es una entrega de diagnóstico, no una solución aún.
- La primera observación KV se realiza sobre el prefijo *anterior* al token, antes de anexar el K/V actual; no confundir esas posiciones.

Prueba portable independiente (no necesita CUDA):

```
javac -d out src/cl/mc3d/kai/llama/KAIQwen3WideCudaTrace.java src/cl/mc3d/kai/llama/KAIQwen3WideCudaTraceSelfTest.java
java -cp out cl.mc3d.kai.llama.KAIQwen3WideCudaTraceSelfTest
```
