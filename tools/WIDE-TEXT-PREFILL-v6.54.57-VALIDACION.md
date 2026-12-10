# KAI-Engine v6.54.57 — prefill Wide textual, independiente del llamador

**Base inmediata:** v6.54.56. **BASE histórica congelada:** v6.54.48. **KAI v6.152.126 intacto.**

## Cambio funcional exacto

En `KAILlamaTransformerBlock.forwardBatch`, las solicitudes Qwen3 dense con `qHeads*headDim != embedding`, RoPE textual ordinaria y CUDA Stage-2 certificado ya no requieren `KAIPlannerPrefillCancel.active()` para utilizar Attention prefill GPU. La pestaña LLM/Multimodal, Planner y otros consumidores del mismo Engine comparten la misma selección por capacidades y geometría.

No se modifican algoritmos Attention, RoPE, kernels PTX, KV FP16/FP32, tolerancias, First-Use Gate ni fallback. Se mantiene la copia KV host exacta en prefill Wide para poder recuperar decode en CPU. `KAIPlannerPrefillCancel.check()` permanece intacto para cancelación exclusiva del Planner.

La propiedad existente `kai.qwen3.wide.plannerCudaPrefill.enabled` se conserva por compatibilidad y **ahora controla el prefill Wide textual para todos los llamadores**. Por defecto sigue `true`; `=false` recupera el antiguo comportamiento de la pestaña LLM, sin deshabilitar Qwen3-VL ni modelos convencionales. Si `kai.qwen3.wide.cudaAttention.disabled=true`, se rechaza la ruta, igual que antes. El gate `KAICudaPrefillAttentionStage2.textEnabled()` sigue siendo obligatorio.

BatchN sigue siendo opt-in (`kai.cuda.prefill.textGqa.batch.enabled=true`); umbral por defecto 32 tokens. Si está desactivado, el motor puede usar Stage2 token-a-token si ya está certificado. La nueva versión **no** corrige el fallo separado `FIRST_USE_GATE` que se ha observado en decode Wide con contextos largos y KV FP16.

## Autoprueba portable CPU (no valida CUDA)

```powershell
javac -d out src/cl/mc3d/kai/llama/KAIWideTextPrefillPolicy.java src/cl/mc3d/kai/llama/KAIWideTextPrefillPolicySelfTest.java
java -cp out cl.mc3d.kai.llama.KAIWideTextPrefillPolicySelfTest
```

Se prueban: llamada directa, Planner activo, otro origen, apagado por la propiedad anterior, rechazo numérico global y recuperación por reinicio. Ninguna prueba CPU sustituye ejecutar GraalVM Java 25 con RTX 4060.

## Verificación funcional en Windows / RTX 4060

1. Compilar KAI-Engine v6.54.57 con GraalVM Java 25, conservando KAI v6.152.126. Partir de nueva JVM sin propiedades de fallo heredadas.
2. En LLM/Multimodal, ejecutar el **mismo prompt largo del Planner** (~2203 tokens), con la configuración CUDA que ya usas. Confirmar `[KAI-PREFILL] ... mode=CUDA_TEXT_BATCHN` cuando BatchN está habilitado y certificado, o `CUDA_TOKEN_STAGE2` si está desactivado / rechazado. Registrar `FIRST_USE_GATE`, `kvFormat`, `flashDecode` y salida final.
3. Cerrar/reiniciar JVM y repetir desde Planner con el mismo prompt y opciones. Debe escoger la misma ruta de prefill si los gates de producción son iguales; diferentes tamaños/modelos o estados CUDA pueden causar selección distinta.
4. Regresión: ejecutar texto corto (15 tokens), Qwen3-VL IM-RoPE real y un modelo de heads convencionales; no deben cambiar las rutas anteriores.
5. Reversión aislada en una nueva JVM: `-Dkai.qwen3.wide.plannerCudaPrefill.enabled=false`. Mantener el resto de propiedades idénticas. En LLM directa volverá a `CPU_CONTROL` para Wide; no cambia CUDA de proyecciones/FFN/logits.

**Criterio de aceptación:** eligibilidad independiente del origen, preservación del host KV y certificaciones previas, y sin regresión en modelo visual. La discrepancia de decode FP16 se debe investigar independientemente; nunca elevar tolerancias para ocultarla.
