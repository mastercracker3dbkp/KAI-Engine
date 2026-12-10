# v6.54.74 — Revisión incremental de iteraciones 5–8

## Contrato arquitectónico

`KAILlamaDecoder` continúa siendo **único**. Su ruta productiva `forward()`, `forwardBatch()` y `forwardReusable()` conserva el comportamiento v6.54.73. La ruta experimental `forwardArchitectureGraph()` usa el grafo, `KAIExecutionSession` y un `KernelBinding` registrado, sin un `if (modelName == ...)` en el decoder genérico.

Los estados son **propiedad de una secuencia**: un nodo KV nunca se confunde con DeltaNet. No se puede ejecutar un token en posición incorrecta; si un operador falla después del primer cambio de estado, la sesión se marca como inválida. Debe reiniciarse la secuencia, sin reejecutar silenciosamente un token en CPU.

## Qwen3-VL

El adaptador existente v6.54.73 y los kernels antiguos se mantienen. `KAIQwen3VLGraphParity.compare` ejecuta los mismos pesos por el decoder convencional y el experimental con KV caches independientes. El método devuelve errores numéricos y rechaza una regresión sobre el valor de tolerancia proporcionado por el ejecutor. **No fue posible probar con el GGUF real ni con M-RoPE/DeepStack CUDA en este entorno**.

## Qwen3.5

Se añadieron operadores CPU de referencia para full attention gated y block residual/FFN; se reutiliza `KAIQwen35DeltaLayer` para Gated DeltaNet. El binding GGUF exige datos reales y valida ancho, heads y nombres; soporta convenciones normativas de post attention más frecuentes. La ejecución real de texto todavía requiere conectar el pipeline de tokenización/embedding/logits, verificar pesos/escala y validar equivalencia numérica con llama.cpp. La inferencia visual requiere además M-RoPE y `mmproj` ejecutables. **La implementación actual solo superó pruebas sintéticas con dimensiones pequeñas.**

## Pruebas portátiles Java 21

```bash
mkdir -p build/test-agnostic
javac -encoding UTF-8 -d build/test-agnostic \
 src/cl/mc3d/kai/llama/runtime/*.java \
 src/cl/mc3d/kai/llama/KAIQwen35GatedDeltaCore.java \
 src/cl/mc3d/kai/llama/KAIQwen35DeltaLayer.java \
 src/cl/mc3d/kai/llama/KAIQwen35HybridBlock.java \
 src/cl/mc3d/kai/llama/KAIQwen35GatedAttentionCpu.java \
 src/cl/mc3d/kai/llama/KAIQwen35HybridBlockSelfTest.java \
 src/cl/mc3d/kai/llama/KAIQwen35GatedAttentionSelfTest.java \
 src/cl/mc3d/kai/llama/KAIQwen35HybridGraphSelfTest.java
java -cp build/test-agnostic cl.mc3d.kai.llama.runtime.KAIModelGraphRuntimeSelfTest
java -cp build/test-agnostic cl.mc3d.kai.llama.runtime.KAIExecutionSessionSelfTest
java -cp build/test-agnostic cl.mc3d.kai.llama.KAIQwen35HybridBlockSelfTest
java -cp build/test-agnostic cl.mc3d.kai.llama.KAIQwen35GatedAttentionSelfTest
java -cp build/test-agnostic cl.mc3d.kai.llama.KAIQwen35HybridGraphSelfTest
```

## Siguiente aceptación en Java 25 / GraalVM

1. Compilar proyecto integral, corregir *únicamente* incompatibilidades detectadas.
2. Ejecutar prueba real de paridad texto/imagen/video de Qwen3-VL.
3. Validar tabla de tensores y cuantización del GGUF Qwen3.5-9B IQ4_XS y los pesos de cada bloque.
4. Comparar logits, atención, DeltaNet, continuidad de estado y tokenización con llama.cpp con el mismo contexto.
5. Implementar CUDA de los nuevos bloques con medición y certificado numérico antes de habilitar la producción.
6. Validar entradas multimodales y memoria M-RoPE antes de activar el `mmproj`.

Un `PASS` sintético, un metadato GGUF válido y la mera detección de una GPU **no certifican** inferencia de modelo real.
