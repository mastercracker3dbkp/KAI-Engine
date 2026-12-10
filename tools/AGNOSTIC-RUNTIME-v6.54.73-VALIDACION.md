# KAI-Engine v6.54.73 — validación del runtime de grafos (iteraciones 1+2+3+4)

## Alcance exacto

- Nuevo perfil GGUF inmutable, registro de arquitecturas, DAG de bloques tipado y ejecutor genérico con preflight.
- API opt-in para ejecutar los bloques Transformer existentes a través del nuevo grafo y el MISMO `KAILlamaDecoder`. Sin activación productiva automática.
- Qwen3.5 solo planificado: tipo `GATED_ATTENTION_BLOCK` propio + `GATED_DELTA_BLOCK`; su ejecución numérica sigue bloqueada.
- Bloques no son todavía nodos tensoriales individuales: este hito no incluye optimizador, memoria GPU ni programación batch del grafo.

## Pruebas portátiles (ejecutadas en contenedor Java 21)

```
javac -encoding UTF-8 -d build/classes src/cl/mc3d/kai/llama/runtime/*.java
java -cp build/classes cl.mc3d.kai.llama.runtime.KAIModelGraphRuntimeSelfTest
```

Resultado esperado: `KAI_MODEL_GRAPH_RUNTIME PASS tests=11`.

## Verificaciones imprescindibles en Windows / GraalVM 25 (pendientes)

1. Compilar el proyecto completo con la configuración real de NetBeans y AspectJ.
2. Correr el self-test de grafos y el probe de decoder existente; realizar ensayo A/B de `KAILlamaDecoder.forward()` vs `forwardGraph()` utilizando los mismos pesos y KV-cache independiente por corrida, sin modificar producción.
3. Validar `KAILlamaModelGraphBridge.describe()` con los metadatos GGUF **reales** (verificar máscaras recurrentes, dimensiones, capas extra MTP, tensor names y valores).
4. Correr regresiones reales con Qwen3-VL: texto, fotografía, video, DeepStack/M-RoPE, CUDA y las cuantizaciones anteriores. El método opt-in NO reemplaza decode residente ni prefill.
5. Confirmar que `QWEN35_HYBRID_GATED_DELTANET_NOT_IMPLEMENTED` se mantiene para modelos Qwen3.5 sin adaptación numérica completa y se rechaza antes de modificar cualquier cache.

## Limitaciones y seguridad

- No se dispone de JDK25 ni RTX4060 para las pruebas físicas de esta entrega.
- El ejecutor recibe una función de kernel proporcionada por el llamador; un `supports()` correcto debe ser de solo lectura y no modificar el estado.
- El executor valida geometría y finitud; los checkpoints atómicos de KV/recurrente y scheduling CUDA son tareas futuras.
- La capacidad de registrar nuevos adaptadores **no equivale** a soporte automático de cualquier GGUF.
