# KAI-Engine v6.54.75 — iteraciones 9, 10, 11 y 12

## Alcance real (implementación experimental, no certificación de modelo)

Base de entrada: `KAI-Engine v6.54.74` (proyecto completo congelado).
`KAI v6.152.160` sin cambios. Versión del motor `6.54.75`.

### 9 — Generación agnóstica

`runtime/KAITextGenerationRuntime` conecta entrada de IDs, embeddings, un
`KAIExecutionGraph` y `KAIExecutionSession`, logits, sampling y EOS. No
introduce otro decoder. Las proyecciones `ModelOutput` son provistas por
el adaptador de pesos del modelo. Respeta la distinción entre un token
*muestreado* y un token *evaluado*; revisa presupuesto de contexto,
anchura, finitud, vocabulario, y bloquea el reuso de sesión al fallar
logits o muestreo. `KAILlamaGraphSamplerBridge` y
`KAILlamaGraphTextCodec` reutilizan el sampler y el tokenizer/vocabulario
existentes, sin implementaciones Qwen duplicadas.

**Límite:** todavía NO existe un adaptador productivo que conecte
embeddings/logits y todos los pesos GGUF reales al grafo híbrido.
Qwen3.5 productivo continúa rechazado de manera intencional.

### 10 — Contrato multimodal agnóstico

`runtime/KAIMultimodalInputPlan` y `KAIMultimodalPrefillRuntime` reciben
spans texto, fotografía o video con embeddings **ya proyectados** por un
codificador real, identidad de modelo/proyector, timestamps, y posiciones
tridimensionales. Validan ancho, finitud, copias defensivas, orden de
fotogramas y presupuesto. **La ejecución visual requiere un adaptador
que declare explícitamente M-RoPE multieje y coincidencia de proyector**;
el camino convencional de 1D es rechazado antes de evaluar ningún token.

**Límite:** son contratos y un orquestador opt-in. No ejecutan el
`mmproj-F16.gguf`, ni materializan M-RoPE en el decoder de Qwen3.5.
Las imágenes/video de Qwen3-VL continúan en la ruta previa.

### 11 — Comparación numérica

`runtime/KAINumericalGraphComparator` compara secuencias a partir de dos
**sesiones y proveedores de kernels independientes**, con tolerancias
absoluta/relativa y continuidad de estado. El informe de paridad **NO**
representa certificación CPU/CUDA; ese título exige kernels efectivos,
modelo GGUF real, versión y hardware registrados en un resultado externo.
El test incluido usa operadores sintéticos CPU, no CUDA.

### 12 — Regresión

`runtime/KAIEngineGraphRegressionSuite` agrupa tests existentes de
arquitecturas y sesiones con nuevas pruebas de generación, posiciones
visuales y comparación numérica. Esta prueba fue ejecutada sobre OpenJDK
21 del entorno de desarrollo. Para repetir en Windows/GraalVM Java 25:

```powershell
powershell -ExecutionPolicy Bypass -File src/tools/validate_agnostic_v6_54_75.ps1
```

**Regresión funcional integral pendiente en equipo real:**

1. Compilar el proyecto integral KAI-Engine en GraalVM Java 25 con sus
   dependencias y AOP sin fallos; ejecutar los tests portátiles.
2. Cargar el GGUF real `Qwen3-VL` y ejecutar texto, fotografía/video,
   M-RoPE, DeepStack, prefill, KV-cache y CUDA residente; comparar
   ruta productiva antigua contra grafo con pesos idénticos.
3. Cargar `Qwen3.5-9B-IQ4_XS.gguf`; probar primero tokenización,
   embeddings, logits y generación CPU con tensores reales. **Hoy está
   pendiente la conexión con el grafo híbrido; no retirar el bloqueo.**
4. Ejecutar prueba IQ4_XS real y comparar CPU/CUDA en NVIDIA RTX 4060;
   la prueba portable NO certifica GPU.
5. Cargar `mmproj-F16.gguf` correspondiente al modelo y ejecutar pesos
   reales para fotografías, video y posiciones multieje. El probe
   `KAIQwen35VisionPreflightProbe` solo verifica metadatos.
6. Repetir flujo Task Builder en KAI sin alterar `KAI v6.152.160`.

La misma infraestructura acepta **adaptadores registrados** para otros
modelos; no promete inferencia automática de cualquier GGUF arbitrario.

## Resultado local

- Pruebas portátiles: 11 tests de perfiles/grafo, 10 tests de sesión/backend,
  10 tests de generación, 9 tests de media y 4 casos de paridad sintética.
- Compilación local: Java 21 del subconjunto `runtime/*.java`.
- Comparación con pesos reales: **NO EJECUTADA**.
- Integración completa GraalVM Java25: **NO EJECUTADA**.
- Certificación CUDA, mmproj, Qwen3.5: **NO EJECUTADA**.
- La ruta `KAILlamaDecoder.forward()/forwardReusable()/forwardBatch()` de
  Qwen3-VL y su gestión CUDA residente no fueron modificadas.
