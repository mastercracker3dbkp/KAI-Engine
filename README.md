# KAI-Engine v6.54.85 — Iteraciones 5+6+7+8: prefill por capas y proyecciones GGUF Batch-N

**Base:** KAI-Engine v6.54.84. **KAI:** v6.152.164 no modificado.

- **I5:** nuevo scheduler de grafo `executeLayerMajor()` para lote causal de una sola secuencia, con transacción de estados `beginBatch/commitBatch` y guardas de fallo seguro; `forwardArchitectureGraphBatch()` es optativo y no altera el decoder Qwen3-VL. Ahora las 32 capas se ejecutan por lote (cada una recorre B tokens) y no por token completo.
- **I6:** proyecciones GGUF `runBatch()` alimentadas por el `KAILlamaWeightMatrix.matBatchMeasured()` existente, incluidas IQ4_XS y Q5_K, con admisión CUDA según certificación del tipo/tensor y fallback CPU previo a cambios de estado. DeltaNet y full-attention tienen QKV preproyectado por lotes; FFN SwiGLU usa Batch-N. No se afirma CUDA fusionado de DeltaNet ni GPU integral.
- **I7:** pruebas de M-RoPE en cinco lotes, 2.251 posiciones físicas y fotogramas con ejes independientes; la etapa real mmproj/video y sus logits requieren el GGUF y el video de referencia en Windows.
- **I8:** regresiones portátiles de paridad de grafo, operadores, M-RoPE, imagen y disposición GGUF; scripts con Clean+Build opcional para KAI/AVVA/MultiModal/Vision. APIs preexistentes conservadas; archivos no tocados idénticos.
- **Pruebas locales:** OpenJDK21 y pruebas sintéticas portátiles. No hay aquí GraalVM25, modelo 9B IQ4_XS ni una RTX4060; no afirmar primer token real, GGUF multimodal, CUDA ni compilación de los dependientes como certificados.
- **Validación:** `src/tools/validate_qwen35_batch_v6_54_85.ps1` y `src/tools/QWEN35-v6.54.85-BATCH-N-Y-REGRESION.md`. Solo una carpeta raíz `src/` en los ZIP.

---

# KAI-Engine v6.54.84 — Iteraciones 1+2+3+4, paridad matemática Qwen3.5 experimental

**Base coherente:** KAI-Engine v6.54.83. **KAI compatible:** v6.152.164 sin modificaciones.

- **I1:** `KAIQwen35GatedDeltaCore` admite explícitamente cabezales `GROUPED_HF` y `TILED_GGUF`. El adaptador de GGUF registra `TILED_GGUF` y asocia cada cabezal V `h` con `K[h % keyHeads]` tal como requiere el conversor oficial de llama.cpp; el constructor anterior preserva `GROUPED_HF`. Los checkpoints rechazan cambio de layout.
- **I2:** regresión cruzada en 60 tokens de Gated DeltaNet y 57 pasos de convolución causal, con equivalencia completa de salidas y estados agrupados/intercalados; guardas de ancho GGUF y formato de vectores. No se altera la matemática recurrente compartida para adaptadores HF.
- **I3:** revisadas puertas Q/G, causal GQA, Q/K RMSNorm, M-RoPE parcial, residual y SwiGLU contra llama.cpp/Transformers; se preservan los operadores ya equivalentes y se agrega traza del primer token cada cuatro capas con su norma RMS y latencia. El test de atención verifica equivalencia entre RoPE y M-RoPE temporal, sensibilidad al eje espacial y continuidad KV. Sin modificación de Qwen3-VL.
- **I4:** el probe de GGUF registra tokens iniciales, latencia de prefill, top-5 de logits y token emitido para contrastarlo con llama.cpp. Progreso detallado para el prefill CPU. **No existe aquí prueba real GGUF 9B ni Java25**: la generación funcional del primer token aún no está certificada.
- **Validación:** `src/tools/validate_qwen35_text_v6_54_84.ps1` y documento de alcance `src/tools/QWEN35-v6.54.84-REFERENCIAS-Y-ALCANCE.md`.
- ZIP completo y ZIP solo cambios con raíz única `src/`; todos los archivos previos no modificados preservados.

---

# KAI-Engine v6.54.83 — Compilación NetBeans: test de prefill compatible con la API real

**Base coherente:** KAI-Engine v6.54.82. **KAI compatible:** v6.152.164, sin cambios.

- **Error de compilación informado:** `KAIPrefillBatchSchedulerSelfTest` declaraba un `new KAILlama() { ... }` que implementaba solo `decode` y `batchFree`, pero la interfaz productiva `KAILlama` tiene más métodos abstractos (incluido `samplerFree`). Además, construía un `new KAILlamaContext()` inexistente: el constructor real requiere modelo, parámetros, caché y estado.
- **Corrección mínima:** el test ahora llama al mismo núcleo `KAIPrefillBatchScheduler.executeChunks()` usado por `decode()` y reproduce literalmente el despacho con `try/finally` y liberación de cada sub-batch. No instancia dobles incompletos ni construye contextos artificiales. La regresión sigue validando 2.251 entradas, 5 sublotes, continuidad, flags de logits y uso seguro después de la liberación.
- **Solo archivos auxiliares:** `KAIPrefillBatchSchedulerSelfTest.java`, `KAIVersion.java`, `src/README.md` y script `src/tools/validate_prefill_v6_54_83.ps1`. El scheduler productivo, `KAILlamaRuntime`, las familias Qwen3-VL/Qwen3.5 y los kernels CUDA permanecen idénticos a v6.54.82.
- **Verificación local:** compilación portátil con OpenJDK 21 y stubs de dependencia, y ejecución del test de prefill. **No equivale a `ant clean jar` integral Java 25 ni certifica GGUF real o CUDA.**

---

# KAI-Engine v6.54.82 — Corrección de ciclo de vida del batch durante prefill incremental

**Base coherente:** KAI-Engine v6.54.81. **KAI compatible:** v6.152.164 sin cambios.

- **Incidente reproducido:** al ejecutar `KAILlamaRuntime.decode()` con 2.251 entradas y `n_batch=512`, el runtime libera correctamente cada sub-batch mediante `runtime.batchFree(piece)` en `finally`; a continuación, `KAIPrefillBatchScheduler.executeChunks()` intentaba leer `piece.position(length - 1)` para registrar el progreso. El batch ya estaba vacío (`tokenCount=0`) y producía `IndexOutOfBoundsException: Invalid batch index: 511`.
- **Corrección localizada:** el scheduler calcula `nextPhysicalPosition` a partir del **batch fuente todavía válido** antes del despacho y nunca inspecciona un sub-batch después de cederlo al decoder. No modifica ni posterga `batchFree`, ni cambia los estados KV/DeltaNet, dimensiones M-RoPE, flags de logits o ruta productiva Qwen3-VL.
- **Regresión reproducible:** `KAIPrefillBatchSchedulerSelfTest` ahora simula el flujo real `KAILlamaRuntime.decode()` donde cada `piece` se libera en `finally`; el test fallaba antes de la corrección y ahora confirma 5/5 liberaciones, 2.251 posiciones, sesión compartida y las tres solicitudes de logits. Se mantiene la prueba de error seguro al interrumpir lotes intermedios.
- **Validación portátil:** ejecutar `src/tools/validate_prefill_v6_54_82.ps1` con un JDK y PowerShell. La ejecución aislada con OpenJDK 21 en Linux pasó **34.128 comprobaciones sintéticas** y el nuevo test de ciclo de vida. No implica certificación integral GraalVM Java25, ejecución GGUF real 9B IQ4_XS, CUDA híbrido ni paridad con llama.cpp.
- No se modifica KAI ni se cambia una sola línea en el decoder de Qwen3-VL. No declarar una versión BASE de producción hasta validar el GGUF real.

---

# KAI-Engine v6.54.81 — Prefill incremental sin perder estado híbrido

**Base coherente:** KAI-Engine v6.54.80. **KAI compatible:** v6.152.164 sin cambios.

- `KAIPrefillBatchScheduler` habilita fraccionamiento automático de prompts grandes **solo en adaptadores que implementen `Continuation`**; la ruta productiva Qwen3-VL mantiene el comportamiento anterior.
- `KAILlamaBatch.slice()` preserva exactamente embeddings/tokens, coordenadas M-RoPE, posiciones físicas, IDs de secuencia y flags de logits, sin volver a proyectar imágenes ni re-tokenizar.
- Se valida todo el prompt antes del primer decode, y `KAIQwen35HybridInferenceEngine` conserva la misma sesión DeltaNet/KV a través de todos los chunks; permite chunks sin logits y acumula las salidas solicitadas. En error invalida sesión y descarta resultados parciales.
- **Caso reportado:** 2.251 entradas / n_batch 512 → 512+512+512+512+203. No aumentar el batch por encima de la capacidad ni reiniciar la sesión por chunk.
- `KAIQwen35RuntimeGGUFProbe` ya no incrementa n_batch para evitar el caso de prueba; script `src/tools/validate_prefill_v6_54_81.ps1`, detalles en `src/tools/CHUNKED-PREFILL-v6.54.81-VALIDACION.md`.
- **Validación:** prueba sintética y compilación portátil aislada con stubs Java21; sin certificación Java25 integral, GGUF 9B IQ4_XS real, mmproj real, paridad llama.cpp o CUDA híbrido. Qwen3-VL no fue modificado.

---

# KAI-Engine v6.54.80 — Corrección de secciones M-RoPE en arrays GGUF

**Base coherente:** KAI-Engine v6.54.79. **KAI compatible:** v6.152.164, sin cambios.

- `KAIQwen35Mrope` ahora interpreta correctamente `qwen35.rope.dimension_sections` cuando `KAIBasicGGUFLoader.readArray()` devuelve `Object[]`, además de aceptar `int[]`, `long[]`, `Number[]` y `List<?>`. No modifica el lector GGUF ni los datos originales.
- Conversión estricta de cuatro componentes enteros no negativos: rechaza tipos no numéricos, fracciones, NaN/infinito, desbordamiento y valores inconsistentes con `qwen35.rope.dimension_count` y la dimensión de la cabeza. Mantiene un mensaje explícito si falta la clave; **no inventa geometría M-RoPE**.
- Se conserva el mismo decoder compartido y se deja intacto el motor convencional Qwen3-VL. Ninguna certificación CUDA/IQ4_XS se activa con este cambio.
- `KAIQwen35MropeSelfTest` incluye casos que reproducen el `Object[]` real del parser, compatibilidad con representaciones anteriores y casos inválidos. Script `src/tools/validate_mrope_v6_54_80.ps1` y detalles en `src/tools/QWEN35-MROPE-GGUF-v6.54.80-VALIDACION.md`.
- **Verificado aquí con Java 21:** 40 comprobaciones M-RoPE, suite portátil de grafo compartido (44 casos), auditoría de backend (3 casos), pruebas de imágenes y dos fotogramas. **No verificado:** compilación integral GraalVM Java 25, GGUF de 9B real, Qwen3-VL productivo, salida numérica del decoder, mmproj o CUDA.

---

# KAI-Engine v6.54.79 — Multimodal Qwen3.5, iteraciones 5+6+7+8 (experimental)

**Base coherente:** KAI-Engine v6.54.78. **Aplicación:** KAI v6.152.164. Archivos históricos intactos salvo la lista de cambios. Versión canónica X.Y.Z.

- **5:** El MMProj real de KAI se conecta a `KAILlamaEmbeddingComposer.composeHybrid`, que lee filas del GGUF IQ4_XS y no carga bloques Transformer convencionales. Verificación adicional de la cabecera del proyector con `KAIQwen35ProjectorGGUF` y `KAIQwen35VisionPreflight` (tipo, nombre, geometría, tensor directory).
- **6:** `KAIQwen35Mrope` aplica M-RoPE intercalado, con dimensiones rotatorias parciales y secciones reales del GGUF; `KAIQwen35RopeSchedule` gestiona posición multieje separada de KV físico y la continuación de texto. Los fotogramas mantienen PTS por texto y grillas visuales: no inventar ticks temporales.
- **7:** `KAIExecutionBackendCoverage` audita la selección por operador. Qwen3.5 permanece CPU_REFERENCE; CUDA y IQ4_XS con GPU requieren certificación numérica externa, no se habilitan por simulación.
- **8:** Nuevas pruebas M-RoPE, cabecera GGUF, visuales y backend, más regresión del grafo/DeltaNet. Test del compositor y ciclo de vida mediante stubs, NO GGUF real. Script `src/tools/validate_multimodal_v6_54_79.ps1` y documentación `src/tools/HYBRID-MULTIMODAL-v6.54.79-VALIDACION.md`.

**No certificado:** prueba integral GraalVM Java25, Qwen3.5-9B-IQ4_XS real, pesos mmproj-F16 reales, paridad llama.cpp, CUDA híbrido y video integral. El decoder Qwen3-VL productivo no cambia.

---

# KAI-Engine v6.54.78 — Integración híbrida de texto (1+2+3+4, experimental)

**Base:** v6.54.77, conservando los archivos no modificados. **KAI:** v6.152.163 sin cambios.

- I1: `KAIArchitectureContextRegistry`, `KAIArchitectureBoundState` y despacho desde el `KAILlamaRuntime` existente según la arquitectura GGUF. Las rutas anteriores no se sustituyen.
- I2: `KAIQwen35HybridInferenceEngine` crea una sesión híbrida con memoria recurrente por capa y KV solo para atención completa; valida todo el lote antes de mutar el estado, admite reset, falla de modo cerrado y libera contextos de forma segura.
- I3: `KAIQwen35DeltaGGUFWeights` resuelve variantes fusionadas `attn_qkv_gate` y `ssm_beta_alpha_cat`; proyecciones seguras sobre el resultado cuantizado y normalización semántica de `ssm_a`. IQ4_XS todavía requiere verificación con GGUF real.
- I4: `KAIQwen35TextGraphRuntime` expone evaluación incremental de tokens y logits; `KAISharedLlamaRuntime` planifica el contexto híbrido con estado recurrente fijo y utiliza el mismo generador/sampler mediante `llama.decode()`. Se incorpora `KAIQwen35RuntimeGGUFProbe` para prueba con Java 25.
- Validación: 44 casos portátiles del grafo, tests DeltaNet 32 tokens, memoria fija y proyecciones fusionadas; prueba aislada del adaptador con stubs Java21. No se ejecutó Java25 integral ni modelo GGUF real, CUDA IQ4_XS o mmproj.
- Archivo de pruebas: `src/tools/validate_hybrid_v6_54_78.ps1` y detalles en `src/tools/HYBRID-RUNTIME-v6.54.78-VALIDACION.md`.

---

# KAI-Engine v6.54.77 — Diagnósticos CUDA por grafo (experimental)

**Base:** v6.54.76. **Aplicación compatible:** KAI v6.152.162.

- Nueva `KAICudaLegacyAttentionDiagnosticGate`: obtiene el grafo GGUF real y solo habilita diagnósticos convencionales KV/atención si todas las capas son Transformer con KV-cache. Para un grafo con Gated DeltaNet/atención con compuertas, el diagnóstico auxiliar queda `SKIP`, sin certificación ni error de carga. No se elimina el bloqueo del decoder convencional.
- `KAICudaAttentionPipelineShadowProbe`, `KAICudaKvStorageShadowProbe`, `KAICudaAttentionGqaProbe` y `KAICudaProductionBootstrap` utilizan la misma compuerta de capacidades, con estado CUDA falso en arquitecturas no soportadas.
- `KAICudaLegacyAttentionDiagnosticGateSelfTest`: prueba portátil de grafos Qwen3-VL, Qwen3.5 con capas híbridas y operaciones no atendidas.
- **Alcance:** una vez completada la carga, las rutas de inferencia que requieren el decoder híbrido sin certificar seguirán fallando de forma explícita. La prueba real Qwen3.5 sigue siendo `KAIQwen35TextGGUFProbe` con los pesos reales en Java 25. No se certifica IQ4_XS GPU ni mmproj.

---

# KAI-Engine v6.54.76 — Integración segura GGUF y corrección de ciclo de vida (experimental)

**Origen:** v6.54.75 congelada. **KAI compatible:** v6.152.161. Versiones X.Y.Z y logs actualizados. Todos los archivos no indicados permanecen idénticos a la base.

- `KAITextGenerationRuntime` admite un `TokenExecutor` opcional y conserva su firma anterior; el scheduler puede delegar al mismo `KAILlamaDecoder.forwardArchitectureGraph(...)` sin crear un bucle de generación distinto.
- `KAIQwen35TextGraphRuntime` enlaza explícitamente el GGUF real a las capas recurrentes y de atención con compuertas registradas, con KV/estado DeltaNet independientes y logits/token embeddings del GGUF. Los pesos se validan antes de evaluar tokens. **Experimental y solo CPU de referencia**; no sustituye el decoder productivo ni su protección de Qwen3.5.
- `KAIQwen35TextGGUFProbe` proporciona un punto de entrada Java25 para probar un primer token de un GGUF real. Las matrices fusionadas, los layouts o cuantizaciones incompatibles continúan rechazándose sin reinterpretaciones silenciosas. No se dispone aquí del GGUF de 9B del usuario ni de GPU de pruebas.
- `KAIQwen35DeltaGGUFWeights` separa la dimensión de claves/estado (`ssm.state_size`) de la dimensión de valores por cabeza (`ssm.inner_size / ssm.time_step_rank`), y rechaza geometrías inconsistentes en la ruta experimental. No hay validación numérica contra GGUF real.
- `KAILlamaWeightMatrix.rowInto` acepta filas `IQ4_NL` e `IQ4_XS` mediante `KAIAllQCodec.dequantizeRow` igual que el ejecutor matricial existente; antes el acceso a embeddings podía fallar pese a admitir la multiplicación de esos formatos.
- `KAITaskManager` evita remarcar tareas ya terminadas y aplica un máximo de tres intentos de movimiento solamente ante `AccessDeniedException`, sin borrar/copiar directorios ni actualizar el estado si no existe movimiento exitoso. Se conserva el primer error.
- `KAITextDecoderBridgeSelfTest` y `KAITaskTransitionSelfTest` verifican las rutas nuevas. El tratamiento de error doble en `KAIIntegrationPipeline` y el perfil de memoria por GGUF están en KAI v6.152.161.

**Validaciones ejecutadas en este entorno:** suite portable agnóstica de 44 casos (11+10+10+9+4), prueba de 5 condiciones del puente, prueba de 5 condiciones de transición de tareas (sistema Linux), compilación aislada del enlace GGUF bajo JDK21 preview contra stubs y pruebas independientes de planificación de memoria del proyecto KAI. **No equivale a build integral GraalVM Java25, Windows AccessDenied con archivos abiertos, IQ4_XS/CUDA real, análisis multimodal ni regresión productiva Qwen3-VL.**

**Probar el modelo real después de compilar el proyecto con Java25:**

```powershell
java --enable-native-access=ALL-UNNAMED -cp "build/classes;lib/*" cl.mc3d.kai.llama.KAIQwen35TextGGUFProbe "C:\ruta\qwen3.5-9b-iq4_xs.gguf" "Hola" 1
```

Un rechazo de pesos fusionados o geometrías desconocidas es un diagnóstico de soporte incompleto, **no** una inferencia exitosa. Mantener la ruta productiva existente y no retirar la protección de `KAILlamaArchitectureConfig` hasta comparación numérica y regresiones de modelos reales.

---

# KAI-Engine v6.54.75 — Runtime agnóstico, iteraciones 9+10+11+12 (experimental)

**BASE preservada:** KAI-Engine v6.54.74. **KAI:** v6.152.160 sin cambios. `KAIVersion` actualizado en X.Y.Z.

- **9:** `KAITextGenerationRuntime`: flujo token/embedding → grafo compartido → logits → muestreo/EOS, con guardas de contexto y estado. Puentes al tokenizer y sampler KAI existentes. Sin conexión productiva a pesos GGUF reales.
- **10:** `KAIMultimodalInputPlan` y `KAIMultimodalPrefillRuntime`: texto + tokens visuales ya proyectados, geometría espacial/temporal, PTS y preflight de proyector; rechazan visual sin adaptador de posiciones multieje. No ejecutan `mmproj`.
- **11:** `KAINumericalGraphComparator` compara ejecuciones de proveedores independientes sin certificar CUDA por similitud sintética.
- **12:** `KAIEngineGraphRegressionSuite` y script PowerShell reproducible. Resultados portátiles OpenJDK21: 11+10+10+9+4 pruebas/casos correctos.

**No certificado:** GGUF real Qwen3.5 IQ4_XS, CUDA, conexión embeddings/logits real al grafo, `mmproj` real, video e integración/compilación integral Java25. Qwen3-VL productivo no se modifica. Protección Qwen3.5 sigue activa. Documento detallado: `src/tools/AGNOSTIC-RUNTIME-v6.54.75-VALIDACION.md`.

---

# KAI-Engine v6.54.74 — Runtime agnóstico, iteraciones 5+6+7+8 (experimental)

**BASE original intacta:** v6.54.73. **KAI:** v6.152.160 (sin cambios). La nueva versión es **X.Y.Z**, se entrega ZIP de proyecto completo y ZIP de solo cambios con raíz `src/` y README acumulativo.

- **5 — Memorias heterogéneas por secuencia:** `runtime/KAIExecutionSession` gestiona por separado estado KV y recurrente, valida posiciones antes y después del token y marca la sesión como fallida ante escrituras parciales. Nunca presume rollback de KV/CUDA inexistente. `KAILlamaGraphStateBridge` conecta la nueva abstracción a la memoria KV previa; `KAIQwen35GraphBindings.session` conecta memoria recurrente y KV-Qwen3.5 aislada.
- **6 — Backend extensible:** `runtime/KAIBackendKernelBinding` registra ejecutores por operador, admite política CPU_ONLY/PREFER_CUDA/REQUIRE_CUDA y exige declaración de certificación para escoger CUDA. No se reintenta automáticamente un fallo CUDA después de mutar estado. **El despacho real CUDA de los nuevos bloques Qwen3.5 no está implementado ni certificado**; se preserva el existente.
- **7 — Compatibilidad Qwen3-VL:** se conserva sin modificaciones la ruta productiva `forward`/`forwardBatch`/`forwardReusable`; se añade `KAIQwen3VLGraphParity.compare` como comprobación opt-in (tokens de texto y pesos reales, dos KV caches). `KAILlamaDecoder.forwardArchitectureGraph` es una entrada opt-in del **mismo decoder**, para registrar operaciones sin duplicar motor. Falta ejecutar la paridad con Qwen3-VL real y las pruebas M-RoPE/DeepStack CUDA.
- **8 — Qwen3.5 híbrido (CPU experimental):** `KAIQwen35HybridBlock` implementa RMSNorm, residual y SwiGLU; `KAIQwen35GatedAttentionCpu` implementa query/gate intercalados, Q/K RMSNorm, RoPE de texto, softmax causal GQA, sigmoid de salida, KV y proyección. `KAIQwen35GraphBindings` combina **capas recurrentes DeltaNet y atención completa con compuerta en un grafo común**, con binding GGUF separado y validación de layout. Se actualizaron los pesos de DeltaNet para respetar explícitamente la máscara recurrente del grafo. **No se habilita automáticamente Qwen3.5 en producción.**

**Pruebas ejecutadas aquí (OpenJDK 21):** los 11 tests portátiles del runtime previo, 10 nuevos checks de sesión/backend, prueba de compuerta Qwen3.5, prueba de residual/SwiGLU y 6 tokens integrados en grafo híbrido 3 DeltaNet + 1 atención completa con continuidad 2+4 y reset. `KAILlamaGraphStateBridge`, `KAIQwen3VLGraphParity` y el binding híbrido se compilaron de forma aislada con clases anteriores/stubs. **No equivalen a compilación integral Java 25.**

**No certificado:** ejecución numérica Qwen3.5-9B IQ4_XS real, pesos GGUF reales (incluidos orden y convenciones de normalización), CUDA Gated DeltaNet/Gated Attention, tokenización/generación autoregresiva de modelo completo, proyector `mmproj`, imágenes, video/M-RoPE, RAM/VRAM y regresión integral Qwen3-VL. El bloqueo `QWEN35_HYBRID_GATED_DELTANET_NOT_IMPLEMENTED` permanece activo en la ruta productiva, intencionalmente.

**Referencia de diseño:** https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp (proyección Q/G, atención completa con compuerta, memoria híbrida) y los metadatos GGUF de cada modelo. Los nombres y formas de pesos de los adaptadores de GGUF requieren contrastar con el archivo real del usuario.

---

# KAI-Engine v6.54.73 — Arquitecturas agnósticas, iteraciones 1+2+3+4 (infraestructura experimental)

**BASE de entrada:** v6.54.72 (preservada). **KAI:** v6.152.160 (sin cambios). **Versionado:** X.Y.Z; sin sobrescribir bases previas.

Esta entrega implementa la primera infraestructura común para modelos extensibles, inspirada en la separación llama.cpp: metadatos GGUF → adaptador de arquitectura → DAG tipado → intérprete de operadores con kernels externos. **No incorpora un segundo decoder.**

1. **Contratos:** `runtime/KAIModelDescriptor` normaliza y valida `general.architecture`, dimensiones y catálogo de tensores; `KAIArchitectureAdapter` describe un modelo sin acoplarlo a un backend. Valores de metadatos importantes se copian defensivamente.
2. **Registro:** `KAIArchitectureRegistry` permite registrar proveedores mediante una clave GGUF, sin discriminación por nombre de archivo. Incluye perfiles declarativos para arquitecturas legacy `llama`, `qwen3`, `qwen3moe`, `qwen3vl` y el híbrido `qwen35`/`qwen3.5`. **La presencia de un perfil no acredita ejecución numérica real de un modelo.** Un ID desconocido falla explícitamente.
3. **Grafo:** `KAIExecutionGraph` crea un DAG inmutable con dependencias verificadas, tipado de bloque y memoria KV/recurrente. Para Qwen3.5 toma `qwen35.attention.recurrent_layers` si existe, como llama.cpp; solo en su ausencia calcula el intervalo. Distingue `GATED_ATTENTION_BLOCK` de `TRANSFORMER_BLOCK`, puesto que la atención completa Qwen3.5 tiene compuerta diferente. `GATED_DELTA_BLOCK` mantiene estado recurrente separado. El grafo de esta fase es **a nivel de bloques**, NO todavía un grafo tensorial GGML completo.
4. **Ejecutor y puente opt-in:** `KAIExecutionGraphExecutor` verifica que todos los operadores estén presentes ANTES de ejecutar el primer bloque; resuelve dependencias, valida anchuras/finitud y delega a kernels externos. `KAIModelGraphRuntime` reúne registro y ejecutor. `KAILlamaModelGraphBridge` convierte el catálogo del cargador GGUF actual a descriptor. Nueva API opcional `KAILlamaDecoder.forwardGraph(...)` reutiliza `KAILlamaTransformerBlock` para modelos de atención convencional, sin modificar `forward()`, `forwardBatch()` ni `forwardReusable()`. La API opcional **rechaza Qwen3.5** hasta que existan los bloques numéricos completos.

### Verificaciones ejecutadas

- `javac` OpenJDK 21 de las clases portátiles de `runtime/`: **PASS**.
- `KAIModelGraphRuntimeSelfTest`: **11 PASS**, incluyendo Qwen3-VL, máscaras recurrentes Qwen3.5, extensibilidad con arquitectura artificial, DAG con ramificación, validación de datos y rechazo antes de tocar estados.
- `KAILlamaModelGraphBridge`: compilación aislada contra stub del cargador GGUF: **PASS** (no sustituye compilación integral).
- Integridad binaria del ZIP completo y correspondencia exacta de los cambios: verificar durante empaquetado.

**NO CERTIFICADO:** build integral Java25/GraalVM, ejecución real del método `forwardGraph` en el proyecto completo, prueba comparativa con pesos GGUF, regresiones productivas Qwen3-VL, aceleración CUDA, decoder Gated DeltaNet y atención Qwen3.5 completa, `mmproj`, inferencia de video. No se ha desactivado `QWEN35_HYBRID_GATED_DELTANET_NOT_IMPLEMENTED` ni habilitado ningún runtime experimental de forma implícita.

**Windows Java 25 - prueba portátil:**

```powershell
javac -encoding UTF-8 -d build/classes src/cl/mc3d/kai/llama/runtime/*.java
java -cp build/classes cl.mc3d.kai.llama.runtime.KAIModelGraphRuntimeSelfTest
```

**Referencia arquitectónica:** https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp — lectura de `attention.recurrent_layers`, `full_attention_interval` y distinción entre atención híbrida y recurrente.

---

# KAI-Engine v6.54.72 — actualización incremental experimental de Qwen3.5

Se parte EXCLUSIVAMENTE de la versión v6.54.71 intacta. Versiones vX.Y.Z.

Cambios: nuevo `KAIQwen35DeltaLayer` (subcapa recurrente CPU completa, **no** decoder), binding GGUF no fusionado `KAIQwen35DeltaGGUFWeights`, despacho faltante de IQ4_NL/XS en `KAILlamaWeightMatrix.matVec`, pares reales de fotogramas con PTS ascendente en `KAIQwen35ImagePatchProcessor` y dos self-tests. El núcleo CUDA experimental de v6.54.70 y las rutas Qwen3-VL existentes permanecen intactos.

**No es una BASE certificada.** La inferencia híbrida y el codificador `mmproj` aún no están integrados a la ruta productiva. Compilación integral Java25 e inferencia real pendientes. Ver `src/tools/QWEN35-v6.54.72-ALCANCE-Y-VALIDACION.md`.

---

# KAI-Engine v6.54.71 — Preparación de fotografías Qwen3.5 (iteración 4, PARCIAL)

**BASE de entrada intacta:** v6.54.70. **KAI:** v6.152.160 sin cambios.

Esta entrega implementa una parte verificable del recorrido imagen → proyector
para `Qwen3.5-9B`, conservando el rechazo explícito del decoder híbrido no
implementado y **sin alterar ninguna clase productiva de Qwen3-VL**.

- `KAIQwen35ImagePatchProcessor`: preprocesamiento Java puro de `BufferedImage`
  para entradas del codificador Qwen3VL usado por Qwen3.5: redimensionado
  aspect-ratio/factor de parche×merge, interpolación bicúbica Java2D,
  RGB normalizado a [-1,1], parches `16×16`, duplicación temporal para
  imágenes estáticas (`temporal_patch_size=2`), orden agrupado por merge,
  y geometría THW/M-RoPE. Los tamaños de parche y merge se leen de la
  geometría validada, no de nombres de archivo.
- Presupuesto de píxeles explícito y límite de tamaño de entrada para
  evitar consumo no controlado. `patchCount` (pre-encoder) es diferente de
  `mergedTokenCount` (salida esperada del projector).
- `validateProjectedEmbeddings`: contrato de número de filas, ancho de
  proyección y finitud para la futura salida real del encoder; rechaza
  automáticamente representaciones incompletas o inválidas.
- `KAIQwen35ImagePatchSelfTest`: pruebas sintéticas de orden de parches,
  canales RGB, duplicación temporal, tamaño y rechazo de resultados de
  proyección incorrectos. Se probó también un fotograma REAL del video
  `seguridad1.mp4` (392×850 → 384×864, 1296 parches, 324 tokens visuales
  estimados tras merge) con Java 21 headless.
- `KAIQwen35ImagePatchProbe`: comando para inspeccionar dos GGUF reales
  y preprocesar una fotografía real con Java 25. No ejecuta el encoder.
- `KAIVersion`: v6.54.71.

**NO IMPLEMENTADO / NO CERTIFICADO:** lectura y ejecución numérica de la torre
visual `mmproj-F16.gguf`, proyecciones del decoder Gated DeltaNet Qwen3.5,
funcionamiento de fotografías de extremo a extremo, equivalencia de
interpolación Java2D vs Pillow/Transformers, CPU/CUDA real y validación de
la versión Java 25. La validación de metadatos v6.54.70 no certifica el
encoder. No desbloquear `QWEN35_HYBRID_GATED_DELTANET_NOT_IMPLEMENTED`.

**Pruebas ejecutadas aquí:** compilación de las clases portátiles con Java 21,
prueba sintética PASS, fotograma real preprocesado PASS. Integridad ZIP y
preservación de base confirmadas al empaquetar. La clase `Probe` se comprobará
como parte del build completo Java 25; no se ejecutó por falta de los GGUF
físicos y de Java 25 en este entorno.

**Comandos recomendados en Windows (con Java 25 y dependencias reales):**

```powershell
java -Djava.awt.headless=true -cp "build/classes;lib/*" cl.mc3d.kai.llama.KAIQwen35ImagePatchSelfTest "fotografia.jpg"
java --enable-native-access=ALL-UNNAMED -cp "build/classes;lib/*" cl.mc3d.kai.llama.KAIQwen35ImagePatchProbe "Qwen3.5-9B-IQ4_XS.gguf" "Qwen3.5-9B-mmproj-F16.gguf" "fotografia.jpg"
```

**Referencias técnicas:**
- https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_vl/image_processing_pil_qwen2_vl.py
- https://github.com/ggml-org/llama.cpp/blob/master/tools/mtmd/models/qwen3vl.cpp

---

# KAI-Engine v6.54.70 — Qwen3.5 CUDA/visión: prototipos aislados (NO CERTIFICADO)

**BASE de entrada intacta:** v6.54.69. **KAI:** v6.152.160 sin cambios.

Alcance solicitado: iteraciones 3 (CUDA Qwen3.5) y 4 (fotografías/mmproj).
El decoder híbrido Qwen3.5 (iteraciones 1/2) sigue **sin integración GGUF
productiva**, por lo que ni texto ni fotografías Qwen3.5 pueden considerarse
funcionales de extremo a extremo. Se mantiene la excepción explícita de
`KAILlamaArchitectureConfig` y no se modifican rutas Qwen3-VL existentes.

**CUDA — avance experimental, no producción:**
- `PhoenixCudaQwen35DeltaStep`: PTX propio para una actualización por token de
  la memoria recurrente Gated DeltaNet. Una hebra por (valueHead,valueDim),
  sin escrituras compartidas; estado permanece residente en VRAM. Borra el
  módulo propio al finalizar; utiliza el CUDA/FFM MatVec existente como dueño
  del contexto. CPU prepara la normalización de Q/K y exp(logDecay), y cada
  llamada todavía copia activaciones del host a CUDA: **NO es la ruta optimizada
  ni completa del decoder Qwen3.5**. No modifica kernels existentes.
- `PhoenixCudaQwen35DeltaStepProbe`: prueba optativa con 80 tokens y contraste
  numérico de salida/estado CUDA contra `KAIQwen35GatedDeltaCore` CPU.
  Requiere Java 25, driver NVIDIA y GPU real; no se ejecutó aquí.

**Visión — avance de compatibilidad, no inferencia:**
- `KAIQwen35VisionPreflight`: valida metadatos GGUF reales del modelo `qwen35`
  y del proyector `clip/qwen3vl_merger`, la dimensión proyectada, geometría
  de parche/cabezas, presencia de tensores `v.` y `mm.`, y rechaza nombres
  de tamaño de modelo incompatibles cuando ambos están explícitos.
  Una validación exitosa no desbloquea la generación ni certifica el encoder.
- `KAIQwen35VisionPreflightProbe`: herramienta optativa que abre dos GGUF con
  el loader actual para revisar sus metadatos. Requiere Java 25 y archivos reales.
- `KAIQwen35VisionPreflightSelfTest`: pruebas portátiles PASS en Java 21 con
  metadatos representativos de Qwen3.5-9B (proyección 4096, encoder 1152,
  768px/16px/merge2), y rechazos de mezclas y geometrías incorrectas.

**Verificado en este entorno:** compilación y ejecución de los tests portátiles
(Java 21), validación de ZIP e integridad binaria del árbol previo.
**No verificado:** compilación integral Java 25, ensamblado PTX real, inferencia
GGUF real, desempeño GPU, procesamiento real de imágenes, comparación contra
GGML y regresiones ejecutadas de Qwen3-VL. Estas son dependencias para certificar
las iteraciones 3/4 y para levantar la protección actual.

**Comandos para el equipo Windows Java 25 (classpath real del proyecto):**
```
java --enable-native-access=ALL-UNNAMED -cp "build/classes;lib/*" cl.mc3d.phoenix.gpu.cuda.PhoenixCudaQwen35DeltaStepProbe
java --enable-native-access=ALL-UNNAMED -cp "build/classes;lib/*" cl.mc3d.kai.llama.KAIQwen35VisionPreflightProbe "Qwen3.5-9B-IQ4_XS.gguf" "Qwen3.5-9B-mmproj-F16.gguf"
```
Si cualquiera falla, conservar Qwen3.5 bloqueado; nunca usar un resultado de
prueba sintética como certificación de inferencia.

Referencias: https://huggingface.co/docs/transformers/model_doc/qwen3_5
https://huggingface.co/unsloth/Qwen3.5-9B-GGUF

---

# KAI-Engine v6.54.69 — Estado recurrente Qwen3.5 (avance parcial, no certificado)

**BASE inmutable:** v6.54.68. **KAI:** v6.152.160, sin cambios.

Esta actualización incorpora la gestión explícita y aislada del estado recurrente
por capa y por secuencia para el núcleo CPU de Gated DeltaNet existente:

- `KAIQwen35GatedDeltaCore`: snapshots/restauración verificados de estado de
  recurrencia y de convolución causal, con validación de forma y de finitud.
- `KAIQwen35RecurrentLayerState`: checkpoint conjunto de recurrencia y
  convolución para continuidad entre prefill y decodificación, sin compartir
  estados entre solicitudes. Se rechazan checkpoints de otra capa/geometría.
- `KAIQwen35RecurrentLayerStateSelfTest`: 32 pasos equivalentes entre ejecución
  continua y 13 pasos de prefill + 19 pasos tras restauración; verifica reinicio,
  aislamiento y rechazo de checkpoint incompatible.
- Actualización de versión interna a `v6.54.69`.

**Pruebas realizadas en Java 21**: compilación de las seis clases de pruebas y
componentes portátiles; PASS del núcleo existente, del perfil híbrido y de
continuidad del nuevo estado. No se compiló el proyecto Java 25 completo.

**AÚN PENDIENTE** de las iteraciones solicitadas:
1. Mapeo real GGUF de pesos Qwen3.5 y proyecciones Q/K/V/gates, convolución,
   normalizaciones y MLP del decoder híbrido.
2. Integración completa de capas full-attention, recurrentes y generación
   autoregresiva con IQ4_XS; los snapshots actuales son solo una pieza.
3. Kernels CUDA de Gated DeltaNet y validación física CPU/GPU.
4. Procesador visual Qwen3.5, mmproj-F16, fotografías y video.

**Seguridad funcional:** no se modifica `KAILlamaArchitectureConfig` ni se quita
el rechazo de Qwen3.5; no se modifican los kernels existentes ni la ruta de
Qwen3-VL. No proclamar inferencia Qwen3.5 operativa o certificada.

Referencia matemática: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py

---

# KAI-Engine v6.54.68 — Núcleo Gated DeltaNet CPU aislado (candidato parcial)

Base oficial de trabajo: v6.54.67, preservada sin sobrescritura. Esta entrega incorpora
`KAIQwen35GatedDeltaCore.java` y `KAIQwen35GatedDeltaCoreSelfTest.java`, más actualización
de `KAIVersion.java`. Contraste matemático con la recurrencia de referencia en
`transformers/models/qwen3_5/modeling_qwen3_5.py` (Hugging Face): normalización L2
de Q/K, decaimiento exponencial de la memoria, corrección delta y lectura de estado
por token, incluyendo repetición de cabezas K sobre cabezas V. La convolución causal
por canal implementa buffers circulares persistentes por secuencia.

Prueba ejecutada con Java 21: `javac` de ambas clases y ejecución del self-test:
`QWEN35_GATED_DELTA_CORE PASS`. Se comparan 60 pasos con un cálculo independiente
y 20 pasos de convolución contra una referencia directa. No se ha efectuado prueba
con pesos GGUF reales ni CUDA. La nueva implementación NO está conectada al
forward de producción: faltan carga/contrato de tensores Qwen3.5, proyecciones,
activaciones, capa completa, integración de cache, kernels CUDA y procesador de
imágenes/video. Se mantiene intencionalmente el rechazo explícito
`QWEN35_HYBRID_GATED_DELTANET_NOT_IMPLEMENTED` para impedir resultados falsos.
El resto del árbol original y los caminos Qwen3-VL permanecen intactos.

---

# KAI-Engine v6.54.67 — revisión de compatibilidad Qwen3.5 (15-nov-2026)

**Avance parcial y seguro; NO IMPLEMENTA TODAVÍA inferencia Qwen3.5.**

- Agregado `KAIQwen35HybridProfile` para interpretar campos GGUF de Gated DeltaNet (`qwen35.ssm.*`) y el patrón híbrido de capas de atención; rechaza metadata incompleta.
- `KAILlamaArchitectureConfig`: una arquitectura `qwen35` se identifica y detiene antes de conectarla indebidamente al decoder Qwen3-VL, evitando inferencias incorrectas.
- Agregado `KAIQwen35HybridProfileSelfTest` (prueba portátil Java).
- **Falta:** implementación Gated DeltaNet causal y estados recurrentes, atención híbrida, kernels CPU/CUDA, procesador visual propio y video; no hay certificación con GGUF real.
- Los componentes Qwen3-VL y los kernels anteriores permanecen sin modificar.
- Versión interna Engine actualizada a v6.54.67.

---

# KAI-Engine v6.54.66 — iteración 5 IQ4: validación ampliada (15-nov-2026)

**Base inmediata:** v6.54.65. **KAI v6.152.159 no modificado.** Las bases previas permanecen intactas.

- Nuevo `KAIIQ4CertificationProbe`: verifica diferentes geometrías IQ4_NL e IQ4_XS, múltiples vectores, descuantización vs producto matriz-vector CPU y opcionalmente ejecución de los **kernels PTX físicos** mediante `PhoenixCudaAllQ` (`--cuda`), sin modificar el runtime productivo.
- Se puede suministrar un tensor GGUF real extraído como bytes crudos (`--nl=<file>`, `--xs=<file>`) para comprobar los algoritmos sobre datos reales. No se inventan dimensiones: por defecto los bytes se consideran una fila de pesos; el flujo de inferencia GGUF de extremo a extremo requiere una prueba adicional con el modelo completo.
- Fallos de CUDA no se convierten en PASS: el test falla con excepción y mensaje. Sin argumento `--cuda`, únicamente se valida CPU.
- **No hay certificación física en este entorno**: solo JDK21, no RTX/CUDA ni GGUF reales. Pendiente compilación/ejecución GraalVM Java25 y comparativa oficial GGML sobre los mismos tensores, y smoke de inferencia GGUF real. No promover a BASE certificada solo por los test sintéticos.
- En `src/tools/IQ4-v6.54.66-CERTIFICACION.md` se explica el procedimiento reproducible y los criterios de admisión.
- No hay cambios en los kernels Q4_K/Q5_K/Q6_K ni en KAI, Planner o VL.

---

# KAI-Engine v6.54.65 — IQ4_NL/IQ4_XS (15-nov-2026)
- Base inmediata: v6.54.64, preservada sin sobrescritura; KAI v6.152.159 sin cambios.
- GGUF: tamaños oficiales IQ4_NL=32/18 bytes e IQ4_XS=256/136 bytes. Se implementa lectura por bloque y contrato de tipo.
- CPU: descuantización + dot matricial usando la tabla no lineal GGML; admite memoria segmentada, CPU paralelo y fallback.
- CUDA FFM: dos kernels PTX directos para IQ4_NL e IQ4_XS en PhoenixCudaAllQ; selección, copia residente y verificación numérica por tipo mediante el gate existente. Se preservan sin modificación los kernels antiguos.
- No se declara CUDA certificada hasta ejecutar GGUF IQ4 reales sobre NVIDIA y pasar gate numérico CPU/CUDA; no se declara comprobación integral Java25 en este entorno (solo JDK21 disponible).
- Fuente matemática: https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h y https://github.com/ggml-org/ggml/blob/master/src/ggml-quants.c (licencia MIT, atribuir según corresponda).
- QA: nuevo KAIIQ4SelfTest con vectores sintéticos de dos bloques, descuantización, dot, tamaños de tensor y fórmula GGML. Requiere JDK25 para su ejecución; las pruebas reales de CUDA/GGUF y compilación integral quedan pendientes.

---

# v6.54.64 — Video Qwen3-VL y presupuesto de contexto (15-nov-2026)
- Nuevo punto de entrada composeQwen3Video que valida timestamps monótonos y cuadrículas espaciales antes de componer la única secuencia multimodal para CPU/CUDA. Conserva M-RoPE espacial T=1 y timestamps intercalados como texto, sin aplicar escalas temporales especulativas.
- La certificación de equivalencia con el procesador Qwen3-VL y pruebas CPU/CUDA con pesos reales está pendiente.

# KAI-Engine v6.54.63 — interfaz temporal M-RoPE (integración en video pendiente)

**BASE:** KAI-Engine v6.54.62 (sin modificar). **KAI:** v6.152.156 sin cambios.

- Diagnóstico: KAI llama al compositor con cuadrículas espaciales `{nx,ny}`, sin posiciones temporales; por eso no se puede certificar video M-RoPE completo desde Engine solo.
- Añadida una sobrecarga retrocompatible de `KAILlamaEmbeddingComposer.compose(...)` que acepta `mediaTemporalOffsets`: posiciones relativas enteras **en unidades temporales del modelo** suministradas por quien prepara el video. `null` mantiene exactamente la ruta anterior para imágenes.
- `KAIMropeTemporalCoordinates` separa posicionamiento temporal del espacial y protege dimensiones, coordenadas y overflow. El cursor lógico reserva la máxima posición temporal alcanzada.
- Test portátil `KAIMropeTemporalCoordinatesSelfTest` para geometrías, preservación de imagen, desbordamientos y rechazo de coordenadas inválidas.
- `KAIVersion` PATCH/VERSION corregidos a `v6.54.63`.
- **No se ha habilitado temporalidad en video productivo:** el llamador de KAI actualmente no pasa marcas de tiempo al compositor ni la escala temporal que requiere Qwen3-VL; integrarlo sin esa información generaría tiempos inventados. CPU/CUDA comparten los valores de M-RoPE recibidos, pero no se ha probado paridad numérica end-to-end con pesos reales ni video real.
- QA: compilación y ejecución del test puro con JDK disponible, comprobación de integridad ZIP, y preservación de los archivos originales no modificados. Compilación integral con las dependencias del usuario y certificación NVIDIA pendientes.

---

# KAI-Engine v6.54.62 — regresión del fallback residente y guía de certificación

**Base inmediata:** v6.54.61. **Base congelada preservada:** v6.54.58. KAI v6.152.152 sin cambios.

- Nueva prueba CPU portátil `KAIPrefillResidentLifetimePolicySelfTest`: geometrías distintas de FFN/hidden, propiedad del buffer, liberación segura, shape inválido y copia exacta bit a bit en simulación.
- Documento `src/tools/PREFILL-RESIDENT-FALLBACK-v6.54.62-VALIDACION.md` con causa raíz, checklist GraalVM 25/RTX 4060, límites y comparación de referencia sin modificar tolerancias.
- La ejecución física de Qwen3_8B_RL_planner en RTX 4060 sigue pendiente. Este paquete resuelve el uso de buffer liberado en el código, pero no certifica todavía el resultado de inferencia completa.

---

# KAI-Engine v6.54.61 — protección del ciclo de vida del workspace residente

**Base inmediata:** v6.54.60. **Base congelada preservada:** v6.54.58. KAI v6.152.152 sin cambios.

- Impide reciclar el workspace cuando su salida CUDA todavía es la única activación viva. Ante cambio de geometría registra `[KAI-CUDA-PREFILL-WORKSPACE] status=RESIZE_DEFERRED` y deja que el camino existente recupere el host antes de continuar.
- Al sustituir un workspace sin activación viva sincroniza primero el stream; limpia la referencia Java antes de liberar los buffers para evitar reutilización accidental tras errores de asignación.
- Las excepciones del Transformer/Decoder informan además el diagnóstico de recuperación del runtime, sin alterar la ruta de inferencia ni forzar reintentos del LLM.
- La protección se aplica a cualquier geometría batch/hidden/FFN, no solo al modelo de la traza.

---

# KAI-Engine v6.54.60 — recuperación host sin liberar el buffer GPU

**Base inmediata:** v6.54.59. **Base congelada preservada:** v6.54.58. KAI v6.152.152 sin cambios.

- Se elimina el `ensurePrefillLayerWorkspace(batch,hidden,hidden)` durante D2H, que reemplazaba/cerraba un workspace cuya dimensión FFN era distinta del hidden del modelo.
- La activación se descarga desde `ws.output` con propiedad y geometría verificadas, usando `ws.hostOutput` existente; las filas host se validan ANTES de comenzar la transferencia.
- Se documenta el evento `[KAI-CUDA-PREFILL-RECOVERY] status=RECOVERED`. Sin nuevos kernels, cambios de precisión, ni asignación adicional de VRAM para el fallback.
- Se introduce `KAIPrefillResidentLifetimePolicy` sin dependencias CUDA para validar el contrato de transferencia.

---

# KAI-Engine v6.54.59 — diagnóstico explícito del fallback prefill residente

**Base inmediata:** v6.54.58. **Base congelada preservada:** v6.54.58. KAI v6.152.152 sin cambios.

- Mide intentos, éxitos, fallos, bytes y duración de materialización host-boundary, sin modificar ejecución GPU, selección de modelos ni kernels.
- Reemplaza el silencio de `catch(Throwable){return false;}` por un evento `[KAI-CUDA-PREFILL-RECOVERY] status=FAILED`, con la causa y el estado de la activación, su generación y la propiedad del workspace.
- No afirma todavía que la recuperación real GPU→CPU esté corregida; el cambio del ciclo de vida se incorpora en v6.54.60.

---

# KAI-Engine v6.54.58 — certificación FP16 real del primer decode Qwen3 Wide

**Base inmediata:** v6.54.57. **BASE histórica congelada:** v6.54.48. **KAI v6.152.126 sin cambios.**

- Conserva íntegra la selección de prefill CUDA_TEXT_BATCHN independiente del Planner implementada en v6.54.57 y los kernels/formatos CUDA existentes.
- El gate original **GPU vs CPU FP32** se ejecuta y registra sin alterar sus umbrales. Solo si falla, se realiza una segunda certificación sobre **el KV FP16 de GPU real**: CUDA Flash/Split-KV frente a CUDA Matrix, paridad con oráculo CPU FP16 calculado desde los datos de GPU y consistencia completa de K/V frente a host dentro de los límites representacionales FP16.
- La nueva ruta no da un `PASS` por cambiar tolerancias ni por ignorar los datos: exige todas las comprobaciones y deja el host FP32 como autoridad si cualquiera falla. Registros independientes `[KAI-QWEN3-WIDE-FP16-GATE]`, `PASS_FP16_DEVICE_CERTIFIED` y `FAIL_CPU_FALLBACK_LAYER`.
- Un rechazo **numérico** afecta solo a la capa/weights mediante un WeakHashMap de rechazados, preservando CUDA en capas independientes. Un **fallo real del runtime CUDA** sigue desactivando globalmente el contexto compartido con la protección existente.
- Nuevo gate puro `KAIWideAttentionPrecisionGate`, prueba portátil con **28 verificaciones PASS** y `src/tools/WIDE-FP16-DECODE-GATE-v6.54.58-VALIDACION.md`. El host mirror, el fallback y las rutas M-RoPE, MoE y no-Wide permanecen sin modificaciones. No se agregan parámetros RUN.
- **Pendiente:** certificación física con GraalVM Java 25 y RTX 4060; el entorno de elaboración solo permite pruebas CPU aisladas y comprobación estructural/compilación parcial. No declarar el rendimiento real ni la resolución del fallo como validada todavía.
- **SOLO-CAMBIOS** acumulativo desde v6.54.48, raíz `src/`, README histórico incluido.

---

# KAI-Engine v6.54.57 — habilitación genérica del prefill CUDA Wide (sin gate de Planner)

**Base inmediata:** v6.54.56. **BASE histórica congelada:** v6.54.48. **KAI v6.152.126 sin cambios.**

- Se elimina **únicamente** la dependencia de `KAIPlannerPrefillCancel.active()` en la elección de Attention prefill de Qwen3 Wide; LLM/Multimodal, Planner y otros invocadores ahora comparten la misma selección basada en geometría dense Wide, RoPE textual, CUDA Stage2 certificado y condiciones de bloqueo existentes.
- `KAIWideTextPrefillPolicy` concentra el control histórico `kai.qwen3.wide.plannerCudaPrefill.enabled` (mismo nombre, default `true` y semántica de desactivación global para Wide) y respeta estrictamente `kai.qwen3.wide.cudaAttention.disabled` después de un rechazo. No se añaden parámetros obligatorios de RUN.
- El prefill de cabezas anchas **continúa manteniendo el KV host** para recuperación en CPU; la cancelación real del Planner, M-RoPE, MoE, geometrías convencionales, atención de decode, RoPE, kernel PTX, FP16 y gates numéricos no cambian. El defecto separado de FIRST_USE_GATE en decode largo no se declara solucionado.
- Nuevo `KAIWideTextPrefillPolicySelfTest` portable: 8 escenarios PASS. `src/tools/WIDE-TEXT-PREFILL-v6.54.57-VALIDACION.md` documenta A/B direct/Planner y reversión con el parámetro heredado.
- **SOLO-CAMBIOS acumulativo** respecto de la BASE v6.54.48, con raíz `src/` y el presente historial. Sin certificación nativa RTX/GraalVM 25 en el entorno de elaboración; verificar antes de promocionar a BASE.

---

# KAI-Engine v6.54.56 — instrumentación del gate Qwen3 Wide CUDA (experimental)

**Base directa:** v6.54.55. **BASE histórica preservada:** v6.54.48. **Referencia físicamente funcional:** v6.54.54. **KAI v6.152.126 sin cambios.**

- Nueva instrumentación **solo de diagnóstico, desactivada por defecto**: `-Dkai.qwen3.wide.trace.enabled=true`; por defecto se observa la **capa 6**, `-Dkai.qwen3.wide.trace.layer=6`, y se permite `=-1` para todas las capas. No altera pesos, RoPE, Attention, KV, tolerancias, certificación ni decisión de fallback.
- En el prefill textual BatchN se comparan **K rotada y V del espejo host contra referencia CPU** para el primer, central y último token. Se registra ubicación de error por cabeza y dimensión, máximos, RMS y conteo de discrepancias.
- Antes del primer decode de cabezas anchas, se registra si el KV GPU se reutilizó o se reconstruyó desde el host; después se comparan muestras de **K/V históricos GPU (incluido FP16 desempaquetado)** contra el espejo host, con índices 0, medio y último, y cabezas 0, central y última. También se comprueban **Q/K rotadas en CUDA** contra la misma RoPE CPU usada por el gate. Las lecturas adicionales solo se ejecutan cuando el diagnóstico está activado para esa capa.
- Se amplía la salida de **FIRST_USE_GATE** con métricas de la diferencia GPU vs CPU y comparación de K actual. Se conserva `FAIL_CPU_FALLBACK` y la propiedad global `kai.qwen3.wide.cudaAttention.disabled`, sin cambiar ni esconder el comportamiento en esta entrega.
- Nueva suite portable `KAIQwen3WideCudaTraceSelfTest`, además de `src/tools/WIDE-CUDA-TRACE-v6.54.56-VALIDACION.md`. Las pruebas CPU no sustituyen la compilación Java 25 ni la ejecución física en NVIDIA.
- **Esta versión sirve para encontrar la causa**, no corrige aún la diferencia numérica. No habilitar en producción hasta revisar sus resultados; con instrumentación desactivada el flujo existente permanece sin cambios algorítmicos.
- `SOLO-CAMBIOS` permanece **acumulativo desde v6.54.48**, con raíz `src/` e historial completo.

---

# KAI-Engine v6.54.55 — prefill de texto Stage2 por microbatches CUDA (experimental)

**Base directa:** v6.54.54. **BASE anterior preservada:** v6.54.48. KAI v6.152.126 **intacto**. No se modifica ninguna versión BASE ni el motor de Whisper/ANPR.

- Nueva ruta opt-in (`-Dkai.cuda.prefill.textGqa.batch.enabled=true`) para prefill **textual** que ya pasa el gate CUDA Stage2: transmite Q/K/V preparados una vez, agrupa RoPE y GQA causal en microbatches, mantiene los buffers de atención en VRAM hasta la proyección posterior. Respeta `w.ropeNeox()` en RoPE estándar y no toca M-RoPE visual. Por defecto permanece desactivada y conserva la ruta token-a-token ya validada.
- Primera ejecución con **certificación CPU vs GPU del primer y último token** (incluida la salida de GQA y K rotada), con tolerancias F32/FP16 preexistentes; en rechazo conserva arrays originales de Q/K/V en host y vuelve a Stage2 token-a-token. Para cabezas anchas conserva el KV host necesario en CPU decode. La ruta Matrix/Flash/Split-KV de v6.54.54 no se modifica.
- Nuevos `KAICudaTextBatchRopePlan` y `KAICudaTextBatchRopePlanSelfTest`: **2.887 comprobaciones PASS** en OpenJDK 21 (geometría, RoPE normal/NeoX, offsets, dimensiones parciales). **No son pruebas físicas CUDA.** Se adjunta `src/tools/TEXT-PREFILL-BATCH-v6.54.55-VALIDACION.md` y un comparador PowerShell de logs A/B.
- Contraste de compilación Java 21: primeras 400 incidencias preexistentes idénticas al v6.54.54 por APIs/dependencias Java 25; **compilación Java 25 y certificación NVIDIA en RTX 4060 pendientes**. No se afirma mejora física ni se declara BASE nueva.
- **Alcance pendiente:** Full GPU Decoder extremo a extremo, fusiones nuevas de kernels, Tensor Cores, Paged KV Cache, Continuous Batching y Speculative Decoding. Son desarrollos posteriores, no parte de esta corrección puntual. El ZIP solo cambios es **acumulativo respecto de v6.54.48**, con raíz `src/` e historial completo.

---

# KAI-Engine v6.54.54 — Split-KV Flash-Decoding y selección de Attention por fase

**Base directa:** v6.54.53; BASE histórica v6.54.48 preservada. KAI v6.152.126 **sin cambios**. Versión **experimental pendiente de JIT/PTX y benchmarks RTX 4060**.

- Nuevo módulo PTX opcional `PhoenixCudaFlashSplitKv` (2 kernels: parciales KV en 2/4/8 particiones y reducción log-sum-exp), con dimensionamiento seguro `PhoenixCudaSplitKvSizing`. Conserva Q F32, KV FP16 head-major, headDim 128, GQA y RoPE/M-RoPE anterior; trabaja sólo en decode largo (desde posición 1023).
- `KAICudaAttentionGqaRuntime` certifica **separadamente** Flash warp para prefill, Flash warp para decode y Split-KV para decode. No obliga a Flash a ganar en ambas fases: puede seleccionar Flash **únicamente en prefill** y utilizar Matrix en decode. El umbral de promoción sigue siendo 0,95 por mediana A/B real y tolerancia absoluta máxima 0,003 frente a oráculo/matriz. Split-KV sólo se usa si supera Matrix y Flash warp en ese escenario de decode.
- La modalidad se fija al crear el estado GPU. `State` reserva score/probabilidades para fallback Matrix cuando decode es Matrix o Split-KV (contexto corto); el workspace de prefill omite scores si prefill Flash está certificado. La representación/copia de KV, la ruta F32, la atención matricial y el mecanismo de replay no cambian.
- Nuevas pruebas `KAICudaFlashSplitKvMathSelfTest` (**30 PASS CPU**) y `KAICudaFlashSplitKvGpuProbe` (pendiente ejecución en RTX 4060), herramienta `src/tools/validate_flash_v6.54.54.ps1` y manual `src/tools/FLASH-v6.54.54-VALIDACION.md`. Las suites previas seleccionadas sumaron **121 casos PASS**, total **151 CPU PASS** con las nuevas pruebas. No se ejecutó inferencia NVIDIA real en el entorno de creación.
- Compilación de contraste con JDK 21: los mismos **203 errores preexistentes** al compilar el runtime, por incompatibilidades FFM/JDK 25; el módulo nuevo fue compilado con clases de prueba simuladas para verificar su sintaxis, **no** para validar CUDA real. No prometer selección Flash ni ganancias de latencia antes de medir en RTX 4060.
- `src/README.md` incluye historial acumulativo. ZIP solo cambios acumulativo desde v6.54.48; no tocar ni sobrescribir ninguna BASE.

---

# KAI-Engine v6.54.53 — Iteración 5/5: validación de integración y regresión Flash

**BASE oficial original (congelada): KAI-Engine v6.54.48.** Base inmediata de implementación: v6.54.52. **KAI v6.152.126 no se modifica.** Entrega incremental acumulativa con árbol `src/` y `src/README.md`.

- Se agregan fixtures deterministas y un test CPU (`KAICudaFlashSequenceFixtures` + `KAICudaFlashSequenceSelfTest`): **42 verificaciones** del contrato causal KV FP16, prefill en múltiples microbatches, continuaciones decode, geometrías GQA y fallback. Escenarios: `TEXT`, `IMAGE_TOKENS_SYNTHETIC` y `VIDEO_FRAMES_SYNTHETIC`. **Los dos últimos NO procesan imágenes ni video reales**.
- `KAICudaFlashSequenceGpuProbe` (opt-in): test CUDA físico de **23 segmentos** sobre los mismos KV de cada secuencia. Compara salida Flash vs matriz FP16 y oráculo CPU, con tolerancia máxima absoluta 0,003; reporta memoria GPU antes/después sin suponer asignación exacta del driver. Requiere CUDA físico y `-Dkai.cuda.flash.sequenceProbe.enabled=true`.
- `KAISharedLlamaFlashE2eProbe`: smoke de generación **de texto real** usando un GGUF aportado por el usuario. Instrumenta selección/fallback del gate y tiempo de ejecución. Requiere comparar dos JVM nuevas (Flash off/on); no presupone paridad literal de texto muestreado.
- `src/tools/validate_flash_v6.54.53.ps1` orquesta la batería portable, pruebas físicas opcionales y smoke GGUF opcional, genera logs por prueba y `flash53-report.json` sin afirmar que escenarios omitidos estén certificados.
- `src/tools/FLASH-v6.54.53-VALIDACION.md` documenta la verificación **manual pendiente** con Qwen3-VL + MMProj (imagen y video reales, IM-RoPE, VRAM, decode y calidad de resultados), además de pruebas A/B y observabilidad.
- **Runtime productivo y PTX de v6.54.52 no modificados.** Flash sigue desactivado por defecto; no se retira el gate ni el fallback. No hay certificación nativa GPU disponible en el entorno de elaboración, ni métricas reales de RTX 4060. **No declarar v6.54.53 apta para producción hasta completar la matriz de pruebas en el equipo objetivo.**
- Compilación CPU aislada de los nuevos fixtures/tests ejecutada con JDK 21. Requiere Java 25 para compilar y ejecutar el producto real con FFM/CUDA; comparativa de errores de compilación de proyecto realizada con versión de JDK disponible según registro de entrega.

---

# KAI-Engine v6.54.52 — Iteración 4/4: VRAM, métricas y A/B conservador para Flash GQA

**Base inmediata:** v6.54.51. **BASE original congelada:** v6.54.48. **KAI v6.152.126 no se modifica.**

- Con **Flash aprobado y seleccionado para un contexto GPU-primary FP16**, `State` omite las matrices temporales de scores y probabilidades de decode, y `MropePrefillBatchWorkspace` omite las matrices temporales de microbatch; no modifica los buffers de Q, K, V, M-RoPE ni la salida. Con matriz/F32 se conserva la reserva anterior.
- El workspace se reconstruye si cambia la modalidad Flash/matricial (no se comparten buffers incompatibles) y los estados no cambian de modalidad durante su vida útil. El cálculo de ahorro de workspace está disponible en `KAICudaFlashPolicy.savedScoreWorkspaceBytes`; es estimación de buffers, no ahorro total de VRAM del driver.
- La certificación GPU ejecutada **antes de seleccionar** compara la referencia causal FP16 y la matriz con el nuevo Flash en cuatro geometrías; benchmark A/B alternado y calentado usa medianas de 7 muestras de prefill **y** decode. El peor ratio debe cumplir `maxRatio` (default 0.95). Mensajes: `[KAI-CUDA-FLASH]`, `[KAI-CUDA-FLASH-AB]`, y contadores `kai.cuda.flash.launches`, `rejections`.
- Opt-in: `-Dkai.cuda.flash.enabled=true`. **Por defecto desactivado.** Reversión: `-Dkai.cuda.flash.enabled=false` al iniciar nueva sesión. Un fallo de PTX/número/rendimiento antes de seleccionar conserva el camino matricial. Fallo CUDA durante una sesión ya seleccionada fuerza el mecanismo existente de recuperación (sin reinterpretar KV).
- Prueba física manual: `cl.mc3d.kai.llama.KAICudaFlashWarpProbe` con `-Dkai.cuda.flash.probe.enabled=true`, sobre Windows/GraalVM Java 25/RTX 4060, además de prefill real Qwen3-VL, continuación de decode, VRAM y comparación de tokens/s. No se declara certificación real de CUDA, PTX, ni mejoras de rendimiento en este entorno Linux sin NVIDIA.
- Pruebas CPU en OpenJDK 21: `KAICudaFlashPolicySelfTest` (16 PASS), `KAICudaFlashWarpMathSelfTest` (14 PASS), `KAICudaAttentionReferenceSelfTest` (14 PASS), `KAICudaFp16BatchSizingSelfTest` (10 PASS) y `KAICudaFp16KvPolicySelfTest` (15 PASS). La compilación contrastada de fuentes con Java 21 registra 203 errores conocidos **iguales a v6.54.48**, por APIs Java 25/FFM y dependencias: el producto debe compilarse con su configuración Java 25 real.
- **SOLO-CAMBIOS acumulativo respecto de v6.54.48**, contiene únicamente clases nuevas/modificadas, `KAIVersion` y `src/README.md` con historial completo.

---

# KAI-Engine v6.54.51 — Iteración 3/4: integración reversible en atención CUDA

**Base inmediata:** v6.54.50. KAI v6.152.126 no se modifica.

- `KAICudaAttentionGqaRuntime` solo intenta seleccionar Flash al crear un **estado nuevo de KV GPU-primary FP16**, nunca durante una sesión ya iniciada; conserva compatibilidad Qwen3-VL, IM-RoPE, decode, prefill residente/host y misma representación K/V.
- Activación **explícita**: `-Dkai.cuda.flash.enabled=true`. Por defecto queda en `false` y se utiliza la ruta preexistente. El nuevo módulo se carga por separado y una prueba GPU interna debe pasar cuatro geometrías de paridad (< = 0.003 absoluto frente a oráculo FP16 y matriz) y dos perfiles A/B (prefill de 16 tokens y decode con contexto de 1.536 posiciones).
- Solo se selecciona Flash si su mediana es como máximo 0,95× la matricial en **ambos** perfiles (modificable con `-Dkai.cuda.flash.maxRatio=0.95`, rango 0.10–1.00). Si falla el gate PTX, precisión o rendimiento, `kai.cuda.flash.disabled=true` y la ruta matricial FP16 permanece operativa para estados nuevos.
- Fallos después de seleccionar Flash no se reintentan sobre un estado KV parcialmente comprometido: delegan al mecanismo de recuperación del runtime. No se cambia a F32 ni se altera KV sin replay autorizado.
- En v6.54.51 los buffers matriciales se siguen reservando aunque Flash sea elegido; la reducción de memoria se implementa en la siguiente iteración.
- `KAIVersion`: v6.54.51; **SOLO-CAMBIOS acumulativo respecto de v6.54.48.**

---

# KAI-Engine v6.54.50 — Iteración 2/4: kernel Flash GQA warp FP16 independiente

**Base inmediata:** v6.54.49. KAI v6.152.126 intacto. No se altera aún el runtime productivo.

- `PhoenixCudaFlashWarp` introduce un **segundo módulo PTX CUDA opt-in** con kernel `kai_f16_flash_gqa_warp`. Un warp por cabeza/consulta procesa cuatro componentes de `headDim=128` por hilo. Emplea `shfl.sync.bfly` sin barreras CTA, online softmax y acumulación FP32; KV FP16 head-major y Q/salida FP32. Mantiene máscara causal y GQA, acepta Q/K ya rotados mediante M-RoPE.
- El PTX original y los kernels matriciales de `PhoenixCudaFp16KvExperimental` no se modifican; el nuevo módulo puede fallar o descargarse sin impedir cargar el FP16 existente.
- `KAICudaFlashWarpProbe`: certificación independiente de varios escenarios causal/pre-fill/decode contra CPU FP16 y matriz, más A/B con medianas, diferencias y VRAM. Ejecutar manualmente con `-Dkai.cuda.flash.probe.enabled=true` en RTX/NVIDIA.
- `KAICudaFlashWarpMathSelfTest` verifica en CPU la distribución de cuatro componentes por hilo, reducciones warp, máscaras, GQA, y softmax incluso con logits altos; `KAICudaFlashPolicySelfTest` verifica elegibilidad, opt-in, límites y cálculo de memoria. **Son pruebas de matemática, NO JIT/PTX real**.
- No se incluyen Tensor Cores ni se promete rendimiento superior. **SOLO-CAMBIOS acumulativo respecto de v6.54.48.**

---

# KAI-Engine v6.54.49 — Iteración 1/4: certificación independiente del Flash escalar existente

**BASE íntegra:** v6.54.48. KAI v6.152.126 no se modifica. Ruta productiva CUDA, FP16 KV y atención matricial conservadas.

- `KAICudaFlashBaselineProbe` (nuevo, solo pruebas): sobre una misma caché FP16 contrasta el Flash escalar original `kai_f16_flash_gqa` con `matrixCausalGqa` y con el oráculo causal FP16 de CPU. Incluye inicio cero, continuación en posición distinta de cero, decode y microbatch.
- Alterna orden de mediciones tras calentamiento y registra mediana (7 muestras), error absoluto, tamaños de workspace de scores/probabilidades y mediciones de memoria libre del driver. No se infieren mejoras ni se promociona Flash.
- Activación exclusivamente manual en Windows + Java 25 + CUDA: `-Dkai.cuda.flash.baselineProbe.enabled=true` al ejecutar `cl.mc3d.kai.llama.KAICudaFlashBaselineProbe`. Sin GPU no se ha ejecutado este probe.
- `KAIVersion`: v6.54.49. **SOLO-CAMBIOS acumulativo respecto de v6.54.48**, árbol `src/`, `src/README.md` con historial retenido.

---

# KAI-Engine v6.54.48 — Integración controlada de KV FP16 CUDA para prefill multimodal y decode

**BASE preservada:** v6.54.47. KAI v6.152.117 queda sin modificaciones. Se entrega un único ZIP completo con `src/` e historial acumulativo.

## Alcance puntual

- `KAICudaAttentionGqaRuntime`: integración de los kernels FP16 CUDA previamente experimentales (v6.54.43–45) como ruta opcional de KV GPU-primary de Qwen3-VL. El modo se selecciona **al crear el primer estado de prefill BatchN**; no se convierte arbitrariamente a mitad de una sesión. La selección exige GPU primaria, sin espejo host solicitado, `headDim=128`, GQA entero y grid de prefill habilitado.
- **Certificación física automática al primer uso:** se abre el módulo PTX lateral y se comprueba sobre el mismo contexto CUDA la carga de K/V F32→FP16 y la atención causal matricial, usando la referencia numérica FP16 de CPU. Comprueba prefijo BatchN y continuación con token individual a posiciones no cero; rechaza valores no finitos y discrepancia absoluta mayor a 0,003. Mide además en CUDA una microbatch causal de 16 tokens y 32/8 cabezas contra la misma operación F32: rechaza retrocesos superiores a 3× (criterio conservador para escenarios de presión de VRAM; no asegura velocidad superior en videos largos). Solo un resultado PASS permite crear estados FP16. Una falla de carga/sonda conserva la ruta F32 sin adjudicarle precisión no comprobada.
- **KV exclusivo en VRAM:** al habilitar FP16 los buffers K y V por capa se reservan de 16 bits en lugar de reservar además otra copia F32. El workspace de activaciones, las consultas Q y la salida siguen en F32. `kvBytes`, liberación y copia D2D en crecimiento usan el tamaño real del elemento. La reconstrucción desde un espejo host disponible convierte explícitamente F32→FP16, nunca copia los bits F32 a un buffer FP16.
- **Prefill y decode:** la misma ruta de K/V FP16 atiende al prefill residente y host IM-RoPE por microbatches, y continúa en decode residente, lógico M-RoPE y host. Q/K conservan el RoPE existente antes del append. Se reutiliza el kernel matricial QK/softmax/PV ya implementado, con acumulación y resultados F32. El kernel Flash FP16 escalar continúa experimental; **no se afirma que sea más rápido**. F32 existente se conserva como fallback previo a la selección.
- **Tolerancias:** el gate del primer lote que compara contra la formulación F32 permite error absoluto de 0,006 para KV FP16 (frente al umbral F32 previo de 0,0005); no cambia la tolerancia F32. No hay degradación silenciosa a una representación distinta dentro de un estado ya elegido.
- **Selector y tests nuevos:** `KAICudaFp16KvPolicy` y `KAICudaFp16KvPolicySelfTest` verifican elegibilidad, opt-out, geometría, overflow y dimensiones. `PhoenixCudaFp16KvExperimental` solo actualiza el comentario del kernel matricial para reflejar su uso condicionado; PTX y kernels de producción F32 no cambian. `KAIVersion` fija `v6.54.48`.

## Ahorro de memoria previsto

En Qwen3-VL (36 capas, 8 cabezas KV, dimensión 128 y capacidad efectiva 4.992):

| Reserva K+V | F32 | FP16 |
|---|---:|---:|
| Por capa | 39 MiB | 19,5 MiB |
| 36 capas | 1.404 MiB | 702 MiB |

La estimación conservadora de admisión del contexto sigue siendo la de F32 **hasta certificar físicamente FP16**. Los 702 MiB son ahorro nominal en K/V, no una garantía de memoria libre del driver ni de completar 12 fotogramas; otras reservas de pesos y trabajo también influyen.

## Controles y diagnóstico

- Automático con `-Dkai.cuda.kv.fp16.enabled=true` (predeterminado). `-Dkai.cuda.kv.fp16.enabled=false` fuerza F32 sin modificar la BASE.
- Buscar `[KAI-CUDA-KV-FP16] stage=CERTIFY result=PASS` seguido de `stage=SELECTED` por capa y `kvMiB=19.50`. Si la certificación falla se registra `result=REJECT fallback=F32`; **no** interpretar `provider=GROWABLE_OFFHEAP_F32` como formato del KV GPU: dicho provider es el espejo host recuperable, que sigue siendo F32.
- Los antiguos probes CUDA continúan disponibles: `KAICudaFp16KvProbe` y `KAICudaFp16BatchAblationProbe` con sus flags explícitos; sirven para validar A/B en hardware.

## Validación y límites

- Pruebas CPU: `KAICudaFp16KvPolicySelfTest` 15 casos PASS; `KAICudaAttentionReferenceSelfTest` 14 PASS; `KAICudaFp16BatchSizingSelfTest` 10 PASS.
- Compilación de contraste con JDK 21: misma lista de 203 errores en la BASE v6.54.47 y v6.54.48, debidos a API FFM de Java 25/vector y dependencias del entorno; **ningún error nuevo** relativo a la integración. La compilación integral y el gate CUDA físico **no se han ejecutado** en Windows/GraalVM 25/RTX 4060.
- No declarar certificación de rendimiento ni superioridad del prefill FP16 hasta medir la prueba de 12 fotogramas en GPU. Este cambio no modifica el presupuesto adaptativo de imágenes de KAI.

---

# KAI-Engine v6.54.47 — decodificación nativa de audio en videos con Windows Media Foundation

**Base de partida intacta:** KAI-Engine v6.54.46 (`KAI-Engine(9).zip`). Se entrega un único ZIP completo del proyecto con su `src/README.md` y el historial anterior conservado. Los cambios de Engine no afectan el pipeline CUDA, cuantización, MMProj, Whisper ni inferencia LLM.

## Iteración 1 — Audio Windows Media Foundation vía FFM

- `src/cl/mc3d/kai/video/KAIMediaFoundationAudioDecoder.java` (nuevo): abre el primer stream de audio con `IMFSourceReader` (índice `MF_SOURCE_READER_FIRST_AUDIO_STREAM`, `0xFFFFFFFD`), solicita salida PCM, detecta ausencia de pista mediante `MF_E_INVALIDSTREAMNUMBER` y diferencia esta condición de errores de códec o lectura. Procesa paquetes PCM16 con PTS original de 100 ns y límites de tamaño, verifica cambios de formato y libera objetos COM, Media Foundation y arenas FFM.
- `src/cl/mc3d/kai/video/KAIPcm16WavWriter.java` (nuevo): escritor streaming PCM16 WAV de 16 kHz, conserva mono/estéreo según origen, remuestrea linealmente 16/44,1/48 kHz y otras frecuencias admitidas, representa huecos PTS auténticos con silencio, procesa multicanal mediante downmix experimental sin inferir identidades de voz y limita tamaño RIFF a 4 GiB. El WAV comienza en la primera muestra real y retorna `audioStartUs` y `videoStartUs` para alinear el timeline con el video.
- `KAIWindowsMediaFoundationDecoder`: **solo** se amplía la visibilidad interna de los helpers FFM ya existentes (`utf16`/`NativeApi`) para reutilizar las llamadas y símbolos nativos, sin cambiar la ruta funcional de fotogramas RGB32.
- `KAIVersion`: `v6.54.47`; número `PATCH=47`, consistente con la versión publicada.
- Pruebas nuevas: `KAIPcm16WavWriterSelfTest` (RIFF, rangos de frecuencia, canales, huecos y entradas inválidas), `KAIMediaFoundationAudioSmokeTest` (video MP4 real, WAV y PTS, para ejecutar en Windows 11 con Java 25 y `--enable-native-access=ALL-UNNAMED`).

**Validación realizada:** compilación aislada de las clases del decodificador con Java 21 preview/FFM como control de sintaxis (el producto exige Java 25); pruebas independientes de WAV ejecutadas y aprobadas con OpenJDK 21 en Linux. **Pendiente:** validar carga de DLL, codec AAC y PTS reales con Windows Media Foundation y GraalVM Java 25. No se afirma certificación nativa en Windows a partir de pruebas Linux.

**Restricción conocida:** el downmix de más de dos canales es genérico, sin mapa espacial; PCM16 estéreo original se conserva para el módulo experimental de diarización. Si el códec no es compatible con Media Foundation, se informa error explícito, no se declara silencio.

---

# KAI-Engine v6.54.46 — liberación de caché visual antes de prefill multimodal

**BASE congelada:** KAI-Engine v6.54.41. **Base inmediata experimental:** v6.54.45. KAI v6.152.95 no se modifica. ZIP SOLO-CAMBIOS acumulativo desde 6.54.41.

- **Causa observada:** durante el prefill de 2.334 posiciones/36 capas, la VRAM libre cae a 0 MiB a partir de la capa 26 y `ensureState()` deja de ser estable. En el mismo log la caché CUDA visual retenía 33 pesos y **357.924.480 bytes** (~341 MiB); un workspace visual permanecía reservado. No se supone que toda la degradación provenga exclusivamente de esa memoria.
- **Liberación conservadora:** después de construir los embeddings visuales, pero antes de iniciar el prefill de Qwen3-VL, `KAILlamaDecoder.forwardBatch` reconoce una tarea multimodal larga con M-RoPE y KV GPU-primary, y `KAICudaQ4KRuntime` drena el stream CUDA antes de cerrar **solo** los pesos F32 de la caché visual y el workspace del vision block. Los datos se pueden volver a cargar para otra tarea de visión. El procedimiento usa la exclusión mutua ya empleada por el runtime visual y publica `[KAI-CUDA-PREFILL-VISION-RELEASE]` con bytes contados; no se promete exactamente la misma variación de VRAM del driver.
- **Aislamiento:** no cambia el cálculo de embeddings, Q4_K/Q6_K, prefill/attention F32, memoria KV, resultado de Qwen3-VL, CPU fallback, M-RoPE, MMProj ni lógica de Task Builder. No se tocan `KAICudaAttentionGqaRuntime` ni `PhoenixCudaFp16KvExperimental`. Las versiones BASE son inmutables.
- **Control:** `-Dkai.cuda.prefill.visionCacheRelease.enabled=false` restaura el comportamiento de v6.54.45. Por defecto se aplica solo cuando hay posiciones M-RoPE, más de 15 capas, KV GPU-primary y al menos 256 posiciones. El límite se controla mediante `-Dkai.cuda.prefill.visionCacheRelease.minTokens=256` (acotado 1..8192).
- **Pruebas:** `KAICudaVisionPrefillBoundarySelfTest` contiene 10 casos sin GPU para el enrutamiento, incluido opt-out y exclusión de texto/CPU. **Pendiente validación física en Windows 11 + Java 25 + RTX 4060:** comprobar línea de liberación antes de `[KAI-PREFILL] stage=BEGIN`, cantidad de VRAM liberada, equivalencia de respuestas, posibles recargas de visión y tiempo por capa. Los kernels FP16 experimentales de v6.54.43–45 siguen sin integrarse en producción porque no hay certificación real de PTX en esta máquina.

---

# KAI-Engine v6.54.45 — prefill FP16 matricial y comparación A/B de kernels

**BASE congelada:** v6.54.41. Iteración 4 de 6: alternativa de prefill matricial en FP16 y banco de comparación A/B.

**Entrega de parches:** `KAI-Engine-v6.54.45-SOLO-CAMBIOS.zip` es **acumulativo respecto de la BASE v6.54.41**, no un parche aplicable solo sobre v6.54.44. Aplicar únicamente sobre la BASE coherente y conservarla sin sobrescribir. El ZIP completo contiene las 4 iteraciones.

**Pruebas:** en Java 25, ejecutar `KAICudaAttentionReferenceSelfTest` y `KAICudaFp16BatchSizingSelfTest`. En el equipo NVIDIA, activar los *main* independientes `KAICudaFp16KvProbe` (`-Dkai.cuda.fp16Kv.probe.enabled=true`) y `KAICudaFp16BatchAblationProbe` (`-Dkai.cuda.fp16Batch.probe.enabled=true`). No activar automáticamente los kernels del motor productivo; la validación CUDA/PTX no se pudo realizar en el entorno Linux sin GPU.

- Sidecar experimental agrega `kai_attention_qk_gqa_prefill_f16`, `kai_softmax_rows_causal_fp16cache` y `kai_attention_v_gqa_prefill_f16`: pipeline por microbatch QK/GQA, softmax causal y P·V en CUDA con **KV FP16 real**. Los kernels QK/V parten de las geometrías existentes F32, preservan M-RoPE ya aplicado y la causalidad.
- La ruta matricial es independiente de Flash Attention FP16: permite medir ambas sobre el mismo KV, con referencia causal F32 y rechazo por `NaN` o error absoluto >0,003.
- `KAICudaFp16BatchSizing`: limita estrictamente el presupuesto de dos matrices de scores/probabilidades, calcula una microbatch potencia de dos con 10 casos de regresión; no modifica la elección del motor productivo.
- `KAICudaFp16BatchAblationProbe`: ejecución CUDA A/B **opt-in**, activable con `-Dkai.cuda.fp16Batch.probe.enabled=true`, reporta milisegundos y VRAM. Una prueba física necesita RTX 4060 + GraalVM 25 y solo debe ejecutarse fuera del contexto de producción.
- **No** se usan tensor cores ni cuBLAS; se trata de una variante matricial F16 de los kernels CUDA existentes. No debe asumirse velocidad superior. La selección automática y promoción son tareas de iteraciones 5 y 6, no realizadas aquí.
- `KAICudaAttentionGqaRuntime`, buffers F32 de producción, Task Builder y KAI v6.152.95 permanecen sin cambios. La BASE v6.54.41 no se sobrescribe.


---

# KAI-Engine v6.54.44 — Flash Attention FP16 experimental con GQA causal

**BASE congelada:** v6.54.41. Iteración 3 de 6: Flash Attention FP16 experimental con Qwen3-VL GQA/M-RoPE ya aplicado a las entradas.

- Kernel PTX `kai_f16_flash_gqa`: causal GQA, FP16 K/V head-major, Q y salida FP32, online softmax y acumulación FP32. Fusiona QK + normalización + P·V, **sin** reservar matrices de scores/probabilidades de tamaño lote × cabezas × contexto.
- Garantiza máscara causal y mapeo de cabezas GQA; trabaja sobre Q/K ya rotados por M-RoPE existente sin reinterpretar sus posiciones. Geometría acotada experimentalmente a `headDim=128` y GPU compatible con `.target sm_70`.
- Probe opt-in compara el resultado con la referencia causal FP32, rechaza resultados no finitos o error absoluto >0,003 y conserva el camino F32 estable sin modificación.
- Este kernel usa reducciones escalares en GPU; **NO** se promociona como Flash Attention de Tensor Cores ni se afirma velocidad superior. La selección y certificación final quedan en iteraciones posteriores.
- Ninguna modificación de estados productivos `KAICudaAttentionGqaRuntime`, núcleos históricos F32, MMProj, Task Builder ni decodificación.


---

# KAI-Engine v6.54.43 — KV FP16 experimental independiente en CUDA Driver

**BASE congelada:** v6.54.41. Iteración 2 de 6: memoria KV FP16 real en GPU, como ruta lateral experimental desactivada por defecto.

- `PhoenixCudaFp16KvExperimental`: PTX independiente `.target sm_70` cargado **solo al llamarlo**, tres kernels para F32→F16, F16→F32 y append KV `[batch][heads][dim]` → `[heads][capacity][dim]` en memoria CUDA de 16 bits; nunca se incorpora al módulo estable F32.
- `KAICudaFp16KvCacheExperimental`: propietario de KV FP16 en device con crecimiento de capacidad que preserva el prefijo por cabeza mediante D2D, sincroniza antes de liberar buffers antiguos y no comparte el `State` F32.
- `KAICudaFp16KvProbe`: prueba real opt-in `-Dkai.cuda.fp16Kv.probe.enabled=true`; compara contra redondeo FP16 de Java y verifica capacidad. Sin driver CUDA no se ejecuta.
- Solo dos funciones nuevas de asignación en bytes, acceso al contexto compartido y copia D2D en bytes en `PhoenixCudaF32Primitives`, sin alterar el PTX ni la ruta de inferencia productiva.
- **Pendiente:** certificación real con CUDA Driver y GraalVM 25; **no activado** como KV de inferencia completa hasta verificar compatibilidad numérica y fallback.


---

# KAI-Engine v6.54.42 — referencia causal FP32/FP16 y pruebas reversibles

**BASE congelada:** v6.54.41. Iteración 1 de 6: línea de referencia y pruebas numéricas. La ruta GPU/CPU productiva sigue intacta.

- Nueva referencia causal FP32 con softmax estable y versión FP16 de softmax online por consulta/cabeza; preserva el layout `[kvHead][capacity][headDim]` y el agrupamiento GQA.
- Casos deterministas para tamaños de cabezas, lote, offset de KV y validación de geometría; ejecución sin CUDA para reproducibilidad.
- Los datos observados en Windows (prefill 113,95 y 188,49 s en dos ejecuciones de v6.54.41; VRAM libre reportada 0) son **referencias externas**, no benchmarks ejecutados por este parche.
- Sin cambios de kernels, política de memoria, inference routing, contextos, GUI ni Task Builder. Ninguna ruta experimental se habilita.


---

# KAI-Engine v6.54.41 — CUDA Qwen3-VL prefill: medición y residencia compacta

**Base íntegra:** KAI-Engine v6.54.40, sin tocar KAI v6.152.95 ni Media Foundation.
**Contexto de prueba observado (v6.54.40):** Qwen3-VL 8B Q4_K_M, 6 fotogramas, 2.322 posiciones, prefill 366,9 s; caída abrupta a partir de la capa 22. La causa exacta de la espera no está certificada. Las medidas nuevas permiten separar memoria, preparación y ejecución.

- **Iteración 1 — Instrumentación:** registro `[KAI-CUDA-PREFILL-PREP]` por capa con `stateMs`, `restoreMs`, `workspaceMs`, `kvCapacity`, `kvMiB`, `workspaceMiB`, VRAM libre antes/después desde el **mismo contexto CUDA**, y `[KAI-CUDA-PREFILL-EXEC]` con tiempo total de ejecución y VRAM posterior. Contadores acumulados publicados en `kai.cuda.prefill.vram.{state,restore,workspace,execution}.ms`. Las métricas son de tiempo de pared, no deben interpretarse como tiempos de kernels CUDA. No se crea un contexto de diagnóstico separado. Desactivable con `-Dkai.cuda.prefill.vram.trace=false`.
- **Iteración 2 — Memoria:** los KV de prefill GPU-primary largos ya no crecen forzosamente a la siguiente potencia de 2. Capacidad = menor entre capacidad heredada y `align64(needed + decodeHeadroom)`, defecto 256 posiciones (2.322 -> 2.624 en vez de 4.096). Las rutas CPU, prefill corto y fallback heredadas conservan su comportamiento. El primer crecimiento tras una capacidad compacta usa incremento moderado en lugar de duplicarla. Se conservan copia exacta K/V, validaciones, host mirror y manejo de estado. Desactivable con `-Dkai.cuda.prefill.kv.compact.enabled=false`; margen configurable y limitado con `-Dkai.cuda.prefill.kv.decodeHeadroom=256`.
- **Iteración 3 — Workspace/residencia:** el prefill QKV ya residente no reserva duplicados `qUpload/kUpload/vUpload` de CUDA, usados únicamente por la ruta host. Si se cambia a la ruta host, el workspace se recrea con los buffers necesarios. Reutilizar un workspace mayor con un lote menor calcula y publica solo las posiciones IM-RoPE activas, evitando acceso fuera de rango. No se modifica ningún kernel PTX ni la selección matemática CUDA/CPU.
- **Ahorro de reservas teórico para la geometría registrada:** 414 MiB de buffers KV (36 capas, 8 cabezas KV, 128 dimensiones F32), 46 MiB de scores/probabilidades (`microBatch=128`, 32 cabezas) y 54,42 MiB de buffers QKV residentes no usados. **Total aproximado: 514,42 MiB** menos de asignaciones nominales. No implica reducción garantizada del pico de VRAM reportado por el driver; depende de otras reservas y de la reutilización real.
- **Iteración 4 — Validación disponible:** `KAICudaPrefillKvCapacitySelfTest` cubre 14 invariantes de capacidad, límites, fallback, continuidad decode y ahorro de reservas. La compilación integral con JDK 21 tiene 87 errores de API FFM Java 25 **idénticos** a la base v6.54.40; no aparecen errores adicionales con el parche. Para certificar funcionalidad y rendimiento es imprescindible compilar y ejecutar bajo GraalVM/JDK 25 y RTX 4060 en Windows 11. **No se realizó esa prueba nativa en este entorno Linux.**

**Regresión requerida en Windows:** usar el mismo `seguridad1.mp4` y las mismas 6 imágenes. Comprobar `kvCapacity=2624` en los `[KAI-CUDA-PREFILL-PREP]`, estados GPU PRIMARY, resultado de Qwen3-VL completo y comparación numérica con v6.54.40; comparar `[KAI-PREFILL] stage=END`, pausas de las capas 22–35 y los dos nuevos registros por capa. Si hay un aumento de tiempos o una regresión numérica, usar `-Dkai.cuda.prefill.kv.compact.enabled=false` y entregar el log para localizar la fase causal.

---

# KAI-Engine v6.54.40 — Admisión MMProj por mmap con límite de commit Windows

**Base íntegra:** KAI-Engine v6.54.39. Consumidor: KAI v6.152.95 sin cambios.

- La API de cuatro argumentos de `KAIResourceManager.admitHostForExecution` reconoce **únicamente** archivos regulares `.gguf` con `kind=MMPROJ_GGUF`, cargados con `MMAP`, en Windows x64, con ejecución transient permitida y sin retención `PINNED`. No modifica la admisión de LLM, embedding, audio ni los caminos explícitos de fallback/generic.
- La política separa las páginas de pesos recuperables desde el archivo (no exige que todo el GGUF esté residente) de una reserva física para el sistema y el burst de memoria privada del MMProj. El límite de caché permanece intacto: bajo presión aplica `TRANSIENT`, `fullPageInAllowed=false`, sin precarga de todo el archivo; conserva la expulsión previa de modelos inactivos.
- Para **Windows x64**, `KAIWindowsCommitMemoryProbe` consulta `GlobalMemoryStatusEx` de `kernel32.dll` mediante Panama FFM de Java, sin JNI/JNA ni dependencia adicional. Lee `MEMORYSTATUSEX.ullAvailPageFile` (capacidad de commit restante para el proceso), en lugar de confundir RAM física o bytes mapeados con memoria comprometible. Una sonda no disponible vuelve a la política genérica conservadora; commit insuficiente rechaza con `HOST_COMMIT/INSUFFICIENT_COMMIT_HEADROOM`.
- Para el escenario de prueba registrado (RAM libre 1.577.824.256 bytes y MMProj 1.159.030.368 bytes), el mínimo físico estimado se reduce de 2.816.894.772 a 1.407.679.487 bytes, **solo si** Windows confirma suficiente commit. La reserva incremental es prudencial, no una medida del consumo máximo real del modelo.
- Se conserva íntegramente la política `PINNED`, las protecciones de modelos CPU, el bridge CUDA de LLM y su validación de fallback. El perfil se puede desactivar con `-Dkai.model.ram.mmprojMappedAdmission.enabled=false` sin revertir archivos.
- Pruebas: `KAIMmprojMappedCommitAdmissionSelfTest` reproduce el rechazo previo, admite MMProj transient con margen físico y commit, admite archivo mayor que RAM libre, rechaza commit insuficiente, margen físico insuficiente, `PINNED` y otros tipos de modelos. La prueba preexistente `KAIHostAdmissionRoutingClosureSelfTest` desactiva explícitamente el nuevo perfil para seguir certificando únicamente el bridge LLM.
- `KAIWindowsCommitMemoryProbeSelfTest` permite certificar el acceso FFM nativo en Windows (`SKIP` fuera de Windows). Compilación y self-tests aislados con JDK 21 preview FFM. **Pendiente:** prueba real `GlobalMemoryStatusEx` + carga MMProj bajo presión en Windows 11/GraalVM 25; no se ha certificado el comportamiento de page faults ni el rendimiento integral de inferencia.

---

# KAI-Engine v6.54.39 — Media Foundation: aceptar cambios del tipo de salida

Base íntegra: KAI-Engine v6.54.38. KAI v6.152.94 permanece sin cambios.

- Corrige la interpretación de `MF_SOURCE_READER_FLAG`: `MF_SOURCE_READERF_ERROR=0x1` y `MF_SOURCE_READERF_ENDOFSTREAM=0x2`. Antes se utilizaba `0x1` para fin de stream.
- Ante `MF_SOURCE_READERF_NATIVEMEDIATYPECHANGED` o `MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED`, vuelve a consultar `IMFSourceReader::GetCurrentMediaType`, valida RGB32, resolución y stride, y, si el decoder perdió RGB32, vuelve a solicitarlo mediante `SetCurrentMediaType`.
- Descarta el sample asociado al evento de cambio de tipo hasta confirmar formato; si el lector emite demasiados cambios consecutivos se informa un error explícito, evitando loops infinitos.
- Conserva temporización PTS, muestreo/seek, los modelos, el formato de respuesta y el fallback FFmpeg existente. No toca kernels de CPU/CUDA ni código de Task Builder.
- Amplía el self-test portátil con comprobación de bits de flags. Ejecutar la prueba nativa en Windows 11 con `seguridad1.mp4`; esta validación real no está disponible aquí.

---

# KAI-Engine v6.54.38 — Windows Media Foundation nativo mediante Panama FFM

**Base íntegra:** v6.54.37. Sin cambios en CUDA, CPU, GGUF, inferencia, KV ni otras funcionalidades.

- Nuevo `cl.mc3d.kai.video.KAIWindowsMediaFoundationDecoder` sin JNI, JNA ni DLL adicionales. Usa `java.lang.foreign` (Java 25) y las DLL del sistema `ole32.dll`, `mfplat.dll`, `mfreadwrite.dll` mediante FFM y vtable COM.
- Inicializa `CoInitializeEx`/`MFStartup` en el hilo de trabajo, crea `IMFSourceReader`, solicita salida RGB32 y consulta dimensiones, framerate, orientación de stride y duración (si está disponible).
- Extrae fotogramas uno a uno con `ReadSample`, timestamp real en unidades de 100 ns convertido a microsegundos; muestreo por intervalo y rango, con seek a keyframe y descarte hasta timestamp objetivo; no carga todo el video en memoria.
- Libera cada `IMFSample`/`IMFMediaBuffer`, desbloquea buffers y cierra `SourceReader`, COM, MF y `Arena` incluso ante excepciones; valida geometría y longitudes para evitar accesos fuera de memoria.
- Prueba estructural portátil `KAIWindowsMediaFoundationSelfTest` (GUID, RGB32, stride y límites). Prueba nativa Windows `KAIWindowsMediaFoundationSmokeTest` requiere un archivo MP4 real. La prueba Windows no se ejecutó en este entorno Linux.
- Acceso nativo requiere Java 25 y autorización FFM de la aplicación (`--enable-native-access=ALL-UNNAMED` cuando aplique). Windows x64 solamente; otros sistemas usan FFmpeg a nivel de KAI.

---

v6.54.37: Se evita el autotuning CPU de 15s para qwen3vl asignado a GPU; se conservan kernels CPU y opt-out. No se activa CUDA visual no certificada.
# KAI-Engine v6.54.36 — Stage-2 CUDA para prefill largo del Planner Qwen3 wide-head

Base: proyecto completo v6.54.35. Solo se altera `KAILlamaTransformerBlock.forwardBatch`, la versión y este historial.

- Problema observado: Task Builder reutiliza Qwen3 dense 4B y admite 722 tokens, pero `ATTENTION_PATH=CPU_CONTROL` consume 15–20 s por capa; la LLM directa con prompt pequeño funciona.
- Ruta nueva **solo con Planner local activo**, Qwen3 dense de geometría de cabeza extendida, estándar RoPE y puerta CUDA Stage-2 certificada; los demás modelos y la LLM directa conservan su lógica original. Desactivable con `-Dkai.qwen3.wide.plannerCudaPrefill.enabled=false`.
- Cada token de prefill CUDA para esta ruta **conserva K/V host completo** (`cache.append`), sin permitir `appendDeviceResident`, para mantener fallback CPU y continuidad decode. Si Stage-2 rechaza un token, utiliza la ruta causal CPU ya existente. Conserva los límites de cancelación del Planner y el gate de producción.
- Validación estática y comprobación de integridad ZIP. No se ha medido con el GGUF real ni ejecutado una compilación integral; comprobar `mode=CUDA_TOKEN_STAGE2`, progreso del prefill y respuesta estructurada. No modifica el tratamiento de `think` ni el cutoff de 120 s.

# KAI-Engine v6.54.35 — CUDA GQA para Qwen3 dense de cabezas extendidas (gate A/B)

Base: proyecto completo v6.54.34. Cambios únicamente en `KAILlamaTransformerBlock`, `KAICudaAttentionGqaRuntime`, versión y este registro.

- Habilita el camino *host-QKV + CUDA GQA* para `qwen3` dense de dimensión de cabeza no convencional; **no** habilita la cadena resident QKV→attention, que permanece protegida.
- Conserva el prefill CPU de v6.54.34 y su KV host continuo. Durante decode wide-head, descarga siempre K tras aplicar RoPE CUDA y actualiza el historial KV CPU en cada token, incluso si la política general del cache es GPU primary. Así el fallback CPU continúa sin perder prefijo.
- En el primer token CUDA por conjunto de pesos/capa, compara la atención GPU con el tensor causal CPU, con umbrales de error absolutos/relativos. Si no pasa, conserva salida CPU y deshabilita la nueva ruta wide-head para las siguientes llamadas. Los pesos certificados se registran con claves débiles para no impedir su descarga.
- Activación por defecto sólo en Qwen3 dense de cabezas extendidas. Desactivable sin revertir: `-Dkai.qwen3.wide.cudaAttention.enabled=false`. Afecta a modelos convencionales o MoE: ninguno. Las rutas originales de CUDA/CPU para esos modelos permanecen como antes.
- Validación: inspección estática de dimensiones y KV; no hay ejecución física en RTX 4060 ni test integral compilado con dependencias externas. Se requiere verificar la traza `KAI-QWEN3-WIDE-CUDA ... PASS` y comparar generación completa.

# KAI-Engine v6.54.34 — KV consistente entre prefill y decode Qwen3 de cabeza extendida

Base: v6.54.33 completo. Corrección acotada a `KAILlamaTransformerBlock.forwardBatch`.

- Defecto reproducido en registro real: tras prefill de 15 tokens el host KV tiene 7 posiciones, el resto es solo GPU; el decoder de cabezas extendidas usa atención CPU y falla al escribir en posición 15 (`KAIKVHostMirrorUnavailableException`).
- Para la geometría `headCount * headDim != embeddingSize`, el prefill ahora conserva la ruta CPU de atención y escribe **todo** el KV en host, tal como exige el decode CPU ya establecido para esta geometría. Se mantienen CUDA para proyecciones Q/K/V, FFN, salida y otras operaciones certificadas.
- Para cabezas convencionales la ruta CUDA Stage-2 permanece sin cambios. No se modifican el cache, la inferencia LLM directa convencional, el modelo, los parámetros de generación, el Task Builder, M-RoPE ni la política de memoria.
- Validación estática: condición aplicada al prefill usa exactamente el mismo criterio que el decode (`moeWideQ`); se evita la coexistencia de prefill GPU-only con decode CPU para esta geometría. No hay validación física con el GGUF del usuario.

# KAI-Engine v6.54.33 — Arranque GPU-first para Qwen3 de atención extendida

Base: proyecto completo v6.54.32. Cambio puntual de `KAIBasicForwardInferenceEngine`:

- Se instrumenta `WEIGHTS_BEGIN`, `WEIGHTS_READY`, `CPU_AUTOTUNE_BEGIN/READY`, `CPU_AUTOTUNE_SKIP` y `CONTEXT_READY` después de `KV-CACHE READY` para identificar bloqueos en la preparación del contexto.
- Para GGUF `qwen3` **dense**, con `model.gpuBacked() == true` y ancho por cabeza distinto de `embedding/head_count`, se omite **únicamente el autotuning costoso del fallback CPU** al crear el contexto. Se mantienen las rutas normales de ejecución y de fallback.
- El cambio no se aplica a Qwen3 convencional, DeepSeek anterior, MoE ni modelos en CPU; se puede revertir con `-Dkai.qwen3.wideGpu.skipCpuAutotune=false`.
- No altera pesos, geometría, tokenización, prompt, CUDA ni la selección de modelos.

**Limitación:** el registro recibido termina en `KV-CACHE READY`, sin excepción ni confirmación de que `createContextState()` haya terminado. Esta modificación atiende una posible demora de autotuning, pero aún no demuestra que sea la única causa de ausencia de respuesta. Requiere validación con el GGUF real en RTX 4060.

# KAI-Engine v6.54.32 — Qwen3 dense con ancho de cabeza de atención independiente

Base: proyecto completo v6.54.31.

- `KAILlamaArchitectureConfig`: para arquitectura `qwen3` obtiene la dimensión real por cabeza de `blk.0.attn_q.weight` y comprueba coherencia con K/V y con los metadatos `attention.key_length` / `attention.value_length` cuando existen. Evita asumir siempre `embedding_length / head_count`. Las arquitecturas distintas de `qwen3` preservan su política previa, incluido `qwen3moe`.
- `KAILlamaTransformerBlockWeights`: emplea el mismo dimensionamiento centralizado, para leer `attn_q_norm.weight` y `attn_k_norm.weight`, validar Q/K/V y configurar RoPE correctamente.
- `KAILlamaTransformerBlock`: para ancho de cabeza no convencional mantiene el procesamiento de atención CPU conservador, igual que el tratamiento anterior de Qwen3-MoE, hasta certificación CUDA específica de esa geometría. Modelos convencionales conservan su ruta CUDA previa.
- `KAIQwen3WideAttentionSelfTest`: prueba GGUF sintético de Qwen3 convencional (32/4=8) y ancho extendido (16, con/sin metadata), validando carga, atención, normas, RoPE y dimensiones de KV cache.
- `KAIVersion`: v6.54.32.

Limitaciones: no se ejecutó el GGUF real del usuario ni se certificó CUDA para geometría ancha. La compilación integral de NetBeans/GraalVM25 depende de librerías que no acompañan el ZIP de código fuente. Ningún otro proyecto fue modificado.

# KAI-Engine v6.54.31 — Prefill CUDA en Task Builder local

Base: proyecto completo v6.54.30.

- `KAICudaPrefillAttentionStage2`: para el plan MIXED_ALLQ acepta el ámbito de prueba de `KAILlamaTestMain` como opt-in local, además de la propiedad experimental previa.
- Mantiene obligatorias las condiciones `productionReady` y `mixedPlanCertified` y la verificación de `planClass`. No fuerza kernels no certificados.
- `KAICudaTextPrefillGateSelfTest`: añade cobertura de opt-in local, rechazo sin certificación y salida del ámbito.
- `KAIVersion`: v6.54.31.
- La política fuera del ámbito de prueba no cambia. Prueba física en RTX 4060 pendiente.

# KAI-Engine v6.54.30 — Ámbito autónomo Task Builder y expulsión local

Agrega `KAIStandaloneTestScope`: contexto local de hilo y reentrante, no global. `KAIModelEvictionExecutor` nunca solicita expulsión o degradación por IPC de un propietario de otra JVM mientras ese ámbito está activo. Preserva el esquema de CSF/IPC original cuando el ámbito no está activo. Prueba aislada de aislamiento y anidamiento del ámbito: PASS con JDK21.

---

# KAI-Engine V6.54.29 — Iteración 5: certificación conservadora del prefill Planner

**Base:** V6.54.28. **Cambio funcional limitado:** `KAITextPrefillCpuTensorGate` mantiene su prueba numérica y fallback, pero la ruta experimental `CPU_TENSOR_VALIDATED` queda **desactivada por defecto**, porque la prueba aislada anterior NO certificó una mejora de velocidad (0,25–0,27× del escalar en comparación sintética afectada por JIT). Solo se puede activar explícitamente con `-Dkai.taskbuilder.prefill.cpuTensor.enabled=true` para comparaciones supervisadas. Este cambio no modifica CUDA, ni habilita experimental MIXED_ALLQ, ni la ruta M-RoPE, ni las demás inferencias. Nunca interpretar una prueba numérica como prueba de rendimiento.

- Versión: `KAIVersion.PATCH=29`, `VERSION=v6.54.29`.
- Regresión: `python qa/prefill/certify.py`: compila núcleo de 8 fuentes con Ant/JDK21 y prueba que la nueva ruta NO se habilita por defecto, que puede habilitarse explícitamente solo para Planner, que mantiene error numérico sintético máximo ≈4,17e-7 y admite cancelación por requestId; PASS. Resultado de rendimiento sintético en esta certificación: ~0,254× (más lento, no apto para promoción automática).
- **No certificado:** GGUF DeepSeek real en GraalVM25, rendimiento de las 36 capas en RTX4060, validación física de CUDA, y build integral NetBeans con dependencias externas.

---

# KAI-Engine V6.54.28 — Prefill de Planner observable, vectorizado y cancelable

**Base:** Engine V6.54.27. **Consumidor recomendado:** KAI V6.152.77. Todas las fuentes previas se conservan; el catálogo de 31 capacidades permanece idéntico. No se modifica la ejecución CSF, los checkpoints, MMProj ni se promocionan rutas CUDA experimentales.

- `KAILlamaDecoder`: publica telemetría de prefill **en el proceso que ejecuta la inferencia** (`kai.llama.prefill.live.*`), con etapas, capa/total, tokens y milisegundos. Es diagnóstico best-effort, no un canal de comunicación entre JVM distintas.
- `KAILlamaTransformerBlock`: ruta original de GQA textual escalar extraída sin cambiar su cálculo; se agrega alternativa CPU tensorial/Vector API para atención causal de prefill del Planner, únicamente cuando `KAITextPrefillCpuTensorGate.eligible()` verifica que el request local corresponde a Planner y supera el tamaño mínimo. Los demás modelos y rutas no se enrutan por esta puerta. `KAITextPrefillCpuTensorGate` verifica matemáticamente ejemplos sintéticos con comparación contra la referencia y, ante falla, conserva la ruta anterior; al fallar una ejecución concreta, deshabilita la alternativa y reintenta la ruta escalar en esa capa.
- `KAIPlannerPrefillCancel`: control cooperativo estrechamente condicionado al request del Planner, sin destruir contextos de otros modelos. Los cambios de timeout de `KAILocalModelClient` son exclusivos de requests `planner-*`, con respeto de deadlines externos.
- `KAIVersion.PATCH=28`, `KAIVersion.VERSION=v6.54.28`.

## Pruebas y límites

- `python qa/prefill/certify.py`: Ant `clean jar` de **8 fuentes aisladas** bajo JDK21 con Vector API; PASS. Prueba de aislamiento/no invasión y cancelación; diferencia máxima de la prueba sintética ~4,2e-7 frente a límite de 8e-4. No prueba capas completas Qwen3 ni rendimiento de la GPU real.
- El primer ensayo de rendimiento estuvo afectado por JIT y fue más lento que el escalar; la aceleración real permanece **sin certificar**. Para desactivar la ruta nueva y conservar comportamiento anterior: `-Dkai.taskbuilder.prefill.cpuTensor.enabled=false`.
- El `--enable-native-access` y los demás parámetros del proyecto NetBeans/GraalVM25 deben mantenerse sin cambios. **Pendiente:** `ant clean jar` completo y DeepSeek real en Windows/RTX 4060; comparar tiempos por capa, uso de RAM/VRAM y precisión de los planes.

---

# KAI-Engine V6.54.27 — Catálogo de conteo de objetos para Task Builder

**Base:** V6.54.26. **KAI recomendado:** V6.152.72. No cambia CUDA, GGUF, tokenizer ni inferencia. Se corrigió además el campo `KAIVersion.PATCH` para que coincida con `VERSION` (27).

- Añadidas cuatro operaciones seleccionables de KAI: `vision.count-objects-image`, `vision.count-objects-video`, `vision.review-object-count`, `vision.request-learning`, sin alterar los contratos existentes de patentes, seguridad y multimodal.
- El catálogo suma 31 operaciones totales y conserva cuatro descriptores experimentales Marqo/escena **no visibles**. Los nuevos contadores usan el detector genérico existente de KAI-Vision con YOLO/YOLOX, FFmpeg para video y marcas temporales; Marqo solo como verificación acotada si un agente certificado está instalado. El Planner debe especificar nombre de clase, no inventar el ID del detector.
- `vision.request-learning` genera una solicitud para que el flujo de entrenamiento verificado de Vision pueda preparar un candidato; **no ejecuta entrenamiento ni promociona checkpoints a producción**.
- Selftest `KAICapabilityRegistrySelfTest` ampliado; PASS aislado con Ant JDK21, 31 operaciones y cuatro bloqueos históricos conservados. Compilación integral con GraalVM25 pendiente.

---

# KAI-Engine V6.54.26 — Contratos de evidencia vehicular para Task Builder

**Base:** V6.54.25. Se amplió exclusivamente `KAICapabilityRegistry` y su self-test, y se actualizó `KAIVersion`. Ningún cambio a kernels CUDA, tokenizador ni modelos.

- Tres capacidades seleccionables nuevas: `vehicle.verify-plates-image` (imagen validada + resultado ANPR previo), `vehicle.verify-plates-video` (video validado + resultado ANPR previo) y `vehicle.reconcile-plates` (hasta ocho referencias de evidencias completadas).
- Los contratos declaran recursos y dependencias; el Planner debe usar `step:<id>` y `dependsOn`. El ejecutor real reside en KAI V6.152.67.
- `KAICapabilityRegistrySelfTest` comprueba visibilidad de las tres y que las cuatro operaciones experimentales ocultas permanecen ocultas; catálogo total 27.
- Certificación de ejecución real de VLM/ANPR/video y `ant clean jar` integral pendiente de pruebas en el equipo de destino.

---

# KAI-Engine V6.54.25 — Catálogo Task Builder (iteraciones 1–4 de integración)

**Base:** KAI-Engine V6.54.24. **KAI recomendado:** V6.152.62. Versionamiento independiente.

- `KAICapabilityRegistry` añade cinco IDs visibles para selección dinámica: `multimodal.analyze`, `multimodal.analyze-video`, `vehicle.read-plates-image`, `vehicle.read-plates-video`, `safety.assess-evidence`.
- La descripción de cada capacidad declara requisitos, argumentos y tipos de evidencia, incluido que video implica **muestreo parcial** y que las patentes solo se leen de píxeles con OCR/ANPR.
- Se mantienen `mmproj.encode-image`, `vehicle.read-plate`, los algoritmos reales de text generation, CUDA, CPU, MoE, y los cuatro descriptores experimentales ocultos existentes; ninguno se promociona.
- Los ejecutores nuevos están implementados en KAI V6.152.62, no en Engine. No usar estas capacidades nuevas con un KAI más antiguo.
- `KAIVersion.PATCH` y `KAIVersion.VERSION` son ambos 25 / `v6.54.25`.
- **Prueba realizada:** compilación aislada y `KAICapabilityRegistrySelfTest` en JDK21, 24 capacidades y 11 componentes; **pendiente:** `ant clean jar` JDK25 y E2E físico.

---

# KAI-Engine V6.54.24 — UTF-8 Qwen y diagnóstico CUDA conservador

## V6.54.22 — Piezas Unicode/BPE

- Nuevo `KAIBpePieceBytes`: conserva el mapeo GPT-2 para bytes, tokens `<0xNN>`, prefijos UTF-8 partidos y secuencias GPT-2 válidas; cuando un GGUF suministra palabras latinas ya decodificadas (por ejemplo `qué`, `Ġespañol` o `¡`), preserva los caracteres con UTF-8 real.
- `KAIStreamingTokenDecoder` sigue siendo incremental y no modifica el tokenizer, logits ni modelo. Se utiliza el estado pendiente de `KAIIncrementalUtf8` para no romper secuencias repartidas entre tokens.
- Nueva prueba `KAIBpePieceBytesSelfTest` y regresión `KAIIncrementalUtf8SelfTest`. Las piezas de vocabulario ya corruptas (U+FFFD en el propio GGUF) no pueden recuperarse sin los bytes originales.

## V6.54.23 — Perfil físico FFN CUDA

- Desglose adicional de la **ruta sincronizada**: preparación/residencia de tensores, transferencia de entrada H2D y salida D2H. Se publica en propiedades `kai.cuda.ffn.resident.syncPath.*`.
- El camino residente encadenado `postAttentionFfn` ya medía lanzamiento, espera/fence, descarga y overhead por separado: esos contadores se conservan, y **no se ha modificado ni promocionado ningún kernel**. El registro aportado evidencia una gran espera en fences; esa espera no puede eliminarse sin una certificación física nueva.

## V6.54.24 — Prefill CUDA de texto con admisión experimental

- Se documenta qué gate bloquea `KAICudaPrefillAttentionStage2.textEnabled()` durante el prefill, registrando `textGate=` junto al modo del batch.
- Se añade la posibilidad **opt-in, desactivada por defecto**, `-Dkai.cuda.prefill.textGqa.mixedAllQ.experimental=true`, limitada a planes `MIXED_ALLQ` que acrediten certificación numérica GQA+pipeline+KV, habilitación productiva y un plan mixto certificado. Con cualquier gate faltante se mantiene el prefill CPU autoritativo.
- No se alteran kernels CUDA, la ruta FFN densa, MoE ni el fallback. La ruta GPU experimental requiere comparación numérica y de rendimiento física con un GGUF real antes de poder promoverse a valor por defecto.
- Nuevas pruebas `KAICudaTextPrefillGateSelfTest`. El trabajo no certifica aún rendimiento real en RTX 4060: compilar con JDK25 del usuario y probar antes de activar el opt-in.

---

# KAI-Engine V6.54.21 — distribución por proyecto con README único

Esta distribución **no modifica el motor, las APIs, ni la versión** de KAI-Engine V6.54.21. Su único cambio es de empaquetado y documentación: `src/` conserva las mismas fuentes y recursos, mientras que los archivos Markdown técnicos históricos se integran más abajo en este único `README.md`.

**Compatibilidad:** proporciona `KAICudaPrefillPrecertifier.prepare(KAILlamaModel)` (V6.54.21) y `KAIStreamingTokenDecoder.finish()` / `malformedUtf8Bytes()` (V6.54.20). Para aprovecharlos en KAI V6.152.53, compila este proyecto primero y verifica que KAI utiliza el JAR actualizado en su classpath de NetBeans.

**Certificación:** este reempaquetado no añade pruebas físicas CUDA y no constituye una certificación nueva del motor.

---

# KAI-Engine v6.54.21 — Iteración 3: certificar prefill en preload

Base v6.54.20. `KAICudaPrefillPrecertifier` ejecuta durante la preparación del
modelo (fuera del prefill del usuario) los mismos gates de Q4_K QKV agrupado
y FFN agrupada que antes se activaban al encontrar la primera geometría. Usa
matrices GGUF reales y activaciones deterministas, sin alterar el KV del prompt.
Los resultados se cachean por geometría *dentro del scope del modelo*: se
limpian en `resetForNewModel()` para impedir reutilizar una certificación
numérica de pesos distintos; un rechazo también se registra y no se repite
indefinidamente. Los kernels originales y su fallback se conservan.

El precertificador es opt-out con
`-Dkai.cuda.prefill.preCertifyOnPreload=false`; requiere CUDA productivo y se
salta de forma explícita para MoE, CPU, geometrías incompatibles o batch >32.
NO certifica CUDA si no hay GPU real. La validación NVIDIA y la medición de
prefill en hardware quedan pendientes.

# KAI-Engine v6.54.20 — Iteración 2: streaming UTF-8 incremental

Base v6.54.19. `KAIIncrementalUtf8` reemplaza la búsqueda del prefijo UTF-8 en
`KAIStreamingTokenDecoder` con decodificación incremental de secuencias completas
(incluye rangos Unicode válidos y detección de secuencias ilegales). Un token de
continuación 0xA1 sin cabecera, observado en el registro Qwen3 como `¡`, pasa a
representarse `¡` mediante recuperación Latin-1 visible en el laboratorio; los
bytes ilegales no imprimibles se escapan como `\xNN`. Una secuencia válida
C2 + A1 dividida entre tokens se convierte naturalmente en un solo `¡`.
Se agrega `finish()` para vaciar el último sufijo sin insertar U+FFFD.

Pruebas: `KAIIncrementalUtf8SelfTest` (13 condiciones) y
`StreamingIntegrationSmoke` (9 condiciones con vocabulario BPE real y un
stub del contrato de Llama; prueba realizada fuera del ZIP).
El cambio no modifica el muestreador, los pesos, la cuantización, CUDA ni
las rutas de otros tokenizadores.

---

# KAI Engine V6.54.19 — MoE hybrid residence, Qwen3-MoE and regression (iterations 9–12)

Incremental delivery from **V6.54.15**; all previous source code and documentation remain. These four iterations include conservative infrastructure and **synthetic-model verification**, not production certification of CUDA or full Qwen3-MoE.

- **V6.54.16 / I9:** optional hybrid RAM/VRAM residency for selected Q4_K/Q6_K experts; GGUF host weights preserved, CPU fallback authoritative.
- **V6.54.17 / I10:** strict bounded expert-only VRAM LRU, safe buffer eviction and reservation rollback, cache metrics and model-close cleanup.
- **V6.54.18 / I11:** plain Qwen3-MoE tensors and routing; key/value head dimensions read explicitly and distinct decoder buffers allocated. Shared experts, dense leading blocks and incompatible MoE variants continue to reject safely.
- **V6.54.19 / I12:** synthetic Qwen3 GGUF full forward / prefill / decode / KV tests, dense-model regression, model-wide CUDA fail-closed guard and independent per-expert GPU numerical certification gate (hardware testing pending).

CUDA expert execution is **OFF by default**, only experimental; no OpenGL compute or changes to dense kernel algorithms. Complete details: `MOE-I9-V6.54.16.md`, `MOE-I10-V6.54.17.md`, `MOE-I11-V6.54.18.md`, `MOE-I12-V6.54.19.md`, and `MOE-CERTIFICATION-V6.54.19.md`.

# KAI Engine V6.54.15 — MoE Mixtral-style, iterations 5–8

Incremental delivery based on V6.54.11. Existing dense decoder, GGUF model
ownership, CUDA production routing, CSF contracts and prior README are retained.
Only `llama`/Mixtral-style GGUF MoE layers are supported here; other families
remain fail-closed (not reinterpreted as dense).

- **V6.54.12 / I5 — CPU expert SwiGLU:** `KAILlamaWeightMatrix.fromExpertView`
  exposes per-expert matrices from read-only GGUF tensor slices. `KAIMoEWeights`
  lazily caches wrappers. `KAIMoEExecutor` performs routing, Top-K, gate/up,
  SiLU, down and weighted accumulation. CPU paths cover F32/F16/BF16 and
  quantized Q4_K/Q6_K using existing kernels (other known GGUF quantized types
  use the established All-Q codec). No model-wide expert heap copy.
- **V6.54.13 / I6 — decoder:** MoE FFN integrated in Transformer single-token,
  reusable decode and prefill; the dense path keeps its existing behavior.
  Model-owned KV and RoPE/attention continue unchanged. Token-wide CUDA
  resident FFN chaining is disabled for MoE to protect checkpoint semantics.
  A synthetic GGUF-backed MoE full-block test covers token, reusable and prefill.
- **V6.54.14 / I7 — experimental direct CUDA integration:** optional
  `-Dkai.moe.cuda.experts.enabled=true` calls the *existing*, independently
  gated CUDA Q4_K/Q6_K MATVEC for selected expert matrices only. It falls back
  to CPU when CUDA is not certified/available. This is **OFF BY DEFAULT**;
  neither GPU numerical equivalence, VRAM admission nor a true MoE-specific
  resident grouped kernel has been certified. Do not enable in production yet.
- **V6.54.15 / I8 — prefill grouping and scratch:** route once per token;
  accumulate selected experts in ranking order, group processing by expert,
  reuse decoder scratch and lazily created matrices. This reduces repeated
  tensor wrappers and scratch allocations; it does not claim fused GPU BatchN.

Quality gates executed: `KAIMoEFoundationsSelfTest`, `KAIMoEExecutionSelfTest`,
`KAIMoEIntegratedSelfTest`, and three historical dense certification probes
(block, decoder and full forward). All passed in a temporary JDK-21 compatibility
build. The distributed source code was NOT downgraded to JDK 21; the production
JDK's CUDA FFM API is required for an unmodified build. Real Mixtral GGUF,
NVIDIA CUDA and performance benchmarks remain pending.

See `MOE-I5-V6.54.12.md`, `MOE-I6-V6.54.13.md`,
`MOE-I7-V6.54.14.md`, `MOE-I8-V6.54.15.md`, and `MOE-CERTIFICATION-V6.54.15.md`.

# KAI Engine v6.54.11 — MoE groundwork (iterations 1–4)

Base: v6.54.7 documented in `SCENE-AGENT-HIDDEN-REGISTRY-V6.54.7.md`
(the original `KAIVersion.java` still reported v6.54.6). All previous code
and capability descriptors are retained. This delivery **does not execute MoE**.

- **v6.54.8 / iteration 1:** `KAIMoEConfig` recognizes GGUF `{arch}.expert_count`,
  `{arch}.expert_used_count` and `{arch}.expert_feed_forward_length`;
  validates Mixtral-style `llama` tensor names/shapes; other MoE layouts fail
  explicitly rather than being treated as dense decoders.
- **v6.54.9 / iteration 2:** `KAIExpertTensorView` exposes read-only 2D
  `MemorySegment` slices from GGUF 3D experts, with quantization block and byte
  length checks. No eager expert conversion or whole-model heap allocation.
- **v6.54.10 / iteration 3:** `KAIMoEWeights` and
  `KAILlamaFeedForwardWeights` select the MoE or dense FFN layout;
  `KAILlamaArchitectureConfig` exposes MoE metadata. The current dense decoder
  deliberately refuses MoE execution until the CPU FFN is implemented.
- **v6.54.11 / iteration 4:** `KAIMoERouter` implements deterministic Top-K,
  stable F32 softmax and Mixtral-style selected-weight renormalization,
  with a separate global-softmax mode for future architectures.

See `MOE-FOUNDATIONS-V6.54.8-11.md` for validation and limitations. No OpenGL
compute path, CSF interface, CUDA kernel, or existing dense primitive is changed.

# KAI Engine v6.54.6 — compatibility restoration for KAI-Multimodal and Marqo

This release is based on **KAI Engine v6.54.5**, NOT v6.42.1.
It retains KAIModelRetentionMode, KAIModelLease.retentionMode(),
KAIModelResidency.retentionMode(), KAIResourceManager.HostExecutionAdmission
and admitHostForExecution(...) used by KAI-Multimodal.

Additively installs three **disabled, planner-hidden** KAI-owned Marqo descriptors.
Restores all v6.54.5 behaviors, including the Kokoro language parameter.
No CSF dependency added to KAI-Engine or KAI-Vision.

This is a source compatibility fix; a full NetBeans rebuild against the final
JAR and CUDA/multimodal runtime validation are still required.

# KAI Engine v6.54.5 — host admission routing closure

- Adds explicit non-bridged `admitGenericHostForExecution(...)` and `admitCpuFallbackHostForExecution(...)` APIs.
- `KAISharedLlamaRuntime` no longer relies on the legacy four-argument admission path for internal CPU/generic execution.
- CPU fallback after placement/bootstrap is always revalidated against the generic RAM floor.
- GPU-primary owners revalidate host RAM again if CUDA is no longer ready at a later prompt/embedding or after prompt preload.
- The v6.54.4 compatibility bridge remains only for legacy/direct `LLM_GGUF` / `LLAMA_GGUF` callers.
- Adds `KAIHostAdmissionRoutingClosureSelfTest`. See `HOST-ADMISSION-ROUTING-CLOSURE-V6.54.5.md`.

# KAI Engine v6.54.3 — adaptive GPU-primary host working set

- Iteration 2 replaces the fixed GPU-primary transient floor with `KAIHostWorkingSetEstimator`.
- First-run admission estimates JVM heap burst, direct/native burst, model-scaled host staging, emergency reserve, and safety margin.
- Successful GPU-primary requests learn a per-model physical/runtime high-watermark and use it on subsequent admissions.
- Admission logs now expose `hostWorkingSetEstimateBytes`, `commitHeadroomBytes`, `vramRequiredBytes`, `vramFreeBytes`, learned peak, and estimate source.
- GGUF mapped capacity is diagnostic only and is not counted as private execution RAM.
- CPU fallback still revalidates the generic floor; low-RAM mmap execution remains `TRANSIENT` with `fullPageInAllowed=false`.
- Adds `KAIAdaptiveHostWorkingSetSelfTest`. See `ADAPTIVE-HOST-WORKING-SET-V6.54.3.md`.

# KAI Engine v6.54.2 — CUDA GPU-primary transient host admission

- Iteration 1 of low-RAM execution: a CUDA-primary GGUF may execute as `TRANSIENT` even when it cannot remain cache-resident in host RAM.
- Adds `KAINodeMemoryPolicy.gpuPrimaryTransientExecutionFloorBytes()` and property `kai.model.ram.gpuPrimaryTransientExecutionReserveBytes`.
- Adds `KAIResourceManager.admitGpuPrimaryHostForExecution(...)`.
- `KAISharedLlamaRuntime` uses the reduced floor only after positive VRAM preflight + CUDA driver certification and revalidates the generic floor if placement/bootstrap falls back to CPU.
- TRANSIENT mmap admission no longer requires `modelBytes <= modelBudgetBytes`; cache residency still does.
- Adds `KAIGpuPrimaryTransientAdmissionSelfTest`, reproducing ~2.16 GiB free RAM with a ~5.03 GB GGUF.

# KAI Engine v6.54.1 — Retrieval/Compute decoupling

- Dedicated `TEXT_EMBEDDING_GGUF` runtime, separate from General LLM/VLM.
- Model-independent `KAICudaComputeRuntime` bootstrap (`model=NONE`).
- General LLAMA runtime cannot be used as the Retrieval embedding provider.

# v6.54.0 — Text embedding runtime for KAI Retrieval

See `EMBEDDING-RUNTIME-V6.54.0.md`.

# v6.53.4 — Model-specific transient host admission

- Adds an optional transient execution-floor override to `KAIResourceManager.admitHostForExecution(...)`.
- The override does not change cache-safe or PINNED admission and preserves the existing API through the original overload.

# v6.53.3 — Local inference completion metadata IPC

- Bumps node-local model-owner protocol to `KAI_LOCAL_TCP_V4`.
- Response now transports `complete` and `stopReason` in addition to text/error/owner timing.
- Backward-compatible seven-argument `KAILocalInferenceResponse` constructor remains available to existing control/self-test paths.
- This lets Phoenix KAI distinguish EOG completion from synchronous transaction timeout even when the Llama owner is another JVM on the same physical node.
- Absolute `deadlineEpochMillis` propagation from v6.53.2 remains unchanged.

## v6.54.4 direct-caller GPU admission compatibility

Legacy LLM callers using the four-argument `KAIResourceManager.admitHostForExecution(...)`
are automatically routed to adaptive GPU-primary admission when CUDA is already certified
and VRAM preflight selects GPU. See `DIRECT-CALLER-GPU-BRIDGE-V6.54.4.md`.

---

# Anexo histórico — documentos técnicos consolidados


---

## Archivo histórico: `src/ADAPTIVE-HOST-WORKING-SET-V6.54.3.md`

# KAI Engine v6.54.3 — Adaptive GPU-primary host working set

Iteration 2 replaces the fixed CUDA-primary transient RAM floor from v6.54.2 with an adaptive estimate.

## Admission model

`KAIHostWorkingSetEstimator` separates three quantities:

- file-backed GGUF size/residency (not a mandatory physical-RAM requirement for `TRANSIENT` mmap execution),
- protected emergency/safety memory,
- incremental host working set required by the GPU-primary request.

The first execution uses a conservative bootstrap estimate built from:

- JVM heap growth reserve,
- direct/native-buffer growth reserve,
- model-scaled CUDA host staging reserve,
- emergency + admission safety reserve.

After successful GPU-primary executions, KAI learns a per-model high-watermark from physical available-memory pressure and JVM/direct-buffer growth. Future admissions use the larger of the bootstrap estimate and the learned peak plus margin.

Mapped GGUF capacity is measured for diagnostics but is not counted as private execution memory.

## New diagnostics

`[KAI-HOST-WORKING-SET] stage=ESTIMATE` exposes:

- `hostWorkingSetEstimateBytes`
- `protectedBaseBytes`
- `bootstrapIncrementalBytes`
- `learnedPeakBytes`
- `learnedWithMarginBytes`
- `heapBurstReserveBytes`
- `nativeBurstReserveBytes`
- `stagingReserveBytes`
- `executionFloorBytes`
- `commitHeadroomBytes`
- `processCommittedVirtualBytes`
- `vramRequiredBytes`
- `vramFreeBytes`
- estimate source (`BOOTSTRAP_ADAPTIVE`, `LEARNED_HIGH_WATERMARK`, or `CONFIGURED_OVERRIDE`)

`[KAI-HOST-WORKING-SET] stage=OBSERVED` records the physical/runtime high-watermark and stage (`TOKENIZE`, `CONTEXT_INIT`, `PREFILL`, `DECODE`, etc.).

## Safety behavior

- `PINNED` admission is unchanged.
- cache-safe admission is unchanged.
- low-RAM `CACHED` may degrade to `TRANSIENT` only when the adaptive execution floor fits.
- `fullPageInAllowed=false` remains mandatory on the pressure/transient path.
- CPU fallback still re-runs generic admission; a GPU floor is never inherited by CPU execution.
- Optional `-Dkai.model.ram.requireCommitHeadroom=true` rejects when the approximate commit headroom is below the estimated incremental host working set.

## Compatibility properties

The v6.54.2 fixed override remains authoritative:

`kai.model.ram.gpuPrimaryTransientExecutionReserveBytes`

New tuning properties:

- `kai.model.ram.gpuPrimaryMinExecutionFloorBytes`
- `kai.model.ram.gpuPrimaryHeapBurstReserveBytes`
- `kai.model.ram.gpuPrimaryNativeBurstReserveBytes`
- `kai.model.ram.gpuPrimaryHostStagingReserveBytes`
- `kai.model.ram.gpuPrimaryLearnedMultiplier` (default 1.25)
- `kai.model.ram.gpuPrimaryLearnedMarginBytes`
- `kai.model.ram.requireCommitHeadroom`

The learned high-watermark is process-local in this iteration. It intentionally resets on JVM restart; persistence/hardening belongs to the next certification iteration.


---

## Archivo histórico: `src/CUDA-PREFILL-PRECERT-V6.54.21.md`

# KAI-Engine v6.54.21 — Iteración 3: certificar prefill en preload

Base v6.54.20. `KAICudaPrefillPrecertifier` ejecuta durante la preparación del
modelo (fuera del prefill del usuario) los mismos gates de Q4_K QKV agrupado
y FFN agrupada que antes se activaban al encontrar la primera geometría. Usa
matrices GGUF reales y activaciones deterministas, sin alterar el KV del prompt.
Los resultados se cachean por geometría *dentro del scope del modelo*: se
limpian en `resetForNewModel()` para impedir reutilizar una certificación
numérica de pesos distintos; un rechazo también se registra y no se repite
indefinidamente. Los kernels originales y su fallback se conservan.

El precertificador es opt-out con
`-Dkai.cuda.prefill.preCertifyOnPreload=false`; requiere CUDA productivo y se
salta de forma explícita para MoE, CPU, geometrías incompatibles o batch >32.
NO certifica CUDA si no hay GPU real. La validación NVIDIA y la medición de
prefill en hardware quedan pendientes.


---

## Archivo histórico: `src/DIRECT-CALLER-GPU-BRIDGE-V6.54.4.md`

# KAI Engine v6.54.4 — Direct caller GPU-primary admission bridge

This iteration fixes legacy/direct LLM callers that still invoke:

```java
KAIResourceManager.admitHostForExecution(key, bytes, retention, transientAllowed)
```

When all of the following are true, the four-argument API now routes the request
through the v6.54.3 adaptive GPU-primary working-set admission automatically:

- model kind is `LLM_GGUF` or `LLAMA_GGUF`;
- transient execution is allowed;
- retention is not `PINNED`;
- CUDA driver/compute is already certified;
- CUDA production has not been marked failed;
- GPU placement is not forced to CPU;
- VRAM preflight independently selects GPU.

The compatibility route emits:

```text
[KAI-HOST-ADMISSION-BRIDGE] stage=GENERIC_TO_GPU_PRIMARY ...
[KAI-HOST-WORKING-SET] stage=ESTIMATE ...
```

and low-RAM `CACHED` requests may become `TRANSIENT` with
`fullPageInAllowed=false`.

The bridge is intentionally limited to LLM GGUF resources and does **not** apply
to `MMPROJ_GGUF`, vision, audio, or arbitrary resources.

Disable it with:

```text
-Dkai.model.ram.autoGpuPrimaryFromGeneric=false
```

Device ordinal resolution for old callers is:

1. `kai.llama.deviceOrdinal`
2. `kai.cuda.device.ordinal`
3. `0`

The explicit six-argument `admitHostForExecution(..., override, profile)` remains
the non-bridged GENERIC path. `KAISharedLlamaRuntime` uses that form when CUDA
placement/bootstrap falls back to CPU, preventing the compatibility bridge from
re-applying a GPU execution floor during its own fallback revalidation.

The external `KAILlamaTestMain.java` that produced the reported stack trace is
not included in the Engine ZIP. This bridge therefore makes its existing
four-argument call benefit from GPU-primary adaptive admission without requiring
that external source to be rebuilt for this iteration.


---

## Archivo histórico: `src/DIRECT-CALLER-INTEGRATION-V6.54.2.md`

# Direct caller integration — v6.54.2

The engine-level shared runtime now selects GPU-primary host admission automatically when the VRAM preflight selects GPU and CUDA has already been certified.

A caller that bypasses `KAISharedLlamaRuntime` and invokes `KAIResourceManager.admitHostForExecution(...)` directly remains on the generic host floor by design.

For a direct LLAMA/VLM load path that has already certified CUDA and confirmed GPU placement, use:

```java
KAIResourceManager.HostExecutionAdmission hostAdmission =
        KAIResourceManager.admitGpuPrimaryHostForExecution(
                key,
                Math.max(0L, key.size()),
                lease.retentionMode(),
                lease.evictable() && !lease.pinned());
```

If final placement or the model-specific CUDA bootstrap falls back to CPU, re-run the generic admission before CPU execution:

```java
hostAdmission = KAIResourceManager.admitHostForExecution(
        key,
        Math.max(0L, key.size()),
        lease.retentionMode(),
        lease.evictable() && !lease.pinned());
```

This revalidation is mandatory: the reduced `LLAMA_CUDA_GPU_PRIMARY` floor must never be inherited by a CPU fallback path.


---

## Archivo histórico: `src/DIRECT-CALLER-INTEGRATION-V6.54.3.md`

# Direct caller integration — v6.54.3

`KAISharedLlamaRuntime` automatically uses adaptive GPU-primary host admission after a positive VRAM preflight and prior CUDA driver certification.

A direct caller that bypasses the shared runtime should pass the placement preflight values so KAI logs the same VRAM/host-working-set decision:

```java
KAIModelPlacementDecision preflight =
        KAIModelPlacementPolicy.decide(key, deviceOrdinal);

KAIResourceManager.HostExecutionAdmission hostAdmission =
        KAIResourceManager.admitGpuPrimaryHostForExecution(
                key,
                Math.max(0L, key.size()),
                lease.retentionMode(),
                lease.evictable() && !lease.pinned(),
                preflight.requiredVramBytes(),
                preflight.freeVramBytes());
```

The four-argument v6.54.2 overload remains compatible, but reports unknown VRAM diagnostic values.

If final placement or model-specific CUDA bootstrap falls back to CPU, re-run generic admission before CPU execution:

```java
hostAdmission = KAIResourceManager.admitHostForExecution(
        key,
        Math.max(0L, key.size()),
        lease.retentionMode(),
        lease.evictable() && !lease.pinned());
```

This revalidation is mandatory. A `LLAMA_CUDA_GPU_PRIMARY_ADAPTIVE:*` execution floor must never be inherited by a CPU fallback path.


---

## Archivo histórico: `src/EMBEDDING-RUNTIME-V6.54.0.md`

# KAI Engine v6.54.0 — Text Embedding Runtime

`KAISharedLlamaRuntime` now exposes `embed(String, EmbeddingOptions)`.

The implementation runs the actual loaded GGUF model through the existing decoder and obtains final RMSNorm-weighted hidden states without executing the vocabulary output projection. Pooling is `MEAN` or `LAST`, with optional L2 normalization.

The same ownership/admission/retention rules used by generation apply to embeddings. If another JVM owns the model, embedding calls use the existing loopback owner protocol with an internal encoded control request; raw vectors are encoded only for that node-local IPC hop.

This is not a synthetic embedding implementation. Semantic quality depends on selecting a Llama-compatible GGUF trained/suitable for embedding and configuring any model-required query/document prefixes in the KAI Model Profile.


---

## Archivo histórico: `src/EMBEDDING-RUNTIME-V6.54.1.md`

# KAI Engine v6.54.1 — retrieval-only text embedding runtime

- Adds `KAISharedTextEmbeddingRuntime` with no text-generation API.
- Adds an independent `TEXT_EMBEDDING_GGUF` residency identity.
- Embedding opens are traced as `TEXT_EMBEDDING_OPEN`, not `LLAMA_OPEN`.
- A retrieval embedding runtime rejects generative requests.
- The numerical forward path remains shared with the proven GGUF decoder implementation; this is code reuse, not a dependency on a General LLM profile.

- General `KAISharedLlamaRuntime` handles reject retrieval-embedding calls; retrieval must use the dedicated runtime.
- Adds `KAICudaComputeRuntime.initialize()` for model-independent CUDA driver/primitive certification (`model=NONE`).
- Full model-specific Q4/Q6 certification/preload remains lazy and occurs only when a concrete model runtime is opened.


---

## Archivo histórico: `src/GPU-PRIMARY-TRANSIENT-ADMISSION-V6.54.2.md`

# KAI Engine v6.54.2 — GPU-primary transient host admission

## Goal
Allow a file-backed GGUF to execute when host RAM is too constrained to cache the full model, provided CUDA is the primary execution path and a protected host working-set floor still fits.

## Decision
- `PINNED`: unchanged; requires cache-safe host RAM.
- `CACHED`: remains cached only when cache-safe.
- Under pressure, `CACHED -> TRANSIENT` with `fullPageInAllowed=false`.
- `TRANSIENT`: model size is no longer required to fit the host model cache budget.
- GPU-primary transient floor defaults to `operationalReserve + admissionSafety`.
- Override with `-Dkai.model.ram.gpuPrimaryTransientExecutionReserveBytes=<bytes>`.

## Safety gate
`KAISharedLlamaRuntime` selects the reduced profile only when:
1. VRAM preflight selects GPU; and
2. CUDA driver/compute has already been certified.

If final placement becomes CPU, or the model-specific CUDA production bootstrap is not ready, KAI immediately re-runs generic host admission. CPU fallback is not allowed to inherit the reduced GPU floor.

## Direct callers
Code that calls `KAIResourceManager.admitHostForExecution(...)` directly (outside `KAISharedLlamaRuntime`) remains on the generic profile by design. A caller that has independently certified CUDA GPU-primary execution should call:

```java
KAIResourceManager.admitGpuPrimaryHostForExecution(
        key, modelBytes, retentionMode, transientAllowed);
```

This explicit API prevents unrelated CPU/file-backed runtimes from accidentally receiving the reduced CUDA floor.


---

## Archivo histórico: `src/HOST-ADMISSION-ROUTING-CLOSURE-V6.54.5.md`

# KAI Engine v6.54.5 — Host admission routing closure

This iteration hardens the low-RAM GPU-primary admission work from v6.54.2–v6.54.4.

## Explicit authority APIs

The four-argument method remains the compatibility entry point for old/direct LLM callers:

```java
admitHostForExecution(model, bytes, retention, transientAllowed)
```

It may auto-route an eligible `LLM_GGUF` / `LLAMA_GGUF` request to GPU-primary adaptive admission.

New code that already knows CPU is authoritative must use one of these non-bridged paths:

```java
admitGenericHostForExecution(...)
admitCpuFallbackHostForExecution(..., reason)
```

`admitCpuFallbackHostForExecution` emits:

```text
[KAI-HOST-ADMISSION-GUARD] stage=CPU_FALLBACK_REVALIDATE ...
```

and always re-applies the generic host execution floor. It cannot be converted back to GPU-primary by the compatibility bridge.

## Shared Llama runtime closure

`KAISharedLlamaRuntime` now uses explicit authority at every load transition:

- positive GPU preflight + certified CUDA -> `admitGpuPrimaryHostForExecution`;
- CPU initial placement -> `admitGenericHostForExecution`;
- placement changes to CPU -> `admitCpuFallbackHostForExecution`;
- model-specific CUDA bootstrap failure -> `admitCpuFallbackHostForExecution`.

A GPU-primary owner also revalidates generic host RAM before a later prompt/embedding is allowed to continue on CPU when CUDA production is no longer ready. A second prompt check occurs after mixed-plan/preload so a preload failure cannot silently inherit the smaller GPU host floor.

## Compatibility bridge scope

Implicit bridging remains intentionally limited to `LLM_GGUF` / `LLAMA_GGUF`. It does not implicitly apply to:

- `MMPROJ_GGUF`;
- `TEXT_EMBEDDING_GGUF`;
- vision/audio resources;
- `PINNED` retention;
- CUDA-uncertified/failed execution;
- forced CPU placement;
- insufficient VRAM preflight.

Embedding runtimes can still use the adaptive GPU-primary estimator explicitly.

## Audit

The v6.54.5 source tree has no production four-argument host-admission caller inside KAI Engine other than the compatibility API itself; production `KAISharedLlamaRuntime` uses explicit GPU/generic/fallback methods. Four-argument calls remaining in the tree are compatibility/admission SelfTests.

`KAIHostAdmissionRoutingClosureSelfTest` certifies the routing matrix, including the reproduced ~2.24 GiB free RAM / ~4.68 GiB GGUF / RTX 4060 fixture.


---

## Archivo histórico: `src/MOE-CERTIFICATION-V6.54.15.md`

# Estado de validación V6.54.15

## Ejecutado

- Compilación global de fuentes en copia temporal de compatibilidad JDK 21: PASS. Los cambios de FFM para JDK 21 se hicieron SOLO en la copia temporal de clases CUDA; no se entregan en los fuentes.
- KAIMoEFoundationsSelfTest: PASS (topología GGUF, vistas de expertos y router Top-K).
- KAIMoEExecutionSelfTest: PASS (SwiGLU, selección, coincidencia token/batch, vistas Q4_K/Q6_K y caché lazy).
- KAIMoEIntegratedSelfTest: PASS (GGUF sintético, fromModel, forward individual, reusable y batch, KV cache).
- Certificación histórica dense KAILlamaTransformerBlockProbe: PASS.
- Certificación histórica dense KAILlamaDecoderProbe: PASS.
- Certificación histórica dense KAILlamaForwardProbe: PASS.

## No realizado

- Compilación sin adaptaciones con JDK de producción (no instalado en el entorno disponible).
- Inferencia con un Mixtral GGUF real y comparación de logits con llama.cpp.
- Pruebas CUDA en NVIDIA: exactitud, memoria VRAM, concurrencia y rendimiento.
- Optimización MoE agrupada mediante kernels especializados y residencia de expertos.
- Pruebas de integración CSF y despliegue de varios nodos.

Las regresiones sintéticas no autorizan el despliegue en producción de la ruta CUDA experimental.


---

## Archivo histórico: `src/MOE-CERTIFICATION-V6.54.19.md`

# KAI Engine V6.54.19 — MoE certification matrix

## Passed in this delivery

- Source compilation in a **temporary Java 21 compatibility copy**, substituting exactly six existing Phoenix CUDA FFM bridge source files from the previously validated Java-21 compatibility copy. No compatibility substitutions were exported.
- `KAIMoEResidencySelfTest`: bounded LRU, cache eviction, rollback and clearing.
- `KAIMoEFoundationsSelfTest`: GGUF metadata/shape detection and expert Top-K.
- `KAIMoEExecutionSelfTest`: CPU expert routing, SwiGLU, expert Q4_K/Q6_K views and token/batch consistency.
- `KAIMoEIntegratedSelfTest`: synthetic Mixtral-style GGUF, single/reusable/prefill and KV cache.
- `KAIMoEQwen3IntegratedSelfTest`: synthetic Qwen3-MoE GGUF, 128-style wider head geometry relative to embedding/head_count, FFN width, forward/reusable logits, prefill/decode, and guards for dense CUDA promotion/preload/warmup.
- Historical dense regression probe `DenseRegression`: transformer block, N-layer decoder and full forward pass.

## NOT certified

- Compilation of the unmodified project with its intended production JDK, final dependency/JAR linkage, CSF integration or workload deployment.
- Real Mixtral / Qwen3-MoE GGUF checkpoints, tokenizer prompt parity and numerical logit equality with llama.cpp.
- Actual NVIDIA CUDA execution, first-use expert numerical gate, VRAM LRU correctness under device contention, performance, CPU/GPU throughput and multi-client concurrency.
- Qwen3-MoE architectures using shared experts, dense warmup layers, grouped experts, unsupported routing semantics, MLA or any other architecture variation not explicitly recognized.

## Release gates for production

1. Clean compile and package using production JDK and all runtime dependencies.
2. Real GGUF numerical parity test against pinned llama.cpp with identical inputs, sampling parameters and quantization format.
3. CUDA real-device per-expert Q4_K/Q6_K numerical gate, cache miss and churn tests with a small VRAM cap, forced no-CUDA fallback and OOM behaviour.
4. Full regression of dense LLM CPU/CUDA and shared runtime, prefill, decode, quantized logits and concurrent jobs.
5. Performance benchmarks: tokens/s, prefill/decode latency, RAM/VRAM bytes and transfer counts. Do not enable `kai.moe.cuda.experts.enabled` by default before these gates.

This release implements the infrastructure and synthetic tests for iterations 9–12; it is NOT a statement that real-GPU and real-checkpoint certification has completed.


---

## Archivo histórico: `src/MOE-EXPERT-V6.54.9.md`

# KAI-Engine V6.54.9 — Read-only views of GGUF expert tensor planes

Added `KAIExpertTensorView`, interpreting GGUF expert weights as `ne0,ne1,n_exp`.
For fixed-block codecs (F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K,
etc.), it checks that the first dimension is quantization-block aligned,
calculates checked byte strides, and exposes a read-only `MemorySegment`
slice for one expert. Zero-copy / no eager model dequantization.

The view retains the GGUF storage lifetime: it MUST NOT outlive KAILlamaModel.
Unsupported block layouts are rejected. No GPU copies or new inference route.


---

## Archivo histórico: `src/MOE-FFN-V6.54.10.md`

# KAI-Engine V6.54.10 — Explicit dense and MoE feed-forward selection

`KAIMoEWeights` stores router + lazy-read-only expert views.
`KAILlamaFeedForwardWeights` selects DENSE vs MOE and preserves the existing
3 dense matrices and their execution semantics. `KAILlamaArchitectureConfig`
reports hasMoE()/moeConfig().

IMPORTANT: `KAILlamaTransformerBlockWeights.fromModel` refuses MOE with
an explicit UnsupportedOperationException because the CPU forward FFN is the
next milestone (iteration 5). The error protects existing dense execution
and avoids silently running a semantically invalid dense fallback.


---

## Archivo histórico: `src/MOE-FOUNDATIONS-V6.54.8-11.md`

# KAI Engine V6.54.8–V6.54.11 — MoE foundation delivery

## Scope

Four additive, separately versioned iterations on top of the supplied KAI-Engine
(v6.54.6 in KAIVersion.java; code also contains v6.54.7 scene registry).
Canonical release is **v6.54.11**. No other modules are changed.

1. V6.54.8: GGUF architecture and expert metadata detection/validation.
2. V6.54.9: 3D GGUF expert tensor views on MemorySegment with quantized strides.
3. V6.54.10: explicit `KAILlamaFeedForwardWeights` dense/MoE selection; model
   architecture exposes MoE topology; current decoder fails closed for MoE.
4. V6.54.11: F32 Top-K router and selected-expert weight normalization.

## Validation evidence

- `KAIMoEFoundationsSelfTest` passed via Java 21 --enable-preview (with
  a minimal `KAILlamaModel` test stub due to JDK mismatch); metadata, missing
  metadata, tensor shapes, unsupported layout, quantized expert views,
  data aliasing/read-only slices, Top-K stability and ties.
- New class set plus `KAILlamaArchitectureConfig` compiled in that isolated
  test with minimal stubs for existing KAILlamaModel/WeightMatrix interfaces.
- Full six-module project build, JDK 25/26 build, actual GGUF model loading,
  real MoE inference, CPU/GPU throughput, and distributed CSF tests were **not**
  performed or certified. No GPU expert execution exists yet.

## Known limitations / next iterations

- Uniform Mixtral-style llama GGUF metadata/tensor layout only. No shared or
  interspersed dense experts. Qwen3/DeepSeek variants require own rules.
- KAITensorType must know the fixed physical block size. IQ*/MXFP4 layouts
  without a known physical block byte count are not covered.
- Expert views are *not* executable 2D matrices yet: iteration 5 will provide
  CPU kernels/accessors, iteration 6 the decoder, and iteration 7+ CUDA.
- Existing dense kernels and CPU/CUDA selection are unchanged; OpenGL Compute
  is not used or proposed as a backend.

## External reference

- llama.cpp `src/models/llama.cpp`: MoE tensor names and FFN selection.
- llama.cpp `gguf-py/gguf/constants.py`: `{arch}.expert_*` metadata.
- llama.cpp `ggml_mul_mat_id` concept: batched expert indexing for future work.


---

## Archivo histórico: `src/MOE-GGUF-V6.54.8.md`

# KAI-Engine V6.54.8 — MoE / GGUF metadata and topology

Prior release: V6.54.7 (see SCENE-AGENT-HIDDEN-REGISTRY-V6.54.7.md).

Implemented `KAIMoEConfig`: detects `{arch}.expert_count`,
`{arch}.expert_used_count`, optional `{arch}.expert_feed_forward_length`.
The GGUF convention is as documented in llama.cpp's gguf-py/gguf/constants.py.
Validates positive integer dimensions, `used <= count`, router `[n_embd,n_exp]`
and three 3D expert tensors `[n_embd,n_ff_exp,n_exp]`,
`[n_embd,n_ff_exp,n_exp]`, `[n_ff_exp,n_embd,n_exp]` for each layer.

This iteration only accepts the uniform Mixtral-style llama GGUF topology.
Unrecognized MoE layouts, shared experts, mixed dense layers, and missing
mandatory metadata fail closed. Qwen/DeepSeek MoE *execution* is NOT supported.
The dense model's metadata/weights remain unchanged.


---

## Archivo histórico: `src/MOE-I10-V6.54.17.md`

# KAI Engine V6.54.17 — MoE iteration 10: VRAM cache eviction

`KAIMoEExpertCacheBudget` implements access-order bounded LRU accounting for expert matrices. On cache miss, it evicts least-recently-used **expert** device buffers (and their corresponding resident-weight handles), never dense/attention/output buffers. A cache hit refreshes LRU recency. The owning CUDA runtime serializes admission, upload, kernel execution and eviction, handles failed uploads by forgetting reservations, and releases expert buffers on model shutdown.

Counters: `kai.moe.cuda.cacheResidentBytes`, `kai.moe.cuda.cacheEvictions`. CPU GGUF source remains intact and authoritative. This is a cache for selected experts, not a fused/grouped MoE CUDA kernel. The single-matrix GPU path remains opt-in and experimentally gated.

`KAIMoEResidencySelfTest` covers cache hit, LRU replacement, strict limit, lowered VRAM budget, failed-admission rollback and clearing the cache. Real GPU memory measurements remain pending.


---

## Archivo histórico: `src/MOE-I11-V6.54.18.md`

# KAI Engine V6.54.18 — MoE iteration 11: plain Qwen3-MoE

Added GGUF `qwen3moe` expert-count, selected-expert, expert-FFN width, scaled router weighting and the plain expert SwiGLU layout (`ffn_gate_inp`, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`). `KAILlamaArchitectureConfig` respects separate attention `key_length`/`value_length` rather than assuming `embedding_length / attention.head_count`; per-head Q/K normalization and the separate RoPE topology are handled by the existing Qwen3 attention path.

Dense `.feed_forward_length` metadata must not override `.expert_feed_forward_length` in MoE execution scratch. Reusable and full `forwardToken` paths now allocate query and KV workspaces independently. CUDA resident GQA and dense FFN scheduling are not used for unsupported MoE head geometries.

This is deliberately **not** blanket Qwen3-MoE support. Shared experts, leading dense blocks, alternating MoE/dense layers, expert groups and other gating rules remain fail-closed. `KAIMoEQwen3IntegratedSelfTest` exercises a synthetic GGUF with wider attention heads and differing dense/expert widths. A real Qwen3-MoE checkpoint is still needed for numerical certification.


---

## Archivo histórico: `src/MOE-I12-V6.54.19.md`

# KAI Engine V6.54.19 — MoE iteration 12: regression, certification safeguards and release

Source-level and synthetic GGUF tests cover Mixtral-style routing, expert Q4_K/Q6_K CPU matrices, Qwen3-MoE widened attention, Top-K, SwiGLU, single-token/prefill/reusable decoding and KV cache consistency. Additional Qwen3 synthetic model validation compares full forward logits against reusable forward logits.

The dense-model CUDA quantization plan, mixed-plan promotion, preload and warmup are explicitly excluded for MoE. An optional expert CUDA operation now has an **independent per-matrix numerical probe** before it can execute a real token; failures fall back to CPU and do not poison the global dense CUDA status. It is still OFF by default, and the numerical probe itself has not been executed on NVIDIA hardware.

Only changes to KAI-Engine are included; KAI core, Falcon-CSF interfaces and other component version numbers are unchanged. See `MOE-CERTIFICATION-V6.54.19.md` for exact scope, risks and remaining steps.


---

## Archivo histórico: `src/MOE-I5-V6.54.12.md`

# Iteración 5 — V6.54.12: Motor CPU MoE

Se agregó `KAIMoEExecutor` para SwiGLU Mixtral, con `router logits -> TopK -> gate/up -> SiLU(gate)*up -> down -> suma ponderada`. Los pesos expertos permanecen en memoria GGUF; `KAILlamaWeightMatrix.fromExpertView` crea una vista 2D para un experto bajo demanda. `KAIMoEWeights` conserva esa vista por experto/capa, sin convertir todos los tensores.

Formatos: F32/F16/BF16 y cuantizados (prioridad Q4_K/Q6_K). Para Q4_K/Q6_K usa las primitivas CPU ya existentes; no usa OpenGL. Validación: MoE sintético F32, Top-K y cálculos de referencia, vistas Q4_K y Q6_K, tests de fundamento previos.

Límites: no se ha verificado la calidad numérica contra un GGUF Mixtral real cuantizado; el sistema no implementa routing DeepSeek ni Qwen3-MoE.


---

## Archivo histórico: `src/MOE-I6-V6.54.13.md`

# Iteración 6 — V6.54.13: Integración con decoder

`KAILlamaTransformerBlockWeights` conserva la FFN densa y admite `KAIMoEWeights` de manera mutuamente exclusiva. `KAILlamaTransformerBlock` llama al ejecutor MoE en token, decode reutilizable y prefill, sin cambiar atención/RoPE/KV de modelos densos. `KAILlamaDecoderWeights.hasMoE()` bloquea el checkpoint CUDA residente de FFN no certificada para capas MoE.

Nueva prueba `KAIMoEIntegratedSelfTest`: construye modelo GGUF sintético con tensores de expertos en almacenamiento real, carga `fromModel`, compara las salidas de token individual, prefill y decode reutilizable, y revisa los KV caches. Pasó con CPU.

El primer Mixtral real, tokenizer y logits completos con cuantización requieren prueba física posterior.


---

## Archivo histórico: `src/MOE-I7-V6.54.14.md`

# Iteración 7 — V6.54.14: Ruta CUDA de expertos (experimental)

El selector de experto aprovecha, sin modificar los kernels densos, `KAICudaQ4KRuntime.execute` a través de `KAILlamaWeightMatrix.matVecInto` para matrices Q4_K/Q6_K individuales. La selección queda restringida por `kai.moe.cuda.experts.enabled=true` y las certificaciones globales existentes de tipo de tensor. Si la ejecución CUDA no se admite, se conserva fallback CPU exacto.

**Por seguridad está desactivada por defecto.** No se ha podido certificar en GPU física, medir el costo de H2D/D2H, VRAM ni construir un kernel agrupado MoE. La ruta CUDA residente de FFN densa continúa inhabilitada en capas MoE. El estado de esta iteración es **integración experimental, no CUDA MoE certificado**.


---

## Archivo histórico: `src/MOE-I8-V6.54.15.md`

# Iteración 8 — V6.54.15: Agrupación y reutilización

La ruta prefill evalúa Top-K una vez por token, procesa los expertos en grupos de ID y conserva la suma en orden de prioridad del router para reproducibilidad. `KAIMoEWorkspace` reutiliza scores, gate, up, activación y contribución durante decode. El cache lazy por experto evita reconstruir matrices cada token.

Esto no es un GEMM MoE fusionado: el prefill agrupa selección y pesos, no ejecuta todavía un kernel de multiplicación por lotes para un experto. Los costes de lanzamientos CUDA, batch, y residencia selectiva deberán optimizarse y medirse con modelos reales.

Prueba de equivalencia batch contra ejecución individual: PASS.


---

## Archivo histórico: `src/MOE-I9-V6.54.16.md`

# KAI Engine V6.54.16 — MoE iteration 9: hybrid CPU/CUDA residency

Base: V6.54.15. The source-owned GGUF expert views remain available on host RAM or mapped storage. A new opt-in CUDA expert path uses Q4_K and Q6_K kernels without evicting dense FFN, attention or output weights. Rejection of CUDA admission always leaves the CPU expert calculation available.

An LRU device cache admits **only** individually selected expert matrices whose names contain `#expert=`, with strictly bounded resident byte budget. GPU expert code is OFF by default and not certified for NVIDIA hardware. No OpenGL Compute path was introduced.

Configuration (experimental only): `-Dkai.moe.cuda.experts.enabled=true` and `-Dkai.moe.cuda.cacheMiB=<positive MiB>`; the CUDA driver must pass its existing certification gate. Enabling an experiment is not a production approval.


---

## Archivo histórico: `src/MOE-ROUTER-V6.54.11.md`

# KAI-Engine V6.54.11 — Stable F32 Top-K router

`KAIMoERouter.select(logits, k)` returns selected expert IDs and weights,
with deterministic tie-break (smallest expert index), finite-logit checks,
max-subtracted softmax and normalization among selected experts. This is
suitable for the Mixtral-style selected-expert weight scheme.

`GLOBAL_SOFTMAX` keeps the original global probability mass for architectures
that do not renormalize Top-K. This mode is NOT yet tied to a model architecture.
Neither routing method executes experts or changes existing CUDA/CPU kernels.

Self-test: `cl.mc3d.kai.llama.KAIMoEFoundationsSelfTest`.
The isolated tests run under Java 21 preview with a minimal model-interface
fixture, while the production project requires its intended JDK and all
external dependencies. See the combined documentation for limitations.


---

## Archivo histórico: `src/MULTIMODAL-MARQO-COMPATIBILITY-V6.54.6.md`

# KAI Engine v6.54.6 compatibility remediation

## Root cause
The coordinated Marqo release used a v6.42.1 Engine source base despite
KAI-Multimodal relying on later KAI Engine APIs present in v6.54.5.
A KAI-Engine JAR compiled from that older branch causes 19 javac errors.

## Repair
Fork v6.54.5, retain every prior Engine implementation byte-for-byte except
README, KAIVersion, capability registry and registry self-test. Cherry-pick
only the three Marqo KAI capability descriptors from v6.42.1.
The descriptors remain planner-hidden and nonexecutable until certification.

## Building in NetBeans
1. Back up the current KAI-Engine project and JAR.
2. Update its sources to v6.54.6; Clean and Build KAI-Engine with the required JDK.
3. Ensure KAI-Multimodal's project libraries reference this rebuilt Engine JAR,
   not the prior v6.42.1 JAR; remove duplicate older Engine JARs in classpath.
4. Clean and Build KAI-Multimodal, then run functional memory/residency tests.
5. Also verify KAI, KAI-Vision and other components against same Engine JAR.

## Scope and validation
The capability-package Java self-test checks preservation of the Kokoro
language parameter, all prior capabilities and Marqo hiding. Source API
contracts for KAI-Multimodal were verified against original v6.54.5.
Not a claim of full compiled multimodal/runtime certification.


---

## Archivo histórico: `src/SCENE-AGENT-HIDDEN-REGISTRY-V6.54.7.md`

# KAI-Engine v6.54.7: capacidad interna de escenas multiclase

Base v6.54.6. Se incorpora exclusivamente el descriptor oculto `vision.scene-multiclass` a `KAICapabilityRegistry`, junto con el ajuste de su self-test. Las capacidades Marqo existentes permanecen igualmente ocultas; no se modifican RAM/VRAM, residencia, `KAIModelLease`, `HostExecutionAdmission`, ni la política de recursos.

La ejecución real, el control de los modelos, el gobierno de los agentes y cualquier interacción CSF corresponden a la aplicación KAI, no a KAI-Engine ni KAI-Vision.


---

## Archivo histórico: `src/UTF8-STREAM-V6.54.20.md`

# KAI-Engine v6.54.20 — Iteración 2: streaming UTF-8 incremental

Base v6.54.19. `KAIIncrementalUtf8` reemplaza la búsqueda del prefijo UTF-8 en
`KAIStreamingTokenDecoder` con decodificación incremental de secuencias completas
(incluye rangos Unicode válidos y detección de secuencias ilegales). Un token de
continuación 0xA1 sin cabecera, observado en el registro Qwen3 como `¡`, pasa a
representarse `¡` mediante recuperación Latin-1 visible en el laboratorio; los
bytes ilegales no imprimibles se escapan como `\xNN`. Una secuencia válida
C2 + A1 dividida entre tokens se convierte naturalmente en un solo `¡`.
Se agrega `finish()` para vaciar el último sufijo sin insertar U+FFFD.

Pruebas: `KAIIncrementalUtf8SelfTest` (13 condiciones) y
`StreamingIntegrationSmoke` (9 condiciones con vocabulario BPE real y un
stub del contrato de Llama; prueba realizada fuera del ZIP).
El cambio no modifica el muestreador, los pesos, la cuantización, CUDA ni
las rutas de otros tokenizadores.

