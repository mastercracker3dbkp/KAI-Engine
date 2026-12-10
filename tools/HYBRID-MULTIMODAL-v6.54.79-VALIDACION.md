# KAI-Engine v6.54.79 — Qwen3.5 multimodal (iteraciones 5–8)

## Alcance implementado

1. **Proyector real → embeddings → decoder compartido.** `KAIQwen35ProjectorGGUF` inspecciona únicamente el encabezado GGUF (sin cargar pesos visuales) y valida con `KAIQwen35VisionPreflight` el modelo de texto, la familia, el tipo `qwen3vl_merger`, dimensión de salida, geometría y presencia de tensores `v.*` y `mm.*`. La aplicación KAI utiliza su codificador real `KAIMultimodalCpuReference.encodeImagesDetailed`; los vectores resultantes se entregan a `KAILlamaEmbeddingComposer`, que ahora dispone de una ruta híbrida exclusiva que lee embeddings cuantizados GGUF del propio modelo y no instancia el Transformer Qwen3-VL.
2. **M-RoPE y continuidad.** `KAIQwen35Mrope` obtiene las secciones y el tamaño rotatorio parcial de `qwen35.rope.dimension_sections` (y `dimension_count` cuando existe); no presume que toda la cabeza gira. `KAIQwen35RopeSchedule` conserva el cursor lógico multieje por contexto. Las capas de atención con compuertas aplican RoPE al Q/K mediante las coordenadas `[t,x,y,z]` (frecuencias T/H/W intercaladas), manteniendo los índices KV físicos consecutivos. Los lotes mixtos pasan posiciones explícitas por `KAILlamaBatch`. La continuación de texto usa el cursor siguiente a la última posición visual; los fallos invalidan sesión y obligan a reset.
3. **Política CPU/CUDA.** `KAIExecutionBackendCoverage` inspecciona la decisión de cada operador y falla antes de ejecutar si falta un kernel. Qwen3.5 sigue en `CPU_GRAPH_REFERENCE` y no anuncia certificación CUDA. KAI no invoca los precargadores del Transformer convencional para Qwen3.5; Qwen3-VL permanece intacto.
4. **Regresiones.** Tests portátiles para M-RoPE, selección de backend, header/proyector, composición texto/imagen mediante stubs, estados recurrentes, proyecciones fusionadas, preparación temporal de dos fotogramas y grafo común. Script `validate_multimodal_v6_54_79.ps1` más regresiones anteriores.

## Condiciones que NO están certificadas

- **GGUF Qwen3.5-9B-IQ4_XS real:** no está presente en el contenedor; NO se validaron logits ni coincidencia token por token frente a llama.cpp.
- **mmproj-F16 real:** el código ahora consume la salida real del codificador existente, pero no hemos podido ejecutar este codificador con los pesos y los vídeos en el entorno Java25 del usuario.
- **CUDA híbrido:** no se implementaron ni certificaron nuevos kernels recurrentes Qwen3.5. El grafo híbrido continúa usando los operadores CPU de referencia; los tests de selección CUDA usan kernels simulados, NO una RTX4060 real.
- **Video y Qwen3-VL productivo:** los nuevos datos de PTS deben estar intercalados como texto según la convención existente de Qwen3-VL; no se inventa una escala temporal. Falta una ejecución integral de los videos reales y regresión multimodal Qwen3-VL en Java25.
- **M-RoPE matemático:** pruebas portátiles de secciones y ejes no sustituyen comparación de tensores frente a llama.cpp para un GGUF real.
- **Compilación integral:** la máquina de pruebas ofrece Java21, no GraalVM Java25; algunas clases Java25 FFM se verificaron solo indirectamente o con stubs portátiles.

## Pruebas realizadas localmente

- Grafo de ejecución y scheduler: **44 pruebas portátiles**, PASS.
- Qwen3.5 M-RoPE, secciones, cursor y fallos: **22 comprobaciones**, PASS.
- Backend por operador CPU/CUDA y rechazo de CUDA no certificado: **3 condiciones**, PASS.
- Atención con compuertas y bloque residual/FFN sintético: PASS.
- Proyecciones fusionadas y DeltaNet CPU, reset/checkpoint: PASS.
- Preparación de imagen y par temporal de video: PASS (Java headless).
- GGUF miniatura: verificación de encabezado, geometría, nombres de tensores y rechazo de familia discordante: PASS.
- Compositor híbrido: texto + cuatro embeddings visuales, M-RoPE y rechazo de dimensiones erróneas: PASS **con stubs** (no pesos GGUF reales).
- Adaptador de ciclo de vida mixto: PASS **con stubs**.

## Próximos pasos de certificación en el equipo del usuario

1. Compilar **KAI-Engine v6.54.79** con GraalVM Java25 y **KAI v6.152.164**. No sustituir los dos proyectos de manera aislada.
2. Ejecutar `KAIQwen35RuntimeGGUFProbe` con `Qwen3.5-9B-IQ4_XS.gguf`, un token, y contrastar con la misma plantilla/tokenización en llama.cpp. Si falla el tensor/binding, conservar el error exacto.
3. Ejecutar una imagen con el `Qwen3.5-9B-mmproj-F16.gguf` correcto. Verificar el registro `[KAI-QWEN35-MMPROJ]` y el primer token; comparar embeddings/logits.
4. Ejecutar video corto, comprobar PTS ordenados, M-RoPE, sesiones 1+N y ausencia de estados reciclados tras fallos.
5. Ejecutar regresión Qwen3-VL de texto/imagen/video en la misma GPU y contrastar latencias/números.

El resultado es **experimental**, no BASE certificada ni habilitación CUDA híbrida real.
