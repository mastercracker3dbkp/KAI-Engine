# KAI-Engine v6.54.72 — Integración experimental Qwen3.5 (no certificada)

Base inmutable: KAI-Engine v6.54.71. KAI v6.152.160 NO se modifica.

## Cambios verificables

- `KAIQwen35DeltaLayer`: CPU per-token para una **subcapa recurrente** Qwen3.5: proyecciones Q/K/V/Z y alfa/beta, convolución causal con SiLU, `-exp(A_log)*softplus(alpha + dt_bias)`, actualización Gated DeltaNet persistente, RMSNorm por cabeza con compuerta SiLU y proyección de salida. Acepta operadores de multiplicación matriz-vector para no acoplarse a GGUF durante las pruebas matemáticas.
- `KAIQwen35DeltaGGUFWeights`: binding opcional de pesos GGUF con validación estricta de dimensiones y separación de capas lineales; usa `KAILlamaWeightMatrix` y el router existente. Solo soporta el esquema **no fusionado** de matrices; las variantes GGUF fusionadas se rechazan explícitamente hasta mapearlas.
- `KAILlamaWeightMatrix.matVec()`: se incorpora la delegación de `IQ4_NL`/`IQ4_XS` a `matVecInto()` ya disponible en v6.54.71. Se detectó que los formatos se cargaban, pero `matVec` no los despachaba. No se modifica ningún kernel ni la política de certificación.
- `KAIQwen35ImagePatchProcessor`: entrada Conv3D para un par temporal de fotogramas **distintos**, con PTS ascendentes; no se duplica un único fotograma cuando hay dos imágenes de video. La función existente de fotografía estática conserva su replicación legítima.
- Nuevas pruebas: `KAIQwen35DeltaLayerSelfTest` y `KAIQwen35VideoPatchSelfTest`.

## Estado por requisito solicitado

1. **Decoder híbrido Qwen3.5:** parcial. La subcapa recurrente proyectada funciona en pruebas aisladas; falta conectar los pesos al decoder principal, las capas de atención completa, FFN, embeddings/tokenizer, logits y el estado por contexto.
2. **Generación autoregresiva e IQ4_XS:** IQ4 ahora llega por `matVec`; la subcapa conserva prefill/decode. **Aún no genera texto Qwen3.5** ni ha sido probada con GGUF IQ4 real.
3. **CUDA:** conservado el kernel experimental previo. No se promovió a producción ni se probó físicamente; faltan integración con las capas, gestión de memoria residente y paridad en la RTX 4060.
4. **Imágenes y video:** preparado el prefill de imágenes y par temporal con PTS originales, **sin ejecutar pesos del mmproj ni el decoder multimodal**. Queda pendiente implementar y certificar Qwen3.5 visual completo, incluyendo M-RoPE nativo.

## Verificación ejecutada (entorno disponible Java 21)

```bash
javac -d test-classes src/cl/mc3d/kai/llama/KAIQwen35GatedDeltaCore.java src/cl/mc3d/kai/llama/KAIQwen35DeltaLayer.java src/cl/mc3d/kai/llama/KAIQwen35DeltaLayerSelfTest.java
java -Djava.awt.headless=true -cp test-classes cl.mc3d.kai.llama.KAIQwen35DeltaLayerSelfTest

# Compilar además HybridProfile, VisionPreflight, ImagePatchProcessor, VideoPatchSelfTest:
java -Djava.awt.headless=true -cp test-classes cl.mc3d.kai.llama.KAIQwen35VideoPatchSelfTest
```

Los archivos dependientes de Java 25/FFM requieren compilación real en GraalVM Java 25 del usuario.
No se dispone aquí de RTX 4060, los pesos Qwen3.5 GGUF de 5 GB ni su `mmproj`; no hay certificación CPU/CUDA ni inferencia real.

## Criterios para desbloquear Qwen3.5

- Ejecutar con GGUF real `qwen35`, mapear todos los tensores sin omisiones y validar lectura IQ4_XS.
- Completar y comparar por capa decoder híbrido, M-RoPE, atención recurrente y completa, FFN, generación y logits contra `llama.cpp`/Transformers.
- Ejecutar `mmproj` de Qwen3.5, comprobar embeddings visuales/posiciones antes de conectar a video.
- Comprobar numéricamente CPU/CUDA sobre RTX 4060 y las regresiones Qwen3-VL, Q4_K/Q6_K/IQ4.
- Hasta entonces, mantener `VIDEO_QWEN35_HYBRID_ARCHITECTURE_NOT_IMPLEMENTED`; **no sustituirlo por fallback al decoder Qwen3-VL**.

Fuentes de referencia: https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp y https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py
