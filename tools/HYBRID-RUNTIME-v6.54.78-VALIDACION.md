# KAI-Engine v6.54.78 — Contexto híbrido de texto, iteraciones 1+2+3+4

## Alcance

- El mismo `KAILlamaRuntime` selecciona el creador de contexto a partir de `general.architecture`.
- Las arquitecturas sin creador registrado (incluyendo Qwen3-VL) siguen utilizando el `KAILlamaInferenceEngine` original, sin reemplazar `forward()`, `forwardBatch()` ni `forwardReusable()`.
- Qwen3.5 enlaza la sesión `KAIExecutionSession` (capas recurrentes + capas KV), el `KAILlamaDecoder.forwardArchitectureGraph`, la proyección de logits y el sampling existentes.
- `KAISharedLlamaRuntime` usa memoria recurrente fija y KV solo para capas de atención, sin introducir un motor de generación paralelo.
- El enlace de tensores admite tanto `attn_qkv.weight` + `attn_gate.weight` como `attn_qkv_gate.weight`, y tanto `ssm_beta.weight` + `ssm_alpha.weight` como `ssm_beta_alpha_cat.weight`. El corte se efectúa sobre el resultado de `matVec`, no sobre bloques cuantizados IQ4_XS.
- `ssm_a` GGUF se transforma del coeficiente negativo almacenado al logaritmo esperado por el núcleo recurrente, sin cambiar sus pruebas sintéticas.

## Validación ejecutada en este entorno

- Java 21: 44 comprobaciones del grafo agnóstico, pruebas de proyecciones fusionadas, planificación con estado fijo, 32 tokens con checkpoint/restablecimiento de DeltaNet.
- Java 21: compilación aislada del adaptador de contexto con dependencias de prueba, verificando despacho, logits, preflight y reset/cierre. **No es compilación integral Java 25**.
- No se dispone de `Qwen3.5-9B-IQ4_XS.gguf`, `mmproj-F16.gguf` ni NVIDIA CUDA del equipo final en este entorno.

## Prueba necesaria en Windows

1. Compilar KAI-Engine v6.54.78 bajo GraalVM Java 25, con las dependencias reales de NetBeans.
2. Ejecutar `src/tools/validate_hybrid_v6_54_78.ps1`.
3. Con `CompiledClassPath` de tu proyecto y `RealGGUF` de 9B, ejecutar `KAIQwen35RuntimeGGUFProbe` para un token de texto.
4. Comparar ID de token y logits con llama.cpp para el mismo prompt, plantilla y parámetros. Verificar al menos dos tokens y continuidad de 2+N.
5. Repetir toda la batería de texto/imágenes/video Qwen3-VL antes de marcar la versión como BASE.

## Limitaciones importantes

- **No declarar certificación Qwen3.5-9B-IQ4_XS** sin comparación numérica real.
- Bloqueo intencional de M-RoPE multimodal, secuencias múltiples y operadores de arquitectura CUDA no certificados.
- Los modelos/adaptadores GGUF desconocidos siguen rechazándose si su motor no dispone de operadores completos; no existe soporte automático de cualquier arquitectura arbitraria.
- El camino de Qwen3.5 en el grafo es CPU de referencia; no se ha reemplazado el pipeline CUDA optimizado de Qwen3-VL.
