# KAI-Engine v6.54.84 — Qwen3.5 1+2+3+4: contraste matemático y prueba de texto

**Base:** v6.54.83. **Aplicación compatible:** KAI v6.152.164, sin modificar.

## Fuentes de referencia consultadas el 18-11-2026
- llama.cpp: `src/models/qwen35.cpp`, `src/models/delta-net-base.cpp`, `conversion/qwen.py`.
- Hugging Face Transformers: `src/transformers/models/qwen3_5/modeling_qwen3_5.py`.
- MNN: discusión `alibaba/MNN#4354`, soporte Qwen3.5.

## I1: disposición de cabezales V
- El conversor GGUF de llama.cpp permuta las V de agrupadas (HF, `repeat_interleave`) a intercaladas/tiled (GGUF, `repeat`): K del head V `h` = `h % keyHeads` para pesos GGUF convertidos.
- `KAIQwen35GatedDeltaCore.HeadLayout` permite ambos órdenes. El constructor de 4 parámetros conserva el comportamiento histórico agrupado; solo el adaptador de grafo GGUF selecciona explícitamente `TILED_GGUF`.
- No volver a permutar el tensor dentro de KAI: el conversor ya permutó las filas de V/Z/alpha/beta, los pesos de convolución V, parámetros SSM y las columnas de salida; permutar dos veces sería incorrecto.
- Los checkpoints se ligan a la disposición de cabezales y rechazan restauraciones cruzadas.

## I2: recurrencia y normalización
- El cálculo L2 por Q/K (epsilon 1e-6), escalado de query por `sqrt(keyDim)`, sigmoid(beta), log-decay negativo (`ssm_a * softplus(alpha + dt)`), actualización por delta, gated RMS norm + SiLU y causal depthwise conv coinciden estructuralmente con la referencia pública.
- La lectura de `ssm_a` ya convertía coeficiente negativo GGUF a log-amplitud y se conserva. Se agrega validación de que la anchura del valor y la de la clave sean iguales para esta ruta GGUF, como requiere `ggml_gated_delta_net` actual. Se endurece verificación de rango y rango de tensores vectoriales y la invalidez de estado cuando un `Error` corta el token.
- `KAIQwen35GGUFHeadLayoutSelfTest` compara 60 pasos de recurrencia y 57 de convolución en los dos formatos, incluyendo checkpoint y estado completo: **referencia sintética, no paridad con pesos reales**.

## I3: full attention/M-RoPE y FFN
- Se conservaron la Q/G intercalada, RMSNorm separado Q/K, M-RoPE parcial, GQA causal, sigmoid de puerta, salida y las dos conexiones residuales con SwiGLU. No hubo evidencia suficiente para alterar numéricamente estos operadores.
- La regresión de atención completa prueba que los logits intermedios (salida del bloque de atención) son iguales entre RoPE temporal y M-RoPE cuando los cuatro ejes coinciden, y que un eje visual distinto modifica el resultado sin desincronizar KV.
- Se conserva la lógica explícita del scheduler M-RoPE y las pruebas previas; no introducir ningún segundo decoder.
- Se añade traza de primer token tras cada bloque de cuatro capas (incluida atención completa) con RMS y tiempo de esa capa; no afecta los vectores de inferencia.

## I4: certificación del primer token
- `KAIQwen35RuntimeGGUFProbe` ahora imprime tokens de prompt, latencia de prefill, top-5 de logits e IDs generados; permite comparar exactamente con llama.cpp el mismo GGUF y el mismo prefijo tokenizado.
- `KAIQwen35HybridInferenceEngine.decode()` anuncia avance del primer token y cada 16 tokens de prefill. No oculta que la ruta híbrida CPU aún recorre tokens de manera secuencial (el prefill vectorizado se abordaría en la iteración 5).
- **Esta entrega no incluye el GGUF real IQ4_XS y no dispone aquí de Java25/CUDA**, por lo que NO se ha demostrado generación ni paridad numérica con llama.cpp en el modelo completo. No declarar certificada la iteración 4 hasta comparar top-5/logits/IDs en el equipo real.

## Comandos

Pruebas Java21+ portátiles desde la raíz del proyecto:

```powershell
powershell -ExecutionPolicy Bypass -File src/tools/validate_qwen35_text_v6_54_84.ps1
```

Prueba GGUF con Java 25, con classpath ya generado por el proyecto NetBeans:

```powershell
java --enable-native-access=ALL-UNNAMED -cp "build/classes;../deps/*" cl.mc3d.kai.llama.KAIQwen35RuntimeGGUFProbe "C:\aplicaciones\llm\Qwen3.5-9B-IQ4_XS.gguf" "Hola" 1
```

Comparador llama.cpp: usar **IDs de prompt idénticos**, misma plantilla y mismos parámetros, no solo la cadena visual `Hola`. Los logits pueden variar con cuantización o backend; comparar una referencia numérica antes de marcar PASS.

## Integridad
- ZIP completo y ZIP solo cambios bajo una única raíz `src/`. `src/README.md` incluye este historial acumulativo. Archivos anteriores no modificados conservados byte a byte.
