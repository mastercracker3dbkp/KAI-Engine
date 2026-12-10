# KAI-Engine v6.54.80 — M-RoPE metadata GGUF

## Regresión reproducida

Al ejecutar Qwen3.5-9B en el flujo visual de KAI, `KAIQwen35GatedAttentionGGUFWeights.load` invocaba `KAIQwen35Mrope.rotaryDimensions`, que rechazaba el array de secciones con `QWEN35_MROPE_GGUF_SECTIONS_REQUIRED`.

`KAIBasicGGUFLoader.readArray` materializa todos los arrays GGUF como `Object[]`. El lector anterior de `KAIQwen35Mrope` admitía `Number[]` y arrays primitivos, pero no `Object[]`; el resultado era un rechazo de tipo, no evidencia suficiente de que faltara la clave GGUF.

## Cambio

El nuevo parser de cuatro secciones acepta `Object[]`, `Number[]` (por herencia de `Object[]`), `int[]`, `long[]` y `List<?>`. Cada elemento se convierte sin truncamiento y se verifica: entero, no negativo, `int` representable, suma finita, 4 componentes y dimensión rotatoria par compatible con el tamaño de cabeza y con el valor explícito `qwen35.rope.dimension_count` si existe. No se incorpora geometría por defecto cuando falta el array.

No se modifica el orden ni la matemática de M-RoPE ni el runtime Qwen3-VL. El error por secciones ausentes permanece deliberadamente para los GGUF que realmente no declaran la clave.

## Ejecutar pruebas

```powershell
powershell -ExecutionPolicy Bypass -File src/tools/validate_mrope_v6_54_80.ps1
```

Tras Clean & Build de KAI-Engine v6.54.80 con GraalVM Java 25, mantener KAI v6.152.164 y ejecutar primero la prueba real de un token de texto (sin Whisper/video):

```powershell
java --enable-native-access=ALL-UNNAMED -cp "build/classes;lib/*" cl.mc3d.kai.llama.KAIQwen35RuntimeGGUFProbe "C:\aplicaciones\llm\Qwen3.5-9B-IQ4_XS.gguf" "Hola" 1
```

**Nota:** no se ha podido probar aquí el GGUF real. La continuación del flujo podría detectar otra incompatibilidad independiente en tensores, semántica de M-RoPE, inferencia IQ4_XS, mmproj o CUDA. No constituye certificación productiva.
