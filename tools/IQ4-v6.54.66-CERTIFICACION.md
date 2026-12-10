# Certificación física IQ4_NL / IQ4_XS — v6.54.66

## Requisitos

- GraalVM Java 25, NVIDIA con Driver CUDA, KAI-Engine compilado con dependencias originales.
- Los tensores IQ4 reales y el GGUF deben obtenerse legítimamente; no se incluyen pesos.
- Ejecutar en una JVM limpia para comparar CPU y GPU; no forzar propiedades de certificación a `true`.

## Pruebas

1. Compilar **todo el proyecto** NetBeans con Java 25 y registrar errores/advertencias.
2. Prueba CPU:
   `java --enable-native-access=ALL-UNNAMED -cp <RUTA_CLASSES_Y_DEPENDENCIAS> cl.mc3d.kai.llama.KAIIQ4CertificationProbe`
3. Prueba CUDA física:
   `java --enable-native-access=ALL-UNNAMED -cp <RUTA_CLASSES_Y_DEPENDENCIAS> cl.mc3d.kai.llama.KAIIQ4CertificationProbe --cuda`
4. Opcionalmente comprobar bytes de un tensor real extraído del GGUF (sin cabecera):
   `...KAIIQ4CertificationProbe --cuda --nl=C:\modelos\tensor_iq4_nl.bin --xs=C:\modelos\tensor_iq4_xs.bin`
   Cada fichero representa una fila empaquetada; el cálculo no valida por sí solo la carga de un modelo GGUF.
5. Ejecutar por separado modelos GGUF IQ4_NL/IQ4_XS completos con KAI-Engine y registrar: load, primer prefill, primer decode, ejecuciones y fallbacks por formato, comparación de logits CPU/CUDA, memoria y tiempo. Si solo hay un tipo en el GGUF, el otro sigue pendiente.
6. Ejecutar pruebas de regresión con un modelo previamente funcional Q4_K_M/Q5_K/Q6_K y comprobar que los outputs y gates existentes no cambian.
7. Comparar contra GGML/llama.cpp usando las **mismas filas empaquetadas** y los **mismos vectores FP32**; los casos sintéticos solo demuestran consistencia entre implementaciones KAI, no paridad independiente con GGML.

## Criterio

`PASS` físico requiere ambos tipos con un modelo real, comparación independiente GGML, sin errores de carga ni resultados no finitos, verificación numérica GPU/CPU y ninguna regresión de formatos previos. Si falta cualquier requisito, estado **PENDIENTE** o **FAIL**, nunca `CERTIFIED`.

## Límites

La prueba usa 9 filas y columnas de 1, 2 y 8 bloques para encontrar errores de alineación y límites. El PTX implementa actualmente matvec por fila, no una vía Tensor Core optimizada; inferencia y rendimiento reales siguen pendientes hasta ejecutarse sobre NVIDIA.
