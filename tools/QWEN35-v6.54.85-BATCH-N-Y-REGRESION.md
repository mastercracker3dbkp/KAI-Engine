# KAI-Engine v6.54.85 — Iteraciones 5–8: alcance real y pendientes

Base: v6.54.84; KAI v6.152.164 sin modificación de fuentes. El decoder de Qwen3-VL mantiene intacto su camino existente de KV/DeepStack y su ejecutor de prefills.

## Iteración 5: batch por capas

- `KAIExecutionGraphExecutor.executeLayerMajor` ejecuta un grafo lineal con **todos los tokens de un nodo antes de pasar al siguiente nodo**; KV/DeltaNet avanzan causalmente en cada capa y se confirma una única transacción por lote con `KAIExecutionSession.beginBatch/commitBatch`. No existe reintento después de cambiar estados.
- `KAILlamaDecoder.forwardArchitectureGraphBatch` es una ruta compartida optativa. Solo `KAIQwen35TextGraphRuntime.evaluateBatch` la usa en Qwen3.5; el camino Qwen3-VL no se alteró.
- `KAIQwen35RopeSchedule.prepareBatch/commitBatch` mantiene 4 ejes M-RoPE, incluyendo cursor lógico y fotogramas, sin publicar posiciones de una transacción que falla.

## Iteración 6: Batch-N de pesos cuantizados y selección CUDA

- `KAIQwen35DeltaLayer.Projection.BatchOperator` permite proyecciones en lote, sin cambiar el constructor público ni el tipo de retorno `Projection`.
- El adaptador GGUF registra **los mismos** `KAILlamaWeightMatrix` y `KAITensorExecutionRouter` usados por el runtime compartido, y para B>1 llama a `matBatchMeasured`, que admite Batch-N Q4_K, Q6_K, Q5_K, IQ4_XS y tipos All-Q con la ruta CUDA existente cuando se certifica por tensor y fallback CPU por tipo. No se implementó ni se certificó un **kernel fusionado de Gated DeltaNet CUDA**. Los bloques compuestos siguen etiquetados CPU; sus proyecciones pueden ejecutar CUDA por separado.
- Gated DeltaNet prepara QKV/alpha/beta/gate por lote y mantiene conv/recurrencia en orden causal. GatedAttention prepara Q/G/K/V por lote y mantiene append KV causal. SwiGLU FFN del bloque híbrido procesa sus tres proyecciones mediante Batch-N.
- `KAIQwen35FusedProjections.slice` conserva Batch-N si el GGUF tiene pesos concatenados. Los resultados numéricos siguen sometidos a pruebas contra llama.cpp con el GGUF real.

## Iteración 7: imagen/video

- Regresión de preparación de parches, 4 ejes M-RoPE y **2251 entradas / 5 sublotes (512+512+512+512+203)**; los timestamps requieren una conversión modelo-específica que no se inventa en el scheduler. No se modificó el codificador visual real ni se afirma que las imágenes hayan producido texto.
- En entorno local real se requiere probar mmproj F16 y un video completo y comparar coordenadas y salida con llama.cpp.

## Iteración 8: regresión, alcance y ejecución real

- `src/tools/validate_qwen35_batch_v6_54_85.ps1`: test portátil, opción `-EngineProject` para Clean+Build con JDK25, `-DependentProjects` para KAI/AVVA/MultiModal/Vision y `-ModelPath` / `-MmprojPath` para verificación real.
- Los ZIP completos preservan todos los archivos no modificados de v6.54.84. Las API existentes conservan firmas; se añadieron métodos y subinterfaces optativos.
- En este entorno solo existe OpenJDK21, sin GraalVM25, RTX4060, GGUF IQ4_XS ni fuentes de AVVA/MultiModal/Vision; no se puede afirmar que esos proyectos compilen, que la ruta CUDA real se haya ejecutado o que el modelo ya genere tokens. Usar la prueba de Windows y comparar logits con llama.cpp.

## Ejemplos

```powershell
powershell -ExecutionPolicy Bypass -File src/tools/validate_qwen35_batch_v6_54_85.ps1

powershell -ExecutionPolicy Bypass -File src/tools/validate_qwen35_batch_v6_54_85.ps1 `
  -EngineProject 'C:\aplicaciones\NetBeansProjects\NetBeansProjects\KAI-Engine' `
  -DependentProjects @('C:\aplicaciones\NetBeansProjects\NetBeansProjects\KAI',
    'C:\aplicaciones\NetBeansProjects\NetBeansProjects\KAI-AVVA',
    'C:\aplicaciones\NetBeansProjects\NetBeansProjects\KAI-MultiModal',
    'C:\aplicaciones\NetBeansProjects\NetBeansProjects\KAI-Vision')
```

Los nombres de los proyectos dependientes son **ejemplos**; ajustar a los directorios reales.
