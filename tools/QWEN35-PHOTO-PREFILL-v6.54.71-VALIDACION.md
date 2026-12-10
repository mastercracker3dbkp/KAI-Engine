# Qwen3.5-9B — fotografía / prefill, v6.54.71 (parcial)

## Qué funciona

La preparación de `BufferedImage` a parches RGB normalizados para el codificador
Qwen3VL se puede probar independientemente del GGUF. La salida sigue el orden
`groupY/groupX/localPatchY/localPatchX/channel/temporal/pixelY/pixelX`, con
`temporal=2` en fotografías, y expone la cuadrícula espacial fusionada.

**No** significa que `mmproj` esté ejecutando las 27 capas, ni que KAI
pueda generar texto con Qwen3.5-9B. El decoder Gated DeltaNet sigue bloqueado.

## Prueba determinista

```powershell
java -Djava.awt.headless=true -cp "build/classes;lib/*" cl.mc3d.kai.llama.KAIQwen35ImagePatchSelfTest
```

Prueba adicional de fotografía real:

```powershell
java -Djava.awt.headless=true -cp "build/classes;lib/*" cl.mc3d.kai.llama.KAIQwen35ImagePatchSelfTest "C:\imagenes\prueba.jpg"
```

## Prueba con GGUF real (solo preprocesamiento)

```powershell
java --enable-native-access=ALL-UNNAMED -Djava.awt.headless=true -cp "build/classes;lib/*" cl.mc3d.kai.llama.KAIQwen35ImagePatchProbe "C:\modelos\Qwen3.5-9B-IQ4_XS.gguf" "C:\modelos\Qwen3.5-9B-mmproj-F16.gguf" "C:\imagenes\prueba.jpg"
```

La salida debe indicar `INFERENCE_CERTIFIED=false` o `QWEN35_IMAGE_ENCODER_PENDING`.

## Próximas validaciones obligatorias

- Comparar preprocesamiento con salida oficial de Transformers para fotografía equivalente.
- Ejecutar pesos visuales reales, medir embeddings producidos y aplicar el contrato de forma.
- Integrar Gated DeltaNet + full attention + generación Qwen3.5, primero en CPU.
- Comprobar numéricamente CPU/CUDA en la misma secuencia y sin tocar Qwen3-VL.
