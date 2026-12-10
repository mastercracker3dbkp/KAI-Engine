# KAI-Engine v6.54.53 — Flash Attention, iteración 5 (regresión e integración)

## Estado y límites

- Base congelada: KAI-Engine **v6.54.48**. Versión inmediatamente anterior: **v6.54.52**. KAI **v6.152.126 sin modificaciones**.
- Flash es **opt-in** con `-Dkai.cuda.flash.enabled=true`, conserva fallback a matriz FP16 y exige **paridad y mejora tanto en prefill como decode** antes de seleccionar.
- No se desactiva el gate para forzar Flash ni se cambia la representación de KV al fallar.
- El desarrollo v6.54.53 **no declara** certificación RTX 4060, CUDA/PTX real, Qwen3-VL real, ni mejora de tokens/s hasta ejecutar estas pruebas en el entorno de destino.

## Contenido de las pruebas

| Prueba | Qué valida | Qué no valida |
|---|---|---|
| `KAICudaFlashSequenceSelfTest` | 42 controles CPU: equivalencia causal del KV FP16 por segmentos y continuación; escenarios de tokens para texto, imagen y fotogramas | GPU, carga de GGUF, mmproj, semántica visual |
| `KAICudaFlashSequenceGpuProbe` | Misma sesión GPU: append FP16, salida Flash, salida matricial, oráculo causal y decode, entre 3 secuencias/23 segmentos | Inferencia de modelos reales |
| `KAICudaFlashWarpProbe` (existente) | Comparación kernel físico vs referencia, benchmark A/B con diferentes geometrías | Concurrencia o pipeline de visión completo |
| `KAISharedLlamaFlashE2eProbe` | Carga real de GGUF + generación de texto, estado de la selección/fallback Flash, tiempo de respuesta | Imagen, video o exactitud semántica |
| Flujo de KAI (manual) | Inferencia real de una imagen y de video con Qwen3-VL + MMProj; observabilidad y fallback | No automatizado en este ZIP |

Los nombres `IMAGE_TOKENS_SYNTHETIC` y `VIDEO_FRAMES_SYNTHETIC` representan **únicamente longitudes, límites de chunk y continuaciones del decodificador**; no son fotografías/videos reales ni validan M-RoPE o el encoder visual. La ruta Q/K recibe matrices preparadas, como en el motor de atención. Las regresiones reales de M-RoPE requieren ejecutar la aplicación completa.

## Cómo ejecutar en Windows (con el proyecto ya compilado)

1. Compilar KAI-Engine v6.54.53 con **su JDK 25 y dependencias nativas reales**. No compilar todo el proyecto con OpenJDK 21.
2. Abrir PowerShell y definir una ruta de clases (`-ClassPath`) que contenga todas las clases y dependencias del producto.
3. Ejecutar:

```powershell
powershell -ExecutionPolicy Bypass -File .\src\tools\validate_flash_v6.54.53.ps1 `
  -Java 'C:\ruta\jdk-25\bin\java.exe' `
  -ClassPath 'C:\ruta\KAI-Engine\build\classes;C:\ruta\libs\*' `
  -Model 'C:\models\qwen3-vl\model.gguf' -RunGpu `
  -ReportDir 'C:\temp\flash53'
```

El `ClassPath` es **solo un ejemplo**: usar los directorios reales del build KAI. El modelo `-Model` es opcional; sin él la inferencia real de texto se marca `SKIP`. El flag `-RunGpu` requiere NVIDIA con CUDA operativo. Los probes no se ejecutan desde el arranque normal de KAI.

La herramienta guarda `flash53-report.json` y un log por prueba; **no marca imagen/video como PASS automáticamente**. Un `PASS` del test de texto con `flashSelected=false` indica que funcionó la ruta de fallback, **no** que Flash aceleró el modelo. Las pruebas A/B son del kernel de atención; el tiempo completo del modelo incluye carga y operaciones ajenas a Flash.

## Validación manual obligatoria en KAI con Qwen3-VL

Ejecutar cada escenario en **dos procesos nuevos de KAI**, uno con `-Dkai.cuda.flash.enabled=false` y otro con `true`, sin reutilizar contextos KV entre variantes.

1. **Texto**: prefill corto y largo; generar varios tokens; comparar resultados, errores, tokens/s, tiempos, VRAM y `[KAI-CUDA-FLASH]` / `[KAI-CUDA-FLASH-AB]`.
2. **Imagen**: cargar Qwen3-VL + MMProj y una imagen real; verificar multimodal embeddings, prefill IM-RoPE, decode, coherencia de salida y estabilidad de GPU. Repetir nuevas sesiones sin fuga acumulativa.
3. **Video**: varios fotogramas con coordenadas temporales, más texto; validar que se preserva el orden de fotogramas, que no hay errores M-RoPE, que funciona el decode y que la sesión libera KV y estado al cerrarse.
4. **Fallback**: forzar desactivación de Flash (no simular fallos en producción) y verificar que la matriz FP16 sigue generando correctamente. Para un error de PTX/precisión/rendimiento durante el gate, debe registrarse `REJECT` y continuar matriz, sin activar Flash.
5. **Rendimiento**: repetir las mismas entradas y parámetros suficientes veces para estabilizar las mediciones; evaluar *separadamente* tiempo de prefill, latencia/token decode, tokens/s y VRAM, no solo wall-time inicial con carga del modelo.

Registrar en el informe final el hardware (GPU/driver/VRAM), versión JDK, modelo GGUF, MMProj, dimensiones, tokens, límites del contexto, errores de salida, ratios A/B, bandera `flashSelected` y cualquier fallo de recuperación.

**Criterio de cierre:** todos los tests nativos aprobados y ejecución real de texto, imagen y video sin regresiones; Flash seleccionado solo donde cumpla la política del gate. Si la GPU no supera el gate, dejar Flash opt-in pero inactivo y NO promocionar a producción hasta resolver el rendimiento.
