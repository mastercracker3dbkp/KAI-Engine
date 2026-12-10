# KAI-Engine v6.54.54 — Validación de Flash por fase y Split-KV

**Base inmutable:** KAI-Engine v6.54.53. **KAI v6.152.126:** no modificado.
**Estado:** desarrollo experimental sujeto a JIT, certificación y A/B real sobre GPU; no está certificado físicamente por la entrega.

## Qué se implementó

- **PREFILL:** conserva `PhoenixCudaFlashWarp` con online-softmax FP32 y Q F32 / KV FP16; se selecciona si supera el oráculo/matriz y el benchmark prefill. No se relaja el límite de promoción (0.95 por defecto).
- **DECODE:** módulo PTX separado `PhoenixCudaFlashSplitKv` con **particiones KV paralelas** (2, 4 y 8 candidatas) y kernel de reducción **log-sum-exp**. Un segundo kernel fusiona las estadísticas y numeradores de cada partición. Para contextos cortos se mantiene Matrix; sin reescribir KV.
- **Selector independiente por fase:** `PREFILL_WARP + DECODE_MATRIX`, `PREFILL_WARP + DECODE_SPLIT_KV`, `PREFILL_MATRIX + DECODE_WARP` y otros resultados posibles según certificación. Sólo se promocionan rutas con paridad numérica y mediana hasta 0,95x el tiempo Matrix. Ninguna opción se fuerza para obtener PASS.
- **Compatibilidad:** atención GQA 32/8/128 y también MHA 8/8/128, M-RoPE upstream, prefill multiframe, KV FP16 head-major; se preservan rutas Matrix/F32. Un fallo PTX de Split-KV no impide seleccionar Flash prefill; un fallo durante ejecución delega en recuperación sin reinterpretación de KV.

No incorpora ni afirma incorporar kernels CUDA literales de FlashInfer, FlashAttention-2 o llama.cpp. Es un **Split-KV propio** implementado como módulo aislado Java FFM/PTX sobre la base ya existente. Uso comercial: sin nuevas bibliotecas, dependencias ni fuentes de terceros.

## Propiedades JVM

En RUN de NetBeans, conservar todos los flags existentes y terminar con:

```
-Dkai.cuda.flash.enabled=true
```

No modificar `kai.cuda.flash.maxRatio`: permanece **0.95**. Para aislar el nuevo módulo y comparar sólo warp/matriz:

```
-Dkai.cuda.flash.enabled=true -Dkai.cuda.flash.split.disabled=true
```

Para referencia de ejecución totalmente matricial:

```
-Dkai.cuda.flash.enabled=false
```

La selección ocurre antes de la creación del estado GPU; usar **JVM nueva** para cada prueba A/B. No cambiar políticas a mitad de una sesión ni forzar promociones.

## Evidencia y métricas esperadas

- `[KAI-CUDA-FLASH-SPLIT] stage=NUMERICAL result=PASS ...` significa que el oráculo numérico de Split-KV fue comprobado sobre NVIDIA, **no** que superó rendimiento.
- `[KAI-CUDA-FLASH-AB] phase=PREFILL_WARP|DECODE_WARP|DECODE_SPLIT2|DECODE_SPLIT4|DECODE_SPLIT8 ... ratio=...` compara cada variante contra Matrix.
- `[KAI-CUDA-FLASH] stage=CERTIFY result=PASS prefill=WARP_FLASH decode=MATRIX|WARP|SPLIT_KV splits=...`: la promoción puede ser **sólo prefill**; las fases no seleccionadas siguen en Matrix.
- `[KAI-CUDA-KV-FP16] stage=SELECTED ... attention=PREFILL_..._DECODE_...` confirma estado creado con modalidad estable.
- `kai.cuda.flash.prefillSelected`, `decodeSelected`, `decodeMode`, `decodeSplits`, `prefillRatio`, `decodeRatio`, `launches`, `rejections` exponen las decisiones y contadores.
- Si `DECODE_SPLIT_KV` fue certificado en contexto ~1536, los contextos de **menos de 1024 posiciones** siguen usando Matrix por decisión conservadora, con su scratch reservado en `State`.

**No confundir:** los perfiles `PREFILL_WARP` representan el runtime IM-RoPE por lotes; otras rutas, como el prefill token a token del Planner/Stage2, mantienen su comportamiento. Ningún resultado A/B de Flash justifica concluir que una pausa de Windows fue causada por Attention.

## Ensayos físicos obligatorios en RTX 4060

Primero compilar el proyecto con la configuración normal de GraalVM Java 25 (no JDK 21), y ejecutar desde PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\src\tools\validate_flash_v6.54.54.ps1 `
  -ClassPath "<CLASSPATH-DE-KAI-ENGINE-Y-DEPENDENCIAS>" `
  -Java "<RUTA-DE-JAVA25>" `
  -RunGpu `
  -Model "C:\aplicaciones\llm\Qwen3-VL-8B-Instruct-abliterated-v2.Q4_K_M.gguf"
```

**Importante:** el smoke de modelo recibe sólo un GGUF y **no certifica** MMProj, imágenes, video ni audio. Validar en KAI con los mismos activos por separado, comparación de resultados y cobertura/velocidad en `seguridad1.mp4`; repetir A/B con y sin Flash y sesiones completamente nuevas.

Antes de medir, usar alimentación de CA, desactivar **suspensión automática del equipo** (no es necesario desactivar apagado de pantalla) y guardar la evidencia de energía/temperatura/uso GPU. Para declarar mejora, exigir métricas reales de **prefill por lote, decode tokens/s, VRAM y ausencia de regresiones**, no sólo un resultado PASS del JIT.

Si Split-KV falla por PTX, números o rendimiento, se mantiene Warp prefill cuando éste sea válido; decode Matrix continúa operando. Las bases v6.54.48 y v6.54.53 no se sobrescriben.
