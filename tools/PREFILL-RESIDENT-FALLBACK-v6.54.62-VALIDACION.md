# KAI-Engine v6.54.62 — Resident prefill fallback validation

## Root cause in v6.54.58

`materializeCurrentPrefillLayerLocked` requested `ensurePrefillLayerWorkspace(batch,hidden,hidden)` even when the live workspace had an FFN width different from `hidden`. `ensurePrefillLayerWorkspace` closes and replaces that workspace; its `ws.output` is also the only resident activation, so the old code attempted D2H on a freed allocation. The error `Unable to materialize resident prefill layer for fallback` was the resulting symptom. The initial memory-pressure hypothesis is not sufficient to establish the root cause.

## Scope of patch

1. v6.54.59: log and counters for failed materialization instead of swallowed errors.
2. v6.54.60: D2H from the existing owner `ws.output` into its existing `ws.hostOutput`; validate shape and ownership before transfer. No extra VRAM allocation.
3. v6.54.61: prevent recycling an active output during geometry change, allowing the caller's existing CPU fallback to recover the host data; synchronize only before replacing a non-active workspace.
4. v6.54.62: portable guard regression, structural verification and trace acceptance checklist.

## Isolated CPU-only regression

```bash
javac -d out src/cl/mc3d/kai/llama/KAIPrefillResidentLifetimePolicy.java src/cl/mc3d/kai/llama/KAIPrefillResidentLifetimePolicySelfTest.java
java -cp out cl.mc3d.kai.llama.KAIPrefillResidentLifetimePolicySelfTest
```

This test simulates allocation lifetime and bit-exact host transfer, including
2,341 rows by 4,096 dimensions (the original Planner prefill geometry). **It does not execute the real CUDA native operations**, and cannot certify a 2341-token Qwen3 GPU prefill.

## Physical test on Windows 11 / GraalVM 25 / RTX 4060

- Run the direct model and then the same Task Builder VIDEO scenario with `Qwen3_8B_RL_planner.Q4_K_S.gguf` and the earlier 2341-token prompt, preserving Stage/Enable.
- Confirm `[KAI-CUDA-PREFILL-RECOVERY] status=RECOVERED` when a host transition occurs; `status=FAILED` must include reason, layer, generation, ownership and shape information.
- Confirm that the next layer completes after the Layer 4 resident output (the earlier exception occurred at Layer 5), and that the Manager/Planner reaches a valid terminal state.
- Inspect `kai.cuda.prefill.layerResident.materialize.*` and `workspaceResizeBlocked`; a deferred workspace resize is allowed but must not cause an invalid device pointer.
- Compare the final answer and numerical checks with the unchanged base (or forced CPU mode) for the same prompt/configuration. Existing GPU validation tolerances remain unchanged.
- Compare peak RAM/VRAM. A genuinely insufficient allocation can still cause a real resource failure: do not mislabel that as an algorithm correction.
- Check cancellations, early aborts, model unload, another batch size, another FFN geometry and a successive execution in the same JVM.

## Limitations

Full-model GraalVM 25 compilation and NVIDIA runtime certification are unavailable in this Linux/OpenJDK 21 packaging environment. This patch has portable policy tests and structural source verification only. KAI v6.152.152 and all KAI-Engine 6.54.58 sources remain unchanged.
