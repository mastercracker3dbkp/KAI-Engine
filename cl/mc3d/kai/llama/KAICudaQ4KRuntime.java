package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaEventTimer;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Production CUDA K-quant runtime.
 *
 * V6.32.0 keeps proactive K-quant residency/resident logits and adds a
 * production-gated true Q4_K Batched-N prefill path with persistent batch workspaces. It preserves
 * resident output logits plus greedy argmax. output.weight may now remain in VRAM and
 * return only a token id; full logits are materialized lazily only for API/debug or
 * non-greedy sampling. Q4_K/Q6_K remain in native GGUF packing in VRAM.
 */
public final class KAICudaQ4KRuntime implements AutoCloseable {
    private static final AtomicLong TOTAL_EXECUTIONS = new AtomicLong();
    private static final AtomicLong WINDOW_EXECUTIONS = new AtomicLong();
    private static final AtomicLong WINDOW_Q4_EXECUTIONS = new AtomicLong();
    private static final AtomicLong WINDOW_Q4_WARP_EXECUTIONS = new AtomicLong();
    private static final AtomicLong WINDOW_Q4_TALL_EXECUTIONS = new AtomicLong();
    private static final AtomicLong WINDOW_Q4_SERIAL_EXECUTIONS = new AtomicLong();
    private static final AtomicLong WINDOW_Q4_GATEUP_PAIR_DISPATCHES = new AtomicLong();
    private static final AtomicLong WINDOW_Q6_EXECUTIONS = new AtomicLong();
    private static final AtomicLong WINDOW_Q6_WARP_EXECUTIONS = new AtomicLong();
    private static final AtomicLong WINDOW_Q6_SERIAL_EXECUTIONS = new AtomicLong();
    private static final AtomicLong FAILOVERS = new AtomicLong();
    private static final AtomicLong TENSOR_UPLOADS = new AtomicLong();
    private static final AtomicLong RESIDENT_TENSORS = new AtomicLong();
    private static final AtomicLong RESIDENT_Q4_TENSORS = new AtomicLong();
    private static final AtomicLong RESIDENT_Q6_TENSORS = new AtomicLong();
    private static final AtomicLong VRAM_BYTES = new AtomicLong();
    private static final AtomicLong H2D_NANOS = new AtomicLong();
    private static final AtomicLong KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong Q4_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong Q4_WARP_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong Q4_TALL_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong Q4_SERIAL_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong Q4_GATEUP_PAIR_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong Q6_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong Q6_WARP_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong Q6_SERIAL_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong D2H_NANOS = new AtomicLong();
    private static final AtomicLong TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong Q4_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong Q4_WARP_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong Q4_TALL_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong Q4_SERIAL_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong Q4_GATEUP_PAIR_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong Q6_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong Q6_WARP_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong Q6_SERIAL_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong WEIGHT_UPLOAD_NANOS = new AtomicLong();
    private static final AtomicLong WORKSPACE_SETUP_NANOS = new AtomicLong();
    private static final AtomicLong PRELOAD_NANOS = new AtomicLong();
    private static final AtomicLong PRELOAD_PASSES = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_NANOS = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_PASSES = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_CALLS = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_Q4_CALLS = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_Q4_WARP_CALLS = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_Q4_PAIR_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_Q6_CALLS = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_Q6_WARP_CALLS = new AtomicLong();
    // V6.32.0 Any-Q warmup telemetry. Historical Q4/Q6 counters remain for
    // compatibility, while every actual GGUF type is now reported explicitly.
    private static final AtomicLong[] PREDECODE_WARMUP_TYPE_CALLS = atomicLongArray(KAITensorType.values().length);
    private static final AtomicLong PREDECODE_WARMUP_ALLQ_CALLS = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_SPECIALIZED_CALLS = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_LOGICAL_MATRICES = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_SKIPPED_DUPLICATES = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_JOIN_WAIT_NANOS = new AtomicLong();
    private static final AtomicLong PREDECODE_WARMUP_OVERLAP_NANOS = new AtomicLong();
    private static final AtomicLong LOGITS_GPU_EXECUTIONS = new AtomicLong();
    private static final AtomicLong LOGITS_ARGMAX_NANOS = new AtomicLong();
    private static final AtomicLong LOGITS_TOKEN_D2H_NANOS = new AtomicLong();
    private static final AtomicLong LOGITS_FULL_D2H_NANOS = new AtomicLong();
    private static final AtomicLong LOGITS_FULL_D2H_BYTES = new AtomicLong();
    private static final AtomicLong LOGITS_AVOIDED_D2H_BYTES = new AtomicLong();
    private static final AtomicLong FINAL_BOUNDARY_DISPATCHES = new AtomicLong();
    private static final AtomicLong FINAL_BOUNDARY_CERTIFICATIONS = new AtomicLong();
    private static final AtomicLong FINAL_BOUNDARY_CERT_FAILURES = new AtomicLong();
    private static final AtomicLong FINAL_BOUNDARY_FALLBACKS = new AtomicLong();
    private static final AtomicLong FINAL_BOUNDARY_H2D_NANOS = new AtomicLong();
    private static final AtomicLong FINAL_BOUNDARY_RMSNORM_NANOS = new AtomicLong();
    private static final AtomicLong FINAL_BOUNDARY_OUTPUT_NANOS = new AtomicLong();
    private static final AtomicLong FINAL_BOUNDARY_D2H_NANOS = new AtomicLong();
    private static final AtomicLong FINAL_BOUNDARY_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong QKV_GROUP_DISPATCHES = new AtomicLong();
    private static final AtomicLong QKV_GROUP_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong QKV_GROUP_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong QKV_GROUP_AVOIDED_H2D_BYTES = new AtomicLong();
    // V6.32.0: resident inter-layer QKV no longer synchronizes. Keep separate
    // counters so physical runs show whether wait moved into Attention.
    private static final AtomicLong QKV_GROUP_SYNC_DISPATCHES = new AtomicLong();
    private static final AtomicLong QKV_GROUP_NOSYNC_DISPATCHES = new AtomicLong();
    private static final AtomicLong QKV_GROUP_NOSYNC_LAUNCH_NANOS = new AtomicLong();
    private static final AtomicLong QKV_RESIDENT_HANDOFF_DISPATCHES = new AtomicLong();
    private static final AtomicLong QKV_RESIDENT_AVOIDED_D2H_BYTES = new AtomicLong();
    private static final AtomicLong ATTN_O_RESIDENT_DISPATCHES = new AtomicLong();
    private static final AtomicLong ATTN_O_RESIDENT_D2D_NANOS = new AtomicLong();
    private static final AtomicLong ATTN_O_RESIDENT_D2D_BYTES = new AtomicLong();
    private static final AtomicLong ATTN_O_RESIDENT_DIRECT_BYTES = new AtomicLong();
    private static final AtomicLong ATTN_O_RESIDENT_AVOIDED_D2D_BYTES = new AtomicLong();
    private static final AtomicLong ATTN_O_RESIDENT_AVOIDED_H2D_BYTES = new AtomicLong();
    private static final AtomicLong ATTN_O_RESIDENT_FALLBACKS = new AtomicLong();
    private static final AtomicLong ATTN_O_RESIDENT_VALIDATIONS = new AtomicLong();
    private static final AtomicLong ATTN_O_RESIDENT_VALIDATION_FAILURES = new AtomicLong();
    // V6.32.0: the resident Attention-O projection is enqueued without a
    // context synchronization. Separate launch metrics prevent inherited GPU
    // wait from being misreported as Q4_K kernel time.
    private static final AtomicLong ATTN_O_RESIDENT_NOSYNC_DISPATCHES = new AtomicLong();
    private static final AtomicLong ATTN_O_RESIDENT_NOSYNC_LAUNCH_NANOS = new AtomicLong();
    private static final AtomicLong ATTN_O_RESIDENT_SYNC_DISPATCHES = new AtomicLong();
    private static final AtomicLong FFN_RESIDENT_DISPATCHES = new AtomicLong();
    private static final AtomicLong FFN_RESIDENT_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong FFN_RESIDENT_TOTAL_NANOS = new AtomicLong();
    // V6.54.23: per-stage, sync-path diagnostic. The existing kernel counter
    // intentionally includes launch/synchronization: never label it as GPU-only.
    private static final AtomicLong FFN_RESIDENT_PREPARE_NANOS = new AtomicLong();
    private static final AtomicLong FFN_RESIDENT_INPUT_H2D_NANOS = new AtomicLong();
    private static final AtomicLong FFN_RESIDENT_OUTPUT_D2H_NANOS = new AtomicLong();
    private static final AtomicLong FFN_RESIDENT_AVOIDED_TRANSFER_BYTES = new AtomicLong();
    // V6.32.0/76 O -> residual -> RMSNorm -> FFN -> residual block-resident chain.
    private static final AtomicLong POST_ATTN_FFN_RESIDENT_DISPATCHES = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_RESIDENT_VALIDATIONS = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_RESIDENT_VALIDATION_FAILURES = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_RESIDENT_FALLBACKS = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_RESIDENT_GPU_NANOS = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_RESIDENT_AVOIDED_D2H_BYTES = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_RESIDENT_AVOIDED_H2D_BYTES = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_RESIDENT_FINAL_D2H_BYTES = new AtomicLong();
    // V6.32.0 stage accounting for the allocation-free composed hot chain.
    private static final AtomicLong POST_ATTN_FFN_INPUT_H2D_NANOS = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_RESIDUAL1_LAUNCH_NANOS = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_RMSNORM_LAUNCH_NANOS = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_FFN_LAUNCH_NANOS = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_RESIDUAL2_LAUNCH_NANOS = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_FENCE_NANOS = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_FINAL_D2H_NANOS = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_VALIDATION_NANOS = new AtomicLong();
    private static final AtomicLong POST_ATTN_FFN_JAVA_OVERHEAD_NANOS = new AtomicLong();
    // V6.32.0 inter-layer activation residency: final residual N -> attention RMSNorm/QKV N+1.
    private static final AtomicLong LAYER_HANDOFFS = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_VALIDATIONS = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_VALIDATION_FAILURES = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_FALLBACKS = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_AVOIDED_D2H_BYTES = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_AVOIDED_H2D_BYTES = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_MATERIALIZATIONS = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_MATERIALIZE_NANOS = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_MATERIALIZE_BYTES = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_MATERIALIZE_FAILURES = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_ATTN_NORM_LAUNCH_NANOS = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_QKV_NANOS = new AtomicLong();
    // V6.32.0: batch only the explicit post-FFN fences. The following layer's
    // grouped QKV fence remains the natural dependency barrier on the default stream.
    private static final AtomicLong POST_ATTN_FFN_FENCE_CALLS = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_FENCE_BATCHES = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_DEFERRED_POST_FFN_FENCES = new AtomicLong();
    private static final AtomicLong LAYER_HANDOFF_FINAL_D2H_FENCES = new AtomicLong();
    private static final AtomicLong ACTIVATION_WORKSPACE_CREATES = new AtomicLong();
    private static final AtomicLong ACTIVATION_WORKSPACE_REUSES = new AtomicLong();
    private static final AtomicLong ACTIVATION_WORKSPACE_DEVICE_BYTES = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_TILE4_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_TILE8_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_VECTORS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_PREPARE_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_PACK_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_H2D_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_D2H_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_SCATTER_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_FULLCALL_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_LOCK_WAIT_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_FALLBACKS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_AVOIDED_WEIGHT_PASSES = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_BATCHN_AVOIDED_WEIGHT_BYTES = new AtomicLong();
    // V6.32.0 aggressive future-iteration jump: grouped Q/K/V Q4 BatchN.
    private static final AtomicLong PREFILL_Q4_QKV_GROUP_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_GROUP_FALLBACKS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_GROUP_H2D_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_GROUP_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_GROUP_D2H_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_GROUP_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_GROUP_AVOIDED_H2D_BYTES = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_GROUP_AVOIDED_FENCES = new AtomicLong();
    // V6.32.0/3 BatchN -> IM-RoPE/GQA resident handoff. V6.32.0 generalizes
    // the original Q4/Q4/Q4 path to the model's Q4/Q4/Q6 attention geometry.
    // v6.54.59: distinguish a host-boundary recovery failure from model/Planner failure.
    private static final AtomicLong PREFILL_LAYER_MATERIALIZE_ATTEMPTS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_MATERIALIZE_SUCCESSES = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_MATERIALIZE_FAILURES = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_MATERIALIZE_BYTES = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_MATERIALIZE_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_WORKSPACE_RESIZE_BLOCKED = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_RESIDENT_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_RESIDENT_FALLBACKS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_RESIDENT_H2D_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_RESIDENT_ENQUEUE_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_RESIDENT_AVOIDED_D2H_BYTES = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_QKV_RESIDENT_AVOIDED_FENCES = new AtomicLong();
    private static final AtomicLong PREFILL_QKV_RESIDENT_Q4Q4Q4_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREFILL_QKV_RESIDENT_Q4Q4Q6_DISPATCHES = new AtomicLong();
    // V6.32.0 Stage2 attention stays on device through the O projection.
    private static final AtomicLong PREFILL_ATTN_O_RESIDENT_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREFILL_ATTN_O_RESIDENT_FALLBACKS = new AtomicLong();
    private static final AtomicLong PREFILL_ATTN_O_RESIDENT_CERTIFICATIONS = new AtomicLong();
    private static final AtomicLong PREFILL_ATTN_O_RESIDENT_REJECTIONS = new AtomicLong();
    private static final AtomicLong PREFILL_ATTN_O_RESIDENT_ENQUEUE_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_ATTN_O_RESIDENT_D2H_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_ATTN_O_RESIDENT_AVOIDED_H2D_BYTES = new AtomicLong();
    private static final AtomicLong PREFILL_ATTN_O_RESIDENT_AVOIDED_ATTN_D2H_BYTES = new AtomicLong();
    // V6.32.0 complete resident prefill layer: O -> residual -> row RMSNorm -> FFN -> residual -> next layer.
    private static final AtomicLong PREFILL_LAYER_RESIDENT_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_RESIDENT_FALLBACKS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_RESIDENT_CERTIFICATIONS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_RESIDENT_REJECTIONS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_RESIDENT_H2D_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_RESIDENT_ATTN_O_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_RESIDENT_NORM_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_RESIDENT_FFN_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_RESIDENT_D2H_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_RESIDENT_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_HANDOFFS = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_AVOIDED_D2H_BYTES = new AtomicLong();
    private static final AtomicLong PREFILL_LAYER_AVOIDED_H2D_BYTES = new AtomicLong();
    private static final AtomicLong PREFILL_DEEPSTACK_GPU_ADDS = new AtomicLong();
    private static final AtomicLong PREFILL_DEEPSTACK_UPLOAD_BYTES = new AtomicLong();
    private static final AtomicLong PREFILL_QKV_GENERIC_RESIDENT_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_FFN_GROUP_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_FFN_GROUP_FALLBACKS = new AtomicLong();
    private static final AtomicLong PREFILL_Q4_FFN_GROUP_TOTAL_NANOS = new AtomicLong();
    // V6.32.0 Qwen3-VL vision F32 GEMM promotion behind fresh CPU numerical gates.
    private static final AtomicLong VISION_F32_GEMM_DISPATCHES = new AtomicLong();
    private static final AtomicLong VISION_F32_GEMM_FALLBACKS = new AtomicLong();
    private static final AtomicLong VISION_F32_GEMM_CERTIFICATIONS = new AtomicLong();
    private static final AtomicLong VISION_F32_GEMM_CERT_FAILURES = new AtomicLong();
    private static final AtomicLong VISION_F32_GEMM_H2D_NANOS = new AtomicLong();
    private static final AtomicLong VISION_F32_GEMM_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong VISION_F32_GEMM_D2H_NANOS = new AtomicLong();
    private static final AtomicLong VISION_F32_GEMM_DEVICE_MICROS = new AtomicLong();
    private static final AtomicLong VISION_F32_GEMM_TOTAL_NANOS = new AtomicLong();
    // V6.32.0 bounds the F32 vision-weight cache so the visual path cannot
    // crowd the resident LLM weights/KV/workspaces out of VRAM on 8 GiB GPUs.
    private static final AtomicLong VISION_F32_WEIGHT_UPLOADS = new AtomicLong();
    private static final AtomicLong VISION_F32_WEIGHT_UPLOAD_BYTES = new AtomicLong();
    private static final AtomicLong VISION_F32_WEIGHT_UPLOAD_NANOS = new AtomicLong();
    private static final AtomicLong VISION_F32_WEIGHT_EVICTIONS = new AtomicLong();
    private static final AtomicLong VISION_F32_WEIGHT_PEAK_BYTES = new AtomicLong();
    // V6.32.0: warp GEMM and end-to-end resident Qwen3-VL block telemetry.
    private static final AtomicLong VISION_F32_GEMM_WARP_DISPATCHES = new AtomicLong();
    private static final AtomicLong VISION_F32_GEMM_SERIAL_DISPATCHES = new AtomicLong();
    private static final AtomicLong VISION_F32_GEMM_WARP_REJECTIONS = new AtomicLong();
    private static final AtomicLong VISION_BLOCK_DISPATCHES = new AtomicLong();
    private static final AtomicLong VISION_BLOCK_FALLBACKS = new AtomicLong();
    private static final AtomicLong VISION_BLOCK_CERTIFICATIONS = new AtomicLong();
    private static final AtomicLong VISION_BLOCK_CERT_FAILURES = new AtomicLong();
    private static final AtomicLong VISION_BLOCK_H2D_NANOS = new AtomicLong();
    private static final AtomicLong VISION_BLOCK_GPU_NANOS = new AtomicLong();
    private static final AtomicLong VISION_BLOCK_D2H_NANOS = new AtomicLong();
    private static final AtomicLong VISION_BLOCK_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong VISION_AUX_LAYERNORM_DISPATCHES = new AtomicLong();
    private static final AtomicLong VISION_AUX_GELU_DISPATCHES = new AtomicLong();
    private static final AtomicLong VISION_AUX_ADD_DISPATCHES = new AtomicLong();
    private static final AtomicLong VISION_AUX_FALLBACKS = new AtomicLong();
    private static final AtomicLong VISION_AUX_GPU_NANOS = new AtomicLong();
    private static final AtomicLong VISION_MLP_DISPATCHES = new AtomicLong();
    private static final AtomicLong VISION_MLP_FALLBACKS = new AtomicLong();
    private static final AtomicLong VISION_MLP_CERTIFICATIONS = new AtomicLong();
    private static final AtomicLong VISION_MLP_CERT_FAILURES = new AtomicLong();
    private static final AtomicLong VISION_MLP_GPU_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_DISPATCHES = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_VECTORS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_PREPARE_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_PACK_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_H2D_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_KERNEL_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_D2H_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_SCATTER_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_FULLCALL_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_LOCK_WAIT_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_FALLBACKS = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_AVOIDED_WEIGHT_PASSES = new AtomicLong();
    private static final AtomicLong PREFILL_Q6_BATCHN_AVOIDED_WEIGHT_BYTES = new AtomicLong();
    // V6.32.0 aggressive experimental Q2/Q3 true BatchN reuse4.
    private static final AtomicLong PREFILL_MIXED_BATCHN_DISPATCHES=new AtomicLong(), PREFILL_MIXED_BATCHN_Q2_DISPATCHES=new AtomicLong(), PREFILL_MIXED_BATCHN_Q3_DISPATCHES=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_BATCHN_VECTORS=new AtomicLong(), PREFILL_MIXED_BATCHN_H2D_NANOS=new AtomicLong(), PREFILL_MIXED_BATCHN_KERNEL_NANOS=new AtomicLong(), PREFILL_MIXED_BATCHN_D2H_NANOS=new AtomicLong(), PREFILL_MIXED_BATCHN_TOTAL_NANOS=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_BATCHN_FALLBACKS=new AtomicLong(), PREFILL_MIXED_BATCHN_CERTS=new AtomicLong(), PREFILL_MIXED_BATCHN_CERT_FAILS=new AtomicLong(), PREFILL_MIXED_BATCHN_AVOIDED_WEIGHT_PASSES=new AtomicLong(), PREFILL_MIXED_BATCHN_AVOIDED_WEIGHT_BYTES=new AtomicLong();
    // V6.32.0 aggressive mixed-prefill residency: reuse8, Q4-V direct gate and fused Q2/Q3 FFN chain.
    private static final AtomicLong PREFILL_MIXED_BATCHN_REUSE4_DISPATCHES=new AtomicLong(), PREFILL_MIXED_BATCHN_REUSE8_DISPATCHES=new AtomicLong();
    // V6.32.0 real device timeline: separates queued CUDA work from the
    // host-visible copy/synchronization boundary. Stored as microseconds.
    private static final AtomicLong PREFILL_MIXED_BATCHN_GPU_EVENT_MICROS=new AtomicLong(), PREFILL_MIXED_BATCHN_GPU_EVENT_SAMPLES=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_Q4_CERTS=new AtomicLong(), PREFILL_MIXED_Q4_CERT_FAILS=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_FFN_CHAIN_DISPATCHES=new AtomicLong(), PREFILL_MIXED_FFN_CHAIN_FALLBACKS=new AtomicLong();
    // v6.41.0: prompt-local forward audit needs type-specific evidence from
    // the fused Gate/Up/Down prefill path, because it bypasses the generic
    // Q4/Q6 Batch-N counters.
    private static final AtomicLong PREFILL_MIXED_FFN_CHAIN_Q4_PROJECTIONS=new AtomicLong(), PREFILL_MIXED_FFN_CHAIN_Q6_PROJECTIONS=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_FFN_CHAIN_CERTS=new AtomicLong(), PREFILL_MIXED_FFN_CHAIN_CERT_FAILS=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_FFN_CHAIN_H2D_NANOS=new AtomicLong(), PREFILL_MIXED_FFN_CHAIN_GATE_NANOS=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_FFN_CHAIN_UP_NANOS=new AtomicLong(), PREFILL_MIXED_FFN_CHAIN_SILU_NANOS=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_FFN_CHAIN_DOWN_NANOS=new AtomicLong(), PREFILL_MIXED_FFN_CHAIN_D2H_NANOS=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_FFN_CHAIN_TOTAL_NANOS=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_FFN_CHAIN_AVOIDED_D2H_BYTES=new AtomicLong(), PREFILL_MIXED_FFN_CHAIN_AVOIDED_H2D_BYTES=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_FFN_CHAIN_GPU_EVENT_MICROS=new AtomicLong(), PREFILL_MIXED_FFN_CHAIN_GPU_EVENT_SAMPLES=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_FFN_CHAIN_PROFILE_PROOF_HITS=new AtomicLong();
    private static final AtomicLong PREFILL_MIXED_FFN_CHAIN_SHORT_CERT_NANOS=new AtomicLong(), PREFILL_MIXED_FFN_CHAIN_FULL_CERT_NANOS=new AtomicLong();
    private static final AtomicLong[] Q4_ROLE_EXECUTIONS = atomicLongArray(Q4Role.values().length);
    private static final AtomicLong[] Q4_ROLE_KERNEL_NANOS = atomicLongArray(Q4Role.values().length);
    private static volatile KAICudaQ4KRuntime INSTANCE;
    private static boolean shutdownHookRegistered;

    private final PhoenixCudaF32MatVec cuda;
    private final IdentityHashMap<KAILlamaWeightMatrix, PhoenixCudaBuffer> weights =
            new IdentityHashMap<>();
    // V6.32.0 universal persistent metadata. The existing buffer map remains the
    // ownership authority; handles add quant/geometry/backend identity without
    // changing buffer lifetime or introducing another allocation path.
    private final IdentityHashMap<KAILlamaWeightMatrix, KAICudaResidentWeightHandle> weightHandles =
            new IdentityHashMap<>();
    // MoE experts have their own bounded cache; never evict dense/QKV/output weights.
    private final KAIMoEExpertCacheBudget<KAILlamaWeightMatrix> moeExpertCache =
            new KAIMoEExpertCacheBudget<>();
    private final List<Workspace> workspaces = new ArrayList<>();
    private final List<PairWorkspace> pairWorkspaces = new ArrayList<>();
    private final List<QkvWorkspace> qkvWorkspaces = new ArrayList<>();
    private final List<FfnWorkspace> ffnWorkspaces = new ArrayList<>();
    private final List<PrefillBatchWorkspace> prefillBatchWorkspaces = new ArrayList<>();
    private final List<PrefillQkvBatchWorkspace> prefillQkvBatchWorkspaces = new ArrayList<>();
    private final List<MixedFfnBatchWorkspace> mixedFfnBatchWorkspaces = new ArrayList<>();
    private PrefillLayerWorkspace prefillLayerWorkspace;
    private ResidentPrefillLayerActivation currentPrefillLayerActivation;
    private PhoenixCudaBuffer prefillDeepstackPlanes;
    private int prefillDeepstackBatch, prefillDeepstackHidden, prefillDeepstackLayers;
    private long prefillLayerGeneration;
    // float[] keeps Object identity equality/hash semantics, so LinkedHashMap gives
    // us an access-order identity-safe LRU without wrapping the tensor arrays.
    private final LinkedHashMap<float[], PhoenixCudaBuffer> visionF32Weights = new LinkedHashMap<>(32, 0.75f, true);
    private long visionF32WeightBytes;
    private VisionBlockWorkspace visionBlockWorkspace;
    private final IdentityHashMap<float[], PhoenixCudaBuffer> postAttentionNormWeights = new IdentityHashMap<>();
    private PhoenixCudaF32Primitives postAttentionPrimitives;
    // V6.32.0: non-Q4_K/Q6_K quantizers share this exact production context.
    private KAICudaAllQResidentBridge allQResidentBridge;
    // V6.32.0: dedicated ping-pong activation storage. Never alias projection workspaces.
    private PhoenixCudaBuffer layerActivationA;
    private PhoenixCudaBuffer layerActivationB;
    private int layerActivationElements;
    // V6.32.0: dedicated final-boundary raw decoder activation.  The output
    // workspace input remains the normalized vector consumed by output.weight.
    private PhoenixCudaBuffer finalBoundaryRaw;
    private int finalBoundaryElements;
    private long logitsGeneration;
    private Workspace lastLogitsWorkspace;
    private int lastLogitsRows;
    private boolean closed;

    private KAICudaQ4KRuntime() {
        cuda = PhoenixCudaF32MatVec.open();
    }

    /**
     * Legacy Q4/Q6-only promotion retained for compatibility. V6.32.0 mixed
     * models use promoteMixedIfSupported() once the exact forward-weight graph
     * is available. Never let this legacy gate revoke an already certified
     * mixed production plan during the same model session.
     */
    public static synchronized boolean promoteIfCertified(String source) {
        if (!Boolean.parseBoolean(System.getProperty("kai.llm.cuda.enabled", "true"))) return false;
        if (Boolean.getBoolean("kai.cuda.production.mixedPlanCertified")) return true;
        boolean failed = Boolean.getBoolean("kai.cuda.production.failed");
        boolean q4Certified = !failed
                && Boolean.getBoolean("kai.cuda.driver.certified")
                && Boolean.getBoolean("kai.cuda.matvec.q4k.certified")
                && Boolean.getBoolean("kai.cuda.matvec.q4k.realTensor.certified")
                && Boolean.getBoolean("kai.cuda.matvec.q4k.fullTensor.certified");
        boolean q6Certified = q4Certified
                && Boolean.getBoolean("kai.cuda.matvec.q6k.certified")
                && Boolean.getBoolean("kai.cuda.matvec.q6k.warp.certified")
                && Boolean.getBoolean("kai.cuda.matvec.q6k.realTensor.certified")
                && Boolean.getBoolean("kai.cuda.matvec.q6k.fullTensor.certified");

        boolean previous = Boolean.getBoolean("kai.cuda.production.enabled");
        boolean previousQ6 = Boolean.getBoolean("kai.cuda.production.q6k.enabled");
        System.setProperty("kai.cuda.production.enabled", Boolean.toString(q4Certified));
        System.setProperty("kai.cuda.production.q6k.enabled", Boolean.toString(q6Certified));
        if (q4Certified) System.setProperty("kai.cuda.production.promotionSource", safeSource(source));
        if (q4Certified && (!previous || previousQ6 != q6Certified)) {
            System.out.println("[KAI-CUDA-KQUANT-PRODUCTION] enabled=true source="
                    + safeSource(source) + " q4k=true q6k=" + q6Certified
                    + " policy=" + (q6Certified ? "CUDA_Q4K_Q6K_CPU_OTHER" : "CUDA_Q4K_CPU_Q6K_HYBRID")
                    + " fallback=CPU");
        } else if (!q4Certified && previous) {
            System.out.println("[KAI-CUDA-KQUANT-PRODUCTION] enabled=false source="
                    + safeSource(source) + " reason=certification-gate");
        }
        return q4Certified;
    }

    /**
     * V6.32.0 model-wide mixed-Q bootstrap. Certification occurs in the exact
     * shared production CUDA context before the production flag is enabled.
     * Every quantizer used by decoder projections must pass; this preserves the
     * fail-closed resident chain while allowing arbitrary supported GGUF mixes.
     */
    public static synchronized boolean promoteMixedIfSupported(KAILlamaForwardWeights forwardWeights, String source) {
        if (!Boolean.parseBoolean(System.getProperty("kai.llm.cuda.enabled", "true"))) return false;
        if (forwardWeights == null || forwardWeights.config().hasMoE()
                || Boolean.getBoolean("kai.cuda.production.failed")
                || !Boolean.getBoolean("kai.cuda.driver.certified")) return false;
        try {
            KAICudaQuantizationPlan plan = KAICudaQuantizationPlan.from(forwardWeights);
            KAICudaMixedPrefillPlan.prepare(plan);
            if (!plan.decoderSupported() || plan.decoderTypes().isEmpty()) {
                System.setProperty("kai.cuda.production.mixedPlanCertified", "false");
                return false;
            }
            KAICudaQ4KRuntime runtime = instance();
            try {
                System.setProperty("kai.cuda.device.name", runtime.cuda.deviceName());
                System.setProperty("kai.cuda.driver.version", Integer.toString(runtime.cuda.driverVersion()));
                KAICudaGpuModelProfile.loadDiagnostic();
            } catch (Throwable ignored) { }
            boolean all = runtime.certifyMixedPlanLocked(plan);
            boolean specializedFastPath = all && plan.specializedQ4Q6Only();
            System.setProperty("kai.cuda.production.mixedPlanCertified", Boolean.toString(all));
            System.setProperty("kai.cuda.production.enabled", Boolean.toString(all));
            System.setProperty("kai.cuda.production.promotionSource", all ? safeSource(source) : "NONE");
            System.setProperty("kai.cuda.production.quantPlan", plan.fingerprint());
            System.setProperty("kai.cuda.production.planClass", specializedFastPath ? "SPECIALIZED_Q4Q6_FAST_PATH" : "MIXED_ALLQ");
            System.setProperty("kai.cuda.production.specializedFastPath", Boolean.toString(specializedFastPath));
            System.setProperty("kai.cuda.qkv.group3.mixedEligible", Boolean.toString(all));
            System.setProperty("kai.cuda.ffn.resident.mixedEligible", Boolean.toString(all));
            // V6.32.0: Q4_K/Q6_K-only models have already passed exact-context
            // per-type certification and use the established grouped kernels.
            // Mark residency ready before token 0; performanceCertified remains
            // independent and may still be false without blocking the resident chain.
            // V6.32.0: mixed Any-Q plans that passed every decoder type gate
            // may enter the complete resident chain from the first decode token.
            // The first real QKV/FFN uses retain their existing numerical validation.
            System.setProperty("kai.cuda.attention.anyQChainBypass", Boolean.toString(all));
            if (specializedFastPath) {
                System.setProperty("kai.cuda.qkv.group3.residencyCertified", "true");
                System.setProperty("kai.cuda.qkv.group3.numerical", "true");
                System.setProperty("kai.cuda.attention.specializedChainBypass", "true");
            } else {
                System.setProperty("kai.cuda.attention.specializedChainBypass", "false");
            }
            // Optional Q2 Gate/Up specialization is fail-open: a rejected pair
            // keeps the certified generic All-Q path authoritative.
            KAILlamaWeightMatrix[] q2Pair = all ? plan.q2GateUpCandidate() : null;
            boolean q2PairCertified = false;
            if (q2Pair != null) {
                q2PairCertified = runtime.ensureAllQResidentBridge().certifyQ2Pair(
                        q2Pair[0], q2Pair[1], runtime.ensureResident(q2Pair[0]), runtime.ensureResident(q2Pair[1]));
            }
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.available", Boolean.toString(q2Pair != null));
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.selected", Boolean.toString(q2PairCertified));
            // V6.32.0: pair V1 stays performance-gated, while Gate and Up also
            // receive independent single-matrix V2A/V2B trials. Only winners
            // gain model-wide ownership; a loser remains exact generic All-Q.
            String q2GateV2="GENERIC_ALLQ",q2UpV2="GENERIC_ALLQ";
            KAILlamaWeightMatrix q2Gate=all?plan.q2FfnGateCandidate():null,q2Up=all?plan.q2FfnUpCandidate():null;
            if(!q2PairCertified&&q2Gate!=null)q2GateV2=runtime.ensureAllQResidentBridge().certifyQ2Ffn(q2Gate,runtime.ensureResident(q2Gate));
            if(!q2PairCertified&&q2Up!=null)q2UpV2=runtime.ensureAllQResidentBridge().certifyQ2Ffn(q2Up,runtime.ensureResident(q2Up));
            // V6.32.0: only after both single-matrix V2 winners exist, test the
            // fused Gate+Up pair against those exact winners with a fair common fence.
            boolean q2FfnV3Selected=false;
            if(!q2PairCertified&&q2Gate!=null&&q2Up!=null
                    &&!"GENERIC_ALLQ".equals(q2GateV2)&&!"GENERIC_ALLQ".equals(q2UpV2)){
                q2FfnV3Selected=runtime.ensureAllQResidentBridge().certifyQ2FfnPairV3(
                        q2Gate,q2Up,runtime.ensureResident(q2Gate),runtime.ensureResident(q2Up),q2GateV2,q2UpV2);
            } else {
                System.setProperty("kai.cuda.q2k.ffn.v3.available","false");
                System.setProperty("kai.cuda.q2k.ffn.v3.selected","false");
                System.setProperty("kai.cuda.q2k.ffn.v3.decision","V2_INDEPENDENT");
            }
            KAILlamaWeightMatrix q3Down = all ? plan.q3DownCandidate() : null;
            boolean q3DownSelected = false;
            if (q3Down != null) {
                q3DownSelected = runtime.ensureAllQResidentBridge().certifyQ3Down(q3Down, runtime.ensureResident(q3Down));
            }
            System.setProperty("kai.cuda.q3k.down.specialized.available", Boolean.toString(q3Down != null));
            System.setProperty("kai.cuda.q3k.down.specialized.selected", Boolean.toString(q3DownSelected));
            // V6.32.0: certify Q3 Attn-O before model-wide ownership so the
            // fresh numerical/performance gate, never a persisted profile alone,
            // decides whether all matching O weights may be claimed.
            boolean q3AttnOSelected=false;
            KAILlamaWeightMatrix q3o=all?plan.q3AttnOCandidate():null;
            if(q3o!=null)q3AttnOSelected=runtime.ensureAllQResidentBridge().certifyQ3AttnO(q3o,runtime.ensureResident(q3o));
            System.setProperty("kai.cuda.q3k.attnO.specialized.available",Boolean.toString(q3o!=null));
            System.setProperty("kai.cuda.q3k.attnO.specialized.selected",Boolean.toString(q3AttnOSelected));
            // V6.32.0 accelerated: Q2 Q and K may independently claim production
            // ownership only after fresh numerical + fair median A/B gates.
            boolean q2QSelected=false,q2KSelected=false;
            KAILlamaWeightMatrix[] qk=all?plan.q2QKCandidate():null;
            if(qk!=null){
                boolean[] qsel=runtime.ensureAllQResidentBridge().certifyQ2QK(
                        qk[0],qk[1],runtime.ensureResident(qk[0]),runtime.ensureResident(qk[1]));
                q2QSelected=qsel[0]; q2KSelected=qsel[1];
            }
            if (all && plan.hasAllQ()) {
                runtime.ensureAllQResidentBridge().configureOwners(plan, q2PairCertified, q2QSelected, q2KSelected, q3DownSelected, q3AttnOSelected, q2GateV2, q2UpV2);
                runtime.ensureAllQResidentBridge().publishRoleCostRanking(plan);
            }
            String planClass = specializedFastPath ? "SPECIALIZED_Q4Q6_FAST_PATH" : "MIXED_ALLQ";
            boolean provenQ4ProfileApplied = all && KAICudaGpuModelProfile.applyExactProvenQ4Profile(planClass);
            boolean anyQResidencyProfileApplied = all && KAICudaGpuModelProfile.applyExactAnyQResidencyProfile(planClass);
            boolean provenProfileApplied = provenQ4ProfileApplied || anyQResidencyProfileApplied;
            System.setProperty("kai.cuda.output.anyQ.ready", Boolean.toString(all
                    && Boolean.getBoolean("kai.cuda.quantPlan.outputCertified")));
            if (all) {
                System.out.println("[KAI-CUDA-MIXED-PRODUCTION] enabled=true source=" + safeSource(source)
                        + " plan=" + plan.fingerprint() + " decoderTypes=" + plan.decoderTypes()
                        + " planClass=" + (specializedFastPath ? "SPECIALIZED_Q4Q6_FAST_PATH" : "MIXED_ALLQ")
                        + " q2GateUpSpecialized=" + q2PairCertified
                        + " q2GateV2=" + q2GateV2 + " q2UpV2=" + q2UpV2
                        + " q2FfnV3Pair=" + q2FfnV3Selected
                        + " q2QSpecialized=" + q2QSelected + " q2KSpecialized=" + q2KSelected
                        + " q3DownSpecialized=" + q3DownSelected
                        + " q3DownVariant=" + System.getProperty("kai.cuda.q3k.down.specialized.variant","GENERIC_ALLQ")
                        + " q3AttnOSpecialized=" + q3AttnOSelected
                        + " provenProfileApplied=" + provenProfileApplied
                        + " anyQResidencyProfileApplied=" + anyQResidencyProfileApplied
                        + " anyQToken0=true policy=PER_TENSOR_SHARED_CONTEXT fallback=CPU_PER_TYPE");
            } else {
                System.out.println("[KAI-CUDA-MIXED-PRODUCTION] enabled=false source=" + safeSource(source)
                        + " plan=" + plan.fingerprint() + " reason=per-type-certification-gate");
            }
            publishMetricsToProperties();
            return all;
        } catch (Throwable failure) {
            System.setProperty("kai.cuda.production.mixedPlanCertified", "false");
            System.setProperty("kai.cuda.production.enabled", "false");
            System.setProperty("kai.cuda.production.promotionSource", "NONE");
            System.setProperty("kai.cuda.qkv.group3.mixedEligible", "false");
            System.setProperty("kai.cuda.ffn.resident.mixedEligible", "false");
            System.setProperty("kai.cuda.output.anyQ.ready", "false");
            System.setProperty("kai.cuda.quantPlan.ready", "false");
            System.out.println("[KAI-CUDA-MIXED-PRODUCTION] enabled=false reason=" + rootMessage(failure));
            return false;
        }
    }

    /** Reset only the per-generation hot-path timing window. */
    public static void beginMeasurementWindow() {
        KAICudaAllQResidentBridge.beginMeasurementWindow();
        WINDOW_EXECUTIONS.set(0L);
        WINDOW_Q4_EXECUTIONS.set(0L);
        WINDOW_Q4_WARP_EXECUTIONS.set(0L);
        WINDOW_Q4_TALL_EXECUTIONS.set(0L);
        WINDOW_Q4_SERIAL_EXECUTIONS.set(0L);
        WINDOW_Q4_GATEUP_PAIR_DISPATCHES.set(0L);
        WINDOW_Q6_EXECUTIONS.set(0L);
        WINDOW_Q6_WARP_EXECUTIONS.set(0L);
        WINDOW_Q6_SERIAL_EXECUTIONS.set(0L);
        H2D_NANOS.set(0L);
        KERNEL_NANOS.set(0L);
        Q4_KERNEL_NANOS.set(0L);
        Q4_WARP_KERNEL_NANOS.set(0L);
        Q4_TALL_KERNEL_NANOS.set(0L);
        Q4_SERIAL_KERNEL_NANOS.set(0L);
        Q4_GATEUP_PAIR_KERNEL_NANOS.set(0L);
        for (AtomicLong counter : Q4_ROLE_KERNEL_NANOS) counter.set(0L);
        for (AtomicLong counter : Q4_ROLE_EXECUTIONS) counter.set(0L);
        Q6_KERNEL_NANOS.set(0L);
        Q6_WARP_KERNEL_NANOS.set(0L);
        Q6_SERIAL_KERNEL_NANOS.set(0L);
        D2H_NANOS.set(0L);
        TOTAL_NANOS.set(0L);
        Q4_TOTAL_NANOS.set(0L);
        Q4_WARP_TOTAL_NANOS.set(0L);
        Q4_TALL_TOTAL_NANOS.set(0L);
        Q4_SERIAL_TOTAL_NANOS.set(0L);
        Q4_GATEUP_PAIR_TOTAL_NANOS.set(0L);
        Q6_TOTAL_NANOS.set(0L);
        Q6_WARP_TOTAL_NANOS.set(0L);
        Q6_SERIAL_TOTAL_NANOS.set(0L);
        LOGITS_GPU_EXECUTIONS.set(0L);
        LOGITS_ARGMAX_NANOS.set(0L);
        LOGITS_TOKEN_D2H_NANOS.set(0L);
        LOGITS_FULL_D2H_NANOS.set(0L);
        LOGITS_FULL_D2H_BYTES.set(0L);
        LOGITS_AVOIDED_D2H_BYTES.set(0L);
        FINAL_BOUNDARY_DISPATCHES.set(0L);
        FINAL_BOUNDARY_CERTIFICATIONS.set(0L);
        FINAL_BOUNDARY_CERT_FAILURES.set(0L);
        FINAL_BOUNDARY_FALLBACKS.set(0L);
        FINAL_BOUNDARY_H2D_NANOS.set(0L);
        FINAL_BOUNDARY_RMSNORM_NANOS.set(0L);
        FINAL_BOUNDARY_OUTPUT_NANOS.set(0L);
        FINAL_BOUNDARY_D2H_NANOS.set(0L);
        FINAL_BOUNDARY_TOTAL_NANOS.set(0L);
        QKV_GROUP_DISPATCHES.set(0L);
        QKV_GROUP_KERNEL_NANOS.set(0L);
        QKV_GROUP_TOTAL_NANOS.set(0L);
        QKV_GROUP_AVOIDED_H2D_BYTES.set(0L);
        QKV_GROUP_SYNC_DISPATCHES.set(0L);
        QKV_GROUP_NOSYNC_DISPATCHES.set(0L);
        QKV_GROUP_NOSYNC_LAUNCH_NANOS.set(0L);
        QKV_RESIDENT_HANDOFF_DISPATCHES.set(0L);
        QKV_RESIDENT_AVOIDED_D2H_BYTES.set(0L);
        ATTN_O_RESIDENT_DISPATCHES.set(0L);
        ATTN_O_RESIDENT_D2D_NANOS.set(0L);
        ATTN_O_RESIDENT_D2D_BYTES.set(0L);
        ATTN_O_RESIDENT_DIRECT_BYTES.set(0L);
        ATTN_O_RESIDENT_AVOIDED_D2D_BYTES.set(0L);
        ATTN_O_RESIDENT_AVOIDED_H2D_BYTES.set(0L);
        ATTN_O_RESIDENT_FALLBACKS.set(0L);
        ATTN_O_RESIDENT_VALIDATIONS.set(0L);
        ATTN_O_RESIDENT_VALIDATION_FAILURES.set(0L);
        ATTN_O_RESIDENT_NOSYNC_DISPATCHES.set(0L);
        ATTN_O_RESIDENT_NOSYNC_LAUNCH_NANOS.set(0L);
        ATTN_O_RESIDENT_SYNC_DISPATCHES.set(0L);
        FFN_RESIDENT_DISPATCHES.set(0L);
        FFN_RESIDENT_KERNEL_NANOS.set(0L);
        FFN_RESIDENT_TOTAL_NANOS.set(0L);
        FFN_RESIDENT_PREPARE_NANOS.set(0L);
        FFN_RESIDENT_INPUT_H2D_NANOS.set(0L);
        FFN_RESIDENT_OUTPUT_D2H_NANOS.set(0L);
        FFN_RESIDENT_AVOIDED_TRANSFER_BYTES.set(0L);
        POST_ATTN_FFN_RESIDENT_DISPATCHES.set(0L);
        POST_ATTN_FFN_RESIDENT_VALIDATIONS.set(0L);
        POST_ATTN_FFN_RESIDENT_VALIDATION_FAILURES.set(0L);
        POST_ATTN_FFN_RESIDENT_FALLBACKS.set(0L);
        POST_ATTN_FFN_RESIDENT_GPU_NANOS.set(0L);
        POST_ATTN_FFN_RESIDENT_AVOIDED_D2H_BYTES.set(0L);
        POST_ATTN_FFN_RESIDENT_AVOIDED_H2D_BYTES.set(0L);
        POST_ATTN_FFN_RESIDENT_FINAL_D2H_BYTES.set(0L);
        POST_ATTN_FFN_INPUT_H2D_NANOS.set(0L);
        POST_ATTN_FFN_RESIDUAL1_LAUNCH_NANOS.set(0L);
        POST_ATTN_FFN_RMSNORM_LAUNCH_NANOS.set(0L);
        POST_ATTN_FFN_FFN_LAUNCH_NANOS.set(0L);
        POST_ATTN_FFN_RESIDUAL2_LAUNCH_NANOS.set(0L);
        POST_ATTN_FFN_FENCE_NANOS.set(0L);
        POST_ATTN_FFN_FINAL_D2H_NANOS.set(0L);
        POST_ATTN_FFN_VALIDATION_NANOS.set(0L);
        POST_ATTN_FFN_JAVA_OVERHEAD_NANOS.set(0L);
        LAYER_HANDOFFS.set(0L);
        LAYER_HANDOFF_VALIDATIONS.set(0L);
        LAYER_HANDOFF_VALIDATION_FAILURES.set(0L);
        LAYER_HANDOFF_FALLBACKS.set(0L);
        LAYER_HANDOFF_AVOIDED_D2H_BYTES.set(0L);
        LAYER_HANDOFF_AVOIDED_H2D_BYTES.set(0L);
        LAYER_HANDOFF_MATERIALIZATIONS.set(0L);
        LAYER_HANDOFF_MATERIALIZE_NANOS.set(0L);
        LAYER_HANDOFF_MATERIALIZE_BYTES.set(0L);
        LAYER_HANDOFF_MATERIALIZE_FAILURES.set(0L);
        LAYER_HANDOFF_ATTN_NORM_LAUNCH_NANOS.set(0L);
        LAYER_HANDOFF_QKV_NANOS.set(0L);
    }

    /** Process-wide model identity currently owning the CUDA production scope. */
    public static synchronized String modelScope() {
        return System.getProperty("kai.cuda.production.modelScope", "").trim();
    }

    public static synchronized boolean modelScopeMatches(String modelId) {
        return modelId != null && !modelId.isBlank() && modelId.trim().equals(modelScope());
    }

    public static synchronized void bindModelScope(String modelId) {
        if (modelId == null || modelId.isBlank()) {
            throw new IllegalArgumentException("CUDA model scope is blank");
        }
        System.setProperty("kai.cuda.production.modelScope", modelId.trim());
    }

    /** New GGUF model = new CUDA resource/metrics scope. */
    public static synchronized void resetForNewModel() {
        System.clearProperty("kai.cuda.production.modelScope");
        // V6.54.21: grouped-prefill numeric certificates belong to the GGUF
        // that supplied their matrices, not to every model of the same shape.
        java.util.List<String> priorModelGeometryGates = new java.util.ArrayList<>();
        for (String key : System.getProperties().stringPropertyNames()) {
            if (key.endsWith(".certified")
                    && (key.startsWith("kai.cuda.prefill.q4.qkvGroup.")
                        || key.startsWith("kai.cuda.prefill.q4.ffnGroup."))) {
                // Keep general capability flags; clear only geometry verdicts.
                if (key.matches("kai\\.cuda\\.prefill\\.q4\\.(qkvGroup|ffnGroup)\\.[0-9]+x.*\\.certified")) {
                    priorModelGeometryGates.add(key);
                }
            }
        }
        for (String key : priorModelGeometryGates) System.clearProperty(key);
        KAICudaAttentionGqaRuntime.closeInstance();
        KAICudaAttentionGqaRuntime.resetMetrics();
        KAICudaFenceAutotuner.reset();
        KAICudaTokenChainDescriptor.reset();
        System.setProperty("kai.cuda.production.enabled", "false");
        System.setProperty("kai.cuda.production.q6k.enabled", "false");
        System.setProperty("kai.cuda.production.failed", "false");
        System.setProperty("kai.cuda.production.disableDeferred", "false");
        System.setProperty("kai.cuda.production.promotionSource", "NONE");
        System.setProperty("kai.cuda.production.mixedPlanCertified", "false");
        System.setProperty("kai.cuda.production.specializedFastPath", "false");
        System.setProperty("kai.cuda.production.planClass", "NONE");
        System.setProperty("kai.cuda.gpuModelProfile.applied", "false");
        System.setProperty("kai.cuda.fence.profile.active", "false");
        System.clearProperty("kai.cuda.fence.profile.batch");
        System.clearProperty("kai.cuda.fence.profile.authority");
        System.setProperty("kai.cuda.attention.specializedChainBypass", "false");
        System.setProperty("kai.cuda.q2k.gateUpPair.specialized.available", "false");
        System.setProperty("kai.cuda.q2k.gateUpPair.specialized.selected", "false");
        System.setProperty("kai.cuda.qkv.group3.mixedEligible", "false");
        System.setProperty("kai.cuda.ffn.resident.mixedEligible", "false");
        System.setProperty("kai.cuda.output.anyQ.ready", "false");
        System.setProperty("kai.cuda.quantPlan.ready", "false");
        System.setProperty("kai.cuda.qkvAttention.resident.disabled", "false");
        System.setProperty("kai.cuda.attentionOutput.resident.disabled", "false");
        System.setProperty("kai.cuda.attentionOutput.resident.certified", "false");
        System.setProperty("kai.cuda.postAttentionFfn.resident.disabled", "false");
        System.setProperty("kai.cuda.postAttentionFfn.resident.certified", "false");
        System.setProperty("kai.cuda.layerHandoff.disabled", "false");
        System.setProperty("kai.cuda.layerHandoff.certified", "false");
        System.setProperty("kai.cuda.layerHandoff.endToEndCertified", "false");
        System.setProperty("kai.cuda.layerHandoff.fallbackHostValid", "false");
        System.setProperty("kai.cuda.qkv.group3.residencyCertified", "false");
        System.clearProperty("kai.cuda.qkv.group3.profileProof");
        System.clearProperty("kai.cuda.prefill.mixedFfnChain.profileProof");
        System.clearProperty("kai.cuda.prefill.mixedFfnChain.profileProof.geometry");
        System.clearProperty("kai.cuda.gpuModelProfile.anyQResidencyApplied");
        System.setProperty("kai.cuda.prefill.mixedPlan.active", "false");
        System.setProperty("kai.cuda.prefill.decodeHandoff.active", "false");
        System.setProperty("kai.cuda.prefill.decodeHandoff.stage2Reuse", "false");
        System.setProperty("kai.cuda.prefill.decodeHandoff.seeded", "false");
        System.setProperty("kai.cuda.prefill.decodeHandoff.ropePreloaded", "false");
        System.setProperty("kai.cuda.prefill.decodeHandoff.seed.ms", "0");
        closeInstance();
        TOTAL_EXECUTIONS.set(0L);
        WINDOW_EXECUTIONS.set(0L);
        WINDOW_Q4_EXECUTIONS.set(0L);
        WINDOW_Q4_WARP_EXECUTIONS.set(0L);
        WINDOW_Q4_TALL_EXECUTIONS.set(0L);
        WINDOW_Q4_SERIAL_EXECUTIONS.set(0L);
        WINDOW_Q4_GATEUP_PAIR_DISPATCHES.set(0L);
        WINDOW_Q6_EXECUTIONS.set(0L);
        WINDOW_Q6_WARP_EXECUTIONS.set(0L);
        WINDOW_Q6_SERIAL_EXECUTIONS.set(0L);
        LOGITS_GPU_EXECUTIONS.set(0L);
        LOGITS_ARGMAX_NANOS.set(0L);
        LOGITS_TOKEN_D2H_NANOS.set(0L);
        LOGITS_FULL_D2H_NANOS.set(0L);
        LOGITS_FULL_D2H_BYTES.set(0L);
        LOGITS_AVOIDED_D2H_BYTES.set(0L);
        FINAL_BOUNDARY_DISPATCHES.set(0L);
        FINAL_BOUNDARY_CERTIFICATIONS.set(0L);
        FINAL_BOUNDARY_CERT_FAILURES.set(0L);
        FINAL_BOUNDARY_FALLBACKS.set(0L);
        FINAL_BOUNDARY_H2D_NANOS.set(0L);
        FINAL_BOUNDARY_RMSNORM_NANOS.set(0L);
        FINAL_BOUNDARY_OUTPUT_NANOS.set(0L);
        FINAL_BOUNDARY_D2H_NANOS.set(0L);
        FINAL_BOUNDARY_TOTAL_NANOS.set(0L);
        System.setProperty("kai.cuda.finalBoundary.active", "false");
        System.setProperty("kai.cuda.finalBoundary.certified", "false");
        KAICudaPrefillAttentionStage2.reset();
        QKV_GROUP_SYNC_DISPATCHES.set(0L);
        QKV_GROUP_NOSYNC_DISPATCHES.set(0L);
        QKV_GROUP_NOSYNC_LAUNCH_NANOS.set(0L);
        QKV_RESIDENT_HANDOFF_DISPATCHES.set(0L);
        QKV_RESIDENT_AVOIDED_D2H_BYTES.set(0L);
        ATTN_O_RESIDENT_DISPATCHES.set(0L);
        ATTN_O_RESIDENT_D2D_NANOS.set(0L);
        ATTN_O_RESIDENT_D2D_BYTES.set(0L);
        ATTN_O_RESIDENT_DIRECT_BYTES.set(0L);
        ATTN_O_RESIDENT_AVOIDED_D2D_BYTES.set(0L);
        ATTN_O_RESIDENT_AVOIDED_H2D_BYTES.set(0L);
        ATTN_O_RESIDENT_FALLBACKS.set(0L);
        ATTN_O_RESIDENT_VALIDATIONS.set(0L);
        ATTN_O_RESIDENT_VALIDATION_FAILURES.set(0L);
        ATTN_O_RESIDENT_NOSYNC_DISPATCHES.set(0L);
        ATTN_O_RESIDENT_NOSYNC_LAUNCH_NANOS.set(0L);
        ATTN_O_RESIDENT_SYNC_DISPATCHES.set(0L);
        POST_ATTN_FFN_RESIDENT_DISPATCHES.set(0L);
        POST_ATTN_FFN_RESIDENT_VALIDATIONS.set(0L);
        POST_ATTN_FFN_RESIDENT_VALIDATION_FAILURES.set(0L);
        POST_ATTN_FFN_RESIDENT_FALLBACKS.set(0L);
        POST_ATTN_FFN_RESIDENT_GPU_NANOS.set(0L);
        POST_ATTN_FFN_RESIDENT_AVOIDED_D2H_BYTES.set(0L);
        POST_ATTN_FFN_RESIDENT_AVOIDED_H2D_BYTES.set(0L);
        POST_ATTN_FFN_RESIDENT_FINAL_D2H_BYTES.set(0L);
        POST_ATTN_FFN_INPUT_H2D_NANOS.set(0L);
        POST_ATTN_FFN_RESIDUAL1_LAUNCH_NANOS.set(0L);
        POST_ATTN_FFN_RMSNORM_LAUNCH_NANOS.set(0L);
        POST_ATTN_FFN_FFN_LAUNCH_NANOS.set(0L);
        POST_ATTN_FFN_RESIDUAL2_LAUNCH_NANOS.set(0L);
        POST_ATTN_FFN_FENCE_NANOS.set(0L);
        POST_ATTN_FFN_FINAL_D2H_NANOS.set(0L);
        POST_ATTN_FFN_VALIDATION_NANOS.set(0L);
        POST_ATTN_FFN_JAVA_OVERHEAD_NANOS.set(0L);
        LAYER_HANDOFFS.set(0L);
        LAYER_HANDOFF_VALIDATIONS.set(0L);
        LAYER_HANDOFF_VALIDATION_FAILURES.set(0L);
        LAYER_HANDOFF_FALLBACKS.set(0L);
        LAYER_HANDOFF_AVOIDED_D2H_BYTES.set(0L);
        LAYER_HANDOFF_AVOIDED_H2D_BYTES.set(0L);
        LAYER_HANDOFF_MATERIALIZATIONS.set(0L);
        LAYER_HANDOFF_MATERIALIZE_NANOS.set(0L);
        LAYER_HANDOFF_MATERIALIZE_BYTES.set(0L);
        LAYER_HANDOFF_MATERIALIZE_FAILURES.set(0L);
        LAYER_HANDOFF_ATTN_NORM_LAUNCH_NANOS.set(0L);
        LAYER_HANDOFF_QKV_NANOS.set(0L);
        FAILOVERS.set(0L);
        TENSOR_UPLOADS.set(0L);
        RESIDENT_TENSORS.set(0L);
        RESIDENT_Q4_TENSORS.set(0L);
        RESIDENT_Q6_TENSORS.set(0L);
        VRAM_BYTES.set(0L);
        WEIGHT_UPLOAD_NANOS.set(0L);
        WORKSPACE_SETUP_NANOS.set(0L);
        PRELOAD_NANOS.set(0L);
        PRELOAD_PASSES.set(0L);
        PREDECODE_WARMUP_NANOS.set(0L);
        PREDECODE_WARMUP_PASSES.set(0L);
        PREDECODE_WARMUP_CALLS.set(0L);
        PREDECODE_WARMUP_Q4_CALLS.set(0L);
        PREDECODE_WARMUP_Q4_WARP_CALLS.set(0L);
        PREDECODE_WARMUP_Q4_PAIR_DISPATCHES.set(0L);
        PREDECODE_WARMUP_Q6_CALLS.set(0L);
        PREDECODE_WARMUP_Q6_WARP_CALLS.set(0L);
        for (AtomicLong x : PREDECODE_WARMUP_TYPE_CALLS) x.set(0L);
        PREDECODE_WARMUP_ALLQ_CALLS.set(0L);
        PREDECODE_WARMUP_SPECIALIZED_CALLS.set(0L);
        PREDECODE_WARMUP_LOGICAL_MATRICES.set(0L);
        PREDECODE_WARMUP_SKIPPED_DUPLICATES.set(0L);
        PREDECODE_WARMUP_JOIN_WAIT_NANOS.set(0L);
        PREDECODE_WARMUP_OVERLAP_NANOS.set(0L);
        ACTIVATION_WORKSPACE_CREATES.set(0L);
        ACTIVATION_WORKSPACE_REUSES.set(0L);
        ACTIVATION_WORKSPACE_DEVICE_BYTES.set(0L);
        PREFILL_Q4_BATCHN_DISPATCHES.set(0L);
        PREFILL_Q4_BATCHN_TILE4_DISPATCHES.set(0L);
        PREFILL_Q4_BATCHN_TILE8_DISPATCHES.set(0L);
        PREFILL_Q4_BATCHN_VECTORS.set(0L);
        PREFILL_Q4_BATCHN_PREPARE_NANOS.set(0L);
        PREFILL_Q4_BATCHN_PACK_NANOS.set(0L);
        PREFILL_Q4_BATCHN_H2D_NANOS.set(0L);
        PREFILL_Q4_BATCHN_KERNEL_NANOS.set(0L);
        PREFILL_Q4_BATCHN_D2H_NANOS.set(0L);
        PREFILL_Q4_BATCHN_SCATTER_NANOS.set(0L);
        PREFILL_Q4_BATCHN_TOTAL_NANOS.set(0L);
        PREFILL_Q4_BATCHN_FULLCALL_NANOS.set(0L);
        PREFILL_Q4_BATCHN_LOCK_WAIT_NANOS.set(0L);
        PREFILL_Q4_BATCHN_FALLBACKS.set(0L);
        PREFILL_Q4_BATCHN_AVOIDED_WEIGHT_PASSES.set(0L);
        PREFILL_Q4_BATCHN_AVOIDED_WEIGHT_BYTES.set(0L);
        PREFILL_Q6_BATCHN_DISPATCHES.set(0L);
        PREFILL_Q6_BATCHN_VECTORS.set(0L);
        PREFILL_Q6_BATCHN_PREPARE_NANOS.set(0L);
        PREFILL_Q6_BATCHN_PACK_NANOS.set(0L);
        PREFILL_Q6_BATCHN_H2D_NANOS.set(0L);
        PREFILL_Q6_BATCHN_KERNEL_NANOS.set(0L);
        PREFILL_Q6_BATCHN_D2H_NANOS.set(0L);
        PREFILL_Q6_BATCHN_SCATTER_NANOS.set(0L);
        PREFILL_Q6_BATCHN_TOTAL_NANOS.set(0L);
        PREFILL_Q6_BATCHN_FULLCALL_NANOS.set(0L);
        PREFILL_Q6_BATCHN_LOCK_WAIT_NANOS.set(0L);
        PREFILL_Q6_BATCHN_FALLBACKS.set(0L);
        PREFILL_Q6_BATCHN_AVOIDED_WEIGHT_PASSES.set(0L);
        PREFILL_Q6_BATCHN_AVOIDED_WEIGHT_BYTES.set(0L);
        PREFILL_MIXED_BATCHN_DISPATCHES.set(0L); PREFILL_MIXED_BATCHN_Q2_DISPATCHES.set(0L); PREFILL_MIXED_BATCHN_Q3_DISPATCHES.set(0L);
        PREFILL_MIXED_BATCHN_VECTORS.set(0L); PREFILL_MIXED_BATCHN_H2D_NANOS.set(0L); PREFILL_MIXED_BATCHN_KERNEL_NANOS.set(0L); PREFILL_MIXED_BATCHN_D2H_NANOS.set(0L); PREFILL_MIXED_BATCHN_TOTAL_NANOS.set(0L);
        PREFILL_MIXED_BATCHN_FALLBACKS.set(0L); PREFILL_MIXED_BATCHN_CERTS.set(0L); PREFILL_MIXED_BATCHN_CERT_FAILS.set(0L); PREFILL_MIXED_BATCHN_AVOIDED_WEIGHT_PASSES.set(0L); PREFILL_MIXED_BATCHN_AVOIDED_WEIGHT_BYTES.set(0L);
        PREFILL_MIXED_BATCHN_REUSE4_DISPATCHES.set(0L); PREFILL_MIXED_BATCHN_REUSE8_DISPATCHES.set(0L);
        PREFILL_MIXED_BATCHN_GPU_EVENT_MICROS.set(0L); PREFILL_MIXED_BATCHN_GPU_EVENT_SAMPLES.set(0L);
        PREFILL_MIXED_Q4_CERTS.set(0L); PREFILL_MIXED_Q4_CERT_FAILS.set(0L);
        PREFILL_MIXED_FFN_CHAIN_DISPATCHES.set(0L); PREFILL_MIXED_FFN_CHAIN_FALLBACKS.set(0L); PREFILL_MIXED_FFN_CHAIN_CERTS.set(0L); PREFILL_MIXED_FFN_CHAIN_CERT_FAILS.set(0L);
        PREFILL_MIXED_FFN_CHAIN_Q4_PROJECTIONS.set(0L); PREFILL_MIXED_FFN_CHAIN_Q6_PROJECTIONS.set(0L);
        PREFILL_MIXED_FFN_CHAIN_H2D_NANOS.set(0L); PREFILL_MIXED_FFN_CHAIN_GATE_NANOS.set(0L); PREFILL_MIXED_FFN_CHAIN_UP_NANOS.set(0L);
        PREFILL_MIXED_FFN_CHAIN_SILU_NANOS.set(0L); PREFILL_MIXED_FFN_CHAIN_DOWN_NANOS.set(0L); PREFILL_MIXED_FFN_CHAIN_D2H_NANOS.set(0L); PREFILL_MIXED_FFN_CHAIN_TOTAL_NANOS.set(0L);
        PREFILL_MIXED_FFN_CHAIN_AVOIDED_D2H_BYTES.set(0L); PREFILL_MIXED_FFN_CHAIN_AVOIDED_H2D_BYTES.set(0L);
        PREFILL_MIXED_FFN_CHAIN_GPU_EVENT_MICROS.set(0L); PREFILL_MIXED_FFN_CHAIN_GPU_EVENT_SAMPLES.set(0L);
        PREFILL_MIXED_FFN_CHAIN_PROFILE_PROOF_HITS.set(0L); PREFILL_MIXED_FFN_CHAIN_SHORT_CERT_NANOS.set(0L); PREFILL_MIXED_FFN_CHAIN_FULL_CERT_NANOS.set(0L);
        for(String key:new ArrayList<>(System.getProperties().stringPropertyNames())) {
            if((key.startsWith("kai.cuda.prefill.mixedBatch.")||key.startsWith("kai.cuda.prefill.mixedFfnChain."))&&key.endsWith(".certified")) System.clearProperty(key);
            if(key.startsWith("kai.cuda.vision.mlp.") || key.startsWith("kai.cuda.vision.gemm.") && key.endsWith(".kernel")) System.clearProperty(key);
        }
        for(AtomicLong x:new AtomicLong[]{VISION_F32_GEMM_DISPATCHES,VISION_F32_GEMM_FALLBACKS,VISION_F32_GEMM_CERTIFICATIONS,VISION_F32_GEMM_CERT_FAILURES,
                VISION_F32_GEMM_WARP_DISPATCHES,VISION_F32_GEMM_SERIAL_DISPATCHES,VISION_F32_GEMM_WARP_REJECTIONS,
                VISION_BLOCK_DISPATCHES,VISION_BLOCK_FALLBACKS,VISION_BLOCK_CERTIFICATIONS,VISION_BLOCK_CERT_FAILURES,VISION_BLOCK_H2D_NANOS,VISION_BLOCK_GPU_NANOS,VISION_BLOCK_D2H_NANOS,VISION_BLOCK_TOTAL_NANOS,
                VISION_AUX_LAYERNORM_DISPATCHES,VISION_AUX_GELU_DISPATCHES,VISION_AUX_ADD_DISPATCHES,VISION_AUX_FALLBACKS,VISION_AUX_GPU_NANOS,
                VISION_MLP_DISPATCHES,VISION_MLP_FALLBACKS,VISION_MLP_CERTIFICATIONS,VISION_MLP_CERT_FAILURES,VISION_MLP_GPU_NANOS,
                VISION_F32_WEIGHT_UPLOADS,VISION_F32_WEIGHT_UPLOAD_BYTES,VISION_F32_WEIGHT_UPLOAD_NANOS,VISION_F32_WEIGHT_EVICTIONS,VISION_F32_WEIGHT_PEAK_BYTES})x.set(0L);
        for(String key:new String[]{"kai.cuda.vision.block.certified","kai.cuda.vision.block.selected","kai.cuda.vision.block.disabled",
                "kai.cuda.vision.aux.layerNorm.certified","kai.cuda.vision.aux.gelu.certified","kai.cuda.vision.aux.add.certified",
                "kai.cuda.vision.aux.disabled","kai.cuda.vision.gemm.disabled"})System.clearProperty(key);
        clearWarpSelectorProperties();
        KAICudaAllQResidentBridge.reset();
        beginMeasurementWindow();
        publishMetricsToProperties();
        System.out.println("[KAI-CUDA-KQUANT-PRODUCTION] modelScope=RESET residentTensors=0 vramBytes=0");
    }

    static boolean eligible(KAILlamaWeightMatrix matrix) {
        if (!Boolean.parseBoolean(System.getProperty("kai.llm.cuda.enabled", "true"))) return false;
        if (matrix == null
                || KAICudaAttentionGqaRuntime.recoveryTokenActive()
                || !Boolean.getBoolean("kai.cuda.production.enabled")
                || Boolean.getBoolean("kai.cuda.production.failed")) return false;
        return switch (matrix.type()) {
            case Q4_K -> Boolean.getBoolean("kai.cuda.matvec.q4k.fullTensor.certified");
            case Q6_K -> Boolean.getBoolean("kai.cuda.production.q6k.enabled")
                    && Boolean.getBoolean("kai.cuda.matvec.q6k.fullTensor.certified");
            default -> KAICudaAllQResidentBridge.supports(matrix.type())
                    && Boolean.getBoolean("kai.cuda.driver.certified")
                    && instance().allQResidentCertifiedLocked(matrix);
        };
    }

    static boolean execute(KAILlamaWeightMatrix matrix, float[] vector, float[] output) {
        if (!eligible(matrix)) return false;
        try {
            return instance().executeLocked(matrix, vector, output);
        } catch (Throwable failure) {
            disableAfterFailure(failure);
            return false;
        }
    }

    /**
     * V6.54.16-19: optional expert CUDA, with an independent exact-matrix
     * numerical gate. Dense-model CUDA certification must not be reused as
     * evidence for a new expert tensor layout. The gate is fail-closed.
     */
    static boolean executeMoeExpert(KAILlamaWeightMatrix matrix, float[] vector, float[] output) {
        if (matrix == null || matrix.name() == null || !matrix.name().contains("#expert=")
                || !Boolean.getBoolean("kai.moe.cuda.experts.enabled")
                || !Boolean.getBoolean("kai.cuda.driver.certified")
                || !Boolean.parseBoolean(System.getProperty("kai.llm.cuda.enabled", "true"))
                || Long.getLong("kai.moe.cuda.cacheMiB", 0L) <= 0L
                || (matrix.type() != KAITensorType.Q4_K && matrix.type() != KAITensorType.Q6_K)
                || vector == null || vector.length != matrix.cols()
                || output == null || output.length != matrix.rows()) return false;
        try {
            return instance().executeMoeExpertValidated(matrix, vector, output);
        } catch (Throwable failed) {
            // Optional MoE optimization: do not poison the model-wide dense
            // CUDA status. The original host GGUF weights remain authoritative.
            return false;
        }
    }

    private final IdentityHashMap<KAILlamaWeightMatrix, Boolean> moeExpertNumericalGate = new IdentityHashMap<>();

    /** Exactly one certification probe per expert before its first real use. */
    private synchronized boolean executeMoeExpertValidated(
            KAILlamaWeightMatrix matrix, float[] vector, float[] output) {
        if (closed) return false;
        Boolean certified = moeExpertNumericalGate.get(matrix);
        if (certified == null) {
            boolean approved = false;
            try {
                float[] probe = new float[matrix.cols()];
                for (int i = 0; i < probe.length; i++)
                    probe[i] = (float) Math.sin((i + 1) * .017) / (float) Math.sqrt(probe.length);
                int n = Math.min(16, matrix.rows());
                float[] expected = matrix.type() == KAITensorType.Q4_K
                        ? matrix.q4KCpuReferenceForCudaProbe(probe, n)
                        : matrix.q6KCpuReferenceForCudaProbe(probe, n);
                float[] actual = new float[matrix.rows()];
                if (executeLocked(matrix, probe, actual)) {
                    approved = true;
                    for (int i = 0; i < n; i++) {
                        float delta = Math.abs(actual[i] - expected[i]);
                        float limit = .01f + .015f * Math.max(1f, Math.abs(expected[i]));
                        if (!Float.isFinite(actual[i]) || delta > limit) {
                            approved = false;
                            break;
                        }
                    }
                }
            } catch (Throwable ignored) { approved = false; }
            moeExpertNumericalGate.put(matrix, approved);
            certified = approved;
        }
        return certified && executeLocked(matrix, vector, output);
    }

    /**
     * V6.32.0 aggressive Q4 ITT prefill: Q/K/V share one packed activation H2D,
     * queue three BatchN kernels without intermediate synchronization, fence once,
     * then materialize the three host tensors required by CPU-authoritative M-RoPE/GQA.
     * A fresh bounded CPU gate protects the first real geometry; any failure falls
     * through to the three established per-projection paths.
     */
    static KAIPrefillMetrics executePrefillQ4QkvBatchN(
            KAILlamaWeightMatrix q, KAILlamaWeightMatrix k, KAILlamaWeightMatrix v,
            float[][] vectors, float[][] qOut, float[][] kOut, float[][] vOut) {
        int minBatch = Math.max(4, Integer.getInteger("kai.cuda.prefill.q4.qkvGroup.minBatch", 8));
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.q4.qkvGroup.enabled", "true"))
                || q == null || k == null || v == null || vectors == null || vectors.length < minBatch
                || qOut == null || kOut == null || vOut == null
                || q.type() != KAITensorType.Q4_K || k.type() != KAITensorType.Q4_K || v.type() != KAITensorType.Q4_K
                || q.cols() != k.cols() || q.cols() != v.cols()
                || qOut.length != vectors.length || kOut.length != vectors.length || vOut.length != vectors.length
                || !eligible(q) || !eligible(k) || !eligible(v)
                || Boolean.getBoolean("kai.cuda.prefill.q4.qkvGroup.disabled")) return null;
        try {
            return instance().executePrefillQ4QkvBatchNLocked(q, k, v, vectors, qOut, kOut, vOut);
        } catch (Throwable failure) {
            PREFILL_Q4_QKV_GROUP_FALLBACKS.incrementAndGet();
            System.setProperty("kai.cuda.prefill.q4.qkvGroup.disabled", "true");
            System.setProperty("kai.cuda.prefill.q4.qkvGroup.lastFailure", rootMessage(failure));
            System.out.println("[KAI-CUDA-PREFILL-Q4-QKV-GROUP] RESULT=FALLBACK reason=" + rootMessage(failure));
            return null;
        }
    }

    /**
     * V6.32.0 resident Q4 BatchN Q/K/V.  This route is enabled only after the
     * established grouped-QKV numerical gate has passed for the exact geometry.
     * It performs one activation H2D, queues the three projection kernels and
     * returns their device buffers without a fence or D2H.
     */
    static ResidentPrefillQkv executePrefillQ4QkvBatchNResident(
            KAILlamaWeightMatrix q, KAILlamaWeightMatrix k, KAILlamaWeightMatrix v,
            float[][] vectors) {
        int minBatch = Math.max(4, Integer.getInteger("kai.cuda.prefill.q4.qkvResident.minBatch", 8));
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.q4.qkvResident.enabled", "true"))
                || Boolean.getBoolean("kai.cuda.prefill.q4.qkvResident.disabled")
                || q == null || k == null || v == null || vectors == null || vectors.length < minBatch
                || q.cols() != k.cols() || q.cols() != v.cols()
                || !eligible(q) || !eligible(k) || !eligible(v)
                || !prefillBatchNGeometryReady(q)||!prefillBatchNGeometryReady(k)||!prefillBatchNGeometryReady(v)) return null;
        try {
            return instance().executePrefillQ4QkvBatchNResidentLocked(q, k, v, vectors);
        } catch (Throwable failure) {
            PREFILL_Q4_QKV_RESIDENT_FALLBACKS.incrementAndGet();
            System.setProperty("kai.cuda.prefill.q4.qkvResident.disabled", "true");
            System.setProperty("kai.cuda.prefill.q4.qkvResident.lastFailure", rootMessage(failure));
            System.out.println("[KAI-CUDA-PREFILL-QKV-RESIDENT] RESULT=FALLBACK reason=" + rootMessage(failure));
            return null;
        }
    }


    /**
     * v6.54.46: the visual encoder has already returned the embeddings before
     * the decoder enters its multimodal prefill.  Its F32 weight LRU and
     * vision-only block workspace are *reconstructible* and otherwise keep
     * hundreds of MiB resident while the 36 layers allocate their KV cache.
     * This is a memory handoff, never an eviction of GGUF/decoder weights or KV.
     *
     * Vision operations on this runtime and the release share the same lock;
     * the CUDA stream is drained before closing either class of buffer.
     */
    static void releaseVisionCacheBeforeMultimodalPrefill(int positions, int layers) {
        KAICudaQ4KRuntime runtime = INSTANCE;
        if (runtime == null || runtime.closed) return;
        try {
            runtime.releaseVisionCacheBeforeMultimodalPrefillLocked(positions, layers);
        } catch (Throwable failure) {
            // Preserve the established F32 path on a failed optional handoff.
            System.out.println("[KAI-CUDA-PREFILL-VISION-RELEASE] status=SKIPPED reason="
                    + rootMessage(failure));
        }
    }

    private synchronized void releaseVisionCacheBeforeMultimodalPrefillLocked(int positions, int layers) {
        if (closed || (visionF32Weights.isEmpty() && visionBlockWorkspace == null)) return;
        long weightBytes = visionF32WeightBytes;
        int weightCount = visionF32Weights.size();
        long workspaceBytes = 0L;
        VisionBlockWorkspace ws = visionBlockWorkspace;
        if (ws != null) {
            for (PhoenixCudaBuffer buffer : new PhoenixCudaBuffer[]{
                    ws.x, ws.n1, ws.qkv, ws.scores, ws.attn, ws.r1,
                    ws.n2, ws.ff, ws.out, ws.freq, ws.zeroHidden}) {
                if (buffer != null) workspaceBytes = Math.addExact(workspaceBytes, buffer.byteSize());
            }
        }
        // Required: pending vision kernels must not reference freed pointers.
        cuda.synchronizeDefaultStream("vision-to-multimodal-prefill");
        int closeErrors = 0;
        for (PhoenixCudaBuffer buffer : visionF32Weights.values()) {
            try { buffer.close(); } catch (Throwable failure) { closeErrors++; }
        }
        visionF32Weights.clear();
        visionF32WeightBytes = 0L;
        if (ws != null) {
            visionBlockWorkspace = null;
            try { ws.close(); } catch (Throwable failure) { closeErrors++; }
        }
        publishVisionF32CacheMetrics();
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-PREFILL-VISION-RELEASE] status=%s tokens=%d layers=%d weights=%d "
                + "weightMiB=%.2f workspaceMiB=%.2f totalMiB=%.2f closeErrors=%d "
                + "policy=RECONSTRUCTIBLE_VISION_ONLY%n",
                closeErrors == 0 ? "RELEASED" : "PARTIAL", positions, layers, weightCount,
                weightBytes / 1048576.0, workspaceBytes / 1048576.0,
                (weightBytes + workspaceBytes) / 1048576.0, closeErrors);
    }

    /** V6.32.0 start a layer-major resident prefill epoch and optionally upload all DeepStack planes once. */
    static void beginPrefillResidentChain(float[][] stackedInputs,int batch,int hidden,int deepstackLayers){
        try{instance().beginPrefillResidentChainLocked(stackedInputs,batch,hidden,deepstackLayers);}catch(Throwable failure){
            System.setProperty("kai.cuda.prefill.layerResident.disabled","true");
            System.setProperty("kai.cuda.prefill.layerResident.lastFailure",rootMessage(failure));
        }
    }

    static ResidentPrefillLayerActivation currentPrefillLayerActivation(int batch,int hidden){
        KAICudaQ4KRuntime r=INSTANCE;if(r==null||r.closed)return null;
        synchronized(r){ResidentPrefillLayerActivation a=r.currentPrefillLayerActivation;return a!=null&&a.valid&&a.batch==batch&&a.hidden==hidden?a:null;}
    }

    static boolean currentPrefillLayerIs(int layer){
        KAICudaQ4KRuntime r=INSTANCE;if(r==null||r.closed)return false;
        synchronized(r){return r.currentPrefillLayerActivation!=null&&r.currentPrefillLayerActivation.valid&&r.currentPrefillLayerActivation.layer==layer;}
    }

    static boolean applyPrefillDeepstackPlane(int layer){
        KAICudaQ4KRuntime r=INSTANCE;if(r==null||r.closed)return false;
        try{return r.applyPrefillDeepstackPlaneLocked(layer);}catch(Throwable failure){PREFILL_LAYER_RESIDENT_FALLBACKS.incrementAndGet();return false;}
    }

    static boolean materializeCurrentPrefillLayer(float[][] output){
        PREFILL_LAYER_MATERIALIZE_ATTEMPTS.incrementAndGet();
        KAICudaQ4KRuntime r=INSTANCE;
        if(r==null||r.closed){
            reportPrefillLayerMaterializationFailure("RUNTIME_UNAVAILABLE",null,output);
            return false;
        }
        long started=System.nanoTime();
        try{
            boolean recovered=r.materializeCurrentPrefillLayerLocked(output);
            PREFILL_LAYER_MATERIALIZE_NANOS.addAndGet(System.nanoTime()-started);
            if(recovered){
                PREFILL_LAYER_MATERIALIZE_SUCCESSES.incrementAndGet();
                synchronized(r){
                    ResidentPrefillLayerActivation a=r.currentPrefillLayerActivation;
                    if(a!=null)PREFILL_LAYER_MATERIALIZE_BYTES.addAndGet((long)a.batch*a.hidden*Float.BYTES);
                }
                System.setProperty("kai.cuda.prefill.layerResident.materialize.lastFailure", "NONE");
                return true;
            }
            reportPrefillLayerMaterializationFailure("RECOVERY_REJECTED",r,output);
            return false;
        }catch(Throwable failure){
            PREFILL_LAYER_MATERIALIZE_NANOS.addAndGet(System.nanoTime()-started);
            reportPrefillLayerMaterializationFailure(rootMessage(failure),r,output);
            return false;
        }
    }

    private static void reportPrefillLayerMaterializationFailure(
            String reason, KAICudaQ4KRuntime runtime, float[][] output){
        PREFILL_LAYER_MATERIALIZE_FAILURES.incrementAndGet();
        System.setProperty("kai.cuda.prefill.layerResident.materialize.lastFailure",reason);
        if(runtime==null){
            System.err.println("[KAI-CUDA-PREFILL-RECOVERY] status=FAILED reason="+reason);
            return;
        }
        synchronized(runtime){
            ResidentPrefillLayerActivation a=runtime.currentPrefillLayerActivation;
            PrefillLayerWorkspace ws=runtime.prefillLayerWorkspace;
            System.err.println("[KAI-CUDA-PREFILL-RECOVERY] status=FAILED reason="+reason
                    +" active="+(a!=null&&a.valid)
                    +" layer="+(a==null?-1:a.layer)
                    +" generation="+(a==null?-1:a.generation)
                    +" batch="+(a==null?-1:a.batch)
                    +" hidden="+(a==null?-1:a.hidden)
                    +" workspaceFfn="+(ws==null?-1:ws.ffn)
                    +" workspaceOwnsActivation="+(a!=null&&ws!=null&&a.device==ws.output)
                    +" outputRows="+(output==null?-1:output.length));
        }
    }

    static void clearCurrentPrefillLayerActivation(){
        KAICudaQ4KRuntime r=INSTANCE;if(r==null||r.closed)return;
        synchronized(r){if(r.currentPrefillLayerActivation!=null)r.currentPrefillLayerActivation.valid=false;r.currentPrefillLayerActivation=null;}
    }

    static void finishPrefillResidentChain(){
        KAICudaQ4KRuntime r=INSTANCE;if(r==null||r.closed)return;
        synchronized(r){if(r.currentPrefillLayerActivation!=null)r.currentPrefillLayerActivation.valid=false;r.currentPrefillLayerActivation=null;
            if(r.prefillDeepstackPlanes!=null){try{r.prefillDeepstackPlanes.close();}catch(Throwable ignored){}r.prefillDeepstackPlanes=null;}
        }
    }

    /** V6.32.0 raw layer activation -> row RMSNorm -> QKV BatchN entirely on GPU. */
    static ResidentPrefillQkv executePrefillQkvBatchNResidentLayerInput(
            KAILlamaTransformerBlockWeights w,float[][] hostInputs){
        if(w==null||hostInputs==null||hostInputs.length<4||!prefillBatchNGeometryReady(w.query())
                ||!prefillBatchNGeometryReady(w.key())||!prefillBatchNGeometryReady(w.value()))return null;
        KAICudaQ4KRuntime r=INSTANCE;if(r==null||r.closed)return null;
        try{return r.executePrefillQkvBatchNResidentLayerInputLocked(w,hostInputs);}
        catch(Throwable failure){PREFILL_Q4_QKV_RESIDENT_FALLBACKS.incrementAndGet();System.setProperty("kai.cuda.prefill.q4.qkvResident.lastFailure",rootMessage(failure));return null;}
    }

    /** V6.32.0 entire post-attention transformer half remains in VRAM. */
    static PrefillResidentLayerResult executePrefillLayerResidentBatch(
            KAILlamaTransformerBlockWeights w,KAICudaAttentionGqaRuntime.ResidentPrefillAttention attention,
            float[][] hostInput,float[][] hostOutput,boolean materializeOutput){
        if(!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.layerResident.enabled","true"))
                ||Boolean.getBoolean("kai.cuda.prefill.layerResident.disabled")||w==null||attention==null
                ||hostInput==null||hostOutput==null||hostInput.length!=attention.batch||hostOutput.length!=attention.batch
                ||!prefillBatchNGeometryReady(w.attentionOutput())||!prefillBatchNGeometryReady(w.ffnGate())
                ||!prefillBatchNGeometryReady(w.ffnUp())||!prefillBatchNGeometryReady(w.ffnDown()))return null;
        try{return instance().executePrefillLayerResidentBatchLocked(w,attention,hostInput,hostOutput,materializeOutput);}
        catch(Throwable failure){PREFILL_LAYER_RESIDENT_FALLBACKS.incrementAndGet();System.setProperty("kai.cuda.prefill.layerResident.lastFailure",rootMessage(failure));
            System.out.println("[KAI-CUDA-PREFILL-LAYER-RESIDENT] RESULT=FALLBACK reason="+rootMessage(failure));return null;}
    }

    /**
     * V6.32.0 consumes the full Stage2 attention batch directly from the shared
     * CUDA context and performs Attention-O BatchN without attention D2H/H2D.
     * The projected O batch is materialized because residual/FFN prefill still
     * has a host-authoritative compatibility path in this iteration.
     */
    static KAIPrefillMetrics executePrefillAttentionOutputResidentBatch(
            KAILlamaWeightMatrix matrix, KAICudaAttentionGqaRuntime.ResidentPrefillAttention attention,
            float[][] output) {
        int minBatch=Math.max(4,Integer.getInteger("kai.cuda.prefill.attnO.resident.minBatch",8));
        if(!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.attnO.resident.enabled","true"))
                ||Boolean.getBoolean("kai.cuda.prefill.attnO.resident.disabled")
                ||(Boolean.getBoolean("kai.cuda.prefill.attnO.resident.certified")&&!Boolean.getBoolean("kai.cuda.prefill.attnO.resident.selected"))
                ||matrix==null||attention==null||output==null||attention.batch<minBatch||output.length!=attention.batch
                ||matrix.cols()!=attention.rows||!eligible(matrix)
                ||(matrix.type()!=KAITensorType.Q4_K&&matrix.type()!=KAITensorType.Q6_K))return null;
        boolean geometryOk=matrix.type()==KAITensorType.Q4_K
                ? Boolean.getBoolean("kai.cuda.prefill.q4.batchN.certified")&&Boolean.getBoolean(KAICudaQ4KPrefillBatchNProbe.geometryProperty(matrix.rows(),matrix.cols()))
                : Boolean.getBoolean("kai.cuda.prefill.q6.batchN.certified")&&Boolean.getBoolean(KAICudaQ6KPrefillBatchNProbe.geometryProperty(matrix.rows(),matrix.cols()));
        if(!geometryOk)return null;
        try{return instance().executePrefillAttentionOutputResidentBatchLocked(matrix,attention,output);}
        catch(Throwable failure){
            PREFILL_ATTN_O_RESIDENT_FALLBACKS.incrementAndGet();
            System.setProperty("kai.cuda.prefill.attnO.resident.lastFailure",rootMessage(failure));
            System.out.println("[KAI-CUDA-PREFILL-ATTN-O-RESIDENT] RESULT=FALLBACK reason="+rootMessage(failure));
            return null;
        }
    }


    private static boolean prefillBatchNGeometryReady(KAILlamaWeightMatrix m){
        if(m==null||!eligible(m))return false;
        if(m.type()==KAITensorType.Q4_K)return Boolean.getBoolean("kai.cuda.prefill.q4.batchN.certified")
                &&Boolean.getBoolean(KAICudaQ4KPrefillBatchNProbe.geometryProperty(m.rows(),m.cols()));
        if(m.type()==KAITensorType.Q6_K)return Boolean.getBoolean("kai.cuda.prefill.q6.batchN.certified")
                &&Boolean.getBoolean(KAICudaQ6KPrefillBatchNProbe.geometryProperty(m.rows(),m.cols()));
        return false;
    }

    /** V6.32.0 pure-Q4 prefill FFN residency: Gate+Up -> SiLU -> Down with one H2D/fence/D2H. */
    static KAIPrefillMetrics executePrefillQ4FfnChain(
            KAILlamaWeightMatrix gate, KAILlamaWeightMatrix up, KAILlamaWeightMatrix down,
            float[][] vectors, float[][] downOutput) {
        int minBatch=Math.max(4,Integer.getInteger("kai.cuda.prefill.q4.ffnGroup.minBatch",8));
        if(!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.q4.ffnGroup.enabled","true"))
                || Boolean.getBoolean("kai.cuda.prefill.q4.ffnGroup.disabled")
                || gate==null||up==null||down==null||vectors==null||downOutput==null||vectors.length<minBatch
                || gate.type()!=KAITensorType.Q4_K||up.type()!=KAITensorType.Q4_K||down.type()!=KAITensorType.Q4_K
                || gate.rows()!=up.rows()||gate.cols()!=up.cols()||down.cols()!=gate.rows()||down.rows()!=gate.cols()
                || !eligible(gate)||!eligible(up)||!eligible(down)) return null;
        try{return instance().executePrefillQ4FfnChainLocked(gate,up,down,vectors,downOutput);}
        catch(Throwable failure){PREFILL_Q4_FFN_GROUP_FALLBACKS.incrementAndGet();
            System.setProperty("kai.cuda.prefill.q4.ffnGroup.disabled","true");
            System.out.println("[KAI-CUDA-PREFILL-Q4-FFN-GROUP] RESULT=FALLBACK reason="+rootMessage(failure)); return null;}
    }

    /**
     * V6.32.0 vision accelerator entry point (V6.32.0 GEMM + bounded LRU VRAM). Returns null when CUDA is unavailable,
     * disabled, numerically rejected, or fails; caller must execute the CPU reference.
     */
    public static float[] executeVisionF32Gemm(
            float[] weights, int out, int in, float[] activations, int batch, float[] bias) {
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.vision.gemm.enabled", "true"))
                || Boolean.getBoolean("kai.cuda.vision.gemm.disabled")
                || weights == null || activations == null || out <= 0 || in <= 0 || batch <= 0
                || weights.length != Math.multiplyExact(out, in)
                || activations.length != Math.multiplyExact(batch, in)
                || (bias != null && bias.length != out)
                || !Boolean.getBoolean("kai.cuda.production.enabled")
                || Boolean.getBoolean("kai.cuda.production.failed")
                || !Boolean.getBoolean("kai.cuda.driver.certified")) return null;
        try {
            return instance().executeVisionF32GemmLocked(weights, out, in, activations, batch, bias);
        } catch (Throwable failure) {
            VISION_F32_GEMM_FALLBACKS.incrementAndGet();
            System.setProperty("kai.cuda.vision.gemm.disabled", "true");
            System.setProperty("kai.cuda.vision.gemm.lastFailure", rootMessage(failure));
            System.out.println("[KAI-CUDA-VISION-GEMM] RESULT=FALLBACK geometry=" + batch + "x" + in
                    + "->" + out + " reason=" + rootMessage(failure));
            return null;
        }
    }


    /** V6.32.0 standalone Vision LayerNorm GPU path for pre/post/deepstack stages. */
    public static float[] executeVisionLayerNorm(float[] input,int rows,int cols,float[] gamma,float[] beta,float eps){
        if(!visionAuxEligible(input)||rows<=0||cols<=0||input.length!=Math.multiplyExact(rows,cols)
                ||gamma==null||gamma.length!=cols||(beta!=null&&beta.length!=cols)||!(eps>0))return null;
        try{return instance().executeVisionLayerNormLocked(input,rows,cols,gamma,beta,eps);}
        catch(Throwable failure){VISION_AUX_FALLBACKS.incrementAndGet();System.out.println("[KAI-CUDA-VISION-AUX] op=LayerNorm FALLBACK reason="+rootMessage(failure));return null;}
    }

    /** V6.32.0 standalone Vision GELU GPU path for merger/deepstack. */
    public static float[] executeVisionGelu(float[] input){
        if(!visionAuxEligible(input))return null;
        try{return instance().executeVisionGeluLocked(input);}
        catch(Throwable failure){VISION_AUX_FALLBACKS.incrementAndGet();System.out.println("[KAI-CUDA-VISION-AUX] op=GELU FALLBACK reason="+rootMessage(failure));return null;}
    }

    /** V6.32.0 standalone vector add GPU path (position/residual auxiliaries). */
    public static float[] executeVisionAdd(float[] a,float[] b){
        if(!visionAuxEligible(a)||b==null||a.length!=b.length)return null;
        try{return instance().executeVisionAddLocked(a,b);}
        catch(Throwable failure){VISION_AUX_FALLBACKS.incrementAndGet();System.out.println("[KAI-CUDA-VISION-AUX] op=ADD FALLBACK reason="+rootMessage(failure));return null;}
    }

    private static boolean visionAuxEligible(float[] input){
        return Boolean.parseBoolean(System.getProperty("kai.cuda.vision.aux.enabled","true"))
                && !Boolean.getBoolean("kai.cuda.vision.aux.disabled") && input!=null && input.length>0
                && Boolean.getBoolean("kai.cuda.production.enabled")
                && !Boolean.getBoolean("kai.cuda.production.failed")
                && Boolean.getBoolean("kai.cuda.driver.certified");
    }

    public record VisionMlpResult(float[] output,double totalMs,double gpuMs,String key) { }

    /**
     * V6.32.0 resident DeepStack/Merger MLP chain. Optional LayerNorm is fused
     * into the same CUDA command stream; one H2D enters and one D2H exits.
     */
    public static VisionMlpResult executeVisionMlpChain(float[] input,int rows,int in,
            float[] normGamma,float[] normBeta,float eps,
            float[] w1,int mid,float[] b1,float[] w2,int out,float[] b2){
        boolean withNorm=normGamma!=null;
        if(!visionAuxEligible(input)||rows<=0||in<=0||mid<=0||out<=0||input.length!=Math.multiplyExact(rows,in)
                ||w1==null||w1.length!=Math.multiplyExact(mid,in)||w2==null||w2.length!=Math.multiplyExact(out,mid)
                ||(b1!=null&&b1.length!=mid)||(b2!=null&&b2.length!=out)
                ||(withNorm&&(normGamma.length!=in||(normBeta!=null&&normBeta.length!=in)||!(eps>0)))) return null;
        try{return instance().executeVisionMlpChainLocked(input,rows,in,normGamma,normBeta,eps,w1,mid,b1,w2,out,b2);}
        catch(Throwable failure){VISION_MLP_FALLBACKS.incrementAndGet();System.out.println("[KAI-CUDA-VISION-MLP] FALLBACK reason="+rootMessage(failure));return null;}
    }

    public static void noteVisionMlpCertification(String key,boolean pass,double maxAbs,double maxRel,double gpuMs,double cpuMs){
        if(pass)VISION_MLP_CERTIFICATIONS.incrementAndGet();else VISION_MLP_CERT_FAILURES.incrementAndGet();
        boolean selected=pass&&Boolean.parseBoolean(System.getProperty("kai.cuda.vision.mlp.promote","true"));
        System.setProperty("kai.cuda.vision.mlp."+key+".certified",Boolean.toString(pass));
        System.setProperty("kai.cuda.vision.mlp."+key+".selected",Boolean.toString(selected));
        System.out.printf(Locale.ROOT,"[KAI-CUDA-VISION-MLP-CERT] key=%s maxAbs=%.9g maxRel=%.9g gpu.ms=%.3f cpu.ms=%.3f speedup=%.3fx RESULT=%s selected=%s stableBaseline=V6.32.0%n",
                key,maxAbs,maxRel,gpuMs,cpuMs,gpuMs>0?cpuMs/gpuMs:0,pass?"PASS":"REJECT",selected);
        publishMetricsToProperties();
    }

    /** Result of one fully resident Qwen3-VL transformer block. */
    public record VisionBlockResult(float[] output, double totalMs, double gpuMs) {
        public VisionBlockResult {
            if (output == null || output.length == 0) throw new IllegalArgumentException("empty vision block output");
        }
    }

    /**
     * V6.32.0 full Qwen3-VL block candidate:
     * LN1 -> QKV -> spatial M-RoPE -> bidirectional attention -> O + residual
     * -> LN2 -> FFN Up -> GELU -> Down + residual.
     *
     * One input H2D and one output D2H are used for the whole block. The caller
     * owns the fresh real-layer numerical gate and falls back to V6.32.0 CPU
     * semantics if this returns null.
     */
    public static VisionBlockResult executeVisionQwenBlock(
            float[] input, int tokens, int hidden, int heads, int gridW, int gridH, int merge,
            float eps,
            float[] ln1Gamma, float[] ln1Beta,
            float[] qkvWeight, float[] qkvBias,
            float[] outWeight, float[] outBias,
            float[] ln2Gamma, float[] ln2Beta,
            float[] ffnUpWeight, int ffnWidth, float[] ffnUpBias,
            float[] ffnDownWeight, float[] ffnDownBias) {
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.vision.block.enabled", "true"))
                || Boolean.getBoolean("kai.cuda.vision.block.disabled")
                || input == null || tokens <= 0 || hidden <= 0 || heads <= 0 || hidden % heads != 0
                || gridW <= 0 || gridH <= 0 || gridW * gridH != tokens || merge <= 0
                || ln1Gamma == null || ln1Gamma.length != hidden
                || ln2Gamma == null || ln2Gamma.length != hidden
                || qkvWeight == null || qkvWeight.length != Math.multiplyExact(hidden * 3, hidden)
                || outWeight == null || outWeight.length != Math.multiplyExact(hidden, hidden)
                || ffnWidth <= 0 || ffnUpWeight == null || ffnUpWeight.length != Math.multiplyExact(ffnWidth, hidden)
                || ffnDownWeight == null || ffnDownWeight.length != Math.multiplyExact(hidden, ffnWidth)
                || input.length != Math.multiplyExact(tokens, hidden)
                || (ln1Beta != null && ln1Beta.length != hidden)
                || (ln2Beta != null && ln2Beta.length != hidden)
                || (qkvBias != null && qkvBias.length != hidden * 3)
                || (outBias != null && outBias.length != hidden)
                || (ffnUpBias != null && ffnUpBias.length != ffnWidth)
                || (ffnDownBias != null && ffnDownBias.length != hidden)
                || !Boolean.getBoolean("kai.cuda.production.enabled")
                || Boolean.getBoolean("kai.cuda.production.failed")
                || !Boolean.getBoolean("kai.cuda.driver.certified")) return null;
        try {
            return instance().executeVisionQwenBlockLocked(
                    input,tokens,hidden,heads,gridW,gridH,merge,eps,
                    ln1Gamma,ln1Beta,qkvWeight,qkvBias,outWeight,outBias,
                    ln2Gamma,ln2Beta,ffnUpWeight,ffnWidth,ffnUpBias,ffnDownWeight,ffnDownBias);
        } catch (Throwable failure) {
            VISION_BLOCK_FALLBACKS.incrementAndGet();
            System.setProperty("kai.cuda.vision.block.disabled","true");
            System.setProperty("kai.cuda.vision.block.lastFailure",rootMessage(failure));
            System.out.println("[KAI-CUDA-VISION-BLOCK] RESULT=FALLBACK reason="+rootMessage(failure));
            publishMetricsToProperties();
            return null;
        }
    }

    /** Caller reports the first full real-layer CPU↔GPU certification. */
    public static void noteVisionBlockCertification(boolean pass, double maxAbs, double maxRel,
            double gpuMs, double cpuMs) {
        if (pass) VISION_BLOCK_CERTIFICATIONS.incrementAndGet(); else VISION_BLOCK_CERT_FAILURES.incrementAndGet();
        boolean selected = pass && Boolean.parseBoolean(System.getProperty("kai.cuda.vision.block.promote","true"));
        System.setProperty("kai.cuda.vision.block.certified",Boolean.toString(pass));
        System.setProperty("kai.cuda.vision.block.selected",Boolean.toString(selected));
        System.setProperty("kai.cuda.vision.block.maxAbs",String.format(Locale.ROOT,"%.9g",maxAbs));
        System.setProperty("kai.cuda.vision.block.maxRel",String.format(Locale.ROOT,"%.9g",maxRel));
        System.setProperty("kai.cuda.vision.block.gpu.ms",String.format(Locale.ROOT,"%.6f",gpuMs));
        System.setProperty("kai.cuda.vision.block.cpu.ms",String.format(Locale.ROOT,"%.6f",cpuMs));
        if (!pass) System.setProperty("kai.cuda.vision.block.disabled","true");
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-VISION-BLOCK-CERT] maxAbs=%.9g maxRel=%.9g gpu.ms=%.3f cpu.ms=%.3f speedup=%.3fx RESULT=%s selected=%s stableBaseline=V6.32.0%n",
                maxAbs,maxRel,gpuMs,cpuMs,gpuMs>0.0?cpuMs/gpuMs:0.0,pass?"PASS":"REJECT",selected);
        publishMetricsToProperties();
    }

    /** V6.32.0 production Q4 BatchN plus accelerated mixed-plan direct gate.
     * In a Q2/Q3 mixed model the Q4 V projection no longer has to wait for the
     * historical raw-load Q4 probe: the first real geometry is validated after
     * execution and then becomes the per-process incumbent. */
    static boolean executePrefillQ4BatchN(KAILlamaWeightMatrix matrix, float[][] vectors, float[][] output) {
        int minBatch = Math.max(4, Integer.getInteger("kai.cuda.prefill.q4.batchN.minBatch", 8));
        if (matrix == null || matrix.type() != KAITensorType.Q4_K || vectors == null || vectors.length < minBatch
                || output == null || output.length != vectors.length || !eligible(matrix)) {
            return false;
        }
        String gp = KAICudaQ4KPrefillBatchNProbe.geometryProperty(matrix.rows(), matrix.cols());
        String mgp = "kai.cuda.prefill.mixedBatch.q4." + matrix.rows() + "x" + matrix.cols() + ".certified";
        boolean established = Boolean.getBoolean("kai.cuda.prefill.q4.batchN.certified")
                && Boolean.getBoolean(gp);
        String mixedState = System.getProperty(mgp);
        boolean mixedApproved = "true".equalsIgnoreCase(mixedState);
        boolean mixedEligible = KAICudaMixedPrefillPlan.active()
                && Boolean.getBoolean("kai.cuda.production.mixedPlanCertified")
                && Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mixedBatch.q4.experimental", "true"));
        boolean mixedDirect = mixedEligible && mixedState == null;
        if (!established && !mixedApproved && !mixedDirect) return false;
        long fullCallStarted = System.nanoTime();
        try {
            boolean result = instance().executePrefillQ4BatchNLocked(matrix, vectors, output, mixedDirect);
            if (result) PREFILL_Q4_BATCHN_FULLCALL_NANOS.addAndGet(System.nanoTime() - fullCallStarted);
            return result;
        } catch (Throwable failure) {
            PREFILL_Q4_BATCHN_FALLBACKS.incrementAndGet();
            if (mixedDirect) {
                System.setProperty("kai.cuda.prefill.mixedBatch.q4." + matrix.rows() + "x" + matrix.cols() + ".certified", "false");
            } else {
                System.setProperty(gp, "false");
            }
            System.out.println("[KAI-CUDA-PREFILL-Q4-BATCHN] RESULT=FALLBACK tensor=" + matrix.name()
                    + " geometry=" + matrix.rows() + "x" + matrix.cols() + " reason=" + rootMessage(failure));
            return false;
        }
    }

    /** V6.32.0 experimental true BatchN prefill for Q2_K/Q3_K. */
    static boolean executePrefillAllQBatchN(KAILlamaWeightMatrix matrix,float[][] vectors,float[][] output){
        int minBatch=Math.max(4,Integer.getInteger("kai.cuda.prefill.mixedBatch.minBatch",8));
        if(matrix==null||(matrix.type()!=KAITensorType.Q2_K&&matrix.type()!=KAITensorType.Q3_K)||vectors==null||vectors.length<minBatch||output==null||output.length!=vectors.length
                ||!eligible(matrix)||!KAICudaMixedPrefillPlan.active()||!Boolean.getBoolean("kai.cuda.production.mixedPlanCertified"))return false;
        try{return instance().executePrefillAllQBatchNLocked(matrix,vectors,output);}
        catch(Throwable failure){PREFILL_MIXED_BATCHN_FALLBACKS.incrementAndGet();String gp=mixedBatchGeometryProperty(matrix);System.setProperty(gp,"false");System.out.println("[KAI-CUDA-PREFILL-MIXED-BATCHN] RESULT=FALLBACK tensor="+matrix.name()+" geometry="+matrix.rows()+"x"+matrix.cols()+" reason="+rootMessage(failure));return false;}
    }

    private static String mixedBatchGeometryProperty(KAILlamaWeightMatrix m){return "kai.cuda.prefill.mixedBatch."+m.type().name().toLowerCase(Locale.ROOT)+"."+m.rows()+"x"+m.cols()+".certified";}

    /**
     * V6.32.0 aggressive prefill FFN chain. For the mixed Q2/Q3 model it keeps
     * Gate, Up and SiLU*Up resident and only materializes the final Down batch.
     * Returning null preserves the V6.32.0 per-projection path unchanged.
     */
    static KAIPrefillMetrics executePrefillMixedFfnChain(
            KAILlamaWeightMatrix gate, KAILlamaWeightMatrix up, KAILlamaWeightMatrix down,
            float[][] vectors, float[][] downOutput) {
        int minBatch=Math.max(4,Integer.getInteger("kai.cuda.prefill.mixedFfnChain.minBatch",8));
        if(gate==null||up==null||down==null||vectors==null||downOutput==null||vectors.length<minBatch
                ||downOutput.length!=vectors.length
                ||gate.type()!=KAITensorType.Q2_K||up.type()!=KAITensorType.Q2_K||down.type()!=KAITensorType.Q3_K
                ||gate.rows()!=up.rows()||gate.cols()!=up.cols()||down.cols()!=gate.rows()||down.rows()!=gate.cols()
                ||!eligible(gate)||!eligible(up)||!eligible(down)
                ||!KAICudaMixedPrefillPlan.active()||!Boolean.getBoolean("kai.cuda.production.mixedPlanCertified")
                ||!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mixedFfnChain.enabled","true"))) return null;
        String gp=mixedFfnGeometryProperty(gate,down);
        if("false".equalsIgnoreCase(System.getProperty(gp)))return null;
        try{
            return instance().executePrefillMixedFfnChainLocked(gate,up,down,vectors,downOutput,gp);
        }catch(Throwable failure){
            PREFILL_MIXED_FFN_CHAIN_FALLBACKS.incrementAndGet();
            System.setProperty(gp,"false");
            System.out.println("[KAI-CUDA-PREFILL-MIXED-FFN] RESULT=FALLBACK geometry="+gate.cols()+"x"+gate.rows()
                    +" reason="+rootMessage(failure));
            return null;
        }
    }

    private static String mixedFfnGeometryProperty(KAILlamaWeightMatrix gate,KAILlamaWeightMatrix down){
        return "kai.cuda.prefill.mixedFfnChain."+gate.cols()+"x"+gate.rows()+"x"+down.rows()+".certified";
    }

    /** V6.32.0 production-gated true Q6_K Batched-N prefill path. */
    static boolean executePrefillQ6BatchN(KAILlamaWeightMatrix matrix, float[][] vectors, float[][] output) {
        int minBatch = Math.max(4, Integer.getInteger("kai.cuda.prefill.q6.batchN.minBatch", 8));
        if (matrix == null || matrix.type() != KAITensorType.Q6_K || vectors == null || vectors.length < minBatch
                || output == null || output.length != vectors.length
                || !eligible(matrix)
                || !Boolean.getBoolean("kai.cuda.prefill.q6.batchN.certified")
                || !Boolean.getBoolean(KAICudaQ6KPrefillBatchNProbe.geometryProperty(matrix.rows(), matrix.cols()))) {
            return false;
        }
        long fullCallStarted = System.nanoTime();
        try {
            boolean result = instance().executePrefillQ6BatchNLocked(matrix, vectors, output);
            if (result) PREFILL_Q6_BATCHN_FULLCALL_NANOS.addAndGet(System.nanoTime() - fullCallStarted);
            return result;
        } catch (Throwable failure) {
            PREFILL_Q6_BATCHN_FALLBACKS.incrementAndGet();
            System.setProperty(KAICudaQ6KPrefillBatchNProbe.geometryProperty(matrix.rows(), matrix.cols()), "false");
            System.out.println("[KAI-CUDA-PREFILL-Q6-BATCHN] RESULT=FALLBACK tensor=" + matrix.name()
                    + " geometry=" + matrix.rows() + "x" + matrix.cols() + " reason=" + rootMessage(failure));
            return false;
        }
    }

    /** V6.32.0 active stage from the V6.32.0 final-boundary roadmap.
     * Final decoder residual is uploaded once, RMSNorm executes in the shared
     * CUDA context, output.weight + argmax remain resident and only one token id
     * returns to the host.  Independent primitive/output gates remain mandatory.
     */
    static GpuLogitsResult executeFinalBoundaryGreedyResident(
            KAILlamaWeightMatrix matrix,int rowIndex,float[] decodedReference,float[] normWeight,float eps){
        KAICudaQ4KRuntime r=INSTANCE;if(r==null||r.closed)return null;
        ResidentPrefillLayerActivation a=r.currentPrefillLayerActivation;
        if(a==null||!a.valid||rowIndex<0||rowIndex>=a.batch||a.hidden!=matrix.cols())return null;
        if(!Boolean.parseBoolean(System.getProperty("kai.cuda.finalBoundary.activate","true"))||matrix==null||normWeight==null
                ||!eligible(matrix)||!"output.weight".equals(matrix.name())||matrix.type()!=KAITensorType.Q6_K
                ||!Boolean.getBoolean("kai.cuda.q6k.outputWarp.selected")||!Boolean.getBoolean("kai.cuda.primitive.rmsnorm.certified")
                ||!Boolean.getBoolean("kai.cuda.primitive.argmax.certified")||!Boolean.getBoolean("kai.cuda.logits.greedy.certified"))return null;
        try{return r.executeFinalBoundaryGreedyResidentLocked(matrix,a,rowIndex,decodedReference,normWeight,eps);}
        catch(Throwable failure){FINAL_BOUNDARY_FALLBACKS.incrementAndGet();System.setProperty("kai.cuda.finalBoundary.resident.lastFailure",rootMessage(failure));return null;}
    }

    static GpuLogitsResult executeFinalBoundaryGreedy(
            KAILlamaWeightMatrix matrix, float[] decoded, float[] normWeight, float eps) {
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.finalBoundary.activate", "true"))
                || matrix == null || decoded == null || normWeight == null
                || decoded.length != matrix.cols() || normWeight.length != matrix.cols()
                || !eligible(matrix) || !"output.weight".equals(matrix.name())
                || matrix.type() != KAITensorType.Q6_K
                || !Boolean.getBoolean("kai.cuda.q6k.outputWarp.selected")
                || !Boolean.getBoolean("kai.cuda.primitive.rmsnorm.certified")
                || !Boolean.getBoolean("kai.cuda.primitive.argmax.certified")
                || !Boolean.getBoolean("kai.cuda.logits.greedy.certified")) {
            return null;
        }
        try {
            return instance().executeFinalBoundaryGreedyLocked(matrix, decoded, normWeight, eps);
        } catch (Throwable failure) {
            FINAL_BOUNDARY_FALLBACKS.incrementAndGet();
            System.setProperty("kai.cuda.finalBoundary.active", "false");
            System.out.println("[KAI-CUDA-FINAL-BOUNDARY] RESULT=FALLBACK reason=" + rootMessage(failure));
            return null;
        }
    }

    /**
     * V6.32.0 optimized final projection for certified GREEDY sampling. The
     * output logits remain resident in the output.weight workspace and only the
     * argmax token id is copied to the host.
     */
    static GpuLogitsResult executeOutputGreedy(KAILlamaWeightMatrix matrix, float[] vector) {
        if (!eligible(matrix) || matrix == null || !"output.weight".equals(matrix.name())
                || matrix.type() != KAITensorType.Q6_K
                || !Boolean.getBoolean("kai.cuda.q6k.outputWarp.selected")
                || !Boolean.getBoolean("kai.cuda.primitive.argmax.certified")
                || !Boolean.getBoolean("kai.cuda.logits.greedy.certified")) {
            return null;
        }
        try {
            return instance().executeOutputGreedyLocked(matrix, vector);
        } catch (Throwable failure) {
            // Preserve logits semantics: a resident-logits optimization failure
            // falls back to the established full-output CUDA/CPU route.
            System.out.println("[KAI-CUDA-LOGITS] RESULT=FALLBACK reason=" + rootMessage(failure));
            return null;
        }
    }

    static float[] materializeGpuLogits(GpuLogitsHandle handle) {
        if (handle == null) throw new NullPointerException("handle");
        try { return instance().materializeGpuLogitsLocked(handle); }
        catch (Throwable failure) { throw failure instanceof RuntimeException r ? r : new IllegalStateException(failure); }
    }

    public record GpuLogitsHandle(long generation, int size, int greedyToken) {
        public GpuLogitsHandle {
            if (generation <= 0 || size <= 0 || greedyToken < 0 || greedyToken >= size)
                throw new IllegalArgumentException("invalid GPU logits handle");
        }
    }

    record GpuLogitsResult(GpuLogitsHandle handle, int token, double pipelineMs, long avoidedBytes) { }

    /** V6.32.0 one-upload/one-sync Gate+Up CUDA dual dispatch. */
    static boolean executeGateUpPair(
            KAILlamaWeightMatrix a, float[] outA,
            KAILlamaWeightMatrix b, float[] outB,
            float[] vector) {
        if (!Boolean.getBoolean("kai.cuda.q4k.gateUpPair.selected")
                || !eligible(a) || !eligible(b)
                || a.type() != KAITensorType.Q4_K || b.type() != KAITensorType.Q4_K
                || a.rows() != b.rows() || a.cols() != b.cols()
                || !isGateUpPair(a.name(), b.name())) {
            return false;
        }
        try {
            return instance().executeGateUpPairLocked(a, outA, b, outB, vector);
        } catch (Throwable failure) {
            disableAfterFailure(failure);
            return false;
        }
    }


    /** V6.32.0 grouped CUDA Q/K/V: one H2D activation, one sync, three outputs. */
    static boolean executeQkvGroup3(
            KAILlamaWeightMatrix a, float[] outA,
            KAILlamaWeightMatrix b, float[] outB,
            KAILlamaWeightMatrix c, float[] outC,
            float[] vector) {
        if (!Boolean.getBoolean("kai.cuda.qkv.group3.certified")
                || !eligible(a) || !eligible(b) || !eligible(c)
                || a.cols() != b.cols() || a.cols() != c.cols()
                || vector == null || vector.length != a.cols()) return false;
        try {
            return instance().executeQkvGroup3Locked(a, outA, b, outB, c, outC, vector);
        } catch (Throwable failure) {
            disableAfterFailure(failure);
            return false;
        }
    }

    /**
     * V6.32.0 resident QKV handoff.  The returned buffers remain owned by this
     * runtime and are valid until the next QKV dispatch reuses the same shape
     * workspace.  No Q/K/V D2H occurs on this path.
     */
    static ResidentQkv executeQkvGroup3Resident(
            KAILlamaWeightMatrix a, KAILlamaWeightMatrix b, KAILlamaWeightMatrix c,
            float[] vector) {
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.qkvAttention.resident.enabled", "true"))
                || Boolean.getBoolean("kai.cuda.qkvAttention.resident.disabled")
                || !(Boolean.getBoolean("kai.cuda.qkv.group3.certified") || qkvResidentGate())
                || !eligible(a) || !eligible(b) || !eligible(c)
                || a.cols() != b.cols() || a.cols() != c.cols()
                || vector == null || vector.length != a.cols()) return null;
        try {
            return instance().executeQkvGroup3ResidentLocked(a, b, c, vector);
        } catch (Throwable failure) {
            disableAfterFailure(failure);
            return null;
        }
    }

    /**
     * V6.32.0 consumes the previous layer's final residual directly on device:
     * Attention RMSNorm is queued into the QKV workspace, then grouped Q/K/V
     * consumes that device buffer.  No inter-layer D2H/H2D occurs.
     */
    static ResidentQkv executeQkvGroup3ResidentFromActivation(
            KAILlamaWeightMatrix a, KAILlamaWeightMatrix b, KAILlamaWeightMatrix c,
            ResidentBlockActivation activation, float[] attentionNormWeight, float rmsEpsilon,
            float[] hostInputForFallback) {
        System.setProperty("kai.cuda.layerHandoff.fallbackHostValid", "false");
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.layerHandoff.enabled", "true"))
                || Boolean.getBoolean("kai.cuda.layerHandoff.disabled")
                || !qkvResidentGate()
                || activation == null || !activation.valid || activation.device == null
                || attentionNormWeight == null || hostInputForFallback == null
                || !eligible(a) || !eligible(b) || !eligible(c)
                || a.cols() != b.cols() || a.cols() != c.cols()
                || activation.elements != a.cols() || attentionNormWeight.length != a.cols()
                || hostInputForFallback.length != a.cols()) return null;
        try {
            return instance().executeQkvGroup3ResidentFromActivationLocked(
                    a, b, c, activation, attentionNormWeight, rmsEpsilon, hostInputForFallback);
        } catch (Throwable failure) {
            LAYER_HANDOFF_FALLBACKS.incrementAndGet();
            // Best effort: preserve an exact host activation before releasing CUDA.
            boolean recovered=false;
            try { recovered=instance().materializeResidentBlockActivationLocked(activation, hostInputForFallback, true); }
            catch (Throwable ignored) { }
            System.setProperty("kai.cuda.layerHandoff.fallbackHostValid", Boolean.toString(recovered));
            disableAfterFailure(failure);
            return null;
        }
    }

    static boolean materializeResidentBlockActivation(ResidentBlockActivation activation, float[] output) {
        if (activation == null || output == null || output.length != activation.elements) return false;
        try { return instance().materializeResidentBlockActivationLocked(activation, output, false); }
        catch (Throwable failure) {
            LAYER_HANDOFF_MATERIALIZE_FAILURES.incrementAndGet();
            publishMetricsToProperties();
            return false;
        }
    }

    static boolean consumeLayerHandoffFallbackHostValid() {
        boolean valid=Boolean.getBoolean("kai.cuda.layerHandoff.fallbackHostValid");
        System.setProperty("kai.cuda.layerHandoff.fallbackHostValid", "false");
        return valid;
    }

    static boolean layerHandoffReady() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.layerHandoff.enabled", "true"))
                && !Boolean.getBoolean("kai.cuda.layerHandoff.disabled")
                && qkvResidentGate()
                && Boolean.parseBoolean(System.getProperty("kai.cuda.postAttentionFfn.resident.enabled", "true"))
                && !Boolean.getBoolean("kai.cuda.postAttentionFfn.resident.disabled")
                && ffnResidentGate();
    }

    static PhoenixCudaF32Primitives openSharedAttentionPrimitives() {
        return PhoenixCudaF32Primitives.openShared(instance().cuda);
    }

    /** V6.32.0 real CUDA-event timer on the shared production default stream. */
    static PhoenixCudaEventTimer newFenceAutotuneEventTimer() {
        return instance().cuda.newEventTimer();
    }

    static void disableSharedProductionAfterFailure(Throwable failure) {
        disableAfterFailure(failure);
    }

    /** V6.32.0 non-owning BatchN projection handoff into shared Attention. */
    static final class ResidentPrefillQkv {
        final PhoenixCudaBuffer q, k, v;
        final int batch, qRows, kRows, vRows, cols;
        final KAIPrefillMetrics metrics;
        ResidentPrefillQkv(PhoenixCudaBuffer q, PhoenixCudaBuffer k, PhoenixCudaBuffer v,
                int batch, int qRows, int kRows, int vRows, int cols, KAIPrefillMetrics metrics) {
            this.q=q; this.k=k; this.v=v; this.batch=batch; this.qRows=qRows; this.kRows=kRows; this.vRows=vRows; this.cols=cols; this.metrics=metrics;
        }
    }

    /** V6.32.0 non-owning final residual for layer-major prefill. */
    static final class ResidentPrefillLayerActivation {
        final PhoenixCudaBuffer device;
        final int batch, hidden, layer;
        final long generation;
        boolean valid=true;
        ResidentPrefillLayerActivation(PhoenixCudaBuffer device,int batch,int hidden,int layer,long generation){
            this.device=device;this.batch=batch;this.hidden=hidden;this.layer=layer;this.generation=generation;
        }
    }

    static final class PrefillResidentLayerResult {
        final ResidentPrefillLayerActivation activation;
        final KAIPrefillMetrics metrics;
        final boolean hostOutputValid;
        PrefillResidentLayerResult(ResidentPrefillLayerActivation activation,KAIPrefillMetrics metrics,boolean hostOutputValid){
            this.activation=activation;this.metrics=metrics;this.hostOutputValid=hostOutputValid;
        }
    }

    static final class ResidentQkv {
        final PhoenixCudaBuffer q;
        final PhoenixCudaBuffer k;
        final PhoenixCudaBuffer v;
        final int qRows;
        final int kRows;
        final int vRows;
        ResidentQkv(PhoenixCudaBuffer q, PhoenixCudaBuffer k, PhoenixCudaBuffer v,
                int qRows, int kRows, int vRows) {
            this.q=q; this.k=k; this.v=v; this.qRows=qRows; this.kRows=kRows; this.vRows=vRows;
        }
    }

    /** Opaque resident O-projection output. Valid only inside this production runtime. */
    static final class ResidentAttentionOutput {
        final Workspace workspace;
        final int elements;
        ResidentAttentionOutput(Workspace workspace, int elements) {
            this.workspace = workspace;
            this.elements = elements;
        }
    }

    /** V6.32.0 opaque final residual that remains in the shared CUDA context. */
    static final class ResidentBlockActivation {
        final Workspace workspace;
        final PhoenixCudaBuffer device;
        final int elements;
        volatile boolean valid = true;
        ResidentBlockActivation(Workspace workspace, PhoenixCudaBuffer device, int elements) {
            this.workspace = workspace;
            this.device = device;
            this.elements = elements;
        }
        void invalidate() { valid = false; }
    }

    public static int layerHandoffFenceBatchSize() {
        return KAICudaExecutionPolicy.layerFenceBatchSize();
    }

    static boolean postAttentionFfnReady(
            KAILlamaWeightMatrix gate, KAILlamaWeightMatrix up, KAILlamaWeightMatrix down) {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.postAttentionFfn.resident.enabled", "true"))
                && !Boolean.getBoolean("kai.cuda.postAttentionFfn.resident.disabled")
                && ffnResidentGate()
                && eligible(gate) && eligible(up) && eligible(down)
                && isSupportedKQuant(gate) && isSupportedKQuant(up) && isSupportedKQuant(down)
                && gate.rows() == up.rows() && gate.cols() == up.cols()
                && down.rows() == gate.cols() && down.cols() == gate.rows();
    }

    /** V6.32.0 O projection stays resident for the following block chain. */
    static ResidentAttentionOutput executeAttentionOutputResidentDevice(
            KAILlamaWeightMatrix matrix, KAILlamaBlockKVCache cache, float[] attentionHost) {
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.attentionOutput.resident.enabled", "true"))
                || Boolean.getBoolean("kai.cuda.attentionOutput.resident.disabled")
                || !eligible(matrix) || !isSupportedKQuant(matrix)
                || matrix.name() == null || !matrix.name().endsWith(".attn_output.weight")
                || attentionHost == null || attentionHost.length != matrix.cols()) return null;
        try {
            return instance().executeAttentionOutputResidentDeviceLocked(matrix, cache, attentionHost);
        } catch (Throwable failure) {
            if (failure instanceof KAICudaTokenCheckpointAbortException aborted) throw aborted;
            ATTN_O_RESIDENT_FALLBACKS.incrementAndGet();
            if (KAICudaAttentionGqaRuntime.tokenCheckpointInFlight()) {
                KAICudaAttentionGqaRuntime.abortTokenForCudaFailure(
                        "attention-output: " + rootMessage(failure), failure);
                throw new KAICudaTokenCheckpointAbortException(
                        "resident attention-output failed; replay current token on CPU", failure);
            }
            disableAfterFailure(failure);
            return null;
        }
    }

    /**
     * V6.32.0 consumes resident O and optionally a resident previous-layer
     * activation. Intermediate layers return the final residual as an opaque
     * device activation; only the last layer (or a fallback) materializes it.
     */
    static ResidentBlockActivation executePostAttentionFfnResidentDevice(
            ResidentAttentionOutput residentO, ResidentBlockActivation residentBlockInput,
            float[] blockInput, float[] ffnNormWeight, float rmsEpsilon,
            KAILlamaWeightMatrix gate, KAILlamaWeightMatrix up, KAILlamaWeightMatrix down,
            float[] blockOutput, boolean materializeOutput, boolean fenceAfterBlock) {
        System.setProperty("kai.cuda.layerHandoff.fallbackHostValid", "false");
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.postAttentionFfn.resident.enabled", "true"))
                || Boolean.getBoolean("kai.cuda.postAttentionFfn.resident.disabled")
                || !ffnResidentGate()
                || residentO == null || blockInput == null || blockOutput == null || ffnNormWeight == null
                || !eligible(gate) || !eligible(up) || !eligible(down)
                || !isSupportedKQuant(gate) || !isSupportedKQuant(up) || !isSupportedKQuant(down)
                || gate.rows() != up.rows() || gate.cols() != up.cols()
                || down.rows() != gate.cols() || down.cols() != gate.rows()
                || blockInput.length != gate.cols() || blockOutput.length != gate.cols()
                || ffnNormWeight.length != gate.cols() || residentO.elements != gate.cols()
                || (residentBlockInput != null && (!residentBlockInput.valid
                    || residentBlockInput.elements != gate.cols()))) return null;
        try {
            return instance().executePostAttentionFfnResidentLocked(
                    residentO, residentBlockInput, blockInput, ffnNormWeight, rmsEpsilon,
                    gate, up, down, blockOutput, materializeOutput, fenceAfterBlock);
        } catch (Throwable failure) {
            if (failure instanceof KAICudaTokenCheckpointAbortException aborted) throw aborted;
            POST_ATTN_FFN_RESIDENT_FALLBACKS.incrementAndGet();
            // V6.32.0: never continue a partially resident token through the
            // host-boundary path while its CPU KV at this position is still
            // uncommitted. Abort the exact token transaction and let Decoder
            // replay the whole token CPU-only from the last committed checkpoint.
            if (KAICudaAttentionGqaRuntime.tokenCheckpointInFlight()) {
                KAICudaAttentionGqaRuntime.abortTokenForCudaFailure(
                        "post-attention-ffn: " + rootMessage(failure), failure);
                throw new KAICudaTokenCheckpointAbortException(
                        "resident post-attention FFN failed; replay current token on CPU", failure);
            }
            boolean recovered=residentBlockInput == null;
            if (residentBlockInput != null) {
                try { recovered=instance().materializeResidentBlockActivationLocked(residentBlockInput, blockInput, false); }
                catch (Throwable ignored) { recovered=false; }
            }
            System.setProperty("kai.cuda.layerHandoff.fallbackHostValid", Boolean.toString(recovered));
            disableAfterFailure(failure);
            return null;
        }
    }

    /** Compatibility entry point used by the V6.32.0 host-boundary callers. */
    static boolean executePostAttentionFfnResident(
            ResidentAttentionOutput residentO, float[] blockInput, float[] ffnNormWeight, float rmsEpsilon,
            KAILlamaWeightMatrix gate, KAILlamaWeightMatrix up, KAILlamaWeightMatrix down, float[] blockOutput) {
        return executePostAttentionFfnResidentDevice(
                residentO, null, blockInput, ffnNormWeight, rmsEpsilon,
                gate, up, down, blockOutput, true, false) != null;
    }

    /**
     * V6.32.0 Attention -> O zero-copy handoff. The O projection consumes the
     * exact Attention device allocation through a non-owning MatVec alias, so
     * neither H2D nor D2D is needed. The host attention mirror is lazy and is
     * materialized only for one-time certification or downstream failover.
     */
    static boolean executeAttentionOutputResident(
            KAILlamaWeightMatrix matrix, KAILlamaBlockKVCache cache, float[] attentionHost, float[] output) {
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.attentionOutput.resident.enabled", "true"))
                || Boolean.getBoolean("kai.cuda.attentionOutput.resident.disabled")
                || !eligible(matrix) || !isSupportedKQuant(matrix)
                || matrix.name() == null || !matrix.name().endsWith(".attn_output.weight")
                || attentionHost == null || attentionHost.length != matrix.cols()
                || output == null || output.length != matrix.rows()) return false;
        try {
            return instance().executeAttentionOutputResidentLocked(matrix, cache, attentionHost, output);
        } catch (Throwable failure) {
            ATTN_O_RESIDENT_FALLBACKS.incrementAndGet();
            System.setProperty("kai.cuda.attentionOutput.resident.disabled", "true");
            System.out.println("[KAI-CUDA-ATTENTION-O-RESIDENT] fallback=LEGACY_GPU_OR_CPU reason=" + rootMessage(failure));
            publishMetricsToProperties();
            return false;
        }
    }

    /** V6.32.0 quant-aware resident FFN: real Q4_K/Q6_K types select each launch. */
    static boolean executeFfnResident(
            KAILlamaWeightMatrix gate, KAILlamaWeightMatrix up, KAILlamaWeightMatrix down,
            float[] vector, float[] downOut) {
        if (!ffnResidentGate()
                || !eligible(gate) || !eligible(up) || !eligible(down)
                || !isSupportedKQuant(gate) || !isSupportedKQuant(up) || !isSupportedKQuant(down)
                || gate.rows() != up.rows() || gate.cols() != up.cols()
                || down.rows() != gate.cols() || down.cols() != gate.rows()
                || vector == null || vector.length != gate.cols()
                || downOut == null || downOut.length != down.rows()) {
            return false;
        }
        try {
            return instance().executeFfnResidentLocked(gate, up, down, vector, downOut);
        } catch (Throwable failure) {
            if (failure instanceof KAICudaTokenCheckpointAbortException aborted) throw aborted;
            disableAfterFailure(failure);
            return false;
        }
    }

    private static boolean isGateUpPair(String a, String b) {
        if (a == null || b == null) return false;
        boolean au = a.endsWith(".ffn_up.weight");
        boolean ag = a.endsWith(".ffn_gate.weight");
        boolean bu = b.endsWith(".ffn_up.weight");
        boolean bg = b.endsWith(".ffn_gate.weight");
        return (ag && bu) || (au && bg);
    }

    /**
     * Proactively uploads every projection matrix used by the immutable forward
     * weights and creates reusable shape workspaces before the first token.
     */
    public static boolean preload(KAILlamaForwardWeights forwardWeights) {
        if (forwardWeights == null || forwardWeights.config().hasMoE()
                || !Boolean.getBoolean("kai.cuda.production.enabled")) return false;
        long started = System.nanoTime();
        try {
            int[] counts = instance().preloadLocked(forwardWeights);
            PRELOAD_NANOS.set(System.nanoTime() - started);
            PRELOAD_PASSES.incrementAndGet();
            publishMetricsToProperties();
            System.out.printf("[KAI-CUDA-PRELOAD] status=READY q4k=%d q6k=%d allq=%d tensors=%d "
                            + "vramBytes=%d uploadMs=%.3f workspaceMs=%.3f wallMs=%.3f%n",
                    counts[0], counts[1], counts.length>2?counts[2]:0, RESIDENT_TENSORS.get(), VRAM_BYTES.get(),
                    weightUploadMillis(), workspaceSetupMillis(), preloadMillis());
            return true;
        } catch (Throwable failure) {
            disableAfterFailure(failure);
            return false;
        }
    }

    private synchronized int[] preloadLocked(KAILlamaForwardWeights forwardWeights) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        IdentityHashMap<KAILlamaWeightMatrix, Boolean> seen = new IdentityHashMap<>();
        int q4 = 0;
        int q6 = 0;
        int allq = 0;
        for (KAILlamaTransformerBlockWeights layer : forwardWeights.decoder().layers()) {
            KAILlamaWeightMatrix[] matrices = {
                layer.query(), layer.key(), layer.value(), layer.attentionOutput(),
                layer.ffnGate(), layer.ffnUp(), layer.ffnDown()
            };
            for (KAILlamaWeightMatrix matrix : matrices) {
                if (seen.put(matrix, Boolean.TRUE) == null && eligible(matrix)) {
                    ensureResident(matrix);
                    ensureWorkspace(matrix.rows(), matrix.cols());
                    if (matrix.type() == KAITensorType.Q4_K) q4++; else if (matrix.type() == KAITensorType.Q6_K) q6++; else allq++;
                }
            }
            if (Boolean.parseBoolean(System.getProperty("kai.cuda.postAttentionFfn.resident.enabled", "true"))) {
                ensurePostAttentionNormWeight(layer.ffnNormInternal());
            }
            if (Boolean.parseBoolean(System.getProperty("kai.cuda.layerHandoff.enabled", "true"))) {
                ensurePostAttentionNormWeight(layer.attentionNormInternal());
            }
        }
        if (Boolean.parseBoolean(System.getProperty("kai.cuda.postAttentionFfn.resident.enabled", "true"))
                || Boolean.parseBoolean(System.getProperty("kai.cuda.layerHandoff.enabled", "true"))) {
            ensurePostAttentionPrimitives();
        }
        KAILlamaWeightMatrix output = forwardWeights.output();
        if (seen.put(output, Boolean.TRUE) == null && eligible(output)) {
            ensureResident(output);
            ensureWorkspace(output.rows(), output.cols());
            if (output.type() == KAITensorType.Q4_K) q4++; else if (output.type() == KAITensorType.Q6_K) q6++; else allq++;
        }
        return new int[] { q4, q6, allq };
    }

    /**
     * V6.32.0 first-touch warmup of every resident decoder projection. It runs
     * after CPU prefill and before beginMeasurementWindow(), so kernel/JIT/page
     * first use does not inflate token 0. No logits/KV/model state is modified.
     */
    public static boolean preDecodeWarmup(KAILlamaForwardWeights forwardWeights) {
        if (forwardWeights == null || forwardWeights.config().hasMoE()
                || !Boolean.getBoolean("kai.cuda.production.enabled")) return false;
        long started = System.nanoTime();
        try {
            int[] counts = instance().preDecodeWarmupLocked(forwardWeights);
            boolean attentionWarm = false;
            if (Boolean.getBoolean("kai.cuda.attention.gqa.certified")
                    && !forwardWeights.decoder().layers().isEmpty()) {
                attentionWarm = KAICudaAttentionGqaRuntime.preDecodeWarmup(
                        forwardWeights.decoder().layers().get(0));
            }
            PREDECODE_WARMUP_NANOS.set(System.nanoTime() - started);
            PREDECODE_WARMUP_PASSES.incrementAndGet();
            PREDECODE_WARMUP_CALLS.addAndGet(counts[0]);
            PREDECODE_WARMUP_Q4_CALLS.addAndGet(counts[1]);
            PREDECODE_WARMUP_Q4_WARP_CALLS.addAndGet(counts[2]);
            PREDECODE_WARMUP_Q6_CALLS.addAndGet(counts[3]);
            PREDECODE_WARMUP_Q6_WARP_CALLS.addAndGet(counts[4]);
            PREDECODE_WARMUP_Q4_PAIR_DISPATCHES.addAndGet(counts[5]);
            PREDECODE_WARMUP_ALLQ_CALLS.addAndGet(counts.length > 10 ? counts[10] : 0);
            PREDECODE_WARMUP_SPECIALIZED_CALLS.addAndGet(counts.length > 11 ? counts[11] : counts[5]);
            if (counts.length >= 12 + KAITensorType.values().length) {
                for (KAITensorType t : KAITensorType.values())
                    PREDECODE_WARMUP_TYPE_CALLS[t.ordinal()].addAndGet(counts[12 + t.ordinal()]);
            }
            PREDECODE_WARMUP_LOGICAL_MATRICES.addAndGet(counts.length > 8 ? counts[8] : counts[0]);
            PREDECODE_WARMUP_SKIPPED_DUPLICATES.addAndGet(counts.length > 9 ? counts[9] : 0);
            System.out.printf(java.util.Locale.ROOT,
                    "[KAI-CUDA-PREDECODE-WARMUP] status=READY policy=%s calls=%d logical=%d dedupSkipped=%d types=%s "
                    + "allq.generic=%d specialized=%d q4.optimized=%d q4.pair.dispatches=%d q6.warp=%d "
                    + "qkv.group=%d ffn.resident=%d attention.gqa=%s ms=%.3f scope=OUTSIDE_DECODE_WINDOW%n",
                    System.getProperty("kai.cuda.predecodeWarmup.policy", "FULL_LEGACY"),
                    counts[0], counts.length > 8 ? counts[8] : counts[0], counts.length > 9 ? counts[9] : 0,
                    warmupTypeSummary(counts), counts.length > 10 ? counts[10] : 0, counts.length > 11 ? counts[11] : counts[5],
                    counts[2], counts[5], counts[4], counts[6], counts[7], attentionWarm, preDecodeWarmupMillis());
            return true;
        } catch (Throwable failure) {
            // Warmup is an optimization only. Do not disable a certified CUDA backend
            // solely because the optional first-touch pass failed.
            System.out.println("[KAI-CUDA-PREDECODE-WARMUP] status=SKIP reason=" + rootMessage(failure));
            return false;
        }
    }

    private static String warmupTypeSummary(int[] counts) {
        if (counts == null || counts.length < 12 + KAITensorType.values().length) return "legacy";
        StringBuilder b = new StringBuilder();
        for (KAITensorType t : KAITensorType.values()) {
            int n = counts[12 + t.ordinal()];
            if (n <= 0) continue;
            if (b.length() > 0) b.append(',');
            b.append(t.name()).append('=').append(n);
        }
        return b.length() == 0 ? "none" : b.toString();
    }

    private int[] preDecodeWarmupLocked(KAILlamaForwardWeights forwardWeights) {
        if (compactPreDecodeWarmupEligible()) {
            System.setProperty("kai.cuda.predecodeWarmup.policy", "COMPACT_UNIQUE_GEOMETRY_V6.32.0");
            return preDecodeWarmupCompact(forwardWeights);
        }
        System.setProperty("kai.cuda.predecodeWarmup.policy", "FULL_LEGACY_FAILOVER");
        synchronized (this) {
            return preDecodeWarmupFullUnderLock(forwardWeights);
        }
    }

    /**
     * V6.32.0: after certified Q4/Q6 Batched-N prefill all resident weights have
     * already been physically read by CUDA.  The pre-decode pass therefore only
     * needs to first-touch each distinct decode kernel geometry/mode plus each
     * grouped pipeline geometry.  Each representative owns the runtime lock only
     * for that single launch, allowing the foreground prefill thread to run between
     * representatives instead of waiting behind one ~300 ms monitor hold.
     */
    private int[] preDecodeWarmupCompact(KAILlamaForwardWeights forwardWeights) {
        Map<Integer, float[]> zeroVectors = new HashMap<>();
        Set<String> matrixKeys = new HashSet<>();
        Set<String> pairKeys = new HashSet<>();
        Set<String> qkvKeys = new HashSet<>();
        Set<String> ffnKeys = new HashSet<>();
        int calls = 0, q4 = 0, q4Warp = 0, q6 = 0, q6Warp = 0, q4PairDispatches = 0;
        int qkvGroupWarmups = 0, ffnResidentWarmups = 0;
        int logicalMatrices = 0, skippedDuplicates = 0, allqCalls = 0, specializedCalls = 0;
        int[] typeCalls = new int[KAITensorType.values().length];

        for (KAILlamaTransformerBlockWeights layer : forwardWeights.decoder().layers()) {
            KAILlamaWeightMatrix[] matrices = {
                layer.query(), layer.key(), layer.value(), layer.attentionOutput(),
                layer.ffnGate(), layer.ffnUp(), layer.ffnDown()
            };
            for (KAILlamaWeightMatrix matrix : matrices) {
                if (!eligible(matrix)) continue;
                logicalMatrices++;
                String key = matrix.type() + ":" + matrix.rows() + "x" + matrix.cols()
                        + ":mode=" + modeOrMinusOne(matrix);
                if (!matrixKeys.add(key)) {
                    skippedDuplicates++;
                    continue;
                }
                boolean[] mode = warmMatrixOneLocked(matrix, zeroVectors);
                calls++; typeCalls[matrix.type().ordinal()]++;
                if (matrix.type() == KAITensorType.Q4_K) { q4++; if (mode[0]) q4Warp++; }
                else if (matrix.type() == KAITensorType.Q6_K) { q6++; if (mode[1]) q6Warp++; }
                else { allqCalls++; }
                Thread.yield();
            }

            if (Boolean.getBoolean("kai.cuda.q4k.gateUpPair.selected")
                    && eligible(layer.ffnGate()) && eligible(layer.ffnUp())
                    && isGateUpPair(layer.ffnGate().name(), layer.ffnUp().name())) {
                String key = layer.ffnGate().rows() + "x" + layer.ffnGate().cols()
                        + ":" + modeOrMinusOne(layer.ffnGate()) + ":" + modeOrMinusOne(layer.ffnUp());
                if (pairKeys.add(key)) {
                    warmGateUpPairOneLocked(layer.ffnGate(), layer.ffnUp(), zeroVectors);
                    q4PairDispatches++; specializedCalls++;
                    Thread.yield();
                }
            }
            if (qkvResidentGate()
                    && eligible(layer.query()) && eligible(layer.key()) && eligible(layer.value())) {
                String key = layer.query().rows() + "/" + layer.key().rows() + "/" + layer.value().rows()
                        + "x" + layer.query().cols() + ":" + modeOrMinusOne(layer.query()) + ":"
                        + modeOrMinusOne(layer.key()) + ":" + modeOrMinusOne(layer.value());
                if (qkvKeys.add(key)) {
                    warmQkvGroupOneLocked(layer, zeroVectors);
                    qkvGroupWarmups++;
                    Thread.yield();
                }
            }
            if (ffnResidentGate()
                    && eligible(layer.ffnGate()) && eligible(layer.ffnUp()) && eligible(layer.ffnDown())) {
                String key = layer.ffnGate().rows() + "/" + layer.ffnUp().rows() + "/" + layer.ffnDown().rows()
                        + "x" + layer.ffnGate().cols() + ":" + modeOrMinusOne(layer.ffnGate()) + ":"
                        + modeOrMinusOne(layer.ffnUp()) + ":" + modeOrMinusOne(layer.ffnDown());
                if (ffnKeys.add(key)) {
                    warmFfnResidentOneLocked(layer, zeroVectors);
                    ffnResidentWarmups++;
                    if (layer.ffnGate().type()==KAITensorType.Q2_K && layer.ffnUp().type()==KAITensorType.Q2_K
                            && (Boolean.getBoolean("kai.cuda.q2k.gateUpPair.specialized.selected")
                                || Boolean.getBoolean("kai.cuda.q2k.ffn.v3.selected"))) specializedCalls++;
                    if (layer.ffnDown().type()==KAITensorType.Q3_K
                            && Boolean.getBoolean("kai.cuda.q3k.down.specialized.selected")) specializedCalls++;
                    Thread.yield();
                }
            }
        }

        KAILlamaWeightMatrix output = forwardWeights.output();
        if (eligible(output)) {
            logicalMatrices++;
            String key = output.type() + ":" + output.rows() + "x" + output.cols()
                    + ":mode=" + modeOrMinusOne(output);
            if (matrixKeys.add(key)) {
                boolean[] mode = warmMatrixOneLocked(output, zeroVectors);
                calls++; typeCalls[output.type().ordinal()]++;
                if (output.type() == KAITensorType.Q4_K) { q4++; if (mode[0]) q4Warp++; }
                else if (output.type() == KAITensorType.Q6_K) { q6++; if (mode[1]) q6Warp++; }
                else { allqCalls++; }
            } else {
                skippedDuplicates++;
            }
        }
        int[] out = new int[12 + KAITensorType.values().length];
        out[0]=calls; out[1]=q4; out[2]=q4Warp; out[3]=q6; out[4]=q6Warp; out[5]=q4PairDispatches;
        out[6]=qkvGroupWarmups; out[7]=ffnResidentWarmups; out[8]=logicalMatrices; out[9]=skippedDuplicates;
        out[10]=allqCalls; out[11]=specializedCalls;
        for (KAITensorType t:KAITensorType.values()) out[12+t.ordinal()]=typeCalls[t.ordinal()];
        return out;
    }

    private synchronized boolean[] warmMatrixOneLocked(KAILlamaWeightMatrix matrix,
            Map<Integer, float[]> zeroVectors) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        return warmMatrix(matrix, zeroVectors);
    }

    private synchronized void warmGateUpPairOneLocked(KAILlamaWeightMatrix gate,
            KAILlamaWeightMatrix up, Map<Integer, float[]> zeroVectors) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        warmGateUpPair(gate, up, zeroVectors);
    }

    private synchronized void warmQkvGroupOneLocked(KAILlamaTransformerBlockWeights layer,
            Map<Integer, float[]> zeroVectors) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        warmQkvGroup(layer, zeroVectors);
    }

    private synchronized void warmFfnResidentOneLocked(KAILlamaTransformerBlockWeights layer,
            Map<Integer, float[]> zeroVectors) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        warmFfnResident(layer, zeroVectors);
    }

    private boolean compactPreDecodeWarmupEligible() {
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.predecodeWarmup.compact", "true"))) return false;
        // V6.32.0 mixed models have already uploaded every resident weight and
        // certified every decoder type. First-touching unique quant/geometry/role
        // representatives is sufficient even though prefill itself is still CPU.
        if (Boolean.getBoolean("kai.cuda.production.mixedPlanCertified")) return true;
        if (!Boolean.getBoolean("kai.cuda.prefill.q4.batchN.certified")) return false;
        return !Boolean.getBoolean("kai.cuda.production.q6k.enabled")
                || Boolean.getBoolean("kai.cuda.prefill.q6.batchN.certified");
    }

    /** Legacy V6.32.0 full warmup retained as compatibility/failover. Caller owns this monitor. */
    private int[] preDecodeWarmupFullUnderLock(KAILlamaForwardWeights forwardWeights) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        IdentityHashMap<KAILlamaWeightMatrix, Boolean> seen = new IdentityHashMap<>();
        Map<Integer, float[]> zeroVectors = new HashMap<>();
        int calls = 0, q4 = 0, q4Warp = 0, q6 = 0, q6Warp = 0, q4PairDispatches = 0;
        int qkvGroupWarmups = 0, ffnResidentWarmups = 0, allqCalls = 0, specializedCalls = 0;
        int[] typeCalls = new int[KAITensorType.values().length];
        for (KAILlamaTransformerBlockWeights layer : forwardWeights.decoder().layers()) {
            KAILlamaWeightMatrix[] matrices = {
                layer.query(), layer.key(), layer.value(), layer.attentionOutput(),
                layer.ffnGate(), layer.ffnUp(), layer.ffnDown()
            };
            for (KAILlamaWeightMatrix matrix : matrices) {
                if (seen.put(matrix, Boolean.TRUE) != null || !eligible(matrix)) continue;
                boolean[] mode = warmMatrix(matrix, zeroVectors);
                calls++; typeCalls[matrix.type().ordinal()]++;
                if (matrix.type() == KAITensorType.Q4_K) { q4++; if (mode[0]) q4Warp++; }
                else if (matrix.type() == KAITensorType.Q6_K) { q6++; if (mode[1]) q6Warp++; }
                else { allqCalls++; }
            }
            if (Boolean.getBoolean("kai.cuda.q4k.gateUpPair.selected")
                    && eligible(layer.ffnGate()) && eligible(layer.ffnUp())
                    && isGateUpPair(layer.ffnGate().name(), layer.ffnUp().name())) {
                warmGateUpPair(layer.ffnGate(), layer.ffnUp(), zeroVectors);
                q4PairDispatches++; specializedCalls++;
            }
            if (qkvResidentGate()
                    && eligible(layer.query()) && eligible(layer.key()) && eligible(layer.value())) {
                warmQkvGroup(layer, zeroVectors);
                qkvGroupWarmups++;
            }
            if (ffnResidentGate()
                    && eligible(layer.ffnGate()) && eligible(layer.ffnUp()) && eligible(layer.ffnDown())) {
                warmFfnResident(layer, zeroVectors);
                ffnResidentWarmups++;
                if (layer.ffnGate().type()==KAITensorType.Q2_K && layer.ffnUp().type()==KAITensorType.Q2_K
                        && (Boolean.getBoolean("kai.cuda.q2k.gateUpPair.specialized.selected")
                            || Boolean.getBoolean("kai.cuda.q2k.ffn.v3.selected"))) specializedCalls++;
                if (layer.ffnDown().type()==KAITensorType.Q3_K
                        && Boolean.getBoolean("kai.cuda.q3k.down.specialized.selected")) specializedCalls++;
            }
        }
        KAILlamaWeightMatrix output = forwardWeights.output();
        if (seen.put(output, Boolean.TRUE) == null && eligible(output)) {
            boolean[] mode = warmMatrix(output, zeroVectors);
            calls++; typeCalls[output.type().ordinal()]++;
            if (output.type() == KAITensorType.Q4_K) { q4++; if (mode[0]) q4Warp++; }
            else if (output.type() == KAITensorType.Q6_K) { q6++; if (mode[1]) q6Warp++; }
            else { allqCalls++; }
        }
        int[] out = new int[12 + KAITensorType.values().length];
        out[0]=calls; out[1]=q4; out[2]=q4Warp; out[3]=q6; out[4]=q6Warp; out[5]=q4PairDispatches;
        out[6]=qkvGroupWarmups; out[7]=ffnResidentWarmups; out[8]=calls; out[9]=0;
        out[10]=allqCalls; out[11]=specializedCalls;
        for (KAITensorType t:KAITensorType.values()) out[12+t.ordinal()]=typeCalls[t.ordinal()];
        return out;
    }

    private void warmQkvGroup(KAILlamaTransformerBlockWeights layer,
            Map<Integer, float[]> zeroVectors) {
        KAILlamaWeightMatrix q=layer.query(), k=layer.key(), v=layer.value();
        QkvWorkspace ws=ensureQkvWorkspace(q.rows(),k.rows(),v.rows(),q.cols());
        boolean certify=!Boolean.getBoolean("kai.cuda.qkv.group3.residencyCertified");
        float[] input=certify?warmupProbeVector(q.cols()):zeroVectors.computeIfAbsent(q.cols(), float[]::new);
        cuda.copyFrom(input,ws.input,ws.hostInput);
        PhoenixCudaBuffer rq=ensureResident(q),rk=ensureResident(k),rv=ensureResident(v);
        if(isOptimizedKQuant(q)&&isOptimizedKQuant(k)&&isOptimizedKQuant(v)){
            cuda.matvecKQuantGroup3(
                    rq,q.rows(),cudaMode(q),ws.outputA,
                    rk,k.rows(),cudaMode(k),ws.outputB,
                    rv,v.rows(),cudaMode(v),ws.outputC,
                    q.cols(),ws.input);
        } else {
            launchQuantNoSync(q,rq,ws.input,ws.outputA,"cuLaunchKernel(warm-q-allq)");
            launchQuantNoSync(k,rk,ws.input,ws.outputB,"cuLaunchKernel(warm-k-allq)");
            launchQuantNoSync(v,rv,ws.input,ws.outputC,"cuLaunchKernel(warm-v-allq)");
            ensurePostAttentionPrimitives().synchronize();
        }
        if(certify){
            int qr=Math.min(16,q.rows()),kr=Math.min(16,k.rows()),vr=Math.min(16,v.rows());
            float[] gq=cuda.download(ws.outputA,qr),gk=cuda.download(ws.outputB,kr),gv=cuda.download(ws.outputC,vr);
            float[] eq=new float[qr],ek=new float[kr],ev=new float[vr];
            KAIAllQCodec.dotRows(q.type(),q.packedSegmentForCuda(),0,qr,q.cols(),input,eq);
            KAIAllQCodec.dotRows(k.type(),k.packedSegmentForCuda(),0,kr,k.cols(),input,ek);
            KAIAllQCodec.dotRows(v.type(),v.packedSegmentForCuda(),0,vr,v.cols(),input,ev);
            double ma=Math.max(maxAbs(eq,gq),Math.max(maxAbs(ek,gk),maxAbs(ev,gv)));
            double mr=Math.max(maxRel(eq,gq),Math.max(maxRel(ek,gk),maxRel(ev,gv)));
            boolean ok=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=2e-3||mr<=3e-3);
            System.setProperty("kai.cuda.qkv.group3.residencyCertified",Boolean.toString(ok));
            System.setProperty("kai.cuda.qkv.group3.numerical",Boolean.toString(ok));
            System.out.printf(Locale.ROOT,"[KAI-CUDA-QKV-MIXED-WARM-CERT] route=%s/%s/%s rows=%d/%d/%d maxAbs=%.9g maxRel=%.9g RESULT=%s scope=OUTSIDE_DECODE_WINDOW%n",
                    q.type(),k.type(),v.type(),qr,kr,vr,ma,mr,ok?"PASS":"REJECT");
        }
    }

    private static float[] warmupProbeVector(int elements){
        float[] v=new float[elements];
        for(int i=0;i<elements;i++) v[i]=(float)(((i%29)-14)*0.0078125);
        return v;
    }

    private void warmFfnResident(KAILlamaTransformerBlockWeights layer,
            Map<Integer, float[]> zeroVectors) {
        KAILlamaWeightMatrix gate=layer.ffnGate(), up=layer.ffnUp(), down=layer.ffnDown();
        FfnWorkspace ws=ensureFfnWorkspace(gate.rows(),gate.cols());
        float[] zero=zeroVectors.computeIfAbsent(gate.cols(), float[]::new);
        cuda.copyFrom(zero,ws.input,ws.hostInput);
        PhoenixCudaBuffer rg=ensureResident(gate),ru=ensureResident(up),rd=ensureResident(down);
        if(isOptimizedKQuant(gate)&&isOptimizedKQuant(up)&&isOptimizedKQuant(down)){
            int gateMode=cudaMode(gate), upMode=cudaMode(up), downMode=cudaMode(down);
            cuda.ffnKQuantPairSiluKQuant(
                    rg,gateMode,ru,upMode,gate.rows(),gate.cols(),ws.input,ws.gate,ws.up,ws.activated,rd,downMode,ws.down);
        } else {
            PhoenixCudaF32Primitives primitives=ensurePostAttentionPrimitives();
            if(gate.type()==KAITensorType.Q2_K && up.type()==KAITensorType.Q2_K
                    && Boolean.getBoolean("kai.cuda.q2k.gateUpPair.specialized.selected")) {
                ensureAllQResidentBridge().pairNoSync(gate,up,rg,ru,ws.input,ws.gate,ws.up,
                        "cuLaunchKernel(warm-q2k-gateup-pair)");
            } else if(gate.type()==KAITensorType.Q2_K && up.type()==KAITensorType.Q2_K
                    && ensureAllQResidentBridge().q2FfnPairV3Owner(gate,up)) {
                ensureAllQResidentBridge().pairFfnV3NoSync(gate,up,rg,ru,ws.input,ws.gate,ws.up,
                        "cuLaunchKernel(warm-q2ffn-v3-pair64)");
            } else {
                launchQuantNoSync(gate,rg,ws.input,ws.gate,"cuLaunchKernel(warm-ffn-gate-allq)");
                launchQuantNoSync(up,ru,ws.input,ws.up,"cuLaunchKernel(warm-ffn-up-allq)");
            }
            primitives.siluMulNoSyncHot(ws.gate,ws.up,ws.activated,gate.rows());
            launchQuantNoSync(down,rd,ws.activated,ws.down,"cuLaunchKernel(warm-ffn-down-allq)");
            primitives.synchronize();
        }
    }

    private void warmGateUpPair(KAILlamaWeightMatrix gate, KAILlamaWeightMatrix up,
            Map<Integer, float[]> zeroVectors) {
        PhoenixCudaBuffer gateResident = ensureResident(gate);
        PhoenixCudaBuffer upResident = ensureResident(up);
        PairWorkspace workspace = ensurePairWorkspace(gate.rows(), gate.cols());
        float[] zero = zeroVectors.computeIfAbsent(gate.cols(), float[]::new);
        cuda.copyFrom(zero, workspace.input, workspace.hostInput);
        boolean tall = "TALL_PAIR".equals(
                System.getProperty("kai.cuda.q4k.gateUpPair.productionMode",
                        System.getProperty("kai.cuda.q4k.gateUpPair.mode", "DISABLED")));
        cuda.matvecQ4KPair(gateResident, upResident, gate.rows(), gate.cols(),
                workspace.input, workspace.outputA, workspace.outputB, tall);
    }

    private boolean[] warmMatrix(KAILlamaWeightMatrix matrix, Map<Integer, float[]> zeroVectors) {
        PhoenixCudaBuffer resident = ensureResident(matrix);
        Workspace workspace = ensureWorkspace(matrix.rows(), matrix.cols());
        float[] zero = zeroVectors.computeIfAbsent(matrix.cols(), float[]::new);
        cuda.copyFrom(zero, workspace.input, workspace.hostInput);
        boolean q4Tall = matrix.type() == KAITensorType.Q4_K && useQ4Tall(matrix);
        boolean q4Warp = matrix.type() == KAITensorType.Q4_K && !q4Tall && useQ4Warp(matrix);
        boolean q6Warp = matrix.type() == KAITensorType.Q6_K && useQ6Warp(matrix);
        if (matrix.type() == KAITensorType.Q4_K) {
            if (q4Tall) cuda.matvecQ4KTall(resident, matrix.rows(), matrix.cols(), workspace.input, workspace.output);
            else if (q4Warp) cuda.matvecQ4KWarp(resident, matrix.rows(), matrix.cols(), workspace.input, workspace.output);
            else cuda.matvecQ4K(resident, matrix.rows(), matrix.cols(), workspace.input, workspace.output);
        } else if (matrix.type() == KAITensorType.Q6_K) {
            if (q6Warp) cuda.matvecQ6KWarp(resident, matrix.rows(), matrix.cols(), workspace.input, workspace.output);
            else cuda.matvecQ6K(resident, matrix.rows(), matrix.cols(), workspace.input, workspace.output);
        } else if (KAICudaAllQResidentBridge.supports(matrix.type())) {
            KAICudaAllQResidentBridge bridge = ensureAllQResidentBridge();
            boolean launched = bridge.warmOwnerAware(matrix, resident, workspace.input, workspace.output,
                    "cuLaunchKernel(warm-allq-"+matrix.type()+")");
            if (launched && bridge.q3DownOwner(matrix)) {
                // Q3 specialized warm is no-sync by design; close the warmup
                // boundary here without routing the tensor back through generic.
                ensurePostAttentionPrimitives().synchronize();
            }
        }
        return new boolean[] { q4Warp || q4Tall, q6Warp };
    }

    private static synchronized KAICudaQ4KRuntime instance() {
        if (INSTANCE == null) {
            INSTANCE = new KAICudaQ4KRuntime();
            if (!shutdownHookRegistered) {
                Runtime.getRuntime().addShutdownHook(
                        new Thread(KAICudaQ4KRuntime::closeInstance, "KAI-CUDA-KQUANT-Shutdown"));
                shutdownHookRegistered = true;
            }
        }
        return INSTANCE;
    }

    private synchronized boolean executeGateUpPairLocked(
            KAILlamaWeightMatrix a, float[] outA, KAILlamaWeightMatrix b, float[] outB,
            float[] vector) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        KAILlamaWeightMatrix gate = a.name().endsWith(".ffn_gate.weight") ? a : b;
        KAILlamaWeightMatrix up = gate == a ? b : a;
        float[] gateOut = gate == a ? outA : outB;
        float[] upOut = gate == a ? outB : outA;

        PhoenixCudaBuffer gateResident = ensureResident(gate);
        PhoenixCudaBuffer upResident = ensureResident(up);
        PairWorkspace workspace = ensurePairWorkspace(gate.rows(), gate.cols());
        boolean tall = "TALL_PAIR".equals(
                System.getProperty("kai.cuda.q4k.gateUpPair.productionMode",
                        System.getProperty("kai.cuda.q4k.gateUpPair.mode", "DISABLED")));

        long totalStarted = System.nanoTime();
        long stageStarted = totalStarted;
        cuda.copyFrom(vector, workspace.input, workspace.hostInput);
        H2D_NANOS.addAndGet(System.nanoTime() - stageStarted);

        stageStarted = System.nanoTime();
        cuda.matvecQ4KPair(gateResident, upResident, gate.rows(), gate.cols(),
                workspace.input, workspace.outputA, workspace.outputB, tall);
        long kernelNanos = System.nanoTime() - stageStarted;
        KERNEL_NANOS.addAndGet(kernelNanos);
        Q4_KERNEL_NANOS.addAndGet(kernelNanos);
        Q4_GATEUP_PAIR_KERNEL_NANOS.addAndGet(kernelNanos);
        if (tall) Q4_TALL_KERNEL_NANOS.addAndGet(kernelNanos);
        else Q4_SERIAL_KERNEL_NANOS.addAndGet(kernelNanos);
        // The pair timing is exact as a shared dispatch. Split only the legacy
        // per-role view evenly; q4.gateUpPair.kernel.ms remains authoritative.
        long half = kernelNanos / 2L;
        Q4_ROLE_KERNEL_NANOS[Q4Role.FFN_GATE.ordinal()].addAndGet(half);
        Q4_ROLE_KERNEL_NANOS[Q4Role.FFN_UP.ordinal()].addAndGet(kernelNanos - half);

        stageStarted = System.nanoTime();
        cuda.downloadInto(workspace.outputA, gateOut, workspace.hostOutputA);
        cuda.downloadInto(workspace.outputB, upOut, workspace.hostOutputB);
        D2H_NANOS.addAndGet(System.nanoTime() - stageStarted);
        long totalNanos = System.nanoTime() - totalStarted;
        TOTAL_NANOS.addAndGet(totalNanos);
        Q4_TOTAL_NANOS.addAndGet(totalNanos);
        Q4_GATEUP_PAIR_TOTAL_NANOS.addAndGet(totalNanos);
        if (tall) Q4_TALL_TOTAL_NANOS.addAndGet(totalNanos);
        else Q4_SERIAL_TOTAL_NANOS.addAndGet(totalNanos);

        TOTAL_EXECUTIONS.addAndGet(2L);
        WINDOW_EXECUTIONS.addAndGet(2L);
        WINDOW_Q4_EXECUTIONS.addAndGet(2L);
        WINDOW_Q4_GATEUP_PAIR_DISPATCHES.incrementAndGet();
        if (tall) WINDOW_Q4_TALL_EXECUTIONS.addAndGet(2L);
        else WINDOW_Q4_SERIAL_EXECUTIONS.addAndGet(2L);
        Q4_ROLE_EXECUTIONS[Q4Role.FFN_GATE.ordinal()].incrementAndGet();
        Q4_ROLE_EXECUTIONS[Q4Role.FFN_UP.ordinal()].incrementAndGet();
        return true;
    }


    private synchronized boolean executeQkvGroup3Locked(
            KAILlamaWeightMatrix a, float[] outA,
            KAILlamaWeightMatrix b, float[] outB,
            KAILlamaWeightMatrix c, float[] outC,
            float[] vector) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        PhoenixCudaBuffer ra = ensureResident(a), rb = ensureResident(b), rc = ensureResident(c);
        QkvWorkspace ws = ensureQkvWorkspace(a.rows(), b.rows(), c.rows(), a.cols());

        long totalStarted = System.nanoTime();
        long stage = totalStarted;
        cuda.copyFrom(vector, ws.input, ws.hostInput);
        H2D_NANOS.addAndGet(System.nanoTime() - stage);

        int modeA = modeOrMinusOne(a), modeB = modeOrMinusOne(b), modeC = modeOrMinusOne(c);
        stage = System.nanoTime();
        if (isOptimizedKQuant(a) && isOptimizedKQuant(b) && isOptimizedKQuant(c)) {
            cuda.matvecKQuantGroup3(
                    ra, a.rows(), modeA, ws.outputA,
                    rb, b.rows(), modeB, ws.outputB,
                    rc, c.rows(), modeC, ws.outputC,
                    a.cols(), ws.input);
        } else {
            launchQuantNoSync(a,ra,ws.input,ws.outputA,"cuLaunchKernel(qkv-A-allq-nosync)");
            launchQuantNoSync(b,rb,ws.input,ws.outputB,"cuLaunchKernel(qkv-B-allq-nosync)");
            launchQuantNoSync(c,rc,ws.input,ws.outputC,"cuLaunchKernel(qkv-C-allq-nosync)");
            ensurePostAttentionPrimitives().synchronize();
        }
        long kernel = System.nanoTime() - stage;
        KERNEL_NANOS.addAndGet(kernel);
        QKV_GROUP_KERNEL_NANOS.addAndGet(kernel);

        stage = System.nanoTime();
        cuda.downloadInto(ws.outputA, outA, ws.hostOutputA);
        cuda.downloadInto(ws.outputB, outB, ws.hostOutputB);
        cuda.downloadInto(ws.outputC, outC, ws.hostOutputC);
        D2H_NANOS.addAndGet(System.nanoTime() - stage);

        long total = System.nanoTime() - totalStarted;
        TOTAL_NANOS.addAndGet(total);
        QKV_GROUP_TOTAL_NANOS.addAndGet(total);
        QKV_GROUP_DISPATCHES.incrementAndGet();
        QKV_GROUP_SYNC_DISPATCHES.incrementAndGet();
        QKV_GROUP_AVOIDED_H2D_BYTES.addAndGet((long) a.cols() * Float.BYTES * 2L);

        countLogicalExecution(a, modeA);
        countLogicalExecution(b, modeB);
        countLogicalExecution(c, modeC);
        return true;
    }

    private synchronized ResidentQkv executeQkvGroup3ResidentLocked(
            KAILlamaWeightMatrix a, KAILlamaWeightMatrix b, KAILlamaWeightMatrix c,
            float[] vector) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        PhoenixCudaBuffer ra=ensureResident(a), rb=ensureResident(b), rc=ensureResident(c);
        QkvWorkspace ws=ensureQkvWorkspace(a.rows(),b.rows(),c.rows(),a.cols());
        long totalStarted=System.nanoTime();
        long stage=totalStarted;
        cuda.copyFrom(vector,ws.input,ws.hostInput);
        H2D_NANOS.addAndGet(System.nanoTime()-stage);
        int modeA=modeOrMinusOne(a),modeB=modeOrMinusOne(b),modeC=modeOrMinusOne(c);
        stage=System.nanoTime();
        if (isOptimizedKQuant(a) && isOptimizedKQuant(b) && isOptimizedKQuant(c)) {
            cuda.matvecKQuantGroup3(
                    ra,a.rows(),modeA,ws.outputA,
                    rb,b.rows(),modeB,ws.outputB,
                    rc,c.rows(),modeC,ws.outputC,
                    a.cols(),ws.input);
        } else {
            launchQuantNoSync(a,ra,ws.input,ws.outputA,"cuLaunchKernel(qkv-A-allq-resident)");
            launchQuantNoSync(b,rb,ws.input,ws.outputB,"cuLaunchKernel(qkv-B-allq-resident)");
            launchQuantNoSync(c,rc,ws.input,ws.outputC,"cuLaunchKernel(qkv-C-allq-resident)");
            ensurePostAttentionPrimitives().synchronize();
            // V6.32.0 first real mixed-Q group proves that the per-type
            // certifications compose correctly for Q/K/V before enabling
            // inter-layer no-sync handoff. This is one-time per model.
            if (Boolean.getBoolean("kai.cuda.qkv.group3.mixedEligible")
                    && !Boolean.getBoolean("kai.cuda.qkv.group3.residencyCertified")) {
                float[] ga=cuda.download(ws.outputA,a.rows());
                float[] gb=cuda.download(ws.outputB,b.rows());
                float[] gc=cuda.download(ws.outputC,c.rows());
                float[] ea=cpuReference(a,vector), eb=cpuReference(b,vector), ec=cpuReference(c,vector);
                double maxAbs=Math.max(maxAbs(ea,ga),Math.max(maxAbs(eb,gb),maxAbs(ec,gc)));
                double maxRel=Math.max(maxRel(ea,ga),Math.max(maxRel(eb,gb),maxRel(ec,gc)));
                boolean ok=Double.isFinite(maxAbs)&&Double.isFinite(maxRel)&&(maxAbs<=1e-2||maxRel<=5e-3);
                System.setProperty("kai.cuda.qkv.group3.residencyCertified",Boolean.toString(ok));
                System.setProperty("kai.cuda.qkv.group3.numerical",Boolean.toString(ok));
                System.out.printf(Locale.ROOT,"[KAI-CUDA-QKV-MIXED-CERT] route=%s/%s/%s maxAbs=%.9g maxRel=%.9g RESULT=%s%n",
                        a.type(),b.type(),c.type(),maxAbs,maxRel,ok?"PASS":"REJECT");
                if(!ok){
                    System.setProperty("kai.cuda.qkv.group3.mixedEligible","false");
                    publishMetricsToProperties();
                    return null;
                }
            }
        }
        long kernel=System.nanoTime()-stage;
        KERNEL_NANOS.addAndGet(kernel);
        QKV_GROUP_KERNEL_NANOS.addAndGet(kernel);
        long total=System.nanoTime()-totalStarted;
        TOTAL_NANOS.addAndGet(total);
        QKV_GROUP_TOTAL_NANOS.addAndGet(total);
        QKV_GROUP_DISPATCHES.incrementAndGet();
        QKV_GROUP_SYNC_DISPATCHES.incrementAndGet();
        QKV_RESIDENT_HANDOFF_DISPATCHES.incrementAndGet();
        QKV_GROUP_AVOIDED_H2D_BYTES.addAndGet((long)a.cols()*Float.BYTES*2L);
        QKV_RESIDENT_AVOIDED_D2H_BYTES.addAndGet((long)(a.rows()+b.rows()+c.rows())*Float.BYTES);
        countLogicalExecution(a,modeA); countLogicalExecution(b,modeB); countLogicalExecution(c,modeC);
        return new ResidentQkv(ws.outputA,ws.outputB,ws.outputC,a.rows(),b.rows(),c.rows());
    }

    private synchronized ResidentQkv executeQkvGroup3ResidentFromActivationLocked(
            KAILlamaWeightMatrix a, KAILlamaWeightMatrix b, KAILlamaWeightMatrix c,
            ResidentBlockActivation activation, float[] attentionNormWeight, float rmsEpsilon,
            float[] hostInputForFallback) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        PhoenixCudaBuffer ra=ensureResident(a), rb=ensureResident(b), rc=ensureResident(c);
        QkvWorkspace ws=ensureQkvWorkspace(a.rows(),b.rows(),c.rows(),a.cols());
        PhoenixCudaBuffer normWeight=ensurePostAttentionNormWeight(attentionNormWeight);
        PhoenixCudaF32Primitives primitives=ensurePostAttentionPrimitives();
        boolean validate=!Boolean.getBoolean("kai.cuda.layerHandoff.certified");
        float[] normReference=null;
        if (validate) {
            LAYER_HANDOFF_VALIDATIONS.incrementAndGet();
            if (!materializeResidentBlockActivationLocked(activation, hostInputForFallback, true)) {
                LAYER_HANDOFF_VALIDATION_FAILURES.incrementAndGet();
                System.setProperty("kai.cuda.layerHandoff.disabled", "true");
                publishMetricsToProperties();
                return null;
            }
            normReference=new float[a.cols()];
            rmsNormReference(hostInputForFallback, attentionNormWeight, rmsEpsilon, normReference);
        }

        long totalStarted=System.nanoTime();
        long stage=System.nanoTime();
        primitives.rmsNormNoSyncHot(activation.device, normWeight, ws.input, a.cols(), rmsEpsilon);
        long normLaunch=System.nanoTime()-stage;
        LAYER_HANDOFF_ATTN_NORM_LAUNCH_NANOS.addAndGet(normLaunch);
        int modeA=modeOrMinusOne(a),modeB=modeOrMinusOne(b),modeC=modeOrMinusOne(c);
        stage=System.nanoTime();
        // V6.32.0: every certified Q* format can now remain on this exact
        // production stream. Q4_K/Q6_K keep the optimized grouped kernel; any
        // other/mixed family queues three shared-context All-Q launches.
        if (isOptimizedKQuant(a) && isOptimizedKQuant(b) && isOptimizedKQuant(c)) {
            cuda.matvecKQuantGroup3NoSync(
                    ra,a.rows(),modeA,ws.outputA,
                    rb,b.rows(),modeB,ws.outputB,
                    rc,c.rows(),modeC,ws.outputC,
                    a.cols(),ws.input);
        } else {
            launchQuantNoSync(a,ra,ws.input,ws.outputA,"cuLaunchKernel(qkv-A-allq-chain)");
            launchQuantNoSync(b,rb,ws.input,ws.outputB,"cuLaunchKernel(qkv-B-allq-chain)");
            launchQuantNoSync(c,rc,ws.input,ws.outputC,"cuLaunchKernel(qkv-C-allq-chain)");
        }
        long qkvNanos=System.nanoTime()-stage;
        QKV_GROUP_NOSYNC_DISPATCHES.incrementAndGet();
        QKV_GROUP_NOSYNC_LAUNCH_NANOS.addAndGet(qkvNanos);
        LAYER_HANDOFF_QKV_NANOS.addAndGet(qkvNanos);
        KERNEL_NANOS.addAndGet(normLaunch+qkvNanos);
        QKV_GROUP_KERNEL_NANOS.addAndGet(normLaunch+qkvNanos);

        if (validate) {
            float[] gotNorm=new float[a.cols()];
            long d2h=System.nanoTime();
            cuda.downloadInto(ws.input, gotNorm, ws.hostInput);
            D2H_NANOS.addAndGet(System.nanoTime()-d2h);
            double maxAbs=maxAbs(normReference,gotNorm), maxRel=maxRel(normReference,gotNorm);
            if (!Double.isFinite(maxAbs) || !Double.isFinite(maxRel)
                    || (maxAbs>5e-4 && maxRel>5e-3)) {
                LAYER_HANDOFF_VALIDATION_FAILURES.incrementAndGet();
                System.setProperty("kai.cuda.layerHandoff.disabled", "true");
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-LAYER-HANDOFF] validation=FAIL maxAbs=%.9g maxRel=%.9g fallback=HOST_LAYER_BOUNDARY%n",
                        maxAbs,maxRel);
                publishMetricsToProperties();
                return null;
            }
            System.setProperty("kai.cuda.layerHandoff.certified", "true");
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-LAYER-HANDOFF] validation=PASS hidden=%d maxAbs=%.9g maxRel=%.9g mode=FINAL_RESIDUAL_TO_ATTN_RMSNORM_QKV%n",
                    a.cols(),maxAbs,maxRel);
        }

        long total=System.nanoTime()-totalStarted;
        TOTAL_NANOS.addAndGet(total);
        QKV_GROUP_TOTAL_NANOS.addAndGet(total);
        QKV_GROUP_DISPATCHES.incrementAndGet();
        QKV_RESIDENT_HANDOFF_DISPATCHES.incrementAndGet();
        QKV_GROUP_AVOIDED_H2D_BYTES.addAndGet((long)a.cols()*Float.BYTES*2L);
        QKV_RESIDENT_AVOIDED_D2H_BYTES.addAndGet((long)(a.rows()+b.rows()+c.rows())*Float.BYTES);
        LAYER_HANDOFFS.incrementAndGet();
        LAYER_HANDOFF_AVOIDED_D2H_BYTES.addAndGet((long)a.cols()*Float.BYTES);
        LAYER_HANDOFF_AVOIDED_H2D_BYTES.addAndGet((long)a.cols()*Float.BYTES*2L);
        countLogicalExecution(a,modeA); countLogicalExecution(b,modeB); countLogicalExecution(c,modeC);
        publishMetricsToProperties();
        return new ResidentQkv(ws.outputA,ws.outputB,ws.outputC,a.rows(),b.rows(),c.rows());
    }

    private synchronized boolean materializeResidentBlockActivationLocked(
            ResidentBlockActivation activation, float[] output, boolean certification) {
        if (closed || activation == null || !activation.valid || activation.device == null
                || output == null || output.length != activation.elements) return false;
        long started=System.nanoTime();
        try {
            MemorySegment staging=activation.workspace != null ? activation.workspace.hostInput : null;
            if (staging != null) cuda.downloadInto(activation.device, output, staging);
            else cuda.downloadInto(activation.device, output);
            long nanos=System.nanoTime()-started;
            long bytes=(long)activation.elements*Float.BYTES;
            D2H_NANOS.addAndGet(nanos);
            LAYER_HANDOFF_MATERIALIZATIONS.incrementAndGet();
            LAYER_HANDOFF_MATERIALIZE_NANOS.addAndGet(nanos);
            LAYER_HANDOFF_MATERIALIZE_BYTES.addAndGet(bytes);
            if (!certification) {
                activation.invalidate();
                publishMetricsToProperties();
            }
            return true;
        } catch (Throwable failure) {
            LAYER_HANDOFF_MATERIALIZE_FAILURES.incrementAndGet();
            if (!certification) publishMetricsToProperties();
            return false;
        }
    }

    private synchronized boolean executeFfnResidentLocked(
            KAILlamaWeightMatrix gate, KAILlamaWeightMatrix up, KAILlamaWeightMatrix down,
            float[] vector, float[] downOut) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        long preparationStart = System.nanoTime();
        PhoenixCudaBuffer rg = ensureResident(gate), ru = ensureResident(up), rd = ensureResident(down);
        FfnWorkspace ws = ensureFfnWorkspace(gate.rows(), gate.cols());
        FFN_RESIDENT_PREPARE_NANOS.addAndGet(System.nanoTime() - preparationStart);

        int gateMode = modeOrMinusOne(gate);
        int upMode = modeOrMinusOne(up);
        int downMode = modeOrMinusOne(down);

        long totalStarted = System.nanoTime();
        long stage = totalStarted;
        cuda.copyFrom(vector, ws.input, ws.hostInput);
        long inputTransferNanos = System.nanoTime() - stage;
        H2D_NANOS.addAndGet(inputTransferNanos);
        FFN_RESIDENT_INPUT_H2D_NANOS.addAndGet(inputTransferNanos);

        stage = System.nanoTime();
        if(isOptimizedKQuant(gate)&&isOptimizedKQuant(up)&&isOptimizedKQuant(down)){
            cuda.ffnKQuantPairSiluKQuant(
                    rg, gateMode, ru, upMode, gate.rows(), gate.cols(), ws.input,
                    ws.gate, ws.up, ws.activated, rd, downMode, ws.down);
        } else {
            PhoenixCudaF32Primitives primitives=ensurePostAttentionPrimitives();
            if(gate.type()==KAITensorType.Q2_K && up.type()==KAITensorType.Q2_K
                    && ensureAllQResidentBridge().q2FfnPairV3Owner(gate,up)) {
                ensureAllQResidentBridge().pairFfnV3NoSync(gate,up,rg,ru,ws.input,ws.gate,ws.up,
                        "cuLaunchKernel(q2ffn-v3-pair64-syncpath)");
            } else {
                launchQuantNoSync(gate,rg,ws.input,ws.gate,"cuLaunchKernel(ffn-gate-allq-syncpath)");
                launchQuantNoSync(up,ru,ws.input,ws.up,"cuLaunchKernel(ffn-up-allq-syncpath)");
            }
            primitives.siluMulNoSyncHot(ws.gate,ws.up,ws.activated,gate.rows());
            launchQuantNoSync(down,rd,ws.activated,ws.down,"cuLaunchKernel(ffn-down-allq-syncpath)");
            primitives.synchronize();
        }
        long kernel = System.nanoTime() - stage;
        KERNEL_NANOS.addAndGet(kernel);
        FFN_RESIDENT_KERNEL_NANOS.addAndGet(kernel);

        stage = System.nanoTime();
        cuda.downloadInto(ws.down, downOut, ws.hostDown);
        long outputTransferNanos = System.nanoTime() - stage;
        D2H_NANOS.addAndGet(outputTransferNanos);
        FFN_RESIDENT_OUTPUT_D2H_NANOS.addAndGet(outputTransferNanos);

        long total = System.nanoTime() - totalStarted;
        TOTAL_NANOS.addAndGet(total);
        FFN_RESIDENT_TOTAL_NANOS.addAndGet(total);
        FFN_RESIDENT_DISPATCHES.incrementAndGet();
        FFN_RESIDENT_AVOIDED_TRANSFER_BYTES.addAndGet((long) gate.rows() * Float.BYTES * 3L);

        countLogicalExecution(gate, gateMode);
        countLogicalExecution(up, upMode);
        countLogicalExecution(down, downMode);
        if (gate.type() == KAITensorType.Q4_K && up.type() == KAITensorType.Q4_K) {
            WINDOW_Q4_GATEUP_PAIR_DISPATCHES.incrementAndGet();
        }
        return true;
    }

    private int cudaMode(KAILlamaWeightMatrix matrix) {
        return KAICudaMatrixDescriptor.of(matrix).kernelMode();
    }

    private static boolean isOptimizedKQuant(KAILlamaWeightMatrix matrix) {
        return matrix != null && (matrix.type() == KAITensorType.Q4_K || matrix.type() == KAITensorType.Q6_K);
    }

    private static boolean isSupportedKQuant(KAILlamaWeightMatrix matrix) {
        return matrix != null && (isOptimizedKQuant(matrix) || KAICudaAllQResidentBridge.supports(matrix.type()));
    }

    private int modeOrMinusOne(KAILlamaWeightMatrix matrix) {
        return isOptimizedKQuant(matrix) ? cudaMode(matrix) : -1;
    }

    private KAICudaAllQResidentBridge ensureAllQResidentBridge() {
        if (allQResidentBridge == null) allQResidentBridge = new KAICudaAllQResidentBridge(cuda);
        return allQResidentBridge;
    }

    private synchronized boolean allQResidentCertifiedLocked(KAILlamaWeightMatrix matrix) {
        if (!KAICudaAllQResidentBridge.supports(matrix.type())) return false;
        return ensureAllQResidentBridge().certify(matrix, ensureResident(matrix));
    }

    private synchronized boolean certifyMixedPlanLocked(KAICudaQuantizationPlan plan) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        boolean all=true;
        int passed=0, failed=0;
        for (KAITensorType type : plan.decoderTypes()) {
            KAILlamaWeightMatrix representative=plan.representative(type);
            boolean ok;
            if (type==KAITensorType.Q4_K || type==KAITensorType.Q6_K)
                ok=certifyOptimizedResidentTypeLocked(representative);
            else if (KAICudaAllQResidentBridge.supports(type))
                ok=allQResidentCertifiedLocked(representative);
            else ok=false;
            System.setProperty("kai.cuda.quantPlan."+type.name().toLowerCase(Locale.ROOT)+".certified",Boolean.toString(ok));
            if(ok)passed++; else {failed++; all=false;}
        }
        // Output is independently certified when supported, but it is not a
        // prerequisite for the decoder resident chain. This lets a mixed model
        // keep decode on GPU even if a future exotic output type must fall back.
        KAILlamaWeightMatrix output=plan.output();
        boolean outputOk=false;
        if (KAICudaQuantizationPlan.supported(output.type())) {
            if (plan.decoderTypes().contains(output.type())) outputOk=Boolean.getBoolean(
                    "kai.cuda.quantPlan."+output.type().name().toLowerCase(Locale.ROOT)+".certified");
            else if (isOptimizedKQuant(output)) outputOk=certifyOptimizedResidentTypeLocked(output);
            else outputOk=allQResidentCertifiedLocked(output);
        }
        System.setProperty("kai.cuda.quantPlan.outputType",output.type().name());
        System.setProperty("kai.cuda.quantPlan.outputCertified",Boolean.toString(outputOk));
        System.setProperty("kai.cuda.quantPlan.certifiedTypes",Integer.toString(passed));
        System.setProperty("kai.cuda.quantPlan.failedTypes",Integer.toString(failed));
        return all;
    }

    /** One-time exact-context certification for Q4_K/Q6_K representatives. */
    private boolean certifyOptimizedResidentTypeLocked(KAILlamaWeightMatrix matrix) {
        if (matrix==null || !isOptimizedKQuant(matrix)) return false;
        String typeKey=matrix.type().name().toLowerCase(Locale.ROOT);
        String prop="kai.cuda.mixed."+typeKey+".resident.certified";
        String current=System.getProperty(prop);
        if("true".equals(current)) return true;
        if("false".equals(current)) return false;
        PhoenixCudaBuffer in=null,out=null;
        try {
            int checked=Math.min(matrix.rows(),Math.max(8,Integer.getInteger("kai.cuda.mixed.optimized.probeRows",16)));
            float[] vector=new float[matrix.cols()];
            for(int i=0;i<vector.length;i++) vector[i]=(float)(Math.sin((i+1)*0.013)*0.35+Math.cos((i+7)*0.019)*0.15);
            float[] ref = matrix.type()==KAITensorType.Q4_K
                    ? matrix.q4KCpuReferenceForCudaProbe(vector, checked)
                    : matrix.q6KCpuReferenceForCudaProbe(vector, checked);
            PhoenixCudaBuffer resident=ensureResident(matrix);
            in=cuda.upload(vector); out=cuda.allocateFloats(matrix.rows());
            long started=System.nanoTime();
            if(matrix.type()==KAITensorType.Q4_K) cuda.matvecQ4K(resident,matrix.rows(),matrix.cols(),in,out);
            else cuda.matvecQ6K(resident,matrix.rows(),matrix.cols(),in,out);
            float[] got=cuda.download(out,matrix.rows());
            double maxAbs=0,maxRel=0;
            for(int r=0;r<checked;r++){double a=Math.abs(got[r]-ref[r]);maxAbs=Math.max(maxAbs,a);maxRel=Math.max(maxRel,a/(Math.abs(ref[r])+1e-5));}
            boolean ok=Double.isFinite(maxAbs)&&Double.isFinite(maxRel)
                    && (maxAbs <= (matrix.type()==KAITensorType.Q4_K?5e-3:1e-2) || maxRel<=3e-3);
            System.setProperty(prop,Boolean.toString(ok));
            if(matrix.type()==KAITensorType.Q4_K){
                System.setProperty("kai.cuda.matvec.q4k.realTensor.certified",Boolean.toString(ok));
                System.setProperty("kai.cuda.matvec.q4k.fullTensor.certified",Boolean.toString(ok));
            } else {
                System.setProperty("kai.cuda.matvec.q6k.realTensor.certified",Boolean.toString(ok));
                System.setProperty("kai.cuda.matvec.q6k.fullTensor.certified",Boolean.toString(ok));
                System.setProperty("kai.cuda.production.q6k.enabled",Boolean.toString(ok));
            }
            System.out.printf(Locale.ROOT,"[KAI-CUDA-MIXED-CERT] type=%s tensor=%s geometry=%dx%d rowsChecked=%d wallMs=%.4f maxAbs=%.9g maxRel=%.9g RESULT=%s context=SHARED_PRODUCTION%n",
                    matrix.type(),matrix.name(),matrix.rows(),matrix.cols(),checked,(System.nanoTime()-started)/1e6,maxAbs,maxRel,ok?"PASS":"REJECT");
            return ok;
        } catch(Throwable x){
            System.setProperty(prop,"false");
            System.out.println("[KAI-CUDA-MIXED-CERT] type="+matrix.type()+" RESULT=UNAVAILABLE reason="+rootMessage(x));
            return false;
        } finally {
            if(out!=null)try{out.close();}catch(Throwable ignored){}
            if(in!=null)try{in.close();}catch(Throwable ignored){}
        }
    }

    private static boolean qkvResidentGate() {
        return Boolean.getBoolean("kai.cuda.qkv.group3.residencyCertified")
                || Boolean.getBoolean("kai.cuda.qkv.group3.mixedEligible");
    }

    private static boolean ffnResidentGate() {
        return Boolean.getBoolean("kai.cuda.ffn.resident.certified")
                || Boolean.getBoolean("kai.cuda.ffn.resident.mixedEligible");
    }

    private static float[] cpuReference(KAILlamaWeightMatrix matrix,float[] vector){
        if(matrix.type()==KAITensorType.Q4_K)return matrix.q4KCpuReferenceForCudaProbe(vector,matrix.rows());
        if(matrix.type()==KAITensorType.Q6_K)return matrix.q6KCpuReferenceForCudaProbe(vector,matrix.rows());
        float[] out=new float[matrix.rows()];
        KAIAllQCodec.dotRows(matrix.type(),matrix.packedSegmentForCuda(),0,matrix.rows(),matrix.cols(),vector,out);
        return out;
    }

    private void launchQuantNoSync(KAILlamaWeightMatrix matrix, PhoenixCudaBuffer resident,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output, String operation) {
        if (isOptimizedKQuant(matrix)) {
            cuda.matvecKQuantNoSyncHot(resident, matrix.rows(), cudaMode(matrix), matrix.cols(),
                    input, output, operation);
        } else {
            ensureAllQResidentBridge().noSync(matrix, resident, input, output, operation);
        }
    }

    private void launchQuantSync(KAILlamaWeightMatrix matrix, PhoenixCudaBuffer resident,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output, String operation) {
        if (isOptimizedKQuant(matrix)) {
            cuda.matvecKQuantNoSyncHot(resident, matrix.rows(), cudaMode(matrix), matrix.cols(),
                    input, output, operation);
            ensurePostAttentionPrimitives().synchronize();
        } else {
            ensureAllQResidentBridge().sync(matrix, resident, input, output, operation);
        }
    }

    private void countLogicalExecution(KAILlamaWeightMatrix matrix, int mode) {
        TOTAL_EXECUTIONS.incrementAndGet();
        WINDOW_EXECUTIONS.incrementAndGet();
        if (matrix.type() == KAITensorType.Q4_K) {
            WINDOW_Q4_EXECUTIONS.incrementAndGet();
            Q4Role role = q4Role(matrix.name());
            Q4_ROLE_EXECUTIONS[role.ordinal()].incrementAndGet();
            if (mode == PhoenixCudaF32MatVec.KERNEL_Q4_WARP) WINDOW_Q4_WARP_EXECUTIONS.incrementAndGet();
            else if (mode == PhoenixCudaF32MatVec.KERNEL_Q4_TALL) WINDOW_Q4_TALL_EXECUTIONS.incrementAndGet();
            else WINDOW_Q4_SERIAL_EXECUTIONS.incrementAndGet();
        } else if (matrix.type() == KAITensorType.Q6_K) {
            WINDOW_Q6_EXECUTIONS.incrementAndGet();
            if (mode == PhoenixCudaF32MatVec.KERNEL_Q6_WARP) WINDOW_Q6_WARP_EXECUTIONS.incrementAndGet();
            else WINDOW_Q6_SERIAL_EXECUTIONS.incrementAndGet();
        }
    }

    private boolean executePrefillAllQBatchNLocked(KAILlamaWeightMatrix matrix,float[][] vectors,float[][] output){
        synchronized(this){return executePrefillAllQBatchNUnderLock(matrix,vectors,output);}
    }

    private boolean executePrefillAllQBatchNUnderLock(KAILlamaWeightMatrix matrix,float[][] vectors,float[][] output){
        if(closed)throw new IllegalStateException("CUDA K-quant runtime closed");
        int batch=vectors.length;
        for(int b=0;b<batch;b++){
            if(vectors[b]==null||vectors[b].length!=matrix.cols()||output[b]==null||output[b].length!=matrix.rows())return false;
        }
        PhoenixCudaBuffer resident=ensureResident(matrix);
        PrefillBatchWorkspace ws=ensurePrefillBatchWorkspace(matrix.rows(),matrix.cols(),batch);
        int inputElements=Math.multiplyExact(batch,matrix.cols()),outputElements=Math.multiplyExact(batch,matrix.rows());
        long rowInBytes=(long)matrix.cols()*Float.BYTES,rowOutBytes=(long)matrix.rows()*Float.BYTES;
        for(int b=0;b<batch;b++)ws.hostInput.asSlice((long)b*rowInBytes,rowInBytes).copyFrom(MemorySegment.ofArray(vectors[b]));

        String gp=mixedBatchGeometryProperty(matrix);
        String rp=gp+".reuse";
        String known=System.getProperty(gp);
        if("false".equalsIgnoreCase(known))return false;
        int reuse=Integer.getInteger(rp,batch>=8?8:4);
        if(reuse>=8&&batch<8)reuse=4;

        long total=System.nanoTime(),t=total;
        cuda.copyFromHost(ws.hostInput,inputElements,ws.input);
        PREFILL_MIXED_BATCHN_H2D_NANOS.addAndGet(System.nanoTime()-t);

        PhoenixCudaEventTimer batchEvent=null;
        boolean sampleBatchEvent=KAICudaExecutionPolicy.cudaEventTimingEnabled()
                &&(known==null||Boolean.getBoolean("kai.cuda.prefill.cudaEventTiming.all"));
        if(sampleBatchEvent){
            try{batchEvent=cuda.newEventTimer();batchEvent.recordStart();}catch(Throwable ignored){batchEvent=null;}
        }
        t=System.nanoTime();
        if(reuse>=8){
            ensureAllQResidentBridge().prefillBatchNReuse8(matrix,resident,batch,ws.input,ws.output,
                    "cuLaunchKernel(mixed-prefill-batch8-"+matrix.type().name()+")");
        }else{
            reuse=4;
            ensureAllQResidentBridge().prefillBatchNReuse4(matrix,resident,batch,ws.input,ws.output,
                    "cuLaunchKernel(mixed-prefill-batch4-"+matrix.type().name()+")");
        }
        PREFILL_MIXED_BATCHN_KERNEL_NANOS.addAndGet(System.nanoTime()-t);
        if(batchEvent!=null){
            try{
                batchEvent.recordStop();
                float gpuMs=batchEvent.synchronizeAndElapsedMillis();
                if(Float.isFinite(gpuMs)&&gpuMs>=0f){
                    PREFILL_MIXED_BATCHN_GPU_EVENT_MICROS.addAndGet(Math.round(gpuMs*1000.0));
                    PREFILL_MIXED_BATCHN_GPU_EVENT_SAMPLES.incrementAndGet();
                }
            }finally{try{batchEvent.close();}catch(Throwable ignored){}}
        }

        // V6.32.0: event synchronization above closes queued device work, so
        // this wall time is now predominantly the actual post-event D2H copy.
        t=System.nanoTime();
        cuda.downloadToHost(ws.output,outputElements,ws.hostOutput);
        PREFILL_MIXED_BATCHN_D2H_NANOS.addAndGet(System.nanoTime()-t);
        for(int b=0;b<batch;b++)MemorySegment.ofArray(output[b]).copyFrom(ws.hostOutput.asSlice((long)b*rowOutBytes,rowOutBytes));

        if(known==null){
            double[] err=mixedBatchError(matrix,vectors,output);
            boolean ok=Double.isFinite(err[0])&&Double.isFinite(err[1])&&(err[0]<=2e-3||err[1]<=3e-3);

            // Reuse8 is deliberately aggressive. If its first real numerical gate
            // rejects, immediately retry the V6.32.0 reuse4 baseline before giving
            // the projection back to CPU.
            if(!ok&&reuse>=8){
                long rt=System.nanoTime();
                ensureAllQResidentBridge().prefillBatchNReuse4(matrix,resident,batch,ws.input,ws.output,
                        "cuLaunchKernel(mixed-prefill-batch4-recovery-"+matrix.type().name()+")");
                PREFILL_MIXED_BATCHN_KERNEL_NANOS.addAndGet(System.nanoTime()-rt);
                rt=System.nanoTime();
                cuda.downloadToHost(ws.output,outputElements,ws.hostOutput);
                PREFILL_MIXED_BATCHN_D2H_NANOS.addAndGet(System.nanoTime()-rt);
                for(int b=0;b<batch;b++)MemorySegment.ofArray(output[b]).copyFrom(ws.hostOutput.asSlice((long)b*rowOutBytes,rowOutBytes));
                err=mixedBatchError(matrix,vectors,output);
                ok=Double.isFinite(err[0])&&Double.isFinite(err[1])&&(err[0]<=2e-3||err[1]<=3e-3);
                if(ok)reuse=4;
            }

            System.setProperty(gp,Boolean.toString(ok));
            if(ok){
                System.setProperty(rp,Integer.toString(reuse));
                PREFILL_MIXED_BATCHN_CERTS.incrementAndGet();
            }else{
                PREFILL_MIXED_BATCHN_CERT_FAILS.incrementAndGet();
            }
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-PREFILL-MIXED-BATCHN-CERT] type=%s geometry=%dx%d batch=%d reuse=%d maxAbs=%.9g maxRel=%.9g RESULT=%s stableBaseline=V6.32.0%n",
                    matrix.type(),matrix.rows(),matrix.cols(),batch,reuse,err[0],err[1],ok?"PASS":"REJECT");
            if(!ok){
                PREFILL_MIXED_BATCHN_FALLBACKS.incrementAndGet();
                return false;
            }
        }else{
            reuse=Integer.getInteger(rp,reuse);
        }

        long elapsed=System.nanoTime()-total;
        PREFILL_MIXED_BATCHN_TOTAL_NANOS.addAndGet(elapsed);
        PREFILL_MIXED_BATCHN_DISPATCHES.incrementAndGet();
        PREFILL_MIXED_BATCHN_VECTORS.addAndGet(batch);
        if(matrix.type()==KAITensorType.Q2_K)PREFILL_MIXED_BATCHN_Q2_DISPATCHES.incrementAndGet();
        else PREFILL_MIXED_BATCHN_Q3_DISPATCHES.incrementAndGet();
        if(reuse>=8)PREFILL_MIXED_BATCHN_REUSE8_DISPATCHES.incrementAndGet();
        else PREFILL_MIXED_BATCHN_REUSE4_DISPATCHES.incrementAndGet();

        int tiles=reuse>=8?(batch+7)/8:(batch+3)/4;
        int avoided=Math.max(0,batch-tiles);
        PREFILL_MIXED_BATCHN_AVOIDED_WEIGHT_PASSES.addAndGet(avoided);
        long blocks=(long)matrix.cols()/256L;
        long blockBytes=matrix.type()==KAITensorType.Q2_K?84L:110L;
        PREFILL_MIXED_BATCHN_AVOIDED_WEIGHT_BYTES.addAndGet(avoided*(long)matrix.rows()*blocks*blockBytes);
        return true;
    }

    private static double[] mixedBatchError(KAILlamaWeightMatrix matrix,float[][] vectors,float[][] output){
        int checkB=Math.min(2,vectors.length),checkR=Math.min(16,matrix.rows());
        double ma=0,mr=0;
        float[] ref=new float[checkR];
        for(int b=0;b<checkB;b++){
            KAIAllQCodec.dotRows(matrix.type(),matrix.packedSegmentForCuda(),0,checkR,matrix.cols(),vectors[b],ref);
            for(int r=0;r<checkR;r++){
                double a=Math.abs(output[b][r]-ref[r]);
                ma=Math.max(ma,a);
                mr=Math.max(mr,a/(Math.abs(ref[r])+1e-5));
            }
        }
        return new double[]{ma,mr};
    }

    private KAIPrefillMetrics executePrefillMixedFfnChainLocked(
            KAILlamaWeightMatrix gate,KAILlamaWeightMatrix up,KAILlamaWeightMatrix down,
            float[][] vectors,float[][] downOutput,String geometryProperty){
        synchronized(this){
            return executePrefillMixedFfnChainUnderLock(gate,up,down,vectors,downOutput,geometryProperty);
        }
    }

    private KAIPrefillMetrics executePrefillMixedFfnChainUnderLock(
            KAILlamaWeightMatrix gate,KAILlamaWeightMatrix up,KAILlamaWeightMatrix down,
            float[][] vectors,float[][] downOutput,String geometryProperty){
        if(closed)throw new IllegalStateException("CUDA K-quant runtime closed");
        int batch=vectors.length,embed=gate.cols(),ffn=gate.rows();
        for(int b=0;b<batch;b++){
            if(vectors[b]==null||vectors[b].length!=embed||downOutput[b]==null||downOutput[b].length!=down.rows())return null;
        }

        MixedFfnBatchWorkspace ws=ensureMixedFfnBatchWorkspace(embed,ffn,batch);
        PhoenixCudaBuffer gateW=ensureResident(gate),upW=ensureResident(up),downW=ensureResident(down);
        long inRowBytes=(long)embed*Float.BYTES,outRowBytes=(long)down.rows()*Float.BYTES;
        for(int b=0;b<batch;b++)ws.hostInput.asSlice((long)b*inRowBytes,inRowBytes).copyFrom(MemorySegment.ofArray(vectors[b]));

        int reuse=Integer.getInteger("kai.cuda.prefill.mixedFfnChain.reuse",batch>=8?8:4);
        if(reuse>=8&&batch<8)reuse=4;
        long totalStart=System.nanoTime(),t=totalStart;

        cuda.copyFromHost(ws.hostInput,Math.multiplyExact(batch,embed),ws.input);
        PREFILL_MIXED_FFN_CHAIN_H2D_NANOS.addAndGet(System.nanoTime()-t);

        String preChainState=System.getProperty(geometryProperty);
        PhoenixCudaEventTimer chainEvent=null;
        boolean sampleChainEvent=KAICudaExecutionPolicy.cudaEventTimingEnabled()
                &&(preChainState==null||Boolean.getBoolean("kai.cuda.prefill.cudaEventTiming.all"));
        if(sampleChainEvent){
            try{chainEvent=cuda.newEventTimer();chainEvent.recordStart();}catch(Throwable ignored){chainEvent=null;}
        }
        t=System.nanoTime();
        if(reuse>=8)ensureAllQResidentBridge().prefillBatchNReuse8(gate,gateW,batch,ws.input,ws.gate,"cuLaunchKernel(prefill-ffn-gate-b8)");
        else ensureAllQResidentBridge().prefillBatchNReuse4(gate,gateW,batch,ws.input,ws.gate,"cuLaunchKernel(prefill-ffn-gate-b4)");
        PREFILL_MIXED_FFN_CHAIN_GATE_NANOS.addAndGet(System.nanoTime()-t);

        t=System.nanoTime();
        if(reuse>=8)ensureAllQResidentBridge().prefillBatchNReuse8(up,upW,batch,ws.input,ws.up,"cuLaunchKernel(prefill-ffn-up-b8)");
        else ensureAllQResidentBridge().prefillBatchNReuse4(up,upW,batch,ws.input,ws.up,"cuLaunchKernel(prefill-ffn-up-b4)");
        PREFILL_MIXED_FFN_CHAIN_UP_NANOS.addAndGet(System.nanoTime()-t);

        t=System.nanoTime();
        ensurePostAttentionPrimitives().siluMulNoSyncHot(ws.gate,ws.up,ws.activated,Math.multiplyExact(batch,ffn));
        PREFILL_MIXED_FFN_CHAIN_SILU_NANOS.addAndGet(System.nanoTime()-t);

        t=System.nanoTime();
        if(reuse>=8)ensureAllQResidentBridge().prefillBatchNReuse8(down,downW,batch,ws.activated,ws.down,"cuLaunchKernel(prefill-ffn-down-b8)");
        else ensureAllQResidentBridge().prefillBatchNReuse4(down,downW,batch,ws.activated,ws.down,"cuLaunchKernel(prefill-ffn-down-b4)");
        PREFILL_MIXED_FFN_CHAIN_DOWN_NANOS.addAndGet(System.nanoTime()-t);

        if(chainEvent!=null){
            try{
                chainEvent.recordStop();
                float gpuMs=chainEvent.synchronizeAndElapsedMillis();
                if(Float.isFinite(gpuMs)&&gpuMs>=0f){
                    PREFILL_MIXED_FFN_CHAIN_GPU_EVENT_MICROS.addAndGet(Math.round(gpuMs*1000.0));
                    PREFILL_MIXED_FFN_CHAIN_GPU_EVENT_SAMPLES.incrementAndGet();
                }
            }finally{try{chainEvent.close();}catch(Throwable ignored){}}
        }

        // Device work is closed by the CUDA event above; this is the actual
        // host transfer boundary instead of inherited asynchronous kernel wait.
        t=System.nanoTime();
        cuda.downloadToHost(ws.down,Math.multiplyExact(batch,down.rows()),ws.hostDown);
        PREFILL_MIXED_FFN_CHAIN_D2H_NANOS.addAndGet(System.nanoTime()-t);
        for(int b=0;b<batch;b++)MemorySegment.ofArray(downOutput[b]).copyFrom(ws.hostDown.asSlice((long)b*outRowBytes,outRowBytes));

        long elapsed=System.nanoTime()-totalStart;
        String state=preChainState;
        if(state==null){
            final String geometry=embed+"x"+ffn+"x"+down.rows();
            boolean ok=false;
            double ma=Double.POSITIVE_INFINITY,mr=Double.POSITIVE_INFINITY;
            boolean priorFullProof=KAICudaGpuModelProfile.priorMixedFfnProof(geometry);
            if(priorFullProof){
                long certStart=System.nanoTime();
                int checkR=Math.min(32,ffn);
                float[] gotGate=cuda.download(ws.gate,checkR);
                float[] gotUp=cuda.download(ws.up,checkR);
                float[] refGate=new float[checkR],refUp=new float[checkR];
                KAIAllQCodec.dotRows(gate.type(),gate.packedSegmentForCuda(),0,checkR,embed,vectors[0],refGate);
                KAIAllQCodec.dotRows(up.type(),up.packedSegmentForCuda(),0,checkR,embed,vectors[0],refUp);
                ma=0.0;mr=0.0;
                for(int r=0;r<checkR;r++){
                    double dg=Math.abs(gotGate[r]-refGate[r]);
                    double du=Math.abs(gotUp[r]-refUp[r]);
                    ma=Math.max(ma,Math.max(dg,du));
                    mr=Math.max(mr,Math.max(dg/(Math.abs(refGate[r])+1e-5),du/(Math.abs(refUp[r])+1e-5)));
                }
                ok=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=2e-3||mr<=3e-3)
                        &&Boolean.getBoolean("kai.cuda.q3k.down.specialized.selected");
                PREFILL_MIXED_FFN_CHAIN_SHORT_CERT_NANOS.addAndGet(System.nanoTime()-certStart);
                PREFILL_MIXED_FFN_CHAIN_PROFILE_PROOF_HITS.incrementAndGet();
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-PREFILL-MIXED-FFN-SHORT-CERT] geometry=%s batch=%d reuse=%d rows=%d priorFullProof=true maxAbs=%.9g maxRel=%.9g q3DownFresh=%s RESULT=%s%n",
                        geometry,batch,reuse,checkR,ma,mr,Boolean.getBoolean("kai.cuda.q3k.down.specialized.selected"),ok?"PASS":"REJECT_TO_FULL");
            }
            if(!ok){
                // First run, profile miss, or short-sanity rejection: retain the
                // exact V6.32.0 end-to-end CPU chain certification as authority.
                long certStart=System.nanoTime();
                float[] refGate=new float[ffn],refUp=new float[ffn],refAct=new float[ffn];
                KAIAllQCodec.dotRows(gate.type(),gate.packedSegmentForCuda(),0,ffn,embed,vectors[0],refGate);
                KAIAllQCodec.dotRows(up.type(),up.packedSegmentForCuda(),0,ffn,embed,vectors[0],refUp);
                for(int i=0;i<ffn;i++){
                    float g=refGate[i];
                    refAct[i]=(float)(g/(1.0+Math.exp(-(double)g)))*refUp[i];
                }
                int checkR=Math.min(16,down.rows());
                float[] refDown=new float[checkR];
                KAIAllQCodec.dotRows(down.type(),down.packedSegmentForCuda(),0,checkR,down.cols(),refAct,refDown);
                ma=0.0;mr=0.0;
                for(int r=0;r<checkR;r++){
                    double d=Math.abs(downOutput[0][r]-refDown[r]);
                    ma=Math.max(ma,d);mr=Math.max(mr,d/(Math.abs(refDown[r])+1e-5));
                }
                ok=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=3e-3||mr<=4e-3);
                PREFILL_MIXED_FFN_CHAIN_FULL_CERT_NANOS.addAndGet(System.nanoTime()-certStart);
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-PREFILL-MIXED-FFN-CERT] geometry=%dx%dx%d batch=%d reuse=%d maxAbs=%.9g maxRel=%.9g RESULT=%s stableBaseline=V6.32.0 authority=FULL_CPU_CHAIN%n",
                        embed,ffn,down.rows(),batch,reuse,ma,mr,ok?"PASS":"REJECT");
            }
            System.setProperty(geometryProperty,Boolean.toString(ok));
            System.setProperty("kai.cuda.prefill.mixedFfnChain.lastGeometry",geometry);
            System.setProperty("kai.cuda.prefill.mixedFfnChain.lastCertified",Boolean.toString(ok));
            if(ok)PREFILL_MIXED_FFN_CHAIN_CERTS.incrementAndGet();else PREFILL_MIXED_FFN_CHAIN_CERT_FAILS.incrementAndGet();
            if(!ok){
                PREFILL_MIXED_FFN_CHAIN_FALLBACKS.incrementAndGet();
                return null;
            }
        }else if(!Boolean.parseBoolean(state))return null;

        PREFILL_MIXED_FFN_CHAIN_DISPATCHES.incrementAndGet();
        if (gate.type() == KAITensorType.Q4_K) PREFILL_MIXED_FFN_CHAIN_Q4_PROJECTIONS.incrementAndGet();
        if (up.type() == KAITensorType.Q4_K) PREFILL_MIXED_FFN_CHAIN_Q4_PROJECTIONS.incrementAndGet();
        if (down.type() == KAITensorType.Q4_K) PREFILL_MIXED_FFN_CHAIN_Q4_PROJECTIONS.incrementAndGet();
        if (gate.type() == KAITensorType.Q6_K) PREFILL_MIXED_FFN_CHAIN_Q6_PROJECTIONS.incrementAndGet();
        if (up.type() == KAITensorType.Q6_K) PREFILL_MIXED_FFN_CHAIN_Q6_PROJECTIONS.incrementAndGet();
        if (down.type() == KAITensorType.Q6_K) PREFILL_MIXED_FFN_CHAIN_Q6_PROJECTIONS.incrementAndGet();
        PREFILL_MIXED_FFN_CHAIN_TOTAL_NANOS.addAndGet(elapsed);
        PREFILL_MIXED_FFN_CHAIN_AVOIDED_D2H_BYTES.addAndGet((long)batch*ffn*Float.BYTES*2L);
        PREFILL_MIXED_FFN_CHAIN_AVOIDED_H2D_BYTES.addAndGet((long)batch*(embed+ffn)*Float.BYTES);
        System.setProperty("kai.cuda.prefill.mixedFfnChain.reuse.effective",Integer.toString(reuse));

        long q2Ns=(elapsed*2L)/3L,q3Ns=elapsed-q2Ns,gateNs=q2Ns/2L,upNs=q2Ns-gateNs;
        return new KAIPrefillMetrics(
                3,3,(long)batch*3L,
                0,0,2,1,0,0,
                elapsed,0,0,q2Ns,q3Ns,
                0,0,1,1,0,1,
                0,0,gateNs,upNs,0,q3Ns);
    }

    private KAIPrefillMetrics executePrefillQ4FfnChainLocked(
            KAILlamaWeightMatrix gate,KAILlamaWeightMatrix up,KAILlamaWeightMatrix down,
            float[][] vectors,float[][] downOutput){
        synchronized(this){
            if(closed)throw new IllegalStateException("CUDA K-quant runtime closed");
            int batch=vectors.length,embed=gate.cols(),ffn=gate.rows();
            for(int b=0;b<batch;b++)if(vectors[b]==null||vectors[b].length!=embed||downOutput[b]==null||downOutput[b].length!=embed)return null;
            MixedFfnBatchWorkspace ws=ensureMixedFfnBatchWorkspace(embed,ffn,batch);
            PhoenixCudaBuffer gw=ensureResident(gate),uw=ensureResident(up),dw=ensureResident(down);
            long inRowBytes=(long)embed*Float.BYTES,outRowBytes=inRowBytes;
            for(int b=0;b<batch;b++)ws.hostInput.asSlice((long)b*inRowBytes,inRowBytes).copyFrom(MemorySegment.ofArray(vectors[b]));
            int tile=Integer.getInteger("kai.cuda.prefill.q4.ffnGroup.reuse",8)>=8?8:4;
            long totalStart=System.nanoTime();
            cuda.copyFromHost(ws.hostInput,Math.multiplyExact(batch,embed),ws.input);
            if(tile==8){
                cuda.launchQ4KBatchNReuse8NoSync(gw,ffn,embed,batch,ws.input,ws.gate);
                cuda.launchQ4KBatchNReuse8NoSync(uw,ffn,embed,batch,ws.input,ws.up);
            }else{
                cuda.launchQ4KBatchNReuse4NoSync(gw,ffn,embed,batch,ws.input,ws.gate);
                cuda.launchQ4KBatchNReuse4NoSync(uw,ffn,embed,batch,ws.input,ws.up);
            }
            ensurePostAttentionPrimitives().siluMulNoSyncHot(ws.gate,ws.up,ws.activated,Math.multiplyExact(batch,ffn));
            if(tile==8)cuda.launchQ4KBatchNReuse8NoSync(dw,embed,ffn,batch,ws.activated,ws.down);
            else cuda.launchQ4KBatchNReuse4NoSync(dw,embed,ffn,batch,ws.activated,ws.down);
            cuda.synchronizeDefaultStream("q4-ffn-batch-group");
            cuda.downloadToHost(ws.down,Math.multiplyExact(batch,embed),ws.hostDown);
            for(int b=0;b<batch;b++)MemorySegment.ofArray(downOutput[b]).copyFrom(ws.hostDown.asSlice((long)b*outRowBytes,outRowBytes));
            String certKey="kai.cuda.prefill.q4.ffnGroup."+embed+"x"+ffn+".certified";
            if ("false".equals(System.getProperty(certKey))) {
                PREFILL_Q4_FFN_GROUP_FALLBACKS.incrementAndGet();
                return null;
            }
            if(System.getProperty(certKey)==null){
                int cb=Math.min(2,batch),cr=Math.min(16,embed);
                float[][] sample=new float[cb][];for(int b=0;b<cb;b++)sample[b]=vectors[b];
                float[][] rg=new float[cb][ffn],ru=new float[cb][ffn],act=new float[cb][ffn],rd=new float[cb][embed];
                gate.q4KCpuBatchForCudaProbe(sample,rg);up.q4KCpuBatchForCudaProbe(sample,ru);
                for(int b=0;b<cb;b++)for(int i=0;i<ffn;i++){float x=rg[b][i];act[b][i]=(float)(x/(1.0+Math.exp(-x))*ru[b][i]);}
                down.q4KCpuBatchForCudaProbe(act,rd);
                double ma=0,mr=0;for(int b=0;b<cb;b++)for(int r=0;r<cr;r++){double d=Math.abs((double)downOutput[b][r]-rd[b][r]);ma=Math.max(ma,d);mr=Math.max(mr,d/(Math.abs(rd[b][r])+1e-5));}
                boolean ok=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=2e-2||mr<=5e-3);
                System.setProperty(certKey,Boolean.toString(ok));
                System.out.printf(Locale.ROOT,"[KAI-CUDA-PREFILL-Q4-FFN-GROUP-CERT] geometry=%dx%d batch=%d reuse=%d maxAbs=%.9g maxRel=%.9g RESULT=%s stableBaseline=V6.32.0%n",embed,ffn,batch,tile,ma,mr,ok?"PASS":"REJECT");
                if(!ok){PREFILL_Q4_FFN_GROUP_FALLBACKS.incrementAndGet();return null;}
            }
            long total=System.nanoTime()-totalStart;PREFILL_Q4_FFN_GROUP_TOTAL_NANOS.addAndGet(total);PREFILL_Q4_FFN_GROUP_DISPATCHES.incrementAndGet();
            System.setProperty("kai.cuda.prefill.q4.ffnGroup.active","true");
            return new KAIPrefillMetrics(3,3,Math.multiplyExact(3L,batch),3,0,0,0,0,0,total,total,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
        }
    }

    private ResidentPrefillQkv executePrefillQ4QkvBatchNResidentLocked(
            KAILlamaWeightMatrix q, KAILlamaWeightMatrix k, KAILlamaWeightMatrix v,
            float[][] vectors) {
        synchronized (this) {
            if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
            int batch = vectors.length, cols = q.cols();
            for (int b=0;b<batch;b++) if (vectors[b] == null || vectors[b].length != cols) return null;
            PhoenixCudaBuffer rq=ensureResident(q), rk=ensureResident(k), rv=ensureResident(v);
            PrefillQkvBatchWorkspace ws=ensurePrefillQkvBatchWorkspace(q.rows(),k.rows(),v.rows(),cols,batch);
            int inputElements=Math.multiplyExact(batch,cols);
            long rowBytes=Math.multiplyExact((long)cols,Float.BYTES);
            for(int b=0;b<batch;b++) ws.hostInput.asSlice((long)b*rowBytes,rowBytes).copyFrom(MemorySegment.ofArray(vectors[b]));
            long totalStart=System.nanoTime(), stage=totalStart;
            cuda.copyFromHost(ws.hostInput,inputElements,ws.input);
            long h2d=System.nanoTime()-stage; PREFILL_Q4_QKV_RESIDENT_H2D_NANOS.addAndGet(h2d);
            int tile=Integer.getInteger("kai.cuda.prefill.q4.qkvGroup.reuse",8)>=8?8:4;
            stage=System.nanoTime();
            if(tile==8){
                cuda.launchQ4KBatchNReuse8NoSync(rq,q.rows(),cols,batch,ws.input,ws.q);
                cuda.launchQ4KBatchNReuse8NoSync(rk,k.rows(),cols,batch,ws.input,ws.k);
            }else{
                cuda.launchQ4KBatchNReuse4NoSync(rq,q.rows(),cols,batch,ws.input,ws.q);
                cuda.launchQ4KBatchNReuse4NoSync(rk,k.rows(),cols,batch,ws.input,ws.k);
            }
            long q4LaunchNanos=System.nanoTime()-stage;
            long q6LaunchNanos=0L;
            if(v.type()==KAITensorType.Q6_K) {
                long q6Started=System.nanoTime();
                cuda.launchQ6KBatchNReuse4NoSync(rv,v.rows(),cols,batch,ws.input,ws.v);
                q6LaunchNanos=System.nanoTime()-q6Started;
                PREFILL_QKV_RESIDENT_Q4Q4Q6_DISPATCHES.incrementAndGet();
            } else {
                long q4vStarted=System.nanoTime();
                if(tile==8) cuda.launchQ4KBatchNReuse8NoSync(rv,v.rows(),cols,batch,ws.input,ws.v);
                else cuda.launchQ4KBatchNReuse4NoSync(rv,v.rows(),cols,batch,ws.input,ws.v);
                q4LaunchNanos+=System.nanoTime()-q4vStarted;
                PREFILL_QKV_RESIDENT_Q4Q4Q4_DISPATCHES.incrementAndGet();
            }
            long enqueue=q4LaunchNanos+q6LaunchNanos; PREFILL_Q4_QKV_RESIDENT_ENQUEUE_NANOS.addAndGet(enqueue);
            long avoided=(long)batch*(q.rows()+k.rows()+v.rows())*Float.BYTES;
            PREFILL_Q4_QKV_RESIDENT_AVOIDED_D2H_BYTES.addAndGet(avoided);
            PREFILL_Q4_QKV_RESIDENT_AVOIDED_FENCES.incrementAndGet();
            PREFILL_Q4_QKV_RESIDENT_DISPATCHES.incrementAndGet();
            long hostNanos=System.nanoTime()-totalStart;
            long q4Count=v.type()==KAITensorType.Q6_K?2:3;
            long q6Count=v.type()==KAITensorType.Q6_K?1:0;
            KAIPrefillMetrics metrics=new KAIPrefillMetrics(3,3,Math.multiplyExact(3L,batch),q4Count,q6Count,0,0,0,0,
                    hostNanos,q4LaunchNanos,q6LaunchNanos,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
            System.setProperty("kai.cuda.prefill.q4.qkvResident.active","true");
            System.setProperty("kai.cuda.prefill.q4.qkvResident.lastRoute", v.type()==KAITensorType.Q6_K ? "Q4_Q4_Q6" : "Q4_Q4_Q4");
            return new ResidentPrefillQkv(ws.q,ws.k,ws.v,batch,q.rows(),k.rows(),v.rows(),cols,metrics);
        }
    }


    private void beginPrefillResidentChainLocked(float[][] stackedInputs,int batch,int hidden,int deepstackLayers){
        synchronized(this){
            if(currentPrefillLayerActivation!=null)currentPrefillLayerActivation.valid=false;
            currentPrefillLayerActivation=null;
            if(prefillDeepstackPlanes!=null){try{prefillDeepstackPlanes.close();}catch(Throwable ignored){}prefillDeepstackPlanes=null;}
            prefillDeepstackBatch=batch;prefillDeepstackHidden=hidden;prefillDeepstackLayers=Math.max(0,deepstackLayers);
            if(deepstackLayers<=0||stackedInputs==null)return;
            int planeElems=Math.multiplyExact(batch,hidden),total=Math.multiplyExact(planeElems,deepstackLayers);
            float[] flat=new float[total];
            for(int l=0;l<deepstackLayers;l++)for(int b=0;b<batch;b++){
                int off=Math.multiplyExact(l+1,hidden);
                if(stackedInputs[b]==null||stackedInputs[b].length<off+hidden)throw new IllegalArgumentException("DeepStack prefill plane mismatch");
                System.arraycopy(stackedInputs[b],off,flat,l*planeElems+b*hidden,hidden);
            }
            prefillDeepstackPlanes=cuda.upload(flat);PREFILL_DEEPSTACK_UPLOAD_BYTES.addAndGet((long)total*Float.BYTES);
        }
    }

    private boolean applyPrefillDeepstackPlaneLocked(int layer){
        synchronized(this){
            ResidentPrefillLayerActivation a=currentPrefillLayerActivation;
            if(a==null||!a.valid||prefillDeepstackPlanes==null||layer<0||layer>=prefillDeepstackLayers
                    ||a.batch!=prefillDeepstackBatch||a.hidden!=prefillDeepstackHidden)return false;
            int elems=Math.multiplyExact(a.batch,a.hidden);long bytes=(long)elems*Float.BYTES;
            try(PhoenixCudaBuffer plane=cuda.aliasExternal(prefillDeepstackPlanes.deviceAddress()+(long)layer*bytes,bytes)){
                ensurePostAttentionPrimitives().residualNoSyncHot(a.device,plane,a.device,elems);
            }
            PREFILL_DEEPSTACK_GPU_ADDS.incrementAndGet();return true;
        }
    }

    /**
     * v6.54.60: recover from the SAME workspace which owns the resident
     * activation. Never ask ensurePrefillLayerWorkspace(batch, hidden, hidden):
     * the FFN width is normally different from hidden and that request would
     * close/free the live ws.output before its D2H copy (use-after-close).
     * All output rows are validated before the device transfer.
     */
    private boolean materializeCurrentPrefillLayerLocked(float[][] output){
        synchronized(this){
            ResidentPrefillLayerActivation a=currentPrefillLayerActivation;
            if(a==null||!a.valid)throw new IllegalStateException("NO_ACTIVE_PREFILL_ACTIVATION");
            PrefillLayerWorkspace ws=prefillLayerWorkspace;
            if(ws==null||ws.output!=a.device||ws.batch!=a.batch||ws.hidden!=a.hidden)
                throw new IllegalStateException("PREFILL_ACTIVATION_WORKSPACE_OWNERSHIP_MISMATCH");
            KAIPrefillResidentLifetimePolicy.requireOutputRows(output,a.batch,a.hidden);
            int elems=Math.multiplyExact(a.batch,a.hidden);
            long bytes=Math.multiplyExact((long)elems,Float.BYTES);
            if(ws.hostOutput.byteSize()<bytes)
                throw new IllegalStateException("PREFILL_HOST_OUTPUT_BUFFER_UNDERSIZED");
            // downloadToHost synchronizes this transfer on the production CUDA
            // context; the output remains owned by the live workspace.
            cuda.downloadToHost(a.device,elems,ws.hostOutput);
            long rowBytes=Math.multiplyExact((long)a.hidden,Float.BYTES);
            for(int b=0;b<a.batch;b++)
                MemorySegment.ofArray(output[b]).copyFrom(ws.hostOutput.asSlice((long)b*rowBytes,rowBytes));
            System.out.println("[KAI-CUDA-PREFILL-RECOVERY] status=RECOVERED layer="+a.layer
                    +" generation="+a.generation+" batch="+a.batch+" hidden="+a.hidden
                    +" bytes="+bytes+" source=LIVE_WORKSPACE_OUTPUT transfer=D2H");
            return true;
        }
    }

    private ResidentPrefillQkv executePrefillQkvBatchNResidentLayerInputLocked(
            KAILlamaTransformerBlockWeights w,float[][] hostInputs){
        synchronized(this){
            KAILlamaWeightMatrix q=w.query(),k=w.key(),v=w.value();int batch=hostInputs.length,cols=w.embeddingSize();
            if(q.cols()!=cols||k.cols()!=cols||v.cols()!=cols)return null;
            PrefillQkvBatchWorkspace ws=ensurePrefillQkvBatchWorkspace(q.rows(),k.rows(),v.rows(),cols,batch);
            ResidentPrefillLayerActivation source=currentPrefillLayerActivation;PhoenixCudaBuffer raw;long h2d=0L;long started=System.nanoTime();
            if(source!=null&&source.valid&&source.batch==batch&&source.hidden==cols&&source.layer==w.layer()-1){raw=source.device;PREFILL_LAYER_HANDOFFS.incrementAndGet();PREFILL_LAYER_AVOIDED_H2D_BYTES.addAndGet((long)batch*cols*Float.BYTES);}
            else{long rowBytes=(long)cols*Float.BYTES;for(int b=0;b<batch;b++){if(hostInputs[b]==null||hostInputs[b].length!=cols)return null;ws.hostInput.asSlice((long)b*rowBytes,rowBytes).copyFrom(MemorySegment.ofArray(hostInputs[b]));}
                long t=System.nanoTime();cuda.copyFromHost(ws.hostInput,Math.multiplyExact(batch,cols),ws.input);h2d=System.nanoTime()-t;PREFILL_Q4_QKV_RESIDENT_H2D_NANOS.addAndGet(h2d);raw=ws.input;}
            PhoenixCudaBuffer normWeight=ensurePostAttentionNormWeight(w.attentionNormInternal());ensurePostAttentionPrimitives().rmsNormRowsNoSyncHot(raw,normWeight,ws.input,batch,cols,w.rmsEpsilon());
            PhoenixCudaBuffer rq=ensureResident(q),rk=ensureResident(k),rv=ensureResident(v);long launchStart=System.nanoTime();
            launchPrefillBatchNNoSync(q,rq,q.rows(),cols,batch,ws.input,ws.q);launchPrefillBatchNNoSync(k,rk,k.rows(),cols,batch,ws.input,ws.k);launchPrefillBatchNNoSync(v,rv,v.rows(),cols,batch,ws.input,ws.v);
            PREFILL_Q4_QKV_RESIDENT_ENQUEUE_NANOS.addAndGet(System.nanoTime()-launchStart);PREFILL_Q4_QKV_RESIDENT_DISPATCHES.incrementAndGet();PREFILL_QKV_GENERIC_RESIDENT_DISPATCHES.incrementAndGet();PREFILL_Q4_QKV_RESIDENT_AVOIDED_FENCES.incrementAndGet();
            long d2h=(long)batch*(q.rows()+k.rows()+v.rows())*Float.BYTES;PREFILL_Q4_QKV_RESIDENT_AVOIDED_D2H_BYTES.addAndGet(d2h);
            long q4=(q.type()==KAITensorType.Q4_K?1:0)+(k.type()==KAITensorType.Q4_K?1:0)+(v.type()==KAITensorType.Q4_K?1:0),q6=3-q4,ns=System.nanoTime()-started;
            return new ResidentPrefillQkv(ws.q,ws.k,ws.v,batch,q.rows(),k.rows(),v.rows(),cols,new KAIPrefillMetrics(3,3,3L*batch,q4,q6,0,0,0,0,ns,ns,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0));
        }
    }

    private PrefillResidentLayerResult executePrefillLayerResidentBatchLocked(
            KAILlamaTransformerBlockWeights w,KAICudaAttentionGqaRuntime.ResidentPrefillAttention attention,
            float[][] hostInput,float[][] hostOutput,boolean materializeOutput){
        synchronized(this){
            int batch=attention.batch,hidden=w.embeddingSize(),ffn=w.ffnGate().rows();
            if(attention.rows!=hidden)return null;
            PrefillLayerWorkspace ws=ensurePrefillLayerWorkspace(batch,hidden,ffn);PhoenixCudaF32Primitives prim=ensurePostAttentionPrimitives();
            ResidentPrefillLayerActivation previous=currentPrefillLayerActivation;
            PhoenixCudaBuffer source;long totalStart=System.nanoTime(),stage=totalStart,h2d=0L;
            if(previous!=null&&previous.valid&&previous.batch==batch&&previous.hidden==hidden&&previous.layer==w.layer()-1)source=previous.device;
            else{
                long rowBytes=(long)hidden*Float.BYTES;for(int b=0;b<batch;b++){if(hostInput[b]==null||hostInput[b].length!=hidden)return null;ws.hostInput.asSlice((long)b*rowBytes,rowBytes).copyFrom(MemorySegment.ofArray(hostInput[b]));}
                cuda.copyFromHost(ws.hostInput,Math.multiplyExact(batch,hidden),ws.input);h2d=System.nanoTime()-stage;PREFILL_LAYER_RESIDENT_H2D_NANOS.addAndGet(h2d);source=ws.input;
            }
            long attentionBytes=(long)batch*hidden*Float.BYTES;
            try(PhoenixCudaBuffer attentionSource=cuda.aliasExternal(attention.deviceAddress,attentionBytes)){
                PhoenixCudaBuffer ow=ensureResident(w.attentionOutput());stage=System.nanoTime();launchPrefillBatchNNoSync(w.attentionOutput(),ow,hidden,hidden,batch,attentionSource,ws.attnO);
                PREFILL_LAYER_RESIDENT_ATTN_O_NANOS.addAndGet(System.nanoTime()-stage);
            }
            int hiddenElems=Math.multiplyExact(batch,hidden),ffnElems=Math.multiplyExact(batch,ffn);
            prim.residualNoSyncHot(source,ws.attnO,ws.residual,hiddenElems);
            PhoenixCudaBuffer normWeight=ensurePostAttentionNormWeight(w.ffnNormInternal());stage=System.nanoTime();
            prim.rmsNormRowsNoSyncHot(ws.residual,normWeight,ws.norm,batch,hidden,w.rmsEpsilon());PREFILL_LAYER_RESIDENT_NORM_NANOS.addAndGet(System.nanoTime()-stage);
            stage=System.nanoTime();PhoenixCudaBuffer gw=ensureResident(w.ffnGate()),uw=ensureResident(w.ffnUp()),dw=ensureResident(w.ffnDown());
            launchPrefillBatchNNoSync(w.ffnGate(),gw,ffn,hidden,batch,ws.norm,ws.gate);launchPrefillBatchNNoSync(w.ffnUp(),uw,ffn,hidden,batch,ws.norm,ws.up);
            prim.siluMulNoSyncHot(ws.gate,ws.up,ws.activated,ffnElems);launchPrefillBatchNNoSync(w.ffnDown(),dw,hidden,ffn,batch,ws.activated,ws.down);
            prim.residualNoSyncHot(ws.residual,ws.down,ws.output,hiddenElems);PREFILL_LAYER_RESIDENT_FFN_NANOS.addAndGet(System.nanoTime()-stage);

            boolean needsGate=!Boolean.getBoolean("kai.cuda.prefill.layerResident.certified");
            if(needsGate){
                float[] gpu=new float[hidden];try(PhoenixCudaBuffer row=cuda.aliasExternal(ws.output.deviceAddress(),(long)hidden*Float.BYTES)){cuda.downloadInto(row,gpu);}
                float[] attention0=KAICudaAttentionGqaRuntime.materializeResidentPrefillAttentionRow(attention,0);if(attention0==null)return null;
                float[][] aIn={attention0},oRef={new float[hidden]};cpuBatchForCudaProbe(w.attentionOutput(),aIn,oRef);
                float[] residual=new float[hidden];for(int i=0;i<hidden;i++)residual[i]=hostInput[0][i]+oRef[0][i];float[] norm=new float[hidden];rmsNormReference(residual,w.ffnNormInternal(),w.rmsEpsilon(),norm);
                float[][] nIn={norm},g={new float[ffn]},u={new float[ffn]};cpuBatchForCudaProbe(w.ffnGate(),nIn,g);cpuBatchForCudaProbe(w.ffnUp(),nIn,u);
                float[][] act={new float[ffn]};for(int i=0;i<ffn;i++){float x=g[0][i];act[0][i]=(float)(x/(1.0+Math.exp(-x))*u[0][i]);}
                float[][] d={new float[hidden]};cpuBatchForCudaProbe(w.ffnDown(),act,d);float[] expected=new float[hidden];for(int i=0;i<hidden;i++)expected[i]=residual[i]+d[0][i];
                double ma=maxAbs(expected,gpu),mr=maxRel(expected,gpu);boolean pass=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=3e-3||mr<=5e-3);
                boolean selected=pass&&Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.layerResident.promote","true"));
                System.setProperty("kai.cuda.prefill.layerResident.certified",Boolean.toString(pass));System.setProperty("kai.cuda.prefill.layerResident.selected",Boolean.toString(selected));
                if(pass)PREFILL_LAYER_RESIDENT_CERTIFICATIONS.incrementAndGet();else PREFILL_LAYER_RESIDENT_REJECTIONS.incrementAndGet();
                System.out.printf(Locale.ROOT,"[KAI-CUDA-PREFILL-LAYER-RESIDENT-CERT] layer=%d batch=%d maxAbs=%.9g maxRel=%.9g RESULT=%s selected=%s stableBaseline=V6.32.0%n",w.layer(),batch,ma,mr,pass?"PASS":"REJECT",selected);
                if(!selected){if(!pass)System.setProperty("kai.cuda.prefill.layerResident.disabled","true");return null;}
            }
            boolean hostValid=false;if(materializeOutput){stage=System.nanoTime();cuda.downloadToHost(ws.output,hiddenElems,ws.hostOutput);long d2h=System.nanoTime()-stage;PREFILL_LAYER_RESIDENT_D2H_NANOS.addAndGet(d2h);long rowBytes=(long)hidden*Float.BYTES;for(int b=0;b<batch;b++){if(hostOutput[b]==null||hostOutput[b].length!=hidden)return null;MemorySegment.ofArray(hostOutput[b]).copyFrom(ws.hostOutput.asSlice((long)b*rowBytes,rowBytes));}hostValid=true;}else PREFILL_LAYER_AVOIDED_D2H_BYTES.addAndGet((long)hiddenElems*Float.BYTES);
            if(previous!=null)previous.valid=false;ResidentPrefillLayerActivation activation=new ResidentPrefillLayerActivation(ws.output,batch,hidden,w.layer(),++prefillLayerGeneration);currentPrefillLayerActivation=activation;
            long total=System.nanoTime()-totalStart;PREFILL_LAYER_RESIDENT_TOTAL_NANOS.addAndGet(total);PREFILL_LAYER_RESIDENT_DISPATCHES.incrementAndGet();System.setProperty("kai.cuda.prefill.layerResident.active","true");
            return new PrefillResidentLayerResult(activation,new KAIPrefillMetrics(4,4,4L*batch,
                    (w.attentionOutput().type()==KAITensorType.Q4_K?1:0)+(w.ffnGate().type()==KAITensorType.Q4_K?1:0)+(w.ffnUp().type()==KAITensorType.Q4_K?1:0)+(w.ffnDown().type()==KAITensorType.Q4_K?1:0),
                    (w.attentionOutput().type()==KAITensorType.Q6_K?1:0)+(w.ffnGate().type()==KAITensorType.Q6_K?1:0)+(w.ffnUp().type()==KAITensorType.Q6_K?1:0)+(w.ffnDown().type()==KAITensorType.Q6_K?1:0),0,0,0,0,total,total,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0),hostValid);
        }
    }

    private void launchPrefillBatchNNoSync(KAILlamaWeightMatrix m,PhoenixCudaBuffer weight,int rows,int cols,int batch,PhoenixCudaBuffer input,PhoenixCudaBuffer output){
        if(m.type()==KAITensorType.Q4_K){int tile=KAICudaQ4KPrefillBatchNProbe.selectedTile(rows,cols);if(tile==8)cuda.launchQ4KBatchNReuse8NoSync(weight,rows,cols,batch,input,output);else cuda.launchQ4KBatchNReuse4NoSync(weight,rows,cols,batch,input,output);}
        else if(m.type()==KAITensorType.Q6_K)cuda.launchQ6KBatchNReuse4NoSync(weight,rows,cols,batch,input,output);else throw new IllegalArgumentException("unsupported prefill resident quant "+m.type());
    }

    private static void cpuBatchForCudaProbe(KAILlamaWeightMatrix m,float[][] in,float[][] out){
        if(m.type()==KAITensorType.Q4_K)m.q4KCpuBatchForCudaProbe(in,out);else if(m.type()==KAITensorType.Q6_K)m.q6KCpuBatchForCudaProbe(in,out);else throw new IllegalArgumentException("unsupported CPU cert quant "+m.type());
    }

    private KAIPrefillMetrics executePrefillAttentionOutputResidentBatchLocked(
            KAILlamaWeightMatrix matrix, KAICudaAttentionGqaRuntime.ResidentPrefillAttention attention,
            float[][] output) {
        synchronized(this){
            if(closed)throw new IllegalStateException("CUDA K-quant runtime closed");
            int batch=attention.batch, rows=matrix.rows(), cols=matrix.cols();
            for(int b=0;b<batch;b++)if(output[b]==null||output[b].length!=rows)return null;
            PhoenixCudaBuffer resident=ensureResident(matrix);
            PrefillBatchWorkspace ws=ensurePrefillBatchWorkspace(rows,cols,batch);
            long sourceBytes=Math.multiplyExact(Math.multiplyExact((long)batch,cols),Float.BYTES);
            long totalStart=System.nanoTime();
            try(PhoenixCudaBuffer source=cuda.aliasExternal(attention.deviceAddress,sourceBytes)){
                long stage=System.nanoTime();
                if(matrix.type()==KAITensorType.Q4_K){
                    int tile=KAICudaQ4KPrefillBatchNProbe.selectedTile(rows,cols);
                    if(tile==8)cuda.launchQ4KBatchNReuse8NoSync(resident,rows,cols,batch,source,ws.output);
                    else cuda.launchQ4KBatchNReuse4NoSync(resident,rows,cols,batch,source,ws.output);
                }else{
                    cuda.launchQ6KBatchNReuse4NoSync(resident,rows,cols,batch,source,ws.output);
                }
                PREFILL_ATTN_O_RESIDENT_ENQUEUE_NANOS.addAndGet(System.nanoTime()-stage);
                stage=System.nanoTime();
                cuda.downloadToHost(ws.output,Math.multiplyExact(batch,rows),ws.hostOutput);
                PREFILL_ATTN_O_RESIDENT_D2H_NANOS.addAndGet(System.nanoTime()-stage);
            }
            long rowBytes=(long)rows*Float.BYTES;
            for(int b=0;b<batch;b++)MemorySegment.ofArray(output[b]).copyFrom(ws.hostOutput.asSlice((long)b*rowBytes,rowBytes));
            if(!Boolean.getBoolean("kai.cuda.prefill.attnO.resident.certified")){
                float[] input0=KAICudaAttentionGqaRuntime.materializeResidentPrefillAttentionRow(attention,0);
                if(input0==null){PREFILL_ATTN_O_RESIDENT_REJECTIONS.incrementAndGet();return null;}
                float[][] sample={input0};float[][] reference={new float[rows]};
                if(matrix.type()==KAITensorType.Q4_K)matrix.q4KCpuBatchForCudaProbe(sample,reference);
                else matrix.q6KCpuBatchForCudaProbe(sample,reference);
                double maxAbs=0.0,maxRel=0.0;int check=Math.min(32,rows);
                for(int r=0;r<check;r++){double d=Math.abs((double)output[0][r]-reference[0][r]);maxAbs=Math.max(maxAbs,d);maxRel=Math.max(maxRel,d/(Math.abs(reference[0][r])+1e-5));}
                boolean pass=Double.isFinite(maxAbs)&&Double.isFinite(maxRel)&&(maxAbs<=2e-2||maxRel<=5e-3);
                boolean selected=pass&&Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.attnO.resident.promote","true"));
                System.setProperty("kai.cuda.prefill.attnO.resident.certified",Boolean.toString(pass));
                System.setProperty("kai.cuda.prefill.attnO.resident.selected",Boolean.toString(selected));
                if(pass)PREFILL_ATTN_O_RESIDENT_CERTIFICATIONS.incrementAndGet();else PREFILL_ATTN_O_RESIDENT_REJECTIONS.incrementAndGet();
                System.out.printf(Locale.ROOT,"[KAI-CUDA-PREFILL-ATTN-O-RESIDENT-CERT] tensor=%s batch=%d quant=%s maxAbs=%.9g maxRel=%.9g RESULT=%s selected=%s stableBaseline=V6.32.0%n",
                        matrix.name(),batch,matrix.type(),maxAbs,maxRel,pass?"PASS":"REJECT",selected);
                if(!selected){if(!pass)System.setProperty("kai.cuda.prefill.attnO.resident.disabled","true");return null;}
            }
            PREFILL_ATTN_O_RESIDENT_DISPATCHES.incrementAndGet();
            PREFILL_ATTN_O_RESIDENT_AVOIDED_H2D_BYTES.addAndGet(sourceBytes);
            PREFILL_ATTN_O_RESIDENT_AVOIDED_ATTN_D2H_BYTES.addAndGet(sourceBytes);
            long elapsed=System.nanoTime()-totalStart;
            System.setProperty("kai.cuda.prefill.attnO.resident.active","true");
            return new KAIPrefillMetrics(1,1,batch,matrix.type()==KAITensorType.Q4_K?1:0,matrix.type()==KAITensorType.Q6_K?1:0,0,0,0,0,
                    elapsed,elapsed,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
        }
    }

    private KAIPrefillMetrics executePrefillQ4QkvBatchNLocked(
            KAILlamaWeightMatrix q, KAILlamaWeightMatrix k, KAILlamaWeightMatrix v,
            float[][] vectors, float[][] qOut, float[][] kOut, float[][] vOut) {
        synchronized (this) {
            if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
            int batch = vectors.length;
            int cols = q.cols();
            for (int b = 0; b < batch; b++) {
                if (vectors[b] == null || vectors[b].length != cols
                        || qOut[b] == null || qOut[b].length != q.rows()
                        || kOut[b] == null || kOut[b].length != k.rows()
                        || vOut[b] == null || vOut[b].length != v.rows()) return null;
            }
            PhoenixCudaBuffer rq = ensureResident(q), rk = ensureResident(k), rv = ensureResident(v);
            PrefillQkvBatchWorkspace ws = ensurePrefillQkvBatchWorkspace(
                    q.rows(), k.rows(), v.rows(), cols, batch);
            int inputElements = Math.multiplyExact(batch, cols);
            long inputRowBytes = Math.multiplyExact((long) cols, Float.BYTES);
            for (int b = 0; b < batch; b++) {
                ws.hostInput.asSlice((long)b * inputRowBytes, inputRowBytes)
                        .copyFrom(MemorySegment.ofArray(vectors[b]));
            }

            long totalStart = System.nanoTime();
            long stage = totalStart;
            cuda.copyFromHost(ws.hostInput, inputElements, ws.input);
            long h2d = System.nanoTime() - stage;
            PREFILL_Q4_QKV_GROUP_H2D_NANOS.addAndGet(h2d);

            int tile = Integer.getInteger("kai.cuda.prefill.q4.qkvGroup.reuse", 8) >= 8 ? 8 : 4;
            stage = System.nanoTime();
            if (tile == 8) {
                cuda.launchQ4KBatchNReuse8NoSync(rq, q.rows(), cols, batch, ws.input, ws.q);
                cuda.launchQ4KBatchNReuse8NoSync(rk, k.rows(), cols, batch, ws.input, ws.k);
                cuda.launchQ4KBatchNReuse8NoSync(rv, v.rows(), cols, batch, ws.input, ws.v);
            } else {
                cuda.launchQ4KBatchNReuse4NoSync(rq, q.rows(), cols, batch, ws.input, ws.q);
                cuda.launchQ4KBatchNReuse4NoSync(rk, k.rows(), cols, batch, ws.input, ws.k);
                cuda.launchQ4KBatchNReuse4NoSync(rv, v.rows(), cols, batch, ws.input, ws.v);
            }
            cuda.synchronizeDefaultStream("q4-qkv-batch-group");
            long kernel = System.nanoTime() - stage;
            PREFILL_Q4_QKV_GROUP_KERNEL_NANOS.addAndGet(kernel);

            stage = System.nanoTime();
            cuda.downloadToHost(ws.q, Math.multiplyExact(batch, q.rows()), ws.hostQ);
            cuda.downloadToHost(ws.k, Math.multiplyExact(batch, k.rows()), ws.hostK);
            cuda.downloadToHost(ws.v, Math.multiplyExact(batch, v.rows()), ws.hostV);
            long d2h = System.nanoTime() - stage;
            PREFILL_Q4_QKV_GROUP_D2H_NANOS.addAndGet(d2h);

            scatterPrefill(ws.hostQ, qOut, q.rows());
            scatterPrefill(ws.hostK, kOut, k.rows());
            scatterPrefill(ws.hostV, vOut, v.rows());

            String certKey = "kai.cuda.prefill.q4.qkvGroup."
                    + q.rows() + "x" + k.rows() + "x" + v.rows() + "x" + cols + ".certified";
            if ("false".equals(System.getProperty(certKey))) {
                PREFILL_Q4_QKV_GROUP_FALLBACKS.incrementAndGet();
                return null;
            }
            if (System.getProperty(certKey) == null) {
                int checkB = Math.min(2, batch);
                int checkQ = Math.min(16, q.rows()), checkK = Math.min(16, k.rows()), checkV = Math.min(16, v.rows());
                float[][] sample = new float[checkB][];
                for (int b = 0; b < checkB; b++) sample[b] = vectors[b];
                float[][] qr = new float[checkB][q.rows()], kr = new float[checkB][k.rows()], vr = new float[checkB][v.rows()];
                q.q4KCpuBatchForCudaProbe(sample, qr); k.q4KCpuBatchForCudaProbe(sample, kr); v.q4KCpuBatchForCudaProbe(sample, vr);
                double ma = 0.0, mr = 0.0;
                for (int b=0;b<checkB;b++) {
                    for(int r=0;r<checkQ;r++){double d=Math.abs((double)qOut[b][r]-qr[b][r]);ma=Math.max(ma,d);mr=Math.max(mr,d/(Math.abs(qr[b][r])+1e-5));}
                    for(int r=0;r<checkK;r++){double d=Math.abs((double)kOut[b][r]-kr[b][r]);ma=Math.max(ma,d);mr=Math.max(mr,d/(Math.abs(kr[b][r])+1e-5));}
                    for(int r=0;r<checkV;r++){double d=Math.abs((double)vOut[b][r]-vr[b][r]);ma=Math.max(ma,d);mr=Math.max(mr,d/(Math.abs(vr[b][r])+1e-5));}
                }
                boolean ok = Double.isFinite(ma) && Double.isFinite(mr) && (ma <= 1e-2 || mr <= 3e-3);
                System.setProperty(certKey, Boolean.toString(ok));
                System.setProperty("kai.cuda.prefill.q4.qkvGroup.cert.maxAbs", String.format(Locale.ROOT,"%.9g",ma));
                System.setProperty("kai.cuda.prefill.q4.qkvGroup.cert.maxRel", String.format(Locale.ROOT,"%.9g",mr));
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-PREFILL-Q4-QKV-GROUP-CERT] geometry=%d/%d/%dx%d batch=%d reuse=%d maxAbs=%.9g maxRel=%.9g RESULT=%s stableBaseline=V6.32.0%n",
                        q.rows(),k.rows(),v.rows(),cols,batch,tile,ma,mr,ok?"PASS":"REJECT");
                if (!ok) {
                    PREFILL_Q4_QKV_GROUP_FALLBACKS.incrementAndGet();
                    return null;
                }
            }

            long total = System.nanoTime() - totalStart;
            PREFILL_Q4_QKV_GROUP_TOTAL_NANOS.addAndGet(total);
            PREFILL_Q4_QKV_GROUP_DISPATCHES.incrementAndGet();
            PREFILL_Q4_QKV_GROUP_AVOIDED_FENCES.addAndGet(2);
            PREFILL_Q4_QKV_GROUP_AVOIDED_H2D_BYTES.addAndGet(2L * inputElements * Float.BYTES);
            System.setProperty("kai.cuda.prefill.q4.qkvGroup.active", "true");
            return new KAIPrefillMetrics(
                    3,3,Math.multiplyExact(3L,batch),3,0,0,0,0,0,
                    total,total,0,0,0,
                    0,0,0,0,0,0,0,0,0,0,0,0);
        }
    }


    private record VisionWeightRef(PhoenixCudaBuffer buffer, boolean temporary) { }

    /**
     * Access-order LRU used by both standalone GEMM and the resident block path.
     * A tensor larger than the cache limit is returned as a temporary allocation.
     */
    private VisionWeightRef acquireVisionWeightLocked(float[] values) {
        PhoenixCudaBuffer cached = visionF32Weights.get(values);
        if (cached != null) return new VisionWeightRef(cached,false);
        long weightBytes=Math.multiplyExact((long)values.length,Float.BYTES);
        long cacheMiB=Math.max(0L,Long.getLong("kai.cuda.vision.gemm.cacheMiB",384L));
        long cacheBytes=cacheMiB<<20;
        boolean temporary=cacheBytes<=0L||weightBytes>cacheBytes;
        if(!temporary){
            while(!visionF32Weights.isEmpty()&&visionF32WeightBytes+weightBytes>cacheBytes){
                Iterator<Map.Entry<float[],PhoenixCudaBuffer>> it=visionF32Weights.entrySet().iterator();
                Map.Entry<float[],PhoenixCudaBuffer> eldest=it.next();
                long evictedBytes=Math.multiplyExact((long)eldest.getKey().length,Float.BYTES);
                try{eldest.getValue().close();}catch(Throwable ignored){}
                it.remove();
                visionF32WeightBytes=Math.max(0L,visionF32WeightBytes-evictedBytes);
                VISION_F32_WEIGHT_EVICTIONS.incrementAndGet();
            }
        }
        long started=System.nanoTime();
        PhoenixCudaBuffer uploaded=cuda.upload(values);
        VISION_F32_WEIGHT_UPLOAD_NANOS.addAndGet(System.nanoTime()-started);
        VISION_F32_WEIGHT_UPLOADS.incrementAndGet();
        VISION_F32_WEIGHT_UPLOAD_BYTES.addAndGet(weightBytes);
        if(!temporary){
            visionF32Weights.put(values,uploaded);
            visionF32WeightBytes+=weightBytes;
            VISION_F32_WEIGHT_PEAK_BYTES.accumulateAndGet(visionF32WeightBytes,Math::max);
        }
        publishVisionF32CacheMetrics();
        return new VisionWeightRef(uploaded,temporary);
    }

    private boolean visionWarpSelected(int out,int in){
        String key="kai.cuda.vision.gemm."+out+"x"+in+".kernel";
        return !"SERIAL".equalsIgnoreCase(System.getProperty(key,"WARP"));
    }

    private void launchVisionGemmNoSync(PhoenixCudaBuffer weight,int out,int in,int batch,
            PhoenixCudaBuffer input,PhoenixCudaBuffer output){
        boolean warp=visionWarpSelected(out,in);
        if(warp){
            cuda.matvecF32BatchWarpNoSync(weight,out,in,batch,input,output);
            VISION_F32_GEMM_WARP_DISPATCHES.incrementAndGet();
        }else{
            cuda.matvecF32BatchNoSync(weight,out,in,batch,input,output);
            VISION_F32_GEMM_SERIAL_DISPATCHES.incrementAndGet();
        }
    }

    private float[] executeVisionF32GemmLocked(
            float[] weights, int out, int in, float[] activations, int batch, float[] bias) {
        synchronized (this) {
            if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
            VisionWeightRef wr = acquireVisionWeightLocked(weights);
            PhoenixCudaBuffer w = wr.buffer();
            boolean temporaryWeight = wr.temporary();
            PrefillBatchWorkspace ws = ensurePrefillBatchWorkspace(out, in, batch);
            int inputElements = Math.multiplyExact(batch, in);
            int outputElements = Math.multiplyExact(batch, out);
            long bytes = Math.multiplyExact((long)inputElements, Float.BYTES);
            ws.hostInput.asSlice(0, bytes).copyFrom(MemorySegment.ofArray(activations));

            long totalStart=System.nanoTime(), stage=totalStart;
            cuda.copyFromHost(ws.hostInput,inputElements,ws.input);
            long h2d=System.nanoTime()-stage; VISION_F32_GEMM_H2D_NANOS.addAndGet(h2d);

            String geometryKey="kai.cuda.vision.gemm."+out+"x"+in;
            String certKey=geometryKey+".certified";
            boolean warp=visionWarpSelected(out,in);

            PhoenixCudaEventTimer visionEvent=null;
            try{visionEvent=cuda.newEventTimer();visionEvent.recordStart();}catch(Throwable ignored){visionEvent=null;}
            stage=System.nanoTime();
            if(warp){
                cuda.matvecF32BatchWarp(w,out,in,batch,ws.input,ws.output);
                VISION_F32_GEMM_WARP_DISPATCHES.incrementAndGet();
            }else{
                cuda.matvecF32Batch(w,out,in,batch,ws.input,ws.output);
                VISION_F32_GEMM_SERIAL_DISPATCHES.incrementAndGet();
            }
            long kernel=System.nanoTime()-stage; VISION_F32_GEMM_KERNEL_NANOS.addAndGet(kernel);
            if(visionEvent!=null){
                try{
                    visionEvent.recordStop();
                    float gpuMs=visionEvent.synchronizeAndElapsedMillis();
                    if(Float.isFinite(gpuMs)&&gpuMs>=0f)
                        VISION_F32_GEMM_DEVICE_MICROS.addAndGet(Math.round(gpuMs*1000.0));
                }finally{try{visionEvent.close();}catch(Throwable ignored){}}
            }

            stage=System.nanoTime();
            cuda.downloadToHost(ws.output,outputElements,ws.hostOutput);
            long d2h=System.nanoTime()-stage; VISION_F32_GEMM_D2H_NANOS.addAndGet(d2h);
            float[] result=new float[outputElements];
            MemorySegment.ofArray(result).copyFrom(ws.hostOutput.asSlice(0,(long)outputElements*Float.BYTES));
            if(bias!=null) addVisionBiasHost(result,batch,out,bias);

            if(!Boolean.getBoolean(certKey)){
                double[] err=visionGemmSampleError(result,weights,out,in,activations,batch,bias);
                double ma=err[0],mr=err[1];
                boolean ok=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=2e-3||mr<=4e-3);

                // Warp is an aggressive V6.32.0 candidate. A numerical miss
                // rejects only the warp geometry and immediately retries the
                // V6.32.0 serial kernel instead of disabling vision CUDA.
                if(!ok&&warp){
                    VISION_F32_GEMM_WARP_REJECTIONS.incrementAndGet();
                    System.setProperty(geometryKey+".kernel","SERIAL");
                    long retry=System.nanoTime();
                    cuda.matvecF32Batch(w,out,in,batch,ws.input,ws.output);
                    VISION_F32_GEMM_SERIAL_DISPATCHES.incrementAndGet();
                    VISION_F32_GEMM_KERNEL_NANOS.addAndGet(System.nanoTime()-retry);
                    stage=System.nanoTime();
                    cuda.downloadToHost(ws.output,outputElements,ws.hostOutput);
                    VISION_F32_GEMM_D2H_NANOS.addAndGet(System.nanoTime()-stage);
                    MemorySegment.ofArray(result).copyFrom(ws.hostOutput.asSlice(0,(long)outputElements*Float.BYTES));
                    if(bias!=null)addVisionBiasHost(result,batch,out,bias);
                    err=visionGemmSampleError(result,weights,out,in,activations,batch,bias);
                    ma=err[0];mr=err[1];
                    ok=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=2e-3||mr<=4e-3);
                    warp=false;
                }

                System.setProperty(certKey,Boolean.toString(ok));
                System.setProperty(geometryKey+".kernel",warp?"WARP":"SERIAL");
                System.setProperty("kai.cuda.vision.gemm.cert.maxAbs",String.format(Locale.ROOT,"%.9g",ma));
                System.setProperty("kai.cuda.vision.gemm.cert.maxRel",String.format(Locale.ROOT,"%.9g",mr));
                if(ok)VISION_F32_GEMM_CERTIFICATIONS.incrementAndGet(); else VISION_F32_GEMM_CERT_FAILURES.incrementAndGet();
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-VISION-GEMM-CERT] geometry=%dx%d batch=%d kernel=%s maxAbs=%.9g maxRel=%.9g RESULT=%s stableBaseline=V6.32.0%n",
                        out,in,batch,warp?"WARP":"SERIAL",ma,mr,ok?"PASS":"REJECT");
                if(!ok){
                    VISION_F32_GEMM_FALLBACKS.incrementAndGet();
                    System.setProperty("kai.cuda.vision.gemm.disabled","true");
                    if(temporaryWeight)try{w.close();}catch(Throwable ignored){}
                    return null;
                }
            }

            long total=System.nanoTime()-totalStart;
            VISION_F32_GEMM_TOTAL_NANOS.addAndGet(total);
            VISION_F32_GEMM_DISPATCHES.incrementAndGet();
            if(temporaryWeight)try{w.close();}catch(Throwable ignored){}
            publishVisionF32CacheMetrics();
            System.setProperty("kai.cuda.vision.gemm.active","true");
            return result;
        }
    }

    private static void addVisionBiasHost(float[] result,int batch,int out,float[] bias){
        for(int b=0;b<batch;b++){int base=b*out;for(int r=0;r<out;r++)result[base+r]+=bias[r];}
    }

    private static double[] visionGemmSampleError(float[] result,float[] weights,int out,int in,
            float[] activations,int batch,float[] bias){
        int cb=Math.min(2,batch),cr=Math.min(16,out);
        double ma=0.0,mr=0.0;
        for(int b=0;b<cb;b++){
            int ab=b*in,yb=b*out;
            for(int r=0;r<cr;r++){
                double ref=bias==null?0.0:bias[r];int wb=r*in;
                for(int c=0;c<in;c++)ref=Math.fma((double)activations[ab+c],(double)weights[wb+c],ref);
                double d=Math.abs(result[yb+r]-ref);
                ma=Math.max(ma,d);mr=Math.max(mr,d/(Math.abs(ref)+1e-5));
            }
        }
        return new double[]{ma,mr};
    }

    private void publishVisionF32CacheMetrics() {
        System.setProperty("kai.cuda.vision.gemm.cacheMiB", Long.toString(Math.max(0L, Long.getLong("kai.cuda.vision.gemm.cacheMiB", 384L))));
        System.setProperty("kai.cuda.vision.gemm.residentWeights", Integer.toString(visionF32Weights.size()));
        System.setProperty("kai.cuda.vision.gemm.residentWeightBytes", Long.toString(visionF32WeightBytes));
        System.setProperty("kai.cuda.vision.gemm.cachePeakBytes", Long.toString(VISION_F32_WEIGHT_PEAK_BYTES.get()));
        System.setProperty("kai.cuda.vision.gemm.weightUploads", Long.toString(VISION_F32_WEIGHT_UPLOADS.get()));
        System.setProperty("kai.cuda.vision.gemm.weightUploadBytes", Long.toString(VISION_F32_WEIGHT_UPLOAD_BYTES.get()));
        System.setProperty("kai.cuda.vision.gemm.weightUpload.ms", String.format(Locale.ROOT, "%.6f", VISION_F32_WEIGHT_UPLOAD_NANOS.get()/1e6));
        System.setProperty("kai.cuda.vision.gemm.weightEvictions", Long.toString(VISION_F32_WEIGHT_EVICTIONS.get()));
    }


    private synchronized float[] executeVisionLayerNormLocked(float[] input,int rows,int cols,float[] gamma,float[] beta,float eps){
        PhoenixCudaF32Primitives primitives=ensurePostAttentionPrimitives();
        VisionWeightRef g=acquireVisionWeightLocked(gamma), b=beta==null?null:acquireVisionWeightLocked(beta);
        PhoenixCudaBuffer x=null,out=null,zero=null;
        long start=System.nanoTime();
        try{
            x=cuda.upload(input);out=cuda.allocateFloats(input.length);
            if(b==null)zero=cuda.upload(new float[cols]);
            try(PhoenixCudaF32Primitives.Buffer xb=primitives.alias(x);
                PhoenixCudaF32Primitives.Buffer ob=primitives.alias(out);
                PhoenixCudaF32Primitives.Buffer gb=primitives.alias(g.buffer());
                PhoenixCudaF32Primitives.Buffer bb=primitives.alias(b==null?zero:b.buffer())){
                primitives.visionLayerNormRowsNoSync(xb,gb,bb,ob,rows,cols,eps);
                primitives.synchronize();
            }
            float[] got=cuda.download(out,input.length);
            if(!Boolean.getBoolean("kai.cuda.vision.aux.layerNorm.certified")){
                double[] err=visionLayerNormError(input,got,rows,cols,gamma,beta,eps);
                boolean pass=Double.isFinite(err[0])&&Double.isFinite(err[1])&&(err[0]<=5e-4||err[1]<=5e-3);
                System.setProperty("kai.cuda.vision.aux.layerNorm.certified",Boolean.toString(pass));
                System.out.printf(Locale.ROOT,"[KAI-CUDA-VISION-AUX-CERT] op=LayerNorm geometry=%dx%d maxAbs=%.9g maxRel=%.9g RESULT=%s stableBaseline=V6.32.0%n",rows,cols,err[0],err[1],pass?"PASS":"REJECT");
                if(!pass)return null;
            }
            VISION_AUX_LAYERNORM_DISPATCHES.incrementAndGet();VISION_AUX_GPU_NANOS.addAndGet(System.nanoTime()-start);return got;
        }finally{
            if(zero!=null)try{zero.close();}catch(Throwable ignored){} if(out!=null)try{out.close();}catch(Throwable ignored){} if(x!=null)try{x.close();}catch(Throwable ignored){}
            releaseVisionWeightRef(g);releaseVisionWeightRef(b);
        }
    }

    private synchronized float[] executeVisionGeluLocked(float[] input){
        PhoenixCudaF32Primitives primitives=ensurePostAttentionPrimitives();
        PhoenixCudaBuffer x=null;long start=System.nanoTime();
        try{
            x=cuda.upload(input);
            try(PhoenixCudaF32Primitives.Buffer xb=primitives.alias(x)){primitives.visionGeluInPlaceNoSync(xb,input.length);primitives.synchronize();}
            float[] got=cuda.download(x,input.length);
            if(!Boolean.getBoolean("kai.cuda.vision.aux.gelu.certified")){
                double[] err=visionGeluError(input,got);boolean pass=Double.isFinite(err[0])&&Double.isFinite(err[1])&&(err[0]<=7e-4||err[1]<=7e-3);
                System.setProperty("kai.cuda.vision.aux.gelu.certified",Boolean.toString(pass));
                System.out.printf(Locale.ROOT,"[KAI-CUDA-VISION-AUX-CERT] op=GELU elements=%d maxAbs=%.9g maxRel=%.9g RESULT=%s stableBaseline=V6.32.0%n",input.length,err[0],err[1],pass?"PASS":"REJECT");
                if(!pass)return null;
            }
            VISION_AUX_GELU_DISPATCHES.incrementAndGet();VISION_AUX_GPU_NANOS.addAndGet(System.nanoTime()-start);return got;
        }finally{if(x!=null)try{x.close();}catch(Throwable ignored){}}
    }

    private synchronized float[] executeVisionAddLocked(float[] a,float[] b){
        PhoenixCudaF32Primitives primitives=ensurePostAttentionPrimitives();PhoenixCudaBuffer da=null,db=null,out=null;long start=System.nanoTime();
        try{
            da=cuda.upload(a);db=cuda.upload(b);out=cuda.allocateFloats(a.length);
            try(PhoenixCudaF32Primitives.Buffer aa=primitives.alias(da);PhoenixCudaF32Primitives.Buffer bb=primitives.alias(db);PhoenixCudaF32Primitives.Buffer oo=primitives.alias(out)){
                primitives.residualNoSync(aa,bb,oo,a.length);primitives.synchronize();
            }
            float[] got=cuda.download(out,a.length);
            if(!Boolean.getBoolean("kai.cuda.vision.aux.add.certified")){
                double ma=0,mr=0;for(int i=0;i<a.length;i++){double ref=(double)a[i]+b[i],d=Math.abs(got[i]-ref);ma=Math.max(ma,d);mr=Math.max(mr,d/(Math.abs(ref)+1e-6));}
                boolean pass=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=1e-6||mr<=1e-6);System.setProperty("kai.cuda.vision.aux.add.certified",Boolean.toString(pass));
                System.out.printf(Locale.ROOT,"[KAI-CUDA-VISION-AUX-CERT] op=ADD elements=%d maxAbs=%.9g maxRel=%.9g RESULT=%s%n",a.length,ma,mr,pass?"PASS":"REJECT");if(!pass)return null;
            }
            VISION_AUX_ADD_DISPATCHES.incrementAndGet();VISION_AUX_GPU_NANOS.addAndGet(System.nanoTime()-start);return got;
        }finally{if(out!=null)try{out.close();}catch(Throwable ignored){}if(db!=null)try{db.close();}catch(Throwable ignored){}if(da!=null)try{da.close();}catch(Throwable ignored){}}
    }

    private static void releaseVisionWeightRef(VisionWeightRef ref){if(ref!=null&&ref.temporary())try{ref.buffer().close();}catch(Throwable ignored){}}
    private static double[] visionLayerNormError(float[] x,float[] got,int rows,int cols,float[] gamma,float[] beta,float eps){
        double ma=0,mr=0;for(int r=0;r<rows;r++){int base=r*cols;double sum=0;for(int c=0;c<cols;c++)sum+=x[base+c];double mean=sum/cols,var=0;for(int c=0;c<cols;c++){double d=x[base+c]-mean;var+=d*d;}double inv=1.0/Math.sqrt(var/cols+eps);for(int c=0;c<cols;c++){double ref=(x[base+c]-mean)*inv*gamma[c]+(beta==null?0:beta[c]);double d=Math.abs(got[base+c]-ref);ma=Math.max(ma,d);mr=Math.max(mr,d/(Math.abs(ref)+1e-5));}}return new double[]{ma,mr};
    }
    private static double[] visionGeluError(float[] x,float[] got){double k=Math.sqrt(2.0/Math.PI),ma=0,mr=0;for(int i=0;i<x.length;i++){double v=x[i],ref=0.5*v*(1.0+Math.tanh(k*(v+0.044715*v*v*v))),d=Math.abs(got[i]-ref);ma=Math.max(ma,d);mr=Math.max(mr,d/(Math.abs(ref)+1e-5));}return new double[]{ma,mr};}

    private synchronized VisionMlpResult executeVisionMlpChainLocked(float[] input,int rows,int in,
            float[] normGamma,float[] normBeta,float eps,float[] w1,int mid,float[] b1,float[] w2,int out,float[] b2){
        if(closed)return null;PhoenixCudaF32Primitives primitives=ensurePostAttentionPrimitives();boolean withNorm=normGamma!=null;
        String key=(withNorm?"LN_":"NO_")+in+"x"+mid+"x"+out;
        List<VisionWeightRef> refs=new ArrayList<>();PhoenixCudaBuffer x=null,norm=null,hid=null,y=null,zero=null;long totalStart=System.nanoTime();
        try{
            VisionWeightRef g=withNorm?acquireVisionWeightLocked(normGamma):null;if(g!=null)refs.add(g);
            VisionWeightRef nb=withNorm&&normBeta!=null?acquireVisionWeightLocked(normBeta):null;if(nb!=null)refs.add(nb);
            VisionWeightRef ww1=acquireVisionWeightLocked(w1);refs.add(ww1);VisionWeightRef bb1=b1==null?null:acquireVisionWeightLocked(b1);if(bb1!=null)refs.add(bb1);
            VisionWeightRef ww2=acquireVisionWeightLocked(w2);refs.add(ww2);VisionWeightRef bb2=b2==null?null:acquireVisionWeightLocked(b2);if(bb2!=null)refs.add(bb2);
            x=cuda.upload(input);PhoenixCudaBuffer source=x;
            if(withNorm){norm=cuda.allocateFloats(Math.multiplyExact(rows,in));if(nb==null)zero=cuda.upload(new float[in]);
                try(PhoenixCudaF32Primitives.Buffer xb=primitives.alias(x);PhoenixCudaF32Primitives.Buffer ob=primitives.alias(norm);
                    PhoenixCudaF32Primitives.Buffer gb=primitives.alias(g.buffer());PhoenixCudaF32Primitives.Buffer nbB=primitives.alias(nb==null?zero:nb.buffer())){
                    primitives.visionLayerNormRowsNoSync(xb,gb,nbB,ob,rows,in,eps);
                }source=norm;
            }
            hid=cuda.allocateFloats(Math.multiplyExact(rows,mid));y=cuda.allocateFloats(Math.multiplyExact(rows,out));
            PhoenixCudaEventTimer event=null;try{event=cuda.newEventTimer();event.recordStart();}catch(Throwable ignored){event=null;}long gs=System.nanoTime();
            launchVisionGemmNoSync(ww1.buffer(),mid,in,rows,source,hid);
            try(PhoenixCudaF32Primitives.Buffer hb=primitives.alias(hid)){
                if(bb1!=null)try(PhoenixCudaF32Primitives.Buffer b=primitives.alias(bb1.buffer())){primitives.visionBiasRowsInPlaceNoSync(hb,b,rows,mid);}
                primitives.visionGeluInPlaceNoSync(hb,Math.multiplyExact(rows,mid));
            }
            launchVisionGemmNoSync(ww2.buffer(),out,mid,rows,hid,y);
            if(bb2!=null)try(PhoenixCudaF32Primitives.Buffer yb=primitives.alias(y);PhoenixCudaF32Primitives.Buffer b=primitives.alias(bb2.buffer())){primitives.visionBiasRowsInPlaceNoSync(yb,b,rows,out);}
            double gpuMs;if(event!=null){try{event.recordStop();gpuMs=event.synchronizeAndElapsedMillis();}finally{try{event.close();}catch(Throwable ignored){}}}else{primitives.synchronize();gpuMs=(System.nanoTime()-gs)/1e6;}
            float[] result=cuda.download(y,Math.multiplyExact(rows,out));long total=System.nanoTime()-totalStart;
            VISION_MLP_DISPATCHES.incrementAndGet();VISION_MLP_GPU_NANOS.addAndGet(Math.round(gpuMs*1e6));return new VisionMlpResult(result,total/1e6,gpuMs,key);
        }finally{
            if(zero!=null)try{zero.close();}catch(Throwable ignored){}if(y!=null)try{y.close();}catch(Throwable ignored){}if(hid!=null)try{hid.close();}catch(Throwable ignored){}if(norm!=null)try{norm.close();}catch(Throwable ignored){}if(x!=null)try{x.close();}catch(Throwable ignored){}
            for(VisionWeightRef ref:refs)releaseVisionWeightRef(ref);
        }
    }

    private VisionBlockResult executeVisionQwenBlockLocked(
            float[] input,int tokens,int hidden,int heads,int gridW,int gridH,int merge,float eps,
            float[] ln1Gamma,float[] ln1Beta,float[] qkvWeight,float[] qkvBias,
            float[] outWeight,float[] outBias,float[] ln2Gamma,float[] ln2Beta,
            float[] ffnUpWeight,int ffnWidth,float[] ffnUpBias,
            float[] ffnDownWeight,float[] ffnDownBias){
        synchronized(this){
            if(closed)throw new IllegalStateException("CUDA runtime closed");
            VisionBlockWorkspace ws=ensureVisionBlockWorkspace(tokens,hidden,heads,ffnWidth);
            PhoenixCudaF32Primitives primitives=ensurePostAttentionPrimitives();

            List<VisionWeightRef> acquired=new ArrayList<>(12);
            try{
                VisionWeightRef ln1g=acquireVisionWeightLocked(ln1Gamma);acquired.add(ln1g);
                VisionWeightRef ln1b=ln1Beta==null?null:acquireVisionWeightLocked(ln1Beta);if(ln1b!=null)acquired.add(ln1b);
                VisionWeightRef qkvW=acquireVisionWeightLocked(qkvWeight);acquired.add(qkvW);
                VisionWeightRef qkvB=qkvBias==null?null:acquireVisionWeightLocked(qkvBias);if(qkvB!=null)acquired.add(qkvB);
                VisionWeightRef outW=acquireVisionWeightLocked(outWeight);acquired.add(outW);
                VisionWeightRef outB=outBias==null?null:acquireVisionWeightLocked(outBias);if(outB!=null)acquired.add(outB);
                VisionWeightRef ln2g=acquireVisionWeightLocked(ln2Gamma);acquired.add(ln2g);
                VisionWeightRef ln2b=ln2Beta==null?null:acquireVisionWeightLocked(ln2Beta);if(ln2b!=null)acquired.add(ln2b);
                VisionWeightRef upW=acquireVisionWeightLocked(ffnUpWeight);acquired.add(upW);
                VisionWeightRef upB=ffnUpBias==null?null:acquireVisionWeightLocked(ffnUpBias);if(upB!=null)acquired.add(upB);
                VisionWeightRef downW=acquireVisionWeightLocked(ffnDownWeight);acquired.add(downW);
                VisionWeightRef downB=ffnDownBias==null?null:acquireVisionWeightLocked(ffnDownBias);if(downB!=null)acquired.add(downB);

                int hiddenElems=Math.multiplyExact(tokens,hidden);
                long inputBytes=Math.multiplyExact((long)hiddenElems,Float.BYTES);
                ws.hostInput.asSlice(0,inputBytes).copyFrom(MemorySegment.ofArray(input));
                long totalStart=System.nanoTime(),stage=totalStart;
                cuda.copyFromHost(ws.hostInput,hiddenElems,ws.x);
                VISION_BLOCK_H2D_NANOS.addAndGet(System.nanoTime()-stage);

                PhoenixCudaEventTimer event=null;
                try{event=cuda.newEventTimer();event.recordStart();}catch(Throwable ignored){event=null;}
                long gpuStart=System.nanoTime();

                try(PhoenixCudaF32Primitives.Buffer x=primitives.alias(ws.x);
                    PhoenixCudaF32Primitives.Buffer n1=primitives.alias(ws.n1);
                    PhoenixCudaF32Primitives.Buffer qkv=primitives.alias(ws.qkv);
                    PhoenixCudaF32Primitives.Buffer scores=primitives.alias(ws.scores);
                    PhoenixCudaF32Primitives.Buffer attn=primitives.alias(ws.attn);
                    PhoenixCudaF32Primitives.Buffer r1=primitives.alias(ws.r1);
                    PhoenixCudaF32Primitives.Buffer n2=primitives.alias(ws.n2);
                    PhoenixCudaF32Primitives.Buffer ff=primitives.alias(ws.ff);
                    PhoenixCudaF32Primitives.Buffer out=primitives.alias(ws.out);
                    PhoenixCudaF32Primitives.Buffer freq=primitives.alias(ws.freq);
                    PhoenixCudaF32Primitives.Buffer ln1gB=primitives.alias(ln1g.buffer());
                    PhoenixCudaF32Primitives.Buffer ln1bB=ln1b==null?primitives.alias(ws.zeroHidden):primitives.alias(ln1b.buffer());
                    PhoenixCudaF32Primitives.Buffer ln2gB=primitives.alias(ln2g.buffer());
                    PhoenixCudaF32Primitives.Buffer ln2bB=ln2b==null?primitives.alias(ws.zeroHidden):primitives.alias(ln2b.buffer())){

                    primitives.visionLayerNormRowsNoSync(x,ln1gB,ln1bB,n1,tokens,hidden,eps);
                    launchVisionGemmNoSync(qkvW.buffer(),hidden*3,hidden,tokens,ws.n1,ws.qkv);
                    if(qkvB!=null){
                        try(PhoenixCudaF32Primitives.Buffer b=primitives.alias(qkvB.buffer())){
                            primitives.visionBiasRowsInPlaceNoSync(qkv,b,tokens,hidden*3);
                        }
                    }
                    primitives.visionMropeFusedQkvNoSync(qkv,freq,hidden,heads,gridW,gridH,merge);
                    primitives.visionAttentionFusedQkvNoSync(qkv,scores,attn,tokens,hidden,heads);

                    launchVisionGemmNoSync(outW.buffer(),hidden,hidden,tokens,ws.attn,ws.r1);
                    if(outB!=null){
                        try(PhoenixCudaF32Primitives.Buffer b=primitives.alias(outB.buffer())){
                            primitives.visionBiasRowsInPlaceNoSync(r1,b,tokens,hidden);
                        }
                    }
                    primitives.residualNoSync(r1,x,r1,hiddenElems);
                    primitives.visionLayerNormRowsNoSync(r1,ln2gB,ln2bB,n2,tokens,hidden,eps);

                    launchVisionGemmNoSync(upW.buffer(),ffnWidth,hidden,tokens,ws.n2,ws.ff);
                    if(upB!=null){
                        try(PhoenixCudaF32Primitives.Buffer b=primitives.alias(upB.buffer())){
                            primitives.visionBiasRowsInPlaceNoSync(ff,b,tokens,ffnWidth);
                        }
                    }
                    primitives.visionGeluInPlaceNoSync(ff,Math.multiplyExact(tokens,ffnWidth));

                    launchVisionGemmNoSync(downW.buffer(),hidden,ffnWidth,tokens,ws.ff,ws.out);
                    if(downB!=null){
                        try(PhoenixCudaF32Primitives.Buffer b=primitives.alias(downB.buffer())){
                            primitives.visionBiasRowsInPlaceNoSync(out,b,tokens,hidden);
                        }
                    }
                    primitives.residualNoSync(out,r1,out,hiddenElems);
                }

                double gpuMs;
                if(event!=null){
                    try{
                        event.recordStop();
                        gpuMs=event.synchronizeAndElapsedMillis();
                    }finally{try{event.close();}catch(Throwable ignored){}}
                }else{
                    primitives.synchronize();
                    gpuMs=(System.nanoTime()-gpuStart)/1_000_000.0;
                }
                VISION_BLOCK_GPU_NANOS.addAndGet(Math.round(gpuMs*1_000_000.0));

                stage=System.nanoTime();
                cuda.downloadToHost(ws.out,hiddenElems,ws.hostOutput);
                VISION_BLOCK_D2H_NANOS.addAndGet(System.nanoTime()-stage);
                float[] result=new float[hiddenElems];
                MemorySegment.ofArray(result).copyFrom(ws.hostOutput.asSlice(0,inputBytes));
                long total=System.nanoTime()-totalStart;
                VISION_BLOCK_TOTAL_NANOS.addAndGet(total);
                VISION_BLOCK_DISPATCHES.incrementAndGet();
                System.setProperty("kai.cuda.vision.block.active","true");
                System.setProperty("kai.cuda.vision.block.dispatches",Long.toString(VISION_BLOCK_DISPATCHES.get()));
                return new VisionBlockResult(result,total/1_000_000.0,gpuMs);
            }finally{
                Set<PhoenixCudaBuffer> closedTemps=new HashSet<>();
                for(VisionWeightRef ref:acquired){
                    if(ref!=null&&ref.temporary()&&closedTemps.add(ref.buffer())){
                        try{ref.buffer().close();}catch(Throwable ignored){}
                    }
                }
            }
        }
    }

    private VisionBlockWorkspace ensureVisionBlockWorkspace(int tokens,int hidden,int heads,int ffnWidth){
        VisionBlockWorkspace ws=visionBlockWorkspace;
        if(ws!=null&&ws.tokens==tokens&&ws.hidden==hidden&&ws.heads==heads&&ws.ffnWidth==ffnWidth)return ws;
        if(ws!=null){try{ws.close();}catch(Throwable ignored){}}
        int hiddenElems=Math.multiplyExact(tokens,hidden);
        int qkvElems=Math.multiplyExact(hiddenElems,3);
        int scoreElems=Math.multiplyExact(Math.multiplyExact(tokens,heads),tokens);
        int ffElems=Math.multiplyExact(tokens,ffnWidth);
        PhoenixCudaBuffer x=null,n1=null,qkv=null,scores=null,attn=null,r1=null,n2=null,ff=null,out=null,freq=null,zero=null;
        Arena host=null;
        try{
            x=cuda.allocateFloats(hiddenElems);n1=cuda.allocateFloats(hiddenElems);qkv=cuda.allocateFloats(qkvElems);
            scores=cuda.allocateFloats(scoreElems);attn=cuda.allocateFloats(hiddenElems);r1=cuda.allocateFloats(hiddenElems);
            n2=cuda.allocateFloats(hiddenElems);ff=cuda.allocateFloats(ffElems);out=cuda.allocateFloats(hiddenElems);
            int headDim=hidden/heads,nDims=headDim/2,section=nDims/2;
            double thetaScale=Math.pow(10000.0,-2.0/nDims);
            float[] freqHost=new float[nDims];
            for(int k=0;k<nDims;k++)freqHost[k]=(float)Math.pow(thetaScale,k<section?k:k-section);
            freq=cuda.upload(freqHost);
            zero=cuda.upload(new float[hidden]);
            host=Arena.ofShared();
            MemorySegment hi=host.allocate((long)hiddenElems*Float.BYTES,64);
            MemorySegment ho=host.allocate((long)hiddenElems*Float.BYTES,64);
            visionBlockWorkspace=new VisionBlockWorkspace(tokens,hidden,heads,ffnWidth,
                    x,n1,qkv,scores,attn,r1,n2,ff,out,freq,zero,host,hi,ho);
            System.setProperty("kai.cuda.vision.block.workspace.scoreMiB",
                    String.format(Locale.ROOT,"%.3f",(scoreElems*4.0)/(1024.0*1024.0)));
            return visionBlockWorkspace;
        }catch(Throwable failure){
            for(PhoenixCudaBuffer b:new PhoenixCudaBuffer[]{zero,freq,out,ff,n2,r1,attn,scores,qkv,n1,x})
                if(b!=null)try{b.close();}catch(Throwable ignored){}
            if(host!=null)try{host.close();}catch(Throwable ignored){}
            throw failure;
        }
    }

    private static void scatterPrefill(MemorySegment host, float[][] output, int rows) {
        long rowBytes=Math.multiplyExact((long)rows,Float.BYTES);
        for(int b=0;b<output.length;b++) MemorySegment.ofArray(output[b]).copyFrom(host.asSlice((long)b*rowBytes,rowBytes));
    }

    private boolean executePrefillQ4BatchNLocked(
            KAILlamaWeightMatrix matrix, float[][] vectors, float[][] output, boolean mixedDirectGate) {
        long lockStarted = System.nanoTime();
        synchronized (this) {
            PREFILL_Q4_BATCHN_LOCK_WAIT_NANOS.addAndGet(System.nanoTime() - lockStarted);
            return executePrefillQ4BatchNUnderLock(matrix, vectors, output, mixedDirectGate);
        }
    }

    private boolean executePrefillQ4BatchNUnderLock(
            KAILlamaWeightMatrix matrix, float[][] vectors, float[][] output, boolean mixedDirectGate) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        int batch = vectors.length;
        for (int b = 0; b < batch; b++) {
            if (vectors[b] == null || vectors[b].length != matrix.cols()) return false;
            if (output[b] == null || output[b].length != matrix.rows()) return false;
        }

        long prepareStarted = System.nanoTime();
        PhoenixCudaBuffer resident = ensureResident(matrix);
        PrefillBatchWorkspace ws = ensurePrefillBatchWorkspace(matrix.rows(), matrix.cols(), batch);
        int inputElements = Math.multiplyExact(batch, matrix.cols());
        int outputElements = Math.multiplyExact(batch, matrix.rows());
        PREFILL_Q4_BATCHN_PREPARE_NANOS.addAndGet(System.nanoTime() - prepareStarted);

        // V6.32.0: pack directly into persistent native host staging.
        // This removes flatInput plus the second flatInput -> MemorySegment copy.
        long packStarted = System.nanoTime();
        long inputRowBytes = Math.multiplyExact((long) matrix.cols(), Float.BYTES);
        for (int b = 0; b < batch; b++) {
            ws.hostInput.asSlice((long) b * inputRowBytes, inputRowBytes)
                    .copyFrom(MemorySegment.ofArray(vectors[b]));
        }
        PREFILL_Q4_BATCHN_PACK_NANOS.addAndGet(System.nanoTime() - packStarted);

        long totalStarted = System.nanoTime();
        long stage = totalStarted;
        cuda.copyFromHost(ws.hostInput, inputElements, ws.input);
        PREFILL_Q4_BATCHN_H2D_NANOS.addAndGet(System.nanoTime() - stage);

        int selectedTile = mixedDirectGate
                ? (Integer.getInteger("kai.cuda.prefill.mixedBatch.q4.reuse", 8) >= 8 ? 8 : 4)
                : KAICudaQ4KPrefillBatchNProbe.selectedTile(matrix.rows(), matrix.cols());

        // V6.32.0: include the first real mixed Q4-V BatchN geometry in the
        // same CUDA-event timeline used by Q2/Q3 BatchN.  This separates the
        // physical GPU execution from the host wall clock that historically
        // charged queued device work to downloadToHost().
        PhoenixCudaEventTimer batchEvent = null;
        boolean sampleBatchEvent = mixedDirectGate && KAICudaExecutionPolicy.cudaEventTimingEnabled();
        if (sampleBatchEvent) {
            try { batchEvent = cuda.newEventTimer(); batchEvent.recordStart(); }
            catch (Throwable ignored) { batchEvent = null; }
        }
        stage = System.nanoTime();
        if (selectedTile == 8) {
            cuda.launchQ4KBatchNReuse8(resident, matrix.rows(), matrix.cols(), batch, ws.input, ws.output);
        } else {
            selectedTile = 4;
            cuda.launchQ4KBatchNReuse4(resident, matrix.rows(), matrix.cols(), batch, ws.input, ws.output);
        }
        PREFILL_Q4_BATCHN_KERNEL_NANOS.addAndGet(System.nanoTime() - stage);
        if (batchEvent != null) {
            try {
                batchEvent.recordStop();
                float gpuMs = batchEvent.synchronizeAndElapsedMillis();
                if (Float.isFinite(gpuMs) && gpuMs >= 0f) {
                    PREFILL_MIXED_BATCHN_GPU_EVENT_MICROS.addAndGet(Math.round(gpuMs * 1000.0));
                    PREFILL_MIXED_BATCHN_GPU_EVENT_SAMPLES.incrementAndGet();
                }
            } finally {
                try { batchEvent.close(); } catch (Throwable ignored) {}
            }
        }

        stage = System.nanoTime();
        cuda.downloadToHost(ws.output, outputElements, ws.hostOutput);
        PREFILL_Q4_BATCHN_D2H_NANOS.addAndGet(System.nanoTime() - stage);

        // V6.32.0: scatter directly from persistent native host staging into
        // the already pooled float[][] output; flatOutput is no longer needed.
        long scatterStarted = System.nanoTime();
        long outputRowBytes = Math.multiplyExact((long) matrix.rows(), Float.BYTES);
        for (int b = 0; b < batch; b++) {
            MemorySegment.ofArray(output[b]).copyFrom(
                    ws.hostOutput.asSlice((long) b * outputRowBytes, outputRowBytes));
        }
        PREFILL_Q4_BATCHN_SCATTER_NANOS.addAndGet(System.nanoTime() - scatterStarted);

        if (mixedDirectGate) {
            int checkB = Math.min(2, batch);
            int checkR = Math.min(16, matrix.rows());
            float[][] sample = new float[checkB][];
            float[][] reference = new float[checkB][matrix.rows()];
            for (int b = 0; b < checkB; b++) sample[b] = vectors[b];
            matrix.q4KCpuBatchForCudaProbe(sample, reference);
            double maxAbs = 0.0, maxRel = 0.0;
            for (int b = 0; b < checkB; b++) {
                for (int r = 0; r < checkR; r++) {
                    double d = Math.abs((double) output[b][r] - reference[b][r]);
                    maxAbs = Math.max(maxAbs, d);
                    maxRel = Math.max(maxRel, d / (Math.abs(reference[b][r]) + 1.0e-5));
                }
            }
            boolean ok = Double.isFinite(maxAbs) && Double.isFinite(maxRel)
                    && (maxAbs <= 1.0e-2 || maxRel <= 3.0e-3);
            String mgp = "kai.cuda.prefill.mixedBatch.q4." + matrix.rows() + "x" + matrix.cols() + ".certified";
            System.setProperty(mgp, Boolean.toString(ok));
            System.setProperty("kai.cuda.prefill.mixedBatch.q4.lastGeometry",matrix.rows()+"x"+matrix.cols());
            System.setProperty("kai.cuda.prefill.mixedBatch.q4.lastCertified",Boolean.toString(ok));
            if (ok) {
                PREFILL_MIXED_Q4_CERTS.incrementAndGet();
                System.setProperty(KAICudaQ4KPrefillBatchNProbe.geometryProperty(matrix.rows(), matrix.cols()), "true");
                System.setProperty(KAICudaQ4KPrefillBatchNProbe.geometryTileProperty(matrix.rows(), matrix.cols()), Integer.toString(selectedTile));
            } else {
                PREFILL_MIXED_Q4_CERT_FAILS.incrementAndGet();
            }
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-PREFILL-MIXED-Q4-CERT] tensor=%s geometry=%dx%d batch=%d reuse=%d maxAbs=%.9g maxRel=%.9g RESULT=%s stableBaseline=V6.32.0%n",
                    matrix.name(), matrix.rows(), matrix.cols(), batch, selectedTile,
                    maxAbs, maxRel, ok ? "PASS" : "REJECT");
            if (!ok) return false;
        }

        long total = System.nanoTime() - totalStarted;
        PREFILL_Q4_BATCHN_TOTAL_NANOS.addAndGet(total);
        PREFILL_Q4_BATCHN_DISPATCHES.incrementAndGet();
        if (selectedTile == 8) PREFILL_Q4_BATCHN_TILE8_DISPATCHES.incrementAndGet();
        else PREFILL_Q4_BATCHN_TILE4_DISPATCHES.incrementAndGet();
        PREFILL_Q4_BATCHN_VECTORS.addAndGet(batch);
        int tiles = selectedTile == 8 ? (batch + 7) / 8 : (batch + 3) / 4;
        int avoidedPasses = Math.max(0, batch - tiles);
        PREFILL_Q4_BATCHN_AVOIDED_WEIGHT_PASSES.addAndGet(avoidedPasses);
        long packedBytes = Math.multiplyExact((long) matrix.rows(),
                Math.multiplyExact((long) matrix.cols() / 256L, 144L));
        PREFILL_Q4_BATCHN_AVOIDED_WEIGHT_BYTES.addAndGet(Math.multiplyExact((long) avoidedPasses, packedBytes));
        return true;
    }

    private boolean executePrefillQ6BatchNLocked(
            KAILlamaWeightMatrix matrix, float[][] vectors, float[][] output) {
        long lockStarted = System.nanoTime();
        synchronized (this) {
            PREFILL_Q6_BATCHN_LOCK_WAIT_NANOS.addAndGet(System.nanoTime() - lockStarted);
            return executePrefillQ6BatchNUnderLock(matrix, vectors, output);
        }
    }

    private boolean executePrefillQ6BatchNUnderLock(
            KAILlamaWeightMatrix matrix, float[][] vectors, float[][] output) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        int batch = vectors.length;
        for (int b = 0; b < batch; b++) {
            if (vectors[b] == null || vectors[b].length != matrix.cols()) return false;
            if (output[b] == null || output[b].length != matrix.rows()) return false;
        }

        long prepareStarted = System.nanoTime();
        PhoenixCudaBuffer resident = ensureResident(matrix);
        PrefillBatchWorkspace ws = ensurePrefillBatchWorkspace(matrix.rows(), matrix.cols(), batch);
        int inputElements = Math.multiplyExact(batch, matrix.cols());
        int outputElements = Math.multiplyExact(batch, matrix.rows());
        PREFILL_Q6_BATCHN_PREPARE_NANOS.addAndGet(System.nanoTime() - prepareStarted);

        long packStarted = System.nanoTime();
        long inputRowBytes = Math.multiplyExact((long) matrix.cols(), Float.BYTES);
        for (int b = 0; b < batch; b++) {
            ws.hostInput.asSlice((long) b * inputRowBytes, inputRowBytes)
                    .copyFrom(MemorySegment.ofArray(vectors[b]));
        }
        PREFILL_Q6_BATCHN_PACK_NANOS.addAndGet(System.nanoTime() - packStarted);

        long totalStarted = System.nanoTime();
        long stage = totalStarted;
        cuda.copyFromHost(ws.hostInput, inputElements, ws.input);
        PREFILL_Q6_BATCHN_H2D_NANOS.addAndGet(System.nanoTime() - stage);
        stage = System.nanoTime();
        cuda.launchQ6KBatchNReuse4(resident, matrix.rows(), matrix.cols(), batch, ws.input, ws.output);
        PREFILL_Q6_BATCHN_KERNEL_NANOS.addAndGet(System.nanoTime() - stage);
        stage = System.nanoTime();
        cuda.downloadToHost(ws.output, outputElements, ws.hostOutput);
        PREFILL_Q6_BATCHN_D2H_NANOS.addAndGet(System.nanoTime() - stage);

        long scatterStarted = System.nanoTime();
        long outputRowBytes = Math.multiplyExact((long) matrix.rows(), Float.BYTES);
        for (int b = 0; b < batch; b++) {
            MemorySegment.ofArray(output[b]).copyFrom(
                    ws.hostOutput.asSlice((long) b * outputRowBytes, outputRowBytes));
        }
        PREFILL_Q6_BATCHN_SCATTER_NANOS.addAndGet(System.nanoTime() - scatterStarted);

        long total = System.nanoTime() - totalStarted;
        PREFILL_Q6_BATCHN_TOTAL_NANOS.addAndGet(total);
        PREFILL_Q6_BATCHN_DISPATCHES.incrementAndGet();
        PREFILL_Q6_BATCHN_VECTORS.addAndGet(batch);
        int tiles = (batch + 3) / 4;
        int avoidedPasses = Math.max(0, batch - tiles);
        PREFILL_Q6_BATCHN_AVOIDED_WEIGHT_PASSES.addAndGet(avoidedPasses);
        long packedBytes = Math.multiplyExact((long) matrix.rows(),
                Math.multiplyExact((long) matrix.cols() / 256L, 210L));
        PREFILL_Q6_BATCHN_AVOIDED_WEIGHT_BYTES.addAndGet(Math.multiplyExact((long) avoidedPasses, packedBytes));
        return true;
    }

    private synchronized ResidentAttentionOutput executeAttentionOutputResidentDeviceLocked(
            KAILlamaWeightMatrix matrix, KAILlamaBlockKVCache cache, float[] attentionHost) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        PhoenixCudaBuffer resident = ensureResident(matrix);
        Workspace workspace = ensureWorkspace(matrix.rows(), matrix.cols());
        long totalStarted = System.nanoTime();
        long attentionAddress = KAICudaAttentionGqaRuntime.residentAttentionDeviceAddress(cache, matrix.cols());
        if (attentionAddress == 0L) return null;
        long inputBytes = (long) matrix.cols() * Float.BYTES;
        try (PhoenixCudaBuffer directInput = cuda.aliasExternal(attentionAddress, inputBytes)) {
            if (!Boolean.getBoolean("kai.cuda.attentionOutput.resident.certified")) {
                ATTN_O_RESIDENT_VALIDATIONS.incrementAndGet();
                if (!KAICudaAttentionGqaRuntime.materializeResidentAttention(cache, attentionHost)) {
                    ATTN_O_RESIDENT_VALIDATION_FAILURES.incrementAndGet();
                    System.out.printf(Locale.ROOT,
                            "[KAI-CUDA-ATTENTION-O-RESIDENT] validation=FAIL tensor=%s reason=LAZY_D2H_UNAVAILABLE fallback=CPU_RECOMPUTE%n",
                            matrix.name());
                    publishMetricsToProperties();
                    return null;
                }
                float[] borrowed = new float[matrix.cols()];
                cuda.downloadInto(directInput, borrowed, workspace.hostInput);
                double maxAbs = 0.0;
                for (int i = 0; i < borrowed.length; i++) {
                    maxAbs = Math.max(maxAbs, Math.abs((double) borrowed[i] - attentionHost[i]));
                }
                if (!Double.isFinite(maxAbs) || maxAbs > 1e-6) {
                    ATTN_O_RESIDENT_VALIDATION_FAILURES.incrementAndGet();
                    System.setProperty("kai.cuda.attentionOutput.resident.disabled", "true");
                    System.out.printf(Locale.ROOT,
                            "[KAI-CUDA-ATTENTION-O-RESIDENT] validation=FAIL tensor=%s maxAbs=%.9g fallback=LEGACY_GPU_OR_CPU%n",
                            matrix.name(), maxAbs);
                    publishMetricsToProperties();
                    return null;
                }
                System.setProperty("kai.cuda.attentionOutput.resident.certified", "true");
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-ATTENTION-O-RESIDENT] validation=PASS mode=ZERO_COPY_DEVICE_POINTER tensor=%s elements=%d maxAbs=%.9g%n",
                        matrix.name(), matrix.cols(), maxAbs);
            }

            long stageStarted = System.nanoTime();
            int mode = modeOrMinusOne(matrix);
            boolean q4Warp = mode == PhoenixCudaF32MatVec.KERNEL_Q4_WARP;
            boolean q4Tall = mode == PhoenixCudaF32MatVec.KERNEL_Q4_TALL;
            boolean q6Warp = mode == PhoenixCudaF32MatVec.KERNEL_Q6_WARP;
            Q4Role role = q4Role(matrix.name());
            // V6.32.0: O remains resident and the following residual/RMSNorm/FFN
            // consumes workspace.output on the same default stream. Do not fence
            // here; the central post-FFN policy remains the next host boundary.
            launchQuantNoSync(matrix,resident,directInput,workspace.output,"cuLaunchKernel(attn-o-nosync-hot-anyq)");
            long kernelNanos = System.nanoTime() - stageStarted;
            ATTN_O_RESIDENT_NOSYNC_DISPATCHES.incrementAndGet();
            ATTN_O_RESIDENT_NOSYNC_LAUNCH_NANOS.addAndGet(kernelNanos);
            KERNEL_NANOS.addAndGet(kernelNanos);
            if (matrix.type() == KAITensorType.Q4_K) {
                Q4_KERNEL_NANOS.addAndGet(kernelNanos);
                Q4_ROLE_KERNEL_NANOS[role.ordinal()].addAndGet(kernelNanos);
                if (q4Tall) Q4_TALL_KERNEL_NANOS.addAndGet(kernelNanos);
                else if (q4Warp) Q4_WARP_KERNEL_NANOS.addAndGet(kernelNanos);
                else Q4_SERIAL_KERNEL_NANOS.addAndGet(kernelNanos);
            } else if (matrix.type() == KAITensorType.Q6_K) {
                Q6_KERNEL_NANOS.addAndGet(kernelNanos);
                if (q6Warp) Q6_WARP_KERNEL_NANOS.addAndGet(kernelNanos);
                else Q6_SERIAL_KERNEL_NANOS.addAndGet(kernelNanos);
            }

            long totalNanos = System.nanoTime() - totalStarted;
            TOTAL_NANOS.addAndGet(totalNanos);
            TOTAL_EXECUTIONS.incrementAndGet();
            WINDOW_EXECUTIONS.incrementAndGet();
            if (matrix.type() == KAITensorType.Q4_K) {
                WINDOW_Q4_EXECUTIONS.incrementAndGet();
                Q4_ROLE_EXECUTIONS[role.ordinal()].incrementAndGet();
                Q4_TOTAL_NANOS.addAndGet(totalNanos);
                if (q4Tall) { WINDOW_Q4_TALL_EXECUTIONS.incrementAndGet(); Q4_TALL_TOTAL_NANOS.addAndGet(totalNanos); }
                else if (q4Warp) { WINDOW_Q4_WARP_EXECUTIONS.incrementAndGet(); Q4_WARP_TOTAL_NANOS.addAndGet(totalNanos); }
                else { WINDOW_Q4_SERIAL_EXECUTIONS.incrementAndGet(); Q4_SERIAL_TOTAL_NANOS.addAndGet(totalNanos); }
            } else if (matrix.type() == KAITensorType.Q6_K) {
                WINDOW_Q6_EXECUTIONS.incrementAndGet();
                Q6_TOTAL_NANOS.addAndGet(totalNanos);
                if (q6Warp) { WINDOW_Q6_WARP_EXECUTIONS.incrementAndGet(); Q6_WARP_TOTAL_NANOS.addAndGet(totalNanos); }
                else { WINDOW_Q6_SERIAL_EXECUTIONS.incrementAndGet(); Q6_SERIAL_TOTAL_NANOS.addAndGet(totalNanos); }
            }
            ATTN_O_RESIDENT_DISPATCHES.incrementAndGet();
            ATTN_O_RESIDENT_DIRECT_BYTES.addAndGet(inputBytes);
            ATTN_O_RESIDENT_AVOIDED_D2D_BYTES.addAndGet(inputBytes);
            ATTN_O_RESIDENT_AVOIDED_H2D_BYTES.addAndGet(inputBytes);
            KAICudaTokenChainDescriptor.observeLayer(true);
            return new ResidentAttentionOutput(workspace, matrix.rows());
        }
    }

    private synchronized ResidentBlockActivation executePostAttentionFfnResidentLocked(
            ResidentAttentionOutput residentO, ResidentBlockActivation residentBlockInput,
            float[] blockInput, float[] ffnNormWeight, float rmsEpsilon,
            KAILlamaWeightMatrix gate, KAILlamaWeightMatrix up, KAILlamaWeightMatrix down,
            float[] blockOutput, boolean materializeOutput, boolean fenceAfterBlock) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        Workspace ows = residentO.workspace;
        if (ows == null || ows.rows != residentO.elements || ows.cols != residentO.elements) return null;

        PhoenixCudaBuffer rg = ensureResident(gate);
        PhoenixCudaBuffer ru = ensureResident(up);
        PhoenixCudaBuffer rd = ensureResident(down);
        FfnWorkspace fws = ensureFfnWorkspace(gate.rows(), gate.cols());
        PhoenixCudaBuffer normWeight = ensurePostAttentionNormWeight(ffnNormWeight);
        PhoenixCudaF32Primitives primitives = ensurePostAttentionPrimitives();
        int hidden = gate.cols();
        int gateMode = modeOrMinusOne(gate), upMode = modeOrMinusOne(up), downMode = modeOrMinusOne(down);
        long totalStarted = System.nanoTime();
        long inputH2dNanos = 0L, residual1LaunchNanos = 0L, rmsLaunchNanos = 0L;
        long ffnLaunchNanos = 0L, residual2LaunchNanos = 0L, fenceNanos = 0L;
        long finalD2hNanos = 0L, validationNanos = 0L;
        PhoenixCudaBuffer finalDevice = null;

        // V6.32.0: layer 0 uploads once; later layers borrow the previous
        // final residual directly.  The source remains valid until residual1
        // has consumed it, after which ows.input may be reused for final output.
        PhoenixCudaBuffer residualSource;
        long stage = System.nanoTime();
        if (residentBlockInput == null) {
            cuda.copyFrom(blockInput, ows.input, ows.hostInput);
            inputH2dNanos = System.nanoTime() - stage;
            H2D_NANOS.addAndGet(inputH2dNanos);
            residualSource = ows.input;
        } else {
            residualSource = residentBlockInput.device;
            inputH2dNanos = 0L;
        }

        float[] residualReference = null;
        float[] normReference = null;
        boolean postValidate = !Boolean.getBoolean("kai.cuda.postAttentionFfn.resident.certified");
        boolean handoffEndToEndValidate = residentBlockInput != null
                && !Boolean.getBoolean("kai.cuda.layerHandoff.endToEndCertified");
        boolean validate = postValidate || handoffEndToEndValidate;
        if (validate) {
            long validationStarted = System.nanoTime();
            POST_ATTN_FFN_RESIDENT_VALIDATIONS.incrementAndGet();
            if (residentBlockInput != null
                    && !materializeResidentBlockActivationLocked(residentBlockInput, blockInput, true)) {
                POST_ATTN_FFN_RESIDENT_VALIDATION_FAILURES.incrementAndGet();
                System.setProperty("kai.cuda.postAttentionFfn.resident.disabled", "true");
                return null;
            }
            float[] oReference = new float[hidden];
            stage = System.nanoTime();
            cuda.downloadInto(ows.output, oReference, ows.hostOutput);
            D2H_NANOS.addAndGet(System.nanoTime() - stage);
            residualReference = new float[hidden];
            normReference = new float[hidden];
            for (int i = 0; i < hidden; i++) residualReference[i] = blockInput[i] + oReference[i];
            rmsNormReference(residualReference, ffnNormWeight, rmsEpsilon, normReference);
            validationNanos += System.nanoTime() - validationStarted;
        }

        long gpuChainStarted = System.nanoTime();
        try {
            stage = System.nanoTime();
            primitives.residualNoSyncHot(residualSource, ows.output, fws.input, hidden);
            residual1LaunchNanos = System.nanoTime() - stage;

            stage = System.nanoTime();
            primitives.rmsNormNoSyncHot(fws.input, normWeight, ows.output, hidden, rmsEpsilon);
            rmsLaunchNanos = System.nanoTime() - stage;

            if (validate) {
                long validationStarted = System.nanoTime();
                float[] gotNorm = new float[hidden];
                stage = System.nanoTime();
                cuda.downloadInto(ows.output, gotNorm, ows.hostOutput);
                D2H_NANOS.addAndGet(System.nanoTime() - stage);
                double maxAbs = maxAbs(normReference, gotNorm);
                double maxRel = maxRel(normReference, gotNorm);
                validationNanos += System.nanoTime() - validationStarted;
                if (!Double.isFinite(maxAbs) || !Double.isFinite(maxRel)
                        || (maxAbs > 5e-4 && maxRel > 5e-3)) {
                    POST_ATTN_FFN_RESIDENT_VALIDATION_FAILURES.incrementAndGet();
                    POST_ATTN_FFN_RESIDENT_FALLBACKS.incrementAndGet();
                    if (handoffEndToEndValidate) {
                        LAYER_HANDOFF_VALIDATION_FAILURES.incrementAndGet();
                        System.setProperty("kai.cuda.layerHandoff.disabled", "true");
                    } else {
                        System.setProperty("kai.cuda.postAttentionFfn.resident.disabled", "true");
                    }
                    System.out.printf(Locale.ROOT,
                            "[KAI-CUDA-POST-ATTN-FFN-RESIDENT] validation=FAIL stage=RESIDUAL_RMSNORM maxAbs=%.9g maxRel=%.9g fallback=HOST_BOUNDARY handoffE2E=%s%n",
                            maxAbs, maxRel, handoffEndToEndValidate);
                    publishMetricsToProperties();
                    return null;
                }
            }

            stage = System.nanoTime();
            if (isOptimizedKQuant(gate) && isOptimizedKQuant(up) && isOptimizedKQuant(down)) {
                cuda.ffnKQuantPairSiluKQuantNoSync(
                        rg, gateMode, ru, upMode, gate.rows(), hidden, ows.output,
                        fws.gate, fws.up, fws.activated, rd, downMode, fws.down);
            } else if (gate.type()==KAITensorType.Q2_K && up.type()==KAITensorType.Q2_K
                    && Boolean.getBoolean("kai.cuda.q2k.gateUpPair.specialized.selected")) {
                ensureAllQResidentBridge().pairNoSync(gate,up,rg,ru,ows.output,fws.gate,fws.up,
                        "cuLaunchKernel(q2k-gateup-pair-nosync)");
                primitives.siluMulNoSyncHot(fws.gate,fws.up,fws.activated,gate.rows());
                launchQuantNoSync(down,rd,fws.activated,fws.down,"cuLaunchKernel(ffn-down-allq-nosync)");
            } else if(gate.type()==KAITensorType.Q2_K && up.type()==KAITensorType.Q2_K
                    && ensureAllQResidentBridge().q2FfnPairV3Owner(gate,up)) {
                ensureAllQResidentBridge().pairFfnV3NoSync(gate,up,rg,ru,ows.output,fws.gate,fws.up,
                        "cuLaunchKernel(q2ffn-v3-pair64-nosync)");
                primitives.siluMulNoSyncHot(fws.gate,fws.up,fws.activated,gate.rows());
                launchQuantNoSync(down,rd,fws.activated,fws.down,"cuLaunchKernel(ffn-down-allq-nosync)");
            } else {
                launchQuantNoSync(gate,rg,ows.output,fws.gate,"cuLaunchKernel(ffn-gate-allq-nosync)");
                launchQuantNoSync(up,ru,ows.output,fws.up,"cuLaunchKernel(ffn-up-allq-nosync)");
                primitives.siluMulNoSyncHot(fws.gate,fws.up,fws.activated,gate.rows());
                launchQuantNoSync(down,rd,fws.activated,fws.down,"cuLaunchKernel(ffn-down-allq-nosync)");
            }
            ffnLaunchNanos = System.nanoTime() - stage;

            float[] downReference = null;
            if (validate) {
                long validationStarted = System.nanoTime();
                downReference = new float[hidden];
                stage = System.nanoTime();
                cuda.downloadInto(fws.down, downReference, fws.hostDown);
                D2H_NANOS.addAndGet(System.nanoTime() - stage);
                validationNanos += System.nanoTime() - validationStarted;
            }

            // V6.32.0: never publish an inter-layer activation from a projection
            // workspace. Use a dedicated ping-pong device buffer so Q/O workspaces
            // cannot overwrite a live residual merely because geometry matches.
            finalDevice = materializeOutput
                    ? ows.input
                    : ensureLayerActivationOutput(hidden, residentBlockInput);
            stage = System.nanoTime();
            primitives.residualNoSyncHot(fws.input, fws.down, finalDevice, hidden);
            residual2LaunchNanos = System.nanoTime() - stage;

            // V6.32.0: explicit post-FFN fences remain centrally batched by the decoder.
            // Resident QKV and Attention are both no-sync; when this fence is deferred,
            // the next layer's exact K/V mirror D2H closes the dependency. A host
            // materialization is itself a synchronization point, so do not issue a
            // redundant explicit fence before D2H.
            if (fenceAfterBlock && !materializeOutput && !validate) {
                stage = System.nanoTime();
                primitives.synchronize();
                fenceNanos = System.nanoTime() - stage;
                POST_ATTN_FFN_FENCE_CALLS.incrementAndGet();
                LAYER_HANDOFF_FENCE_BATCHES.incrementAndGet();
            } else if (!materializeOutput) {
                LAYER_HANDOFF_DEFERRED_POST_FFN_FENCES.incrementAndGet();
            }

            if (materializeOutput || validate) {
                stage = System.nanoTime();
                cuda.downloadInto(finalDevice, blockOutput, ows.hostInput);
                finalD2hNanos = System.nanoTime() - stage;
                D2H_NANOS.addAndGet(finalD2hNanos);
                POST_ATTN_FFN_RESIDENT_FINAL_D2H_BYTES.addAndGet((long) hidden * Float.BYTES);
                if (materializeOutput) LAYER_HANDOFF_FINAL_D2H_FENCES.incrementAndGet();
            }

            if (validate) {
                long validationStarted = System.nanoTime();
                float[] finalReference = new float[hidden];
                for (int i = 0; i < hidden; i++) finalReference[i] = residualReference[i] + downReference[i];
                double maxAbs = maxAbs(finalReference, blockOutput);
                double maxRel = maxRel(finalReference, blockOutput);
                validationNanos += System.nanoTime() - validationStarted;
                if (!Double.isFinite(maxAbs) || !Double.isFinite(maxRel)
                        || (maxAbs > 5e-4 && maxRel > 5e-3)) {
                    POST_ATTN_FFN_RESIDENT_VALIDATION_FAILURES.incrementAndGet();
                    POST_ATTN_FFN_RESIDENT_FALLBACKS.incrementAndGet();
                    if (handoffEndToEndValidate) {
                        LAYER_HANDOFF_VALIDATION_FAILURES.incrementAndGet();
                        System.setProperty("kai.cuda.layerHandoff.disabled", "true");
                    } else {
                        System.setProperty("kai.cuda.postAttentionFfn.resident.disabled", "true");
                    }
                    System.out.printf(Locale.ROOT,
                            "[KAI-CUDA-POST-ATTN-FFN-RESIDENT] validation=FAIL stage=FINAL_RESIDUAL maxAbs=%.9g maxRel=%.9g fallback=HOST_BOUNDARY handoffE2E=%s%n",
                            maxAbs, maxRel, handoffEndToEndValidate);
                    publishMetricsToProperties();
                    return null;
                }
                System.setProperty("kai.cuda.postAttentionFfn.resident.certified", "true");
                if (handoffEndToEndValidate) {
                    System.setProperty("kai.cuda.layerHandoff.endToEndCertified", "true");
                    System.out.printf(Locale.ROOT,
                            "[KAI-CUDA-LAYER-HANDOFF] endToEndValidation=PASS hidden=%d maxAbs=%.9g maxRel=%.9g buffer=DEDICATED_PING_PONG%n",
                            hidden, maxAbs, maxRel);
                }
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-POST-ATTN-FFN-RESIDENT] validation=PASS hidden=%d ffn=%d route=%s/%s/%s hotParams=V6.32.0 mixedPlan=true anyQResident=true fencePolicyCentral=true qkvNoSyncResident=true sharedRope=true attentionNoSyncResident=true layerHandoff=true%n",
                        hidden, gate.rows(), gate.type(), up.type(), down.type());
            }
            // The prior activation is dead only after the complete consumer chain
            // has succeeded (including the one-time end-to-end validation).
            if (residentBlockInput != null) residentBlockInput.invalidate();
        } catch (Throwable failure) {
            throw failure;
        }

        long gpuChainNanos = System.nanoTime() - gpuChainStarted;
        POST_ATTN_FFN_RESIDENT_GPU_NANOS.addAndGet(gpuChainNanos);
        KERNEL_NANOS.addAndGet(gpuChainNanos);
        FFN_RESIDENT_KERNEL_NANOS.addAndGet(gpuChainNanos);
        long total = System.nanoTime() - totalStarted;
        TOTAL_NANOS.addAndGet(total);
        FFN_RESIDENT_TOTAL_NANOS.addAndGet(total);
        FFN_RESIDENT_DISPATCHES.incrementAndGet();
        POST_ATTN_FFN_RESIDENT_DISPATCHES.incrementAndGet();
        POST_ATTN_FFN_INPUT_H2D_NANOS.addAndGet(inputH2dNanos);
        POST_ATTN_FFN_RESIDUAL1_LAUNCH_NANOS.addAndGet(residual1LaunchNanos);
        POST_ATTN_FFN_RMSNORM_LAUNCH_NANOS.addAndGet(rmsLaunchNanos);
        POST_ATTN_FFN_FFN_LAUNCH_NANOS.addAndGet(ffnLaunchNanos);
        POST_ATTN_FFN_RESIDUAL2_LAUNCH_NANOS.addAndGet(residual2LaunchNanos);
        POST_ATTN_FFN_FENCE_NANOS.addAndGet(fenceNanos);
        if (fenceNanos > 0L) KAICudaFenceAutotuner.observeProductionFence(fenceNanos);
        POST_ATTN_FFN_FINAL_D2H_NANOS.addAndGet(finalD2hNanos);
        POST_ATTN_FFN_VALIDATION_NANOS.addAndGet(validationNanos);
        long accounted = inputH2dNanos + residual1LaunchNanos + rmsLaunchNanos + ffnLaunchNanos
                + residual2LaunchNanos + fenceNanos + finalD2hNanos + validationNanos;
        POST_ATTN_FFN_JAVA_OVERHEAD_NANOS.addAndGet(Math.max(0L, total - accounted));
        POST_ATTN_FFN_RESIDENT_AVOIDED_D2H_BYTES.addAndGet((long) hidden * Float.BYTES);
        POST_ATTN_FFN_RESIDENT_AVOIDED_H2D_BYTES.addAndGet((long) hidden * Float.BYTES);
        FFN_RESIDENT_AVOIDED_TRANSFER_BYTES.addAndGet((long) gate.rows() * Float.BYTES * 3L);
        countLogicalExecution(gate, gateMode);
        countLogicalExecution(up, upMode);
        countLogicalExecution(down, downMode);
        if (gate.type() == KAITensorType.Q4_K && up.type() == KAITensorType.Q4_K) {
            WINDOW_Q4_GATEUP_PAIR_DISPATCHES.incrementAndGet();
        }
        publishMetricsToProperties();
        return new ResidentBlockActivation(ows, finalDevice, hidden);
    }


    private PhoenixCudaBuffer ensureLayerActivationOutput(
            int hidden, ResidentBlockActivation previous) {
        if (layerActivationElements != hidden || layerActivationA == null || layerActivationB == null
                || !layerActivationA.resident() || !layerActivationB.resident()) {
            if (layerActivationA != null) try { layerActivationA.close(); } catch (Throwable ignored) { }
            if (layerActivationB != null) try { layerActivationB.close(); } catch (Throwable ignored) { }
            layerActivationA = cuda.allocateFloats(hidden);
            layerActivationB = cuda.allocateFloats(hidden);
            layerActivationElements = hidden;
        }
        if (previous != null && previous.device == layerActivationA) return layerActivationB;
        return layerActivationA;
    }


    private PhoenixCudaF32Primitives ensurePostAttentionPrimitives() {
        if (postAttentionPrimitives == null) {
            postAttentionPrimitives = PhoenixCudaF32Primitives.openShared(cuda);
        }
        return postAttentionPrimitives;
    }

    private PhoenixCudaBuffer ensurePostAttentionNormWeight(float[] weight) {
        PhoenixCudaBuffer buffer = postAttentionNormWeights.get(weight);
        if (buffer != null && buffer.resident()) return buffer;
        buffer = cuda.upload(weight);
        postAttentionNormWeights.put(weight, buffer);
        return buffer;
    }


    private static void rmsNormReference(float[] x, float[] weight, float eps, float[] out) {
        double sumSquares = 0.0d;
        for (float value : x) sumSquares += (double) value * value;
        double invRms = 1.0d / Math.sqrt(sumSquares / x.length + eps);
        for (int i = 0; i < x.length; i++) out[i] = (float) (x[i] * invRms) * weight[i];
    }

    private static double maxAbs(float[] expected, float[] actual) {
        double max = 0.0d;
        for (int i = 0; i < expected.length; i++) {
            max = Math.max(max, Math.abs((double) expected[i] - actual[i]));
        }
        return max;
    }

    private static double maxRel(float[] expected, float[] actual) {
        double max = 0.0d;
        for (int i = 0; i < expected.length; i++) {
            double delta = Math.abs((double) expected[i] - actual[i]);
            double denom = Math.max(1e-6d, Math.abs((double) expected[i]));
            max = Math.max(max, delta / denom);
        }
        return max;
    }

    private synchronized boolean executeAttentionOutputResidentLocked(
            KAILlamaWeightMatrix matrix, KAILlamaBlockKVCache cache, float[] attentionHost, float[] output) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        PhoenixCudaBuffer resident = ensureResident(matrix);
        Workspace workspace = ensureWorkspace(matrix.rows(), matrix.cols());
        long totalStarted = System.nanoTime();
        long attentionAddress = KAICudaAttentionGqaRuntime.residentAttentionDeviceAddress(cache, matrix.cols());
        if (attentionAddress == 0L) return false;
        long inputBytes = (long) matrix.cols() * Float.BYTES;
        try (PhoenixCudaBuffer directInput = cuda.aliasExternal(attentionAddress, inputBytes)) {
            if (!Boolean.getBoolean("kai.cuda.attentionOutput.resident.certified")) {
                ATTN_O_RESIDENT_VALIDATIONS.incrementAndGet();
                if (!KAICudaAttentionGqaRuntime.materializeResidentAttention(cache, attentionHost)) {
                    ATTN_O_RESIDENT_VALIDATION_FAILURES.incrementAndGet();
                    System.out.printf(Locale.ROOT, "[KAI-CUDA-ATTENTION-O-RESIDENT] validation=FAIL tensor=%s reason=LAZY_D2H_UNAVAILABLE fallback=CPU_RECOMPUTE%n", matrix.name());
                    publishMetricsToProperties();
                    return false;
                }
                float[] borrowed = new float[matrix.cols()];
                cuda.downloadInto(directInput, borrowed, workspace.hostInput);
                double maxAbs = 0.0;
                for (int i = 0; i < borrowed.length; i++) {
                    maxAbs = Math.max(maxAbs, Math.abs((double) borrowed[i] - attentionHost[i]));
                }
                if (!Double.isFinite(maxAbs) || maxAbs > 1e-6) {
                    ATTN_O_RESIDENT_VALIDATION_FAILURES.incrementAndGet();
                    System.setProperty("kai.cuda.attentionOutput.resident.disabled", "true");
                    System.out.printf(Locale.ROOT, "[KAI-CUDA-ATTENTION-O-RESIDENT] validation=FAIL tensor=%s maxAbs=%.9g fallback=LEGACY_GPU_OR_CPU%n", matrix.name(), maxAbs);
                    publishMetricsToProperties();
                    return false;
                }
                System.setProperty("kai.cuda.attentionOutput.resident.certified", "true");
                System.out.printf(Locale.ROOT, "[KAI-CUDA-ATTENTION-O-RESIDENT] validation=PASS mode=ZERO_COPY_DEVICE_POINTER tensor=%s elements=%d maxAbs=%.9g%n", matrix.name(), matrix.cols(), maxAbs);
            }
            long stageStarted = System.nanoTime();
            boolean q4Warp = matrix.type() == KAITensorType.Q4_K && useQ4Warp(matrix);
            boolean q4Tall = matrix.type() == KAITensorType.Q4_K && useQ4Tall(matrix);
            boolean q6Warp = matrix.type() == KAITensorType.Q6_K && useQ6Warp(matrix);
            Q4Role role = q4Role(matrix.name());
            launchQuantSync(matrix,resident,directInput,workspace.output,"cuLaunchKernel(attn-o-sync-anyq)");
        long kernelNanos = System.nanoTime() - stageStarted;
        ATTN_O_RESIDENT_SYNC_DISPATCHES.incrementAndGet();
        KERNEL_NANOS.addAndGet(kernelNanos);
        if (matrix.type() == KAITensorType.Q4_K) {
            Q4_KERNEL_NANOS.addAndGet(kernelNanos);
            Q4_ROLE_KERNEL_NANOS[role.ordinal()].addAndGet(kernelNanos);
            if (q4Tall) Q4_TALL_KERNEL_NANOS.addAndGet(kernelNanos);
            else if (q4Warp) Q4_WARP_KERNEL_NANOS.addAndGet(kernelNanos);
            else Q4_SERIAL_KERNEL_NANOS.addAndGet(kernelNanos);
        } else if (matrix.type() == KAITensorType.Q6_K) {
            Q6_KERNEL_NANOS.addAndGet(kernelNanos);
            if (q6Warp) Q6_WARP_KERNEL_NANOS.addAndGet(kernelNanos); else Q6_SERIAL_KERNEL_NANOS.addAndGet(kernelNanos);
        }
        stageStarted = System.nanoTime();
        cuda.downloadInto(workspace.output, output, workspace.hostOutput);
        D2H_NANOS.addAndGet(System.nanoTime() - stageStarted);
        long totalNanos = System.nanoTime() - totalStarted;
        TOTAL_NANOS.addAndGet(totalNanos);
        TOTAL_EXECUTIONS.incrementAndGet(); WINDOW_EXECUTIONS.incrementAndGet();
        if (matrix.type() == KAITensorType.Q4_K) {
            WINDOW_Q4_EXECUTIONS.incrementAndGet(); Q4_ROLE_EXECUTIONS[role.ordinal()].incrementAndGet(); Q4_TOTAL_NANOS.addAndGet(totalNanos);
            if (q4Tall) { WINDOW_Q4_TALL_EXECUTIONS.incrementAndGet(); Q4_TALL_TOTAL_NANOS.addAndGet(totalNanos); }
            else if (q4Warp) { WINDOW_Q4_WARP_EXECUTIONS.incrementAndGet(); Q4_WARP_TOTAL_NANOS.addAndGet(totalNanos); }
            else { WINDOW_Q4_SERIAL_EXECUTIONS.incrementAndGet(); Q4_SERIAL_TOTAL_NANOS.addAndGet(totalNanos); }
        } else if (matrix.type() == KAITensorType.Q6_K) {
            WINDOW_Q6_EXECUTIONS.incrementAndGet(); Q6_TOTAL_NANOS.addAndGet(totalNanos);
            if (q6Warp) { WINDOW_Q6_WARP_EXECUTIONS.incrementAndGet(); Q6_WARP_TOTAL_NANOS.addAndGet(totalNanos); }
            else { WINDOW_Q6_SERIAL_EXECUTIONS.incrementAndGet(); Q6_SERIAL_TOTAL_NANOS.addAndGet(totalNanos); }
        }
            ATTN_O_RESIDENT_DISPATCHES.incrementAndGet();
            ATTN_O_RESIDENT_DIRECT_BYTES.addAndGet(inputBytes);
            ATTN_O_RESIDENT_AVOIDED_D2D_BYTES.addAndGet(inputBytes);
            ATTN_O_RESIDENT_AVOIDED_H2D_BYTES.addAndGet(inputBytes);
            return true;
        }
    }

    private synchronized boolean executeLocked(
            KAILlamaWeightMatrix matrix, float[] vector, float[] output) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        PhoenixCudaBuffer resident = ensureResident(matrix);
        Workspace workspace = ensureWorkspace(matrix.rows(), matrix.cols());

        long totalStarted = System.nanoTime();
        long stageStarted = totalStarted;
        cuda.copyFrom(vector, workspace.input, workspace.hostInput);
        H2D_NANOS.addAndGet(System.nanoTime() - stageStarted);

        stageStarted = System.nanoTime();
        boolean q4Warp = false;
        boolean q4Tall = false;
        boolean q6Warp = false;
        Q4Role q4Role = Q4Role.OTHER;
        if (matrix.type() == KAITensorType.Q4_K) {
            q4Tall = useQ4Tall(matrix);
            q4Warp = !q4Tall && useQ4Warp(matrix);
            q4Role = q4Role(matrix.name());
            if (q4Tall) {
                cuda.matvecQ4KTall(resident, matrix.rows(), matrix.cols(), workspace.input, workspace.output);
            } else if (q4Warp) {
                cuda.matvecQ4KWarp(resident, matrix.rows(), matrix.cols(), workspace.input, workspace.output);
            } else {
                cuda.matvecQ4K(resident, matrix.rows(), matrix.cols(), workspace.input, workspace.output);
            }
        } else if (matrix.type() == KAITensorType.Q6_K) {
            q6Warp = useQ6Warp(matrix);
            if (q6Warp) {
                cuda.matvecQ6KWarp(resident, matrix.rows(), matrix.cols(), workspace.input, workspace.output);
            } else {
                cuda.matvecQ6K(resident, matrix.rows(), matrix.cols(), workspace.input, workspace.output);
            }
        } else if (KAICudaAllQResidentBridge.supports(matrix.type())) {
            // V6.32.0 host-visible compatibility must respect the same backend
            // owner as the resident chain. In particular Q3 FFN_DOWN cannot
            // silently route back through generic after its specialization won.
            KAICudaAllQResidentBridge bridge = ensureAllQResidentBridge();
            if (bridge.q3DownOwner(matrix)) {
                bridge.noSync(matrix,resident,workspace.input,workspace.output,
                        "cuLaunchKernel(allq-production-owner-q3down)");
                ensurePostAttentionPrimitives().synchronize();
            } else {
                bridge.sync(matrix,resident,workspace.input,workspace.output,
                        "cuLaunchKernel(allq-production-sync-"+matrix.type().name().toLowerCase(Locale.ROOT)+")");
            }
        } else {
            throw new IllegalArgumentException("Unsupported CUDA K-quant type " + matrix.type());
        }
        long kernelNanos = System.nanoTime() - stageStarted;
        KERNEL_NANOS.addAndGet(kernelNanos);
        if (matrix.type() == KAITensorType.Q4_K) {
            Q4_KERNEL_NANOS.addAndGet(kernelNanos);
            if (q4Tall) Q4_TALL_KERNEL_NANOS.addAndGet(kernelNanos);
            else if (q4Warp) Q4_WARP_KERNEL_NANOS.addAndGet(kernelNanos);
            else Q4_SERIAL_KERNEL_NANOS.addAndGet(kernelNanos);
            Q4_ROLE_KERNEL_NANOS[q4Role.ordinal()].addAndGet(kernelNanos);
        } else if (matrix.type() == KAITensorType.Q6_K) {
            Q6_KERNEL_NANOS.addAndGet(kernelNanos);
            if (q6Warp) Q6_WARP_KERNEL_NANOS.addAndGet(kernelNanos);
            else Q6_SERIAL_KERNEL_NANOS.addAndGet(kernelNanos);
        }

        stageStarted = System.nanoTime();
        cuda.downloadInto(workspace.output, output, workspace.hostOutput);
        D2H_NANOS.addAndGet(System.nanoTime() - stageStarted);
        long totalNanos = System.nanoTime() - totalStarted;
        TOTAL_NANOS.addAndGet(totalNanos);

        TOTAL_EXECUTIONS.incrementAndGet();
        WINDOW_EXECUTIONS.incrementAndGet();
        if (matrix.type() == KAITensorType.Q4_K) {
            WINDOW_Q4_EXECUTIONS.incrementAndGet();
            Q4_ROLE_EXECUTIONS[q4Role.ordinal()].incrementAndGet();
            Q4_TOTAL_NANOS.addAndGet(totalNanos);
            if (q4Tall) {
                WINDOW_Q4_TALL_EXECUTIONS.incrementAndGet();
                Q4_TALL_TOTAL_NANOS.addAndGet(totalNanos);
            } else if (q4Warp) {
                WINDOW_Q4_WARP_EXECUTIONS.incrementAndGet();
                Q4_WARP_TOTAL_NANOS.addAndGet(totalNanos);
            } else {
                WINDOW_Q4_SERIAL_EXECUTIONS.incrementAndGet();
                Q4_SERIAL_TOTAL_NANOS.addAndGet(totalNanos);
            }
        } else if (matrix.type() == KAITensorType.Q6_K) {
            WINDOW_Q6_EXECUTIONS.incrementAndGet();
            Q6_TOTAL_NANOS.addAndGet(totalNanos);
            if (q6Warp) {
                WINDOW_Q6_WARP_EXECUTIONS.incrementAndGet();
                Q6_WARP_TOTAL_NANOS.addAndGet(totalNanos);
            } else {
                WINDOW_Q6_SERIAL_EXECUTIONS.incrementAndGet();
                Q6_SERIAL_TOTAL_NANOS.addAndGet(totalNanos);
            }
        }
        return true;
    }

    private synchronized GpuLogitsResult executeFinalBoundaryGreedyResidentLocked(
            KAILlamaWeightMatrix matrix,ResidentPrefillLayerActivation activation,int rowIndex,float[] decodedReference,float[] normWeight,float eps){
        if(closed)throw new IllegalStateException("CUDA K-quant runtime closed");
        PhoenixCudaBuffer resident=ensureResident(matrix);Workspace workspace=ensureWorkspace(matrix.rows(),matrix.cols());PhoenixCudaBuffer norm=ensurePostAttentionNormWeight(normWeight);
        long totalStarted=System.nanoTime();long rowBytes=(long)matrix.cols()*Float.BYTES;
        try(PhoenixCudaBuffer row=cuda.aliasExternal(activation.device.deviceAddress()+(long)rowIndex*rowBytes,rowBytes)){
            long stage=System.nanoTime();ensurePostAttentionPrimitives().rmsNormNoSyncHot(row,norm,workspace.input,matrix.cols(),eps);FINAL_BOUNDARY_RMSNORM_NANOS.addAndGet(System.nanoTime()-stage);
            stage=System.nanoTime();cuda.matvecQ6KWarpArgmax(resident,matrix.rows(),matrix.cols(),workspace.input,workspace.output,workspace.argmaxIndex);long outputNs=System.nanoTime()-stage;FINAL_BOUNDARY_OUTPUT_NANOS.addAndGet(outputNs);KERNEL_NANOS.addAndGet(outputNs);Q6_KERNEL_NANOS.addAndGet(outputNs);Q6_WARP_KERNEL_NANOS.addAndGet(outputNs);LOGITS_ARGMAX_NANOS.addAndGet(outputNs);
            boolean certified=Boolean.getBoolean("kai.cuda.finalBoundary.certified");
            if(!certified&&decodedReference!=null){int check=Math.min(32,matrix.cols());float[] gpuNorm=cuda.download(workspace.input,check);float[] reference=new float[matrix.cols()];rmsNormReference(decodedReference,normWeight,eps,reference);double ma=0,mr=0;for(int i=0;i<check;i++){double d=Math.abs((double)gpuNorm[i]-reference[i]);ma=Math.max(ma,d);mr=Math.max(mr,d/(Math.abs(reference[i])+1e-5));}certified=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=5e-4||mr<=5e-3);System.setProperty("kai.cuda.finalBoundary.certified",Boolean.toString(certified));if(certified)FINAL_BOUNDARY_CERTIFICATIONS.incrementAndGet();else FINAL_BOUNDARY_CERT_FAILURES.incrementAndGet();if(!certified)return null;}
            stage=System.nanoTime();int token=cuda.downloadInt(workspace.argmaxIndex,workspace.hostArgmax);long d2h=System.nanoTime()-stage;FINAL_BOUNDARY_D2H_NANOS.addAndGet(d2h);D2H_NANOS.addAndGet(d2h);LOGITS_TOKEN_D2H_NANOS.addAndGet(d2h);
            long totalNs=System.nanoTime()-totalStarted;FINAL_BOUNDARY_TOTAL_NANOS.addAndGet(totalNs);FINAL_BOUNDARY_DISPATCHES.incrementAndGet();LOGITS_GPU_EXECUTIONS.incrementAndGet();System.setProperty("kai.cuda.finalBoundary.resident","true");long avoided=Math.max(0L,(long)matrix.rows()*Float.BYTES-Integer.BYTES);LOGITS_AVOIDED_D2H_BYTES.addAndGet(avoided);logitsGeneration++;lastLogitsWorkspace=workspace;lastLogitsRows=matrix.rows();return new GpuLogitsResult(new GpuLogitsHandle(logitsGeneration,matrix.rows(),token),token,totalNs/1_000_000.0,avoided);
        }
    }

    private synchronized GpuLogitsResult executeFinalBoundaryGreedyLocked(
            KAILlamaWeightMatrix matrix, float[] decoded, float[] normWeight, float eps) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        PhoenixCudaBuffer resident = ensureResident(matrix);
        Workspace workspace = ensureWorkspace(matrix.rows(), matrix.cols());
        if (finalBoundaryRaw == null || !finalBoundaryRaw.resident() || finalBoundaryElements != matrix.cols()) {
            if (finalBoundaryRaw != null) try { finalBoundaryRaw.close(); } catch (Throwable ignored) { }
            finalBoundaryRaw = cuda.allocateFloats(matrix.cols());
            finalBoundaryElements = matrix.cols();
        }
        PhoenixCudaBuffer norm = ensurePostAttentionNormWeight(normWeight);

        long totalStarted = System.nanoTime();
        long stage = totalStarted;
        cuda.copyFrom(decoded, finalBoundaryRaw, workspace.hostInput);
        FINAL_BOUNDARY_H2D_NANOS.addAndGet(System.nanoTime() - stage);

        stage = System.nanoTime();
        ensurePostAttentionPrimitives().rmsNormNoSyncHot(
                finalBoundaryRaw, norm, workspace.input, matrix.cols(), eps);
        FINAL_BOUNDARY_RMSNORM_NANOS.addAndGet(System.nanoTime() - stage);

        stage = System.nanoTime();
        cuda.matvecQ6KWarpArgmax(resident, matrix.rows(), matrix.cols(),
                workspace.input, workspace.output, workspace.argmaxIndex);
        long outputNs = System.nanoTime() - stage;
        FINAL_BOUNDARY_OUTPUT_NANOS.addAndGet(outputNs);
        KERNEL_NANOS.addAndGet(outputNs);
        Q6_KERNEL_NANOS.addAndGet(outputNs);
        Q6_WARP_KERNEL_NANOS.addAndGet(outputNs);
        LOGITS_ARGMAX_NANOS.addAndGet(outputNs);

        boolean certified = Boolean.getBoolean("kai.cuda.finalBoundary.certified");
        if (!certified) {
            int check = Math.min(32, matrix.cols());
            float[] gpuNorm = cuda.download(workspace.input, check);
            float[] reference = new float[matrix.cols()];
            rmsNormReference(decoded, normWeight, eps, reference);
            double ma = 0.0, mr = 0.0;
            for (int i = 0; i < check; i++) {
                double d = Math.abs((double) gpuNorm[i] - reference[i]);
                ma = Math.max(ma, d);
                mr = Math.max(mr, d / (Math.abs(reference[i]) + 1.0e-5));
            }
            certified = Double.isFinite(ma) && Double.isFinite(mr)
                    && (ma <= 5.0e-4 || mr <= 5.0e-3);
            System.setProperty("kai.cuda.finalBoundary.certified", Boolean.toString(certified));
            System.setProperty("kai.cuda.finalBoundary.cert.maxAbs", String.format(Locale.ROOT, "%.9g", ma));
            System.setProperty("kai.cuda.finalBoundary.cert.maxRel", String.format(Locale.ROOT, "%.9g", mr));
            if (certified) FINAL_BOUNDARY_CERTIFICATIONS.incrementAndGet();
            else FINAL_BOUNDARY_CERT_FAILURES.incrementAndGet();
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-FINAL-BOUNDARY-CERT] hidden=%d rowsChecked=%d maxAbs=%.9g maxRel=%.9g RESULT=%s stableBaseline=V6.32.0%n",
                    matrix.cols(), check, ma, mr, certified ? "PASS" : "REJECT");
            if (!certified) {
                FINAL_BOUNDARY_FALLBACKS.incrementAndGet();
                System.setProperty("kai.cuda.finalBoundary.active", "false");
                return null;
            }
        }

        stage = System.nanoTime();
        int token = cuda.downloadInt(workspace.argmaxIndex, workspace.hostArgmax);
        long d2h = System.nanoTime() - stage;
        FINAL_BOUNDARY_D2H_NANOS.addAndGet(d2h);
        D2H_NANOS.addAndGet(d2h);
        LOGITS_TOKEN_D2H_NANOS.addAndGet(d2h);

        long totalNs = System.nanoTime() - totalStarted;
        FINAL_BOUNDARY_TOTAL_NANOS.addAndGet(totalNs);
        FINAL_BOUNDARY_DISPATCHES.incrementAndGet();
        System.setProperty("kai.cuda.finalBoundary.active", "true");

        TOTAL_NANOS.addAndGet(totalNs);
        Q6_TOTAL_NANOS.addAndGet(totalNs);
        Q6_WARP_TOTAL_NANOS.addAndGet(totalNs);
        TOTAL_EXECUTIONS.incrementAndGet();
        WINDOW_EXECUTIONS.incrementAndGet();
        WINDOW_Q6_EXECUTIONS.incrementAndGet();
        WINDOW_Q6_WARP_EXECUTIONS.incrementAndGet();
        LOGITS_GPU_EXECUTIONS.incrementAndGet();
        long fullBytes = (long) matrix.rows() * Float.BYTES;
        long avoided = Math.max(0L, fullBytes - Integer.BYTES);
        LOGITS_AVOIDED_D2H_BYTES.addAndGet(avoided);
        long generation = ++logitsGeneration;
        lastLogitsWorkspace = workspace;
        lastLogitsRows = matrix.rows();
        GpuLogitsHandle handle = new GpuLogitsHandle(generation, matrix.rows(), token);
        return new GpuLogitsResult(handle, token, totalNs / 1_000_000.0, avoided);
    }

    private synchronized GpuLogitsResult executeOutputGreedyLocked(
            KAILlamaWeightMatrix matrix, float[] vector) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        if (vector == null || vector.length != matrix.cols())
            throw new IllegalArgumentException("output logits input width mismatch");
        PhoenixCudaBuffer resident = ensureResident(matrix);
        Workspace workspace = ensureWorkspace(matrix.rows(), matrix.cols());

        long totalStarted = System.nanoTime();
        long stageStarted = totalStarted;
        cuda.copyFrom(vector, workspace.input, workspace.hostInput);
        H2D_NANOS.addAndGet(System.nanoTime() - stageStarted);

        stageStarted = System.nanoTime();
        cuda.matvecQ6KWarpArgmax(resident, matrix.rows(), matrix.cols(),
                workspace.input, workspace.output, workspace.argmaxIndex);
        long pipelineKernelNanos = System.nanoTime() - stageStarted;
        KERNEL_NANOS.addAndGet(pipelineKernelNanos);
        Q6_KERNEL_NANOS.addAndGet(pipelineKernelNanos);
        Q6_WARP_KERNEL_NANOS.addAndGet(pipelineKernelNanos);
        LOGITS_ARGMAX_NANOS.addAndGet(pipelineKernelNanos);

        stageStarted = System.nanoTime();
        int token = cuda.downloadInt(workspace.argmaxIndex, workspace.hostArgmax);
        long tokenD2hNanos = System.nanoTime() - stageStarted;
        D2H_NANOS.addAndGet(tokenD2hNanos);
        LOGITS_TOKEN_D2H_NANOS.addAndGet(tokenD2hNanos);

        long totalNanos = System.nanoTime() - totalStarted;
        TOTAL_NANOS.addAndGet(totalNanos);
        Q6_TOTAL_NANOS.addAndGet(totalNanos);
        Q6_WARP_TOTAL_NANOS.addAndGet(totalNanos);
        TOTAL_EXECUTIONS.incrementAndGet();
        WINDOW_EXECUTIONS.incrementAndGet();
        WINDOW_Q6_EXECUTIONS.incrementAndGet();
        WINDOW_Q6_WARP_EXECUTIONS.incrementAndGet();
        LOGITS_GPU_EXECUTIONS.incrementAndGet();

        long fullBytes = (long) matrix.rows() * Float.BYTES;
        long avoided = Math.max(0L, fullBytes - Integer.BYTES);
        LOGITS_AVOIDED_D2H_BYTES.addAndGet(avoided);
        long generation = ++logitsGeneration;
        lastLogitsWorkspace = workspace;
        lastLogitsRows = matrix.rows();
        GpuLogitsHandle handle = new GpuLogitsHandle(generation, matrix.rows(), token);
        return new GpuLogitsResult(handle, token, totalNanos / 1_000_000.0, avoided);
    }

    private synchronized float[] materializeGpuLogitsLocked(GpuLogitsHandle handle) {
        if (closed) throw new IllegalStateException("CUDA K-quant runtime closed");
        if (handle.generation() != logitsGeneration || lastLogitsWorkspace == null
                || handle.size() != lastLogitsRows) {
            throw new IllegalStateException("GPU logits handle is no longer current");
        }
        float[] output = new float[handle.size()];
        long started = System.nanoTime();
        cuda.downloadInto(lastLogitsWorkspace.output, output, lastLogitsWorkspace.hostOutput);
        long nanos = System.nanoTime() - started;
        D2H_NANOS.addAndGet(nanos);
        LOGITS_FULL_D2H_NANOS.addAndGet(nanos);
        LOGITS_FULL_D2H_BYTES.addAndGet((long) output.length * Float.BYTES);
        return output;
    }

    /** V6.32.0: tall Q4 is restricted to real Gate/Up selection. */
    private static boolean useQ4Tall(KAILlamaWeightMatrix matrix) {
        if (matrix == null || matrix.type() != KAITensorType.Q4_K
                || !Boolean.getBoolean("kai.cuda.matvec.q4k.tall.certified")
                || !Boolean.getBoolean("kai.cuda.q4k.tall.gateUp.selected")) return false;
        String name = matrix.name();
        return matrix.cols() == 3584
                && (name.endsWith(".ffn_gate.weight") || name.endsWith(".ffn_up.weight"));
    }

    /** Q4 warp is chosen only by a real-tensor geometry A/B gate. */
    private static boolean useQ4Warp(KAILlamaWeightMatrix matrix) {
        if (matrix == null || matrix.type() != KAITensorType.Q4_K
                || !Boolean.getBoolean("kai.cuda.matvec.q4k.warp.certified")) return false;
        return Boolean.getBoolean(KAICudaQ4KWarpGeometryProbe.geometryProperty(
                matrix.rows(), matrix.cols()));
    }

    /**
     * Q6 FFN-down keeps the certified warp path. output.weight may also use warp,
     * but only when its independent real-tensor A/B benchmark selected it.
     */
    private static boolean useQ6Warp(KAILlamaWeightMatrix matrix) {
        if (matrix == null || matrix.type() != KAITensorType.Q6_K
                || !Boolean.getBoolean("kai.cuda.matvec.q6k.warp.certified")) return false;
        if (matrix.name().contains(".ffn_down.weight") && matrix.cols() >= 8192) return true;
        return matrix.name().equals("output.weight")
                && Boolean.getBoolean("kai.cuda.q6k.outputWarp.selected");
    }

    private static Q4Role q4Role(String name) {
        if (name == null) return Q4Role.OTHER;
        if (name.endsWith(".attn_q.weight")) return Q4Role.ATTN_Q;
        if (name.endsWith(".attn_k.weight")) return Q4Role.ATTN_K;
        if (name.endsWith(".attn_v.weight")) return Q4Role.ATTN_V;
        if (name.endsWith(".attn_output.weight")) return Q4Role.ATTN_O;
        if (name.endsWith(".ffn_gate.weight")) return Q4Role.FFN_GATE;
        if (name.endsWith(".ffn_up.weight")) return Q4Role.FFN_UP;
        if (name.endsWith(".ffn_down.weight")) return Q4Role.FFN_DOWN;
        return Q4Role.OTHER;
    }

    private PhoenixCudaBuffer ensureResident(KAILlamaWeightMatrix matrix) {
        boolean isExpert = matrix.name().contains("#expert=");
        long expertBudget = 0L;
        if (isExpert) {
            // Default is zero: experimental GPU experts remain disabled.
            long mib = Long.getLong("kai.moe.cuda.cacheMiB", 0L);
            if (mib <= 0 || mib > Long.MAX_VALUE / (1024L * 1024L))
                throw new IllegalStateException("Invalid MoE CUDA cache budget");
            expertBudget = mib * 1024L * 1024L;
            long bytes = matrix.packedSegmentForCuda().byteSize();
            for (KAILlamaWeightMatrix evicted : moeExpertCache.admit(matrix, bytes, expertBudget)) {
                PhoenixCudaBuffer old = weights.remove(evicted);
                weightHandles.remove(evicted);
                if (old != null) {
                    long freed = old.byteSize();
                    try { old.close(); } catch (Throwable ignored) { }
                    VRAM_BYTES.addAndGet(-freed);
                    RESIDENT_TENSORS.decrementAndGet();
                    if (evicted.type() == KAITensorType.Q4_K) RESIDENT_Q4_TENSORS.decrementAndGet();
                    if (evicted.type() == KAITensorType.Q6_K) RESIDENT_Q6_TENSORS.decrementAndGet();
                }
            }
            System.setProperty("kai.moe.cuda.cacheResidentBytes",Long.toString(moeExpertCache.bytes()));
            System.setProperty("kai.moe.cuda.cacheEvictions",Long.toString(moeExpertCache.evictions()));
        }
        PhoenixCudaBuffer resident = weights.get(matrix);
        if (resident != null) return resident;
        long uploadStarted = System.nanoTime();
        try {
            resident = cuda.upload(matrix.packedSegmentForCuda());
        } catch (Throwable failed) {
            if (isExpert) moeExpertCache.forget(matrix);
            throw failed;
        }
        WEIGHT_UPLOAD_NANOS.addAndGet(System.nanoTime() - uploadStarted);
        weights.put(matrix, resident);
        weightHandles.put(matrix, KAICudaResidentWeightHandle.of(matrix,resident));
        System.setProperty("kai.cuda.residentWeightHandles",Integer.toString(weightHandles.size()));
        TENSOR_UPLOADS.incrementAndGet();
        RESIDENT_TENSORS.incrementAndGet();
        if (matrix.type() == KAITensorType.Q4_K) RESIDENT_Q4_TENSORS.incrementAndGet();
        if (matrix.type() == KAITensorType.Q6_K) RESIDENT_Q6_TENSORS.incrementAndGet();
        VRAM_BYTES.addAndGet(resident.byteSize());
        return resident;
    }


    private PrefillLayerWorkspace ensurePrefillLayerWorkspace(int batch,int hidden,int ffn){
        PrefillLayerWorkspace ws=prefillLayerWorkspace;
        if(ws!=null&&ws.batch==batch&&ws.hidden==hidden&&ws.ffn==ffn)return ws;
        // v6.54.61: never recycle the workspace while its ws.output is the
        // current layer's sole valid activation. The caller can fall back to
        // materialization from that live output and then clear the activation.
        ResidentPrefillLayerActivation active=currentPrefillLayerActivation;
        if(ws!=null&&KAIPrefillResidentLifetimePolicy.wouldRecycleLiveOutput(
                active!=null&&active.valid,active!=null&&active.device==ws.output)){
            PREFILL_LAYER_WORKSPACE_RESIZE_BLOCKED.incrementAndGet();
            System.setProperty("kai.cuda.prefill.layerResident.workspace.lastFailure",
                    "ACTIVE_RESIDENT_OUTPUT_PREVENTS_RESIZE");
            System.out.println("[KAI-CUDA-PREFILL-WORKSPACE] status=RESIZE_DEFERRED"
                    +" reason=ACTIVE_RESIDENT_OUTPUT layer="+active.layer
                    +" generation="+active.generation
                    +" oldBatch="+ws.batch+" oldHidden="+ws.hidden+" oldFfn="+ws.ffn
                    +" newBatch="+batch+" newHidden="+hidden+" newFfn="+ffn);
            throw new IllegalStateException("ACTIVE_RESIDENT_PREFILL_OUTPUT_PREVENTS_WORKSPACE_RESIZE");
        }
        if(ws!=null){
            // Shape changes are rare; finish pending GPU writes before closing
            // the old buffers. No extra fence is introduced in the hot path.
            cuda.synchronizeDefaultStream("prefill-workspace-resize");
            prefillLayerWorkspace=null;
            try{ws.close();}catch(Throwable ignored){}
        }
        Arena host=Arena.ofShared();PhoenixCudaBuffer input=null,attnO=null,residual=null,norm=null,gate=null,up=null,activated=null,down=null,output=null;
        try{int h=Math.multiplyExact(batch,hidden),m=Math.multiplyExact(batch,ffn);input=cuda.allocateFloats(h);attnO=cuda.allocateFloats(h);residual=cuda.allocateFloats(h);norm=cuda.allocateFloats(h);gate=cuda.allocateFloats(m);up=cuda.allocateFloats(m);activated=cuda.allocateFloats(m);down=cuda.allocateFloats(h);output=cuda.allocateFloats(h);
            ws=new PrefillLayerWorkspace(batch,hidden,ffn,input,attnO,residual,norm,gate,up,activated,down,output,host,host.allocate((long)h*Float.BYTES,Float.BYTES),host.allocate((long)h*Float.BYTES,Float.BYTES));prefillLayerWorkspace=ws;return ws;
        }catch(Throwable t){for(PhoenixCudaBuffer b:new PhoenixCudaBuffer[]{output,down,activated,up,gate,norm,residual,attnO,input})if(b!=null)try{b.close();}catch(Throwable ignored){}try{host.close();}catch(Throwable ignored){}throw t;}
    }

    private MixedFfnBatchWorkspace ensureMixedFfnBatchWorkspace(int embed,int ffn,int batch){
        for(MixedFfnBatchWorkspace ws:mixedFfnBatchWorkspaces)if(ws.embed==embed&&ws.ffn==ffn&&ws.batch==batch)return ws;
        MixedFfnBatchWorkspace ws=createMixedFfnBatchWorkspace(embed,ffn,batch);
        mixedFfnBatchWorkspaces.add(ws);
        return ws;
    }

    private MixedFfnBatchWorkspace createMixedFfnBatchWorkspace(int embed,int ffn,int batch){
        PhoenixCudaBuffer input=null,gate=null,up=null,activated=null,down=null;
        Arena host=Arena.ofShared();
        try{
            int in=Math.multiplyExact(batch,embed),mid=Math.multiplyExact(batch,ffn),out=in;
            input=cuda.allocateFloats(in);gate=cuda.allocateFloats(mid);up=cuda.allocateFloats(mid);
            activated=cuda.allocateFloats(mid);down=cuda.allocateFloats(out);
            return new MixedFfnBatchWorkspace(embed,ffn,batch,input,gate,up,activated,down,host,
                    host.allocate((long)in*Float.BYTES,Float.BYTES),
                    host.allocate((long)out*Float.BYTES,Float.BYTES));
        }catch(Throwable t){
            if(down!=null)try{down.close();}catch(Throwable ignored){}
            if(activated!=null)try{activated.close();}catch(Throwable ignored){}
            if(up!=null)try{up.close();}catch(Throwable ignored){}
            if(gate!=null)try{gate.close();}catch(Throwable ignored){}
            if(input!=null)try{input.close();}catch(Throwable ignored){}
            try{host.close();}catch(Throwable ignored){}
            throw t;
        }
    }

    private PrefillQkvBatchWorkspace ensurePrefillQkvBatchWorkspace(
            int qRows, int kRows, int vRows, int cols, int batch) {
        for (PrefillQkvBatchWorkspace ws : prefillQkvBatchWorkspaces) {
            if (ws.qRows==qRows && ws.kRows==kRows && ws.vRows==vRows && ws.cols==cols && ws.batch==batch) return ws;
        }
        PhoenixCudaBuffer input=null,q=null,k=null,v=null;
        Arena host=Arena.ofShared();
        try {
            int inElements=Math.multiplyExact(batch,cols);
            int qElements=Math.multiplyExact(batch,qRows), kElements=Math.multiplyExact(batch,kRows), vElements=Math.multiplyExact(batch,vRows);
            input=cuda.allocateFloats(inElements); q=cuda.allocateFloats(qElements); k=cuda.allocateFloats(kElements); v=cuda.allocateFloats(vElements);
            PrefillQkvBatchWorkspace ws=new PrefillQkvBatchWorkspace(qRows,kRows,vRows,cols,batch,input,q,k,v,host,
                    host.allocate((long)inElements*Float.BYTES,Float.BYTES),
                    host.allocate((long)qElements*Float.BYTES,Float.BYTES),
                    host.allocate((long)kElements*Float.BYTES,Float.BYTES),
                    host.allocate((long)vElements*Float.BYTES,Float.BYTES));
            prefillQkvBatchWorkspaces.add(ws); return ws;
        } catch(Throwable t) {
            if(v!=null)try{v.close();}catch(Throwable ignored){}
            if(k!=null)try{k.close();}catch(Throwable ignored){}
            if(q!=null)try{q.close();}catch(Throwable ignored){}
            if(input!=null)try{input.close();}catch(Throwable ignored){}
            try{host.close();}catch(Throwable ignored){}
            throw t;
        }
    }

    private PrefillBatchWorkspace ensurePrefillBatchWorkspace(int rows, int cols, int batch) {
        for (PrefillBatchWorkspace ws : prefillBatchWorkspaces) {
            if (ws.rows == rows && ws.cols == cols && ws.batch == batch) return ws;
        }
        PrefillBatchWorkspace ws = createPrefillBatchWorkspace(rows, cols, batch);
        prefillBatchWorkspaces.add(ws);
        return ws;
    }

    private PrefillBatchWorkspace createPrefillBatchWorkspace(int rows, int cols, int batch) {
        PhoenixCudaBuffer input = null, output = null;
        Arena host = Arena.ofShared();
        try {
            int inElements = Math.multiplyExact(batch, cols);
            int outElements = Math.multiplyExact(batch, rows);
            input = cuda.allocateFloats(inElements);
            output = cuda.allocateFloats(outElements);
            return new PrefillBatchWorkspace(rows, cols, batch, input, output, host,
                    host.allocate((long) inElements * Float.BYTES, Float.BYTES),
                    host.allocate((long) outElements * Float.BYTES, Float.BYTES));
        } catch (Throwable t) {
            if (output != null) try { output.close(); } catch (Throwable ignored) { }
            if (input != null) try { input.close(); } catch (Throwable ignored) { }
            try { host.close(); } catch (Throwable ignored) { }
            throw t;
        }
    }

    private Workspace ensureWorkspace(int rows, int cols) {
        Workspace workspace = workspaceFor(rows, cols);
        if (workspace != null) return workspace;
        long setupStarted = System.nanoTime();
        workspace = createWorkspace(rows, cols);
        WORKSPACE_SETUP_NANOS.addAndGet(System.nanoTime() - setupStarted);
        workspaces.add(workspace);
        return workspace;
    }

    private Workspace workspaceFor(int rows, int cols) {
        for (Workspace workspace : workspaces) {
            if (workspace.rows == rows && workspace.cols == cols) return workspace;
        }
        return null;
    }

    private Workspace createWorkspace(int rows, int cols) {
        PhoenixCudaBuffer input = null;
        PhoenixCudaBuffer output = null;
        PhoenixCudaBuffer argmaxIndex = null;
        Arena hostArena = Arena.ofShared();
        try {
            input = cuda.upload(new float[cols]);
            output = cuda.upload(new float[rows]);
            argmaxIndex = cuda.allocateFloats(1);
            MemorySegment hostInput = hostArena.allocate((long) cols * Float.BYTES, Float.BYTES);
            MemorySegment hostOutput = hostArena.allocate((long) rows * Float.BYTES, Float.BYTES);
            MemorySegment hostArgmax = hostArena.allocate(ValueLayout.JAVA_INT);
            return new Workspace(rows, cols, input, output, argmaxIndex, hostArena, hostInput, hostOutput, hostArgmax);
        } catch (Throwable failure) {
            if (argmaxIndex != null) try { argmaxIndex.close(); } catch (Throwable ignored) { }
            if (output != null) try { output.close(); } catch (Throwable ignored) { }
            if (input != null) try { input.close(); } catch (Throwable ignored) { }
            try { hostArena.close(); } catch (Throwable ignored) { }
            throw failure;
        }
    }

    private PairWorkspace ensurePairWorkspace(int rows, int cols) {
        for (PairWorkspace workspace : pairWorkspaces) {
            if (workspace.rows == rows && workspace.cols == cols) return workspace;
        }
        long setupStarted = System.nanoTime();
        PairWorkspace workspace = createPairWorkspace(rows, cols);
        WORKSPACE_SETUP_NANOS.addAndGet(System.nanoTime() - setupStarted);
        pairWorkspaces.add(workspace);
        return workspace;
    }

    private PairWorkspace createPairWorkspace(int rows, int cols) {
        PhoenixCudaBuffer input = null, outputA = null, outputB = null;
        Arena hostArena = Arena.ofShared();
        try {
            input = cuda.upload(new float[cols]);
            outputA = cuda.upload(new float[rows]);
            outputB = cuda.upload(new float[rows]);
            MemorySegment hostInput = hostArena.allocate((long) cols * Float.BYTES, Float.BYTES);
            MemorySegment hostOutputA = hostArena.allocate((long) rows * Float.BYTES, Float.BYTES);
            MemorySegment hostOutputB = hostArena.allocate((long) rows * Float.BYTES, Float.BYTES);
            return new PairWorkspace(rows, cols, input, outputA, outputB, hostArena,
                    hostInput, hostOutputA, hostOutputB);
        } catch (Throwable failure) {
            if (outputB != null) try { outputB.close(); } catch (Throwable ignored) { }
            if (outputA != null) try { outputA.close(); } catch (Throwable ignored) { }
            if (input != null) try { input.close(); } catch (Throwable ignored) { }
            try { hostArena.close(); } catch (Throwable ignored) { }
            throw failure;
        }
    }


    private QkvWorkspace ensureQkvWorkspace(int rowsA, int rowsB, int rowsC, int cols) {
        for (QkvWorkspace ws : qkvWorkspaces) {
            if (ws.rowsA == rowsA && ws.rowsB == rowsB && ws.rowsC == rowsC && ws.cols == cols) {
                ACTIVATION_WORKSPACE_REUSES.incrementAndGet();
                return ws;
            }
        }
        long started = System.nanoTime();
        QkvWorkspace ws = createQkvWorkspace(rowsA, rowsB, rowsC, cols);
        WORKSPACE_SETUP_NANOS.addAndGet(System.nanoTime() - started);
        qkvWorkspaces.add(ws);
        ACTIVATION_WORKSPACE_CREATES.incrementAndGet();
        ACTIVATION_WORKSPACE_DEVICE_BYTES.addAndGet((long)(cols + rowsA + rowsB + rowsC) * Float.BYTES);
        return ws;
    }

    private QkvWorkspace createQkvWorkspace(int rowsA, int rowsB, int rowsC, int cols) {
        PhoenixCudaBuffer input = null, a = null, b = null, c = null;
        Arena host = Arena.ofShared();
        try {
            input = cuda.upload(new float[cols]);
            a = cuda.upload(new float[rowsA]);
            b = cuda.upload(new float[rowsB]);
            c = cuda.upload(new float[rowsC]);
            return new QkvWorkspace(rowsA, rowsB, rowsC, cols, input, a, b, c, host,
                    host.allocate((long)cols * Float.BYTES, Float.BYTES),
                    host.allocate((long)rowsA * Float.BYTES, Float.BYTES),
                    host.allocate((long)rowsB * Float.BYTES, Float.BYTES),
                    host.allocate((long)rowsC * Float.BYTES, Float.BYTES));
        } catch (Throwable t) {
            if (c != null) try { c.close(); } catch (Throwable ignored) { }
            if (b != null) try { b.close(); } catch (Throwable ignored) { }
            if (a != null) try { a.close(); } catch (Throwable ignored) { }
            if (input != null) try { input.close(); } catch (Throwable ignored) { }
            try { host.close(); } catch (Throwable ignored) { }
            throw t;
        }
    }

    private FfnWorkspace ensureFfnWorkspace(int ffnRows, int hidden) {
        for (FfnWorkspace ws : ffnWorkspaces) {
            if (ws.ffnRows == ffnRows && ws.hidden == hidden) {
                ACTIVATION_WORKSPACE_REUSES.incrementAndGet();
                return ws;
            }
        }
        long started = System.nanoTime();
        FfnWorkspace ws = createFfnWorkspace(ffnRows, hidden);
        WORKSPACE_SETUP_NANOS.addAndGet(System.nanoTime() - started);
        ffnWorkspaces.add(ws);
        ACTIVATION_WORKSPACE_CREATES.incrementAndGet();
        ACTIVATION_WORKSPACE_DEVICE_BYTES.addAndGet((long)(hidden * 2L + ffnRows * 3L) * Float.BYTES);
        return ws;
    }

    private FfnWorkspace createFfnWorkspace(int ffnRows, int hidden) {
        PhoenixCudaBuffer input=null, gate=null, up=null, activated=null, down=null;
        Arena host = Arena.ofShared();
        try {
            input = cuda.upload(new float[hidden]);
            gate = cuda.upload(new float[ffnRows]);
            up = cuda.upload(new float[ffnRows]);
            activated = cuda.upload(new float[ffnRows]);
            down = cuda.upload(new float[hidden]);
            return new FfnWorkspace(ffnRows, hidden, input, gate, up, activated, down, host,
                    host.allocate((long)hidden * Float.BYTES, Float.BYTES),
                    host.allocate((long)hidden * Float.BYTES, Float.BYTES));
        } catch (Throwable t) {
            if (down != null) try { down.close(); } catch (Throwable ignored) { }
            if (activated != null) try { activated.close(); } catch (Throwable ignored) { }
            if (up != null) try { up.close(); } catch (Throwable ignored) { }
            if (gate != null) try { gate.close(); } catch (Throwable ignored) { }
            if (input != null) try { input.close(); } catch (Throwable ignored) { }
            try { host.close(); } catch (Throwable ignored) { }
            throw t;
        }
    }

    private static synchronized void disableAfterFailure(Throwable failure) {
        // V6.32.0: if the failure occurred inside an uncommitted token, do not
        // tear down CUDA underneath that token and then try to reconstruct a
        // partial host state. Abort/replay the whole token first; the recovery
        // completion hook calls us again after exact CPU KV has been rebuilt.
        if (KAICudaAttentionGqaRuntime.tokenCheckpointInFlight()) {
            KAICudaAttentionGqaRuntime.abortTokenForCudaFailure(
                    "shared-production: " + rootMessage(failure), failure);
            System.setProperty("kai.cuda.production.disableDeferred", "true");
            publishMetricsToProperties();
            System.out.println("[KAI-CUDA-KQUANT-PRODUCTION] disable=DEFERRED_UNTIL_CPU_TOKEN_REPLAY resourcesReleased=false reason="
                    + rootMessage(failure));
            return;
        }
        long failovers = FAILOVERS.incrementAndGet();
        System.setProperty("kai.cuda.production.enabled", "false");
        System.setProperty("kai.cuda.production.q6k.enabled", "false");
        System.setProperty("kai.cuda.production.failed", "true");
        System.setProperty("kai.cuda.production.disableDeferred", "false");
        System.setProperty("kai.cuda.matvec.production.failovers", Long.toString(failovers));
        closeInstance();
        publishMetricsToProperties();
        System.out.println("[KAI-CUDA-KQUANT-PRODUCTION] DISABLED fallback=CPU resourcesReleased=true reason="
                + rootMessage(failure));
    }

    public static long executions() { return WINDOW_EXECUTIONS.get(); }
    public static long q4Executions() { return WINDOW_Q4_EXECUTIONS.get(); }
    public static long q4WarpExecutions() { return WINDOW_Q4_WARP_EXECUTIONS.get(); }
    public static long q4TallExecutions() { return WINDOW_Q4_TALL_EXECUTIONS.get(); }
    public static long q4SerialExecutions() { return WINDOW_Q4_SERIAL_EXECUTIONS.get(); }
    public static long q4GateUpPairDispatches() { return WINDOW_Q4_GATEUP_PAIR_DISPATCHES.get(); }
    public static long q6Executions() { return WINDOW_Q6_EXECUTIONS.get(); }
    public static long q6WarpExecutions() { return WINDOW_Q6_WARP_EXECUTIONS.get(); }
    public static long q6SerialExecutions() { return WINDOW_Q6_SERIAL_EXECUTIONS.get(); }
    public static long totalExecutions() { return TOTAL_EXECUTIONS.get(); }
    public static long failovers() { return FAILOVERS.get(); }
    public static long tensorUploads() { return TENSOR_UPLOADS.get(); }
    public static long tensorsUploaded() { return RESIDENT_TENSORS.get(); }
    public static long q4TensorsUploaded() { return RESIDENT_Q4_TENSORS.get(); }
    public static long q6TensorsUploaded() { return RESIDENT_Q6_TENSORS.get(); }
    public static long vramBytes() { return VRAM_BYTES.get(); }
    public static long activationWorkspaceCreates() { return ACTIVATION_WORKSPACE_CREATES.get(); }
    public static long activationWorkspaceReuses() { return ACTIVATION_WORKSPACE_REUSES.get(); }
    public static long activationWorkspaceDeviceBytes() { return ACTIVATION_WORKSPACE_DEVICE_BYTES.get(); }
    public static long prefillQ4BatchNDispatches() { return PREFILL_Q4_BATCHN_DISPATCHES.get(); }
    public static long prefillQ4BatchNTile4Dispatches() { return PREFILL_Q4_BATCHN_TILE4_DISPATCHES.get(); }
    public static long prefillQ4BatchNTile8Dispatches() { return PREFILL_Q4_BATCHN_TILE8_DISPATCHES.get(); }
    public static long prefillQ4BatchNVectors() { return PREFILL_Q4_BATCHN_VECTORS.get(); }
    public static double prefillQ4BatchNPrepareMillis() { return PREFILL_Q4_BATCHN_PREPARE_NANOS.get() / 1_000_000.0; }
    public static double prefillQ4BatchNPackMillis() { return PREFILL_Q4_BATCHN_PACK_NANOS.get() / 1_000_000.0; }
    public static double prefillQ4BatchNH2dMillis() { return PREFILL_Q4_BATCHN_H2D_NANOS.get() / 1_000_000.0; }
    public static double prefillQ4BatchNKernelMillis() { return PREFILL_Q4_BATCHN_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double prefillQ4BatchND2hMillis() { return PREFILL_Q4_BATCHN_D2H_NANOS.get() / 1_000_000.0; }
    public static double prefillQ4BatchNScatterMillis() { return PREFILL_Q4_BATCHN_SCATTER_NANOS.get() / 1_000_000.0; }
    public static double prefillQ4BatchNTotalMillis() { return PREFILL_Q4_BATCHN_TOTAL_NANOS.get() / 1_000_000.0; }
    public static double prefillQ4BatchNFullCallMillis() { return PREFILL_Q4_BATCHN_FULLCALL_NANOS.get() / 1_000_000.0; }
    public static double prefillQ4BatchNLockWaitMillis() { return PREFILL_Q4_BATCHN_LOCK_WAIT_NANOS.get() / 1_000_000.0; }
    public static long prefillQ4BatchNFallbacks() { return PREFILL_Q4_BATCHN_FALLBACKS.get(); }
    public static long prefillQ4BatchNAvoidedWeightPasses() { return PREFILL_Q4_BATCHN_AVOIDED_WEIGHT_PASSES.get(); }
    public static long prefillQ4BatchNAvoidedWeightBytes() { return PREFILL_Q4_BATCHN_AVOIDED_WEIGHT_BYTES.get(); }
    public static long prefillQ6BatchNDispatches() { return PREFILL_Q6_BATCHN_DISPATCHES.get(); }
    public static long prefillQ6BatchNVectors() { return PREFILL_Q6_BATCHN_VECTORS.get(); }
    public static double prefillQ6BatchNPrepareMillis() { return PREFILL_Q6_BATCHN_PREPARE_NANOS.get() / 1_000_000.0; }
    public static double prefillQ6BatchNPackMillis() { return PREFILL_Q6_BATCHN_PACK_NANOS.get() / 1_000_000.0; }
    public static double prefillQ6BatchNH2dMillis() { return PREFILL_Q6_BATCHN_H2D_NANOS.get() / 1_000_000.0; }
    public static double prefillQ6BatchNKernelMillis() { return PREFILL_Q6_BATCHN_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double prefillQ6BatchND2hMillis() { return PREFILL_Q6_BATCHN_D2H_NANOS.get() / 1_000_000.0; }
    public static double prefillQ6BatchNScatterMillis() { return PREFILL_Q6_BATCHN_SCATTER_NANOS.get() / 1_000_000.0; }
    public static double prefillQ6BatchNTotalMillis() { return PREFILL_Q6_BATCHN_TOTAL_NANOS.get() / 1_000_000.0; }
    public static double prefillQ6BatchNFullCallMillis() { return PREFILL_Q6_BATCHN_FULLCALL_NANOS.get() / 1_000_000.0; }
    public static double prefillQ6BatchNLockWaitMillis() { return PREFILL_Q6_BATCHN_LOCK_WAIT_NANOS.get() / 1_000_000.0; }
    public static long prefillQ6BatchNFallbacks() { return PREFILL_Q6_BATCHN_FALLBACKS.get(); }
    public static long prefillQ6BatchNAvoidedWeightPasses() { return PREFILL_Q6_BATCHN_AVOIDED_WEIGHT_PASSES.get(); }
    public static long prefillQ6BatchNAvoidedWeightBytes() { return PREFILL_Q6_BATCHN_AVOIDED_WEIGHT_BYTES.get(); }
    public static double h2dMillis() { return H2D_NANOS.get() / 1_000_000.0; }
    public static long logitsGpuExecutions() { return LOGITS_GPU_EXECUTIONS.get(); }
    public static double logitsPipelineKernelMillis() { return LOGITS_ARGMAX_NANOS.get() / 1_000_000.0; }
    public static double logitsTokenD2hMillis() { return LOGITS_TOKEN_D2H_NANOS.get() / 1_000_000.0; }
    public static double logitsFullD2hMillis() { return LOGITS_FULL_D2H_NANOS.get() / 1_000_000.0; }
    public static long logitsFullD2hBytes() { return LOGITS_FULL_D2H_BYTES.get(); }
    public static long logitsAvoidedD2hBytes() { return LOGITS_AVOIDED_D2H_BYTES.get(); }
    public static long qkvGroupDispatches() { return QKV_GROUP_DISPATCHES.get(); }
    public static double qkvGroupKernelMillis() { return QKV_GROUP_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double qkvGroupTotalMillis() { return QKV_GROUP_TOTAL_NANOS.get() / 1_000_000.0; }
    public static long qkvGroupAvoidedH2dBytes() { return QKV_GROUP_AVOIDED_H2D_BYTES.get(); }
    public static long qkvGroupSyncDispatches() { return QKV_GROUP_SYNC_DISPATCHES.get(); }
    public static long qkvGroupNoSyncDispatches() { return QKV_GROUP_NOSYNC_DISPATCHES.get(); }
    public static double qkvGroupNoSyncLaunchMillis() { return QKV_GROUP_NOSYNC_LAUNCH_NANOS.get() / 1_000_000.0; }
    public static long qkvResidentHandoffDispatches() { return QKV_RESIDENT_HANDOFF_DISPATCHES.get(); }
    public static long qkvResidentAvoidedD2hBytes() { return QKV_RESIDENT_AVOIDED_D2H_BYTES.get(); }
    public static long attentionOutputResidentDispatches() { return ATTN_O_RESIDENT_DISPATCHES.get(); }
    public static double attentionOutputResidentD2dMillis() { return ATTN_O_RESIDENT_D2D_NANOS.get() / 1_000_000.0; }
    public static long attentionOutputResidentD2dBytes() { return ATTN_O_RESIDENT_D2D_BYTES.get(); }
    public static long attentionOutputResidentDirectBytes() { return ATTN_O_RESIDENT_DIRECT_BYTES.get(); }
    public static long attentionOutputResidentAvoidedD2dBytes() { return ATTN_O_RESIDENT_AVOIDED_D2D_BYTES.get(); }
    public static long attentionOutputResidentAvoidedH2dBytes() { return ATTN_O_RESIDENT_AVOIDED_H2D_BYTES.get(); }
    public static long attentionOutputResidentFallbacks() { return ATTN_O_RESIDENT_FALLBACKS.get(); }
    public static long attentionOutputResidentValidations() { return ATTN_O_RESIDENT_VALIDATIONS.get(); }
    public static long attentionOutputResidentValidationFailures() { return ATTN_O_RESIDENT_VALIDATION_FAILURES.get(); }
    public static long attentionOutputResidentNoSyncDispatches() { return ATTN_O_RESIDENT_NOSYNC_DISPATCHES.get(); }
    public static double attentionOutputResidentNoSyncLaunchMillis() { return ATTN_O_RESIDENT_NOSYNC_LAUNCH_NANOS.get() / 1_000_000.0; }
    public static long attentionOutputResidentSyncDispatches() { return ATTN_O_RESIDENT_SYNC_DISPATCHES.get(); }
    public static long postAttentionFfnResidentDispatches() { return POST_ATTN_FFN_RESIDENT_DISPATCHES.get(); }
    public static long postAttentionFfnResidentValidations() { return POST_ATTN_FFN_RESIDENT_VALIDATIONS.get(); }
    public static long postAttentionFfnResidentValidationFailures() { return POST_ATTN_FFN_RESIDENT_VALIDATION_FAILURES.get(); }
    public static long postAttentionFfnResidentFallbacks() { return POST_ATTN_FFN_RESIDENT_FALLBACKS.get(); }
    public static double postAttentionFfnResidentGpuMillis() { return POST_ATTN_FFN_RESIDENT_GPU_NANOS.get() / 1_000_000.0; }
    public static long postAttentionFfnResidentAvoidedD2hBytes() { return POST_ATTN_FFN_RESIDENT_AVOIDED_D2H_BYTES.get(); }
    public static long postAttentionFfnResidentAvoidedH2dBytes() { return POST_ATTN_FFN_RESIDENT_AVOIDED_H2D_BYTES.get(); }
    public static long postAttentionFfnResidentFinalD2hBytes() { return POST_ATTN_FFN_RESIDENT_FINAL_D2H_BYTES.get(); }
    public static double postAttentionFfnInputH2dMillis() { return POST_ATTN_FFN_INPUT_H2D_NANOS.get() / 1_000_000.0; }
    public static double postAttentionFfnResidual1LaunchMillis() { return POST_ATTN_FFN_RESIDUAL1_LAUNCH_NANOS.get() / 1_000_000.0; }
    public static double postAttentionFfnRmsNormLaunchMillis() { return POST_ATTN_FFN_RMSNORM_LAUNCH_NANOS.get() / 1_000_000.0; }
    public static double postAttentionFfnFfnLaunchMillis() { return POST_ATTN_FFN_FFN_LAUNCH_NANOS.get() / 1_000_000.0; }
    public static double postAttentionFfnResidual2LaunchMillis() { return POST_ATTN_FFN_RESIDUAL2_LAUNCH_NANOS.get() / 1_000_000.0; }
    public static double postAttentionFfnFenceMillis() { return POST_ATTN_FFN_FENCE_NANOS.get() / 1_000_000.0; }
    public static double postAttentionFfnFinalD2hMillis() { return POST_ATTN_FFN_FINAL_D2H_NANOS.get() / 1_000_000.0; }
    public static double postAttentionFfnValidationMillis() { return POST_ATTN_FFN_VALIDATION_NANOS.get() / 1_000_000.0; }
    public static double postAttentionFfnJavaOverheadMillis() { return POST_ATTN_FFN_JAVA_OVERHEAD_NANOS.get() / 1_000_000.0; }
    public static long layerHandoffs() { return LAYER_HANDOFFS.get(); }
    public static long layerHandoffValidations() { return LAYER_HANDOFF_VALIDATIONS.get(); }
    public static long layerHandoffValidationFailures() { return LAYER_HANDOFF_VALIDATION_FAILURES.get(); }
    public static long layerHandoffFallbacks() { return LAYER_HANDOFF_FALLBACKS.get(); }
    public static long layerHandoffAvoidedD2hBytes() { return LAYER_HANDOFF_AVOIDED_D2H_BYTES.get(); }
    public static long layerHandoffAvoidedH2dBytes() { return LAYER_HANDOFF_AVOIDED_H2D_BYTES.get(); }
    public static long layerHandoffMaterializations() { return LAYER_HANDOFF_MATERIALIZATIONS.get(); }
    public static double layerHandoffMaterializeMillis() { return LAYER_HANDOFF_MATERIALIZE_NANOS.get() / 1_000_000.0; }
    public static long layerHandoffMaterializeBytes() { return LAYER_HANDOFF_MATERIALIZE_BYTES.get(); }
    public static long layerHandoffMaterializeFailures() { return LAYER_HANDOFF_MATERIALIZE_FAILURES.get(); }
    public static double layerHandoffAttentionNormLaunchMillis() { return LAYER_HANDOFF_ATTN_NORM_LAUNCH_NANOS.get() / 1_000_000.0; }
    public static double layerHandoffQkvMillis() { return LAYER_HANDOFF_QKV_NANOS.get() / 1_000_000.0; }
    public static long postAttentionFfnFenceCalls() { return POST_ATTN_FFN_FENCE_CALLS.get(); }
    public static long layerHandoffFenceBatches() { return LAYER_HANDOFF_FENCE_BATCHES.get(); }
    public static long layerHandoffDeferredPostFfnFences() { return LAYER_HANDOFF_DEFERRED_POST_FFN_FENCES.get(); }
    public static long layerHandoffFinalD2hFences() { return LAYER_HANDOFF_FINAL_D2H_FENCES.get(); }
    /** Legacy V6.32.0 metric hook retained for compatibility; V6.32.0 zero-copy does not call it. */
    static void recordAttentionOutputD2d(long nanos, long bytes) {
        ATTN_O_RESIDENT_D2D_NANOS.addAndGet(Math.max(0L, nanos));
        ATTN_O_RESIDENT_D2D_BYTES.addAndGet(Math.max(0L, bytes));
    }
    public static long ffnResidentDispatches() { return FFN_RESIDENT_DISPATCHES.get(); }
    public static double ffnResidentKernelMillis() { return FFN_RESIDENT_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double ffnResidentTotalMillis() { return FFN_RESIDENT_TOTAL_NANOS.get() / 1_000_000.0; }
    public static double ffnResidentPrepareMillis() { return FFN_RESIDENT_PREPARE_NANOS.get() / 1_000_000.0; }
    public static double ffnResidentH2dMillis() { return FFN_RESIDENT_INPUT_H2D_NANOS.get() / 1_000_000.0; }
    public static double ffnResidentD2hMillis() { return FFN_RESIDENT_OUTPUT_D2H_NANOS.get() / 1_000_000.0; }
    public static long ffnResidentAvoidedTransferBytes() { return FFN_RESIDENT_AVOIDED_TRANSFER_BYTES.get(); }
    public static double kernelMillis() { return KERNEL_NANOS.get() / 1_000_000.0; }
    public static double q4KernelMillis() { return Q4_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double q4WarpKernelMillis() { return Q4_WARP_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double q4TallKernelMillis() { return Q4_TALL_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double q4SerialKernelMillis() { return Q4_SERIAL_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double q4GateUpPairKernelMillis() { return Q4_GATEUP_PAIR_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double q6KernelMillis() { return Q6_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double q6WarpKernelMillis() { return Q6_WARP_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double q6SerialKernelMillis() { return Q6_SERIAL_KERNEL_NANOS.get() / 1_000_000.0; }
    public static double d2hMillis() { return D2H_NANOS.get() / 1_000_000.0; }
    public static double totalMillis() { return TOTAL_NANOS.get() / 1_000_000.0; }
    public static double q4TotalMillis() { return Q4_TOTAL_NANOS.get() / 1_000_000.0; }
    public static double q4WarpTotalMillis() { return Q4_WARP_TOTAL_NANOS.get() / 1_000_000.0; }
    public static double q4TallTotalMillis() { return Q4_TALL_TOTAL_NANOS.get() / 1_000_000.0; }
    public static double q4SerialTotalMillis() { return Q4_SERIAL_TOTAL_NANOS.get() / 1_000_000.0; }
    public static double q4GateUpPairTotalMillis() { return Q4_GATEUP_PAIR_TOTAL_NANOS.get() / 1_000_000.0; }
    public static double q6TotalMillis() { return Q6_TOTAL_NANOS.get() / 1_000_000.0; }
    public static double q6WarpTotalMillis() { return Q6_WARP_TOTAL_NANOS.get() / 1_000_000.0; }
    public static double q6SerialTotalMillis() { return Q6_SERIAL_TOTAL_NANOS.get() / 1_000_000.0; }
    public static double weightUploadMillis() { return WEIGHT_UPLOAD_NANOS.get() / 1_000_000.0; }
    public static double workspaceSetupMillis() { return WORKSPACE_SETUP_NANOS.get() / 1_000_000.0; }
    public static double preloadMillis() { return PRELOAD_NANOS.get() / 1_000_000.0; }
    public static long preloadPasses() { return PRELOAD_PASSES.get(); }
    public static double preDecodeWarmupMillis() { return PREDECODE_WARMUP_NANOS.get() / 1_000_000.0; }
    public static double preDecodeWarmupJoinWaitMillis() { return PREDECODE_WARMUP_JOIN_WAIT_NANOS.get() / 1_000_000.0; }
    public static double preDecodeWarmupOverlapMillis() { return PREDECODE_WARMUP_OVERLAP_NANOS.get() / 1_000_000.0; }
    public static double preDecodeWarmupHiddenPct() {
        long warm = PREDECODE_WARMUP_NANOS.get();
        return warm == 0L ? 0.0 : Math.min(100.0, PREDECODE_WARMUP_OVERLAP_NANOS.get() * 100.0 / warm);
    }
    public static void recordPreDecodeWarmupOverlap(long prefillNanos, long joinWaitNanos) {
        long warm = PREDECODE_WARMUP_NANOS.get();
        PREDECODE_WARMUP_JOIN_WAIT_NANOS.set(Math.max(0L, joinWaitNanos));
        PREDECODE_WARMUP_OVERLAP_NANOS.set(Math.min(Math.max(0L, warm), Math.max(0L, prefillNanos)));
    }
    public static long preDecodeWarmupPasses() { return PREDECODE_WARMUP_PASSES.get(); }
    public static long preDecodeWarmupCalls() { return PREDECODE_WARMUP_CALLS.get(); }
    public static long preDecodeWarmupQ4Calls() { return PREDECODE_WARMUP_Q4_CALLS.get(); }
    public static long preDecodeWarmupQ4WarpCalls() { return PREDECODE_WARMUP_Q4_WARP_CALLS.get(); }
    public static long preDecodeWarmupQ4PairDispatches() { return PREDECODE_WARMUP_Q4_PAIR_DISPATCHES.get(); }
    public static long preDecodeWarmupQ6Calls() { return PREDECODE_WARMUP_Q6_CALLS.get(); }
    public static long preDecodeWarmupQ6WarpCalls() { return PREDECODE_WARMUP_Q6_WARP_CALLS.get(); }
    public static long preDecodeWarmupTypeCalls(KAITensorType type) { return type == null ? 0L : PREDECODE_WARMUP_TYPE_CALLS[type.ordinal()].get(); }
    public static long preDecodeWarmupAllQCalls() { return PREDECODE_WARMUP_ALLQ_CALLS.get(); }
    public static long preDecodeWarmupSpecializedCalls() { return PREDECODE_WARMUP_SPECIALIZED_CALLS.get(); }
    public static long preDecodeWarmupLogicalMatrices() { return PREDECODE_WARMUP_LOGICAL_MATRICES.get(); }
    public static long preDecodeWarmupSkippedDuplicates() { return PREDECODE_WARMUP_SKIPPED_DUPLICATES.get(); }
    public static String preDecodeWarmupPolicy() { return System.getProperty("kai.cuda.predecodeWarmup.policy", "UNSET"); }
    public static double coldMillis() { return preloadMillis() + preDecodeWarmupMillis(); }
    public static double hotMillis() { return totalMillis(); }
    public static double averageTotalMillis() {
        long calls = WINDOW_EXECUTIONS.get();
        return calls == 0L ? 0.0 : totalMillis() / calls;
    }
    public static double q4AverageTotalMillis() {
        long calls = WINDOW_Q4_EXECUTIONS.get();
        return calls == 0L ? 0.0 : q4TotalMillis() / calls;
    }
    public static double q4WarpAverageTotalMillis() {
        long calls = WINDOW_Q4_WARP_EXECUTIONS.get();
        return calls == 0L ? 0.0 : q4WarpTotalMillis() / calls;
    }
    public static double q4TallAverageTotalMillis() {
        long calls = WINDOW_Q4_TALL_EXECUTIONS.get();
        return calls == 0L ? 0.0 : q4TallTotalMillis() / calls;
    }
    public static double q4SerialAverageTotalMillis() {
        long calls = WINDOW_Q4_SERIAL_EXECUTIONS.get();
        return calls == 0L ? 0.0 : q4SerialTotalMillis() / calls;
    }
    public static double q6AverageTotalMillis() {
        long calls = WINDOW_Q6_EXECUTIONS.get();
        return calls == 0L ? 0.0 : q6TotalMillis() / calls;
    }
    public static double q6WarpAverageTotalMillis() {
        long calls = WINDOW_Q6_WARP_EXECUTIONS.get();
        return calls == 0L ? 0.0 : q6WarpTotalMillis() / calls;
    }
    public static double q6SerialAverageTotalMillis() {
        long calls = WINDOW_Q6_SERIAL_EXECUTIONS.get();
        return calls == 0L ? 0.0 : q6SerialTotalMillis() / calls;
    }

    public static String[] q4RoleNames() {
        Q4Role[] values = Q4Role.values();
        String[] names = new String[values.length];
        for (int i = 0; i < values.length; i++) names[i] = values[i].metricName;
        return names;
    }

    public static long q4RoleExecutions(String metricName) {
        Q4Role role = Q4Role.fromMetricName(metricName);
        return Q4_ROLE_EXECUTIONS[role.ordinal()].get();
    }

    public static double q4RoleKernelMillis(String metricName) {
        Q4Role role = Q4Role.fromMetricName(metricName);
        return Q4_ROLE_KERNEL_NANOS[role.ordinal()].get() / 1_000_000.0;
    }

    /** Immutable decode-window mark used for exact per-token deltas. */
    public record MeasurementMark(long executions, long q4Executions,
            long q4WarpExecutions, long q4TallExecutions, long q4SerialExecutions,
            long q4GateUpPairDispatches, long q6Executions, long q6WarpExecutions, long q6SerialExecutions,
            long h2dNanos, long kernelNanos, long q4KernelNanos,
            long q4WarpKernelNanos, long q4TallKernelNanos, long q4SerialKernelNanos,
            long q4GateUpPairKernelNanos, long q6KernelNanos,
            long q6WarpKernelNanos, long q6SerialKernelNanos, long d2hNanos, long totalNanos,
            long logitsGpuExecutions, long logitsPipelineNanos, long logitsTokenD2hNanos,
            long logitsFullD2hBytes, long logitsAvoidedD2hBytes,
            long qkvGroupDispatches, long qkvGroupKernelNanos, long qkvGroupAvoidedH2dBytes,
            long ffnResidentDispatches, long ffnResidentKernelNanos, long ffnResidentAvoidedTransferBytes,
            long prefillQ4BatchNDispatches, long prefillQ6BatchNDispatches,
            long prefillQ4QkvGroupDispatches, long prefillQ4FfnGroupDispatches,
            long prefillQkvResidentQ4Q4Q6Dispatches,
            long prefillLayerResidentDispatches, long prefillMixedFfnChainDispatches,
            long prefillMixedFfnChainQ4Projections, long prefillMixedFfnChainQ6Projections) { }

    public static MeasurementMark measurementMark() {
        return new MeasurementMark(WINDOW_EXECUTIONS.get(), WINDOW_Q4_EXECUTIONS.get(),
                WINDOW_Q4_WARP_EXECUTIONS.get(), WINDOW_Q4_TALL_EXECUTIONS.get(),
                WINDOW_Q4_SERIAL_EXECUTIONS.get(), WINDOW_Q4_GATEUP_PAIR_DISPATCHES.get(),
                WINDOW_Q6_EXECUTIONS.get(), WINDOW_Q6_WARP_EXECUTIONS.get(),
                WINDOW_Q6_SERIAL_EXECUTIONS.get(), H2D_NANOS.get(), KERNEL_NANOS.get(),
                Q4_KERNEL_NANOS.get(), Q4_WARP_KERNEL_NANOS.get(), Q4_TALL_KERNEL_NANOS.get(),
                Q4_SERIAL_KERNEL_NANOS.get(), Q4_GATEUP_PAIR_KERNEL_NANOS.get(),
                Q6_KERNEL_NANOS.get(), Q6_WARP_KERNEL_NANOS.get(), Q6_SERIAL_KERNEL_NANOS.get(),
                D2H_NANOS.get(), TOTAL_NANOS.get(), LOGITS_GPU_EXECUTIONS.get(),
                LOGITS_ARGMAX_NANOS.get(), LOGITS_TOKEN_D2H_NANOS.get(),
                LOGITS_FULL_D2H_BYTES.get(), LOGITS_AVOIDED_D2H_BYTES.get(),
                QKV_GROUP_DISPATCHES.get(), QKV_GROUP_KERNEL_NANOS.get(), QKV_GROUP_AVOIDED_H2D_BYTES.get(),
                FFN_RESIDENT_DISPATCHES.get(), FFN_RESIDENT_KERNEL_NANOS.get(), FFN_RESIDENT_AVOIDED_TRANSFER_BYTES.get(),
                PREFILL_Q4_BATCHN_DISPATCHES.get(), PREFILL_Q6_BATCHN_DISPATCHES.get(),
                PREFILL_Q4_QKV_GROUP_DISPATCHES.get(), PREFILL_Q4_FFN_GROUP_DISPATCHES.get(),
                PREFILL_QKV_RESIDENT_Q4Q4Q6_DISPATCHES.get(),
                PREFILL_LAYER_RESIDENT_DISPATCHES.get(), PREFILL_MIXED_FFN_CHAIN_DISPATCHES.get(),
                PREFILL_MIXED_FFN_CHAIN_Q4_PROJECTIONS.get(), PREFILL_MIXED_FFN_CHAIN_Q6_PROJECTIONS.get());
    }

    public static void logTokenDelta(int tokenIndex, MeasurementMark before) {
        if (before == null) return;
        MeasurementMark after = measurementMark();
        System.out.printf(java.util.Locale.ROOT,
                "[KAI-CUDA-TOKEN] token=%d calls=%d q4.calls=%d q4.warp.calls=%d q4.tall.calls=%d q4.serial.calls=%d "
                + "q4.gateUpPair.dispatches=%d q6.calls=%d q6.warp.calls=%d q6.serial.calls=%d h2d.ms=%.3f kernel.ms=%.3f "
                + "q4.kernel.ms=%.3f q4.warp.kernel.ms=%.3f q4.tall.kernel.ms=%.3f q4.serial.kernel.ms=%.3f "
                + "q4.gateUpPair.kernel.ms=%.3f q6.kernel.ms=%.3f q6.warp.kernel.ms=%.3f q6.serial.kernel.ms=%.3f "
                + "d2h.ms=%.3f total.ms=%.3f logits.gpu=%d logits.pipeline.ms=%.3f logits.tokenD2h.ms=%.3f "
                + "logits.fullD2h.bytes=%d logits.avoidedD2h.bytes=%d qkv.group=%d qkv.kernel.ms=%.3f "
                + "qkv.avoidedH2d.bytes=%d ffn.resident=%d ffn.kernel.ms=%.3f ffn.avoidedTransfer.bytes=%d%n",
                tokenIndex,
                after.executions() - before.executions(),
                after.q4Executions() - before.q4Executions(),
                after.q4WarpExecutions() - before.q4WarpExecutions(),
                after.q4TallExecutions() - before.q4TallExecutions(),
                after.q4SerialExecutions() - before.q4SerialExecutions(),
                after.q4GateUpPairDispatches() - before.q4GateUpPairDispatches(),
                after.q6Executions() - before.q6Executions(),
                after.q6WarpExecutions() - before.q6WarpExecutions(),
                after.q6SerialExecutions() - before.q6SerialExecutions(),
                (after.h2dNanos() - before.h2dNanos()) / 1_000_000.0,
                (after.kernelNanos() - before.kernelNanos()) / 1_000_000.0,
                (after.q4KernelNanos() - before.q4KernelNanos()) / 1_000_000.0,
                (after.q4WarpKernelNanos() - before.q4WarpKernelNanos()) / 1_000_000.0,
                (after.q4TallKernelNanos() - before.q4TallKernelNanos()) / 1_000_000.0,
                (after.q4SerialKernelNanos() - before.q4SerialKernelNanos()) / 1_000_000.0,
                (after.q4GateUpPairKernelNanos() - before.q4GateUpPairKernelNanos()) / 1_000_000.0,
                (after.q6KernelNanos() - before.q6KernelNanos()) / 1_000_000.0,
                (after.q6WarpKernelNanos() - before.q6WarpKernelNanos()) / 1_000_000.0,
                (after.q6SerialKernelNanos() - before.q6SerialKernelNanos()) / 1_000_000.0,
                (after.d2hNanos() - before.d2hNanos()) / 1_000_000.0,
                (after.totalNanos() - before.totalNanos()) / 1_000_000.0,
                after.logitsGpuExecutions() - before.logitsGpuExecutions(),
                (after.logitsPipelineNanos() - before.logitsPipelineNanos()) / 1_000_000.0,
                (after.logitsTokenD2hNanos() - before.logitsTokenD2hNanos()) / 1_000_000.0,
                after.logitsFullD2hBytes() - before.logitsFullD2hBytes(),
                after.logitsAvoidedD2hBytes() - before.logitsAvoidedD2hBytes(),
                after.qkvGroupDispatches() - before.qkvGroupDispatches(),
                (after.qkvGroupKernelNanos() - before.qkvGroupKernelNanos()) / 1_000_000.0,
                after.qkvGroupAvoidedH2dBytes() - before.qkvGroupAvoidedH2dBytes(),
                after.ffnResidentDispatches() - before.ffnResidentDispatches(),
                (after.ffnResidentKernelNanos() - before.ffnResidentKernelNanos()) / 1_000_000.0,
                after.ffnResidentAvoidedTransferBytes() - before.ffnResidentAvoidedTransferBytes());
    }

    /** Publish only at lifecycle/summary boundaries, never on every MATVEC. */
    public static void publishMetricsToProperties() {
        System.setProperty("kai.cuda.matvec.production.executions", Long.toString(executions()));
        System.setProperty("kai.cuda.matvec.production.totalExecutions", Long.toString(totalExecutions()));
        System.setProperty("kai.cuda.matvec.production.q4k.executions", Long.toString(q4Executions()));
        System.setProperty("kai.cuda.matvec.production.q4k.warpExecutions", Long.toString(q4WarpExecutions()));
        System.setProperty("kai.cuda.matvec.production.q4k.tallExecutions", Long.toString(q4TallExecutions()));
        System.setProperty("kai.cuda.matvec.production.q4k.serialExecutions", Long.toString(q4SerialExecutions()));
        System.setProperty("kai.cuda.matvec.production.q4k.gateUpPairDispatches", Long.toString(q4GateUpPairDispatches()));
        System.setProperty("kai.cuda.matvec.production.q6k.executions", Long.toString(q6Executions()));
        System.setProperty("kai.cuda.matvec.production.q6k.warpExecutions", Long.toString(q6WarpExecutions()));
        System.setProperty("kai.cuda.matvec.production.q6k.serialExecutions", Long.toString(q6SerialExecutions()));
        System.setProperty("kai.cuda.matvec.production.tensors", Long.toString(tensorsUploaded()));
        System.setProperty("kai.cuda.matvec.production.tensorUploads", Long.toString(tensorUploads()));
        System.setProperty("kai.cuda.matvec.production.vramBytes", Long.toString(vramBytes()));
        System.setProperty("kai.cuda.matvec.production.failovers", Long.toString(failovers()));
        System.setProperty("kai.cuda.logits.gpu.executions", Long.toString(logitsGpuExecutions()));
        System.setProperty("kai.cuda.logits.avoidedD2hBytes", Long.toString(logitsAvoidedD2hBytes()));
        System.setProperty("kai.cuda.logits.fullD2hBytes", Long.toString(logitsFullD2hBytes()));
        System.setProperty("kai.cuda.finalBoundary.dispatches", Long.toString(FINAL_BOUNDARY_DISPATCHES.get()));
        System.setProperty("kai.cuda.finalBoundary.certifications", Long.toString(FINAL_BOUNDARY_CERTIFICATIONS.get()));
        System.setProperty("kai.cuda.finalBoundary.certificationFailures", Long.toString(FINAL_BOUNDARY_CERT_FAILURES.get()));
        System.setProperty("kai.cuda.finalBoundary.fallbacks", Long.toString(FINAL_BOUNDARY_FALLBACKS.get()));
        System.setProperty("kai.cuda.finalBoundary.h2d.ms", String.format(Locale.ROOT, "%.6f", FINAL_BOUNDARY_H2D_NANOS.get()/1e6));
        System.setProperty("kai.cuda.finalBoundary.rmsnorm.ms", String.format(Locale.ROOT, "%.6f", FINAL_BOUNDARY_RMSNORM_NANOS.get()/1e6));
        System.setProperty("kai.cuda.finalBoundary.output.ms", String.format(Locale.ROOT, "%.6f", FINAL_BOUNDARY_OUTPUT_NANOS.get()/1e6));
        System.setProperty("kai.cuda.finalBoundary.d2h.ms", String.format(Locale.ROOT, "%.6f", FINAL_BOUNDARY_D2H_NANOS.get()/1e6));
        System.setProperty("kai.cuda.finalBoundary.total.ms", String.format(Locale.ROOT, "%.6f", FINAL_BOUNDARY_TOTAL_NANOS.get()/1e6));
        System.setProperty("kai.cuda.qkv.group3.dispatches", Long.toString(qkvGroupDispatches()));
        System.setProperty("kai.cuda.qkv.group3.avoidedH2dBytes", Long.toString(qkvGroupAvoidedH2dBytes()));
        System.setProperty("kai.cuda.qkv.group3.sync.dispatches", Long.toString(qkvGroupSyncDispatches()));
        System.setProperty("kai.cuda.qkv.group3.noSync.dispatches", Long.toString(qkvGroupNoSyncDispatches()));
        System.setProperty("kai.cuda.qkv.group3.noSync.launchMs", String.format(Locale.ROOT, "%.6f", qkvGroupNoSyncLaunchMillis()));
        System.setProperty("kai.cuda.qkvAttention.resident.dispatches", Long.toString(qkvResidentHandoffDispatches()));
        System.setProperty("kai.cuda.qkvAttention.resident.avoidedD2hBytes", Long.toString(qkvResidentAvoidedD2hBytes()));
        System.setProperty("kai.cuda.attentionOutput.resident.dispatches", Long.toString(attentionOutputResidentDispatches()));
        System.setProperty("kai.cuda.attentionOutput.resident.d2dMs", String.format(Locale.ROOT, "%.6f", attentionOutputResidentD2dMillis()));
        System.setProperty("kai.cuda.attentionOutput.resident.d2dBytes", Long.toString(attentionOutputResidentD2dBytes()));
        System.setProperty("kai.cuda.attentionOutput.resident.directBytes", Long.toString(attentionOutputResidentDirectBytes()));
        System.setProperty("kai.cuda.attentionOutput.resident.avoidedD2dBytes", Long.toString(attentionOutputResidentAvoidedD2dBytes()));
        System.setProperty("kai.cuda.attentionOutput.resident.avoidedH2dBytes", Long.toString(attentionOutputResidentAvoidedH2dBytes()));
        System.setProperty("kai.cuda.attentionOutput.resident.fallbacks", Long.toString(attentionOutputResidentFallbacks()));
        System.setProperty("kai.cuda.attentionOutput.resident.validations", Long.toString(attentionOutputResidentValidations()));
        System.setProperty("kai.cuda.attentionOutput.resident.validationFailures", Long.toString(attentionOutputResidentValidationFailures()));
        System.setProperty("kai.cuda.attentionOutput.resident.noSync.dispatches", Long.toString(attentionOutputResidentNoSyncDispatches()));
        System.setProperty("kai.cuda.attentionOutput.resident.noSync.launchMs", String.format(Locale.ROOT, "%.6f", attentionOutputResidentNoSyncLaunchMillis()));
        System.setProperty("kai.cuda.attentionOutput.resident.sync.dispatches", Long.toString(attentionOutputResidentSyncDispatches()));
        System.setProperty("kai.cuda.attentionOutput.resident.syncAvoided", Long.toString(attentionOutputResidentNoSyncDispatches()));
        System.setProperty("kai.cuda.ffn.resident.dispatches", Long.toString(ffnResidentDispatches()));
        System.setProperty("kai.cuda.ffn.resident.syncPath.prepare.ms", String.format(Locale.ROOT, "%.6f", ffnResidentPrepareMillis()));
        System.setProperty("kai.cuda.ffn.resident.syncPath.inputH2d.ms", String.format(Locale.ROOT, "%.6f", ffnResidentH2dMillis()));
        System.setProperty("kai.cuda.ffn.resident.syncPath.outputD2h.ms", String.format(Locale.ROOT, "%.6f", ffnResidentD2hMillis()));
        System.setProperty("kai.cuda.ffn.resident.avoidedTransferBytes", Long.toString(ffnResidentAvoidedTransferBytes()));
        System.setProperty("kai.cuda.postAttentionFfn.resident.dispatches", Long.toString(postAttentionFfnResidentDispatches()));
        System.setProperty("kai.cuda.postAttentionFfn.resident.validations", Long.toString(postAttentionFfnResidentValidations()));
        System.setProperty("kai.cuda.postAttentionFfn.resident.validationFailures", Long.toString(postAttentionFfnResidentValidationFailures()));
        System.setProperty("kai.cuda.postAttentionFfn.resident.fallbacks", Long.toString(postAttentionFfnResidentFallbacks()));
        System.setProperty("kai.cuda.postAttentionFfn.resident.gpuMs", String.format(Locale.ROOT, "%.6f", postAttentionFfnResidentGpuMillis()));
        System.setProperty("kai.cuda.postAttentionFfn.resident.avoidedD2hBytes", Long.toString(postAttentionFfnResidentAvoidedD2hBytes()));
        System.setProperty("kai.cuda.postAttentionFfn.resident.avoidedH2dBytes", Long.toString(postAttentionFfnResidentAvoidedH2dBytes()));
        System.setProperty("kai.cuda.postAttentionFfn.resident.finalD2hBytes", Long.toString(postAttentionFfnResidentFinalD2hBytes()));
        System.setProperty("kai.cuda.postAttentionFfn.inputH2dMs", String.format(Locale.ROOT, "%.6f", postAttentionFfnInputH2dMillis()));
        System.setProperty("kai.cuda.postAttentionFfn.residual1LaunchMs", String.format(Locale.ROOT, "%.6f", postAttentionFfnResidual1LaunchMillis()));
        System.setProperty("kai.cuda.postAttentionFfn.rmsnormLaunchMs", String.format(Locale.ROOT, "%.6f", postAttentionFfnRmsNormLaunchMillis()));
        System.setProperty("kai.cuda.postAttentionFfn.ffnLaunchMs", String.format(Locale.ROOT, "%.6f", postAttentionFfnFfnLaunchMillis()));
        System.setProperty("kai.cuda.postAttentionFfn.residual2LaunchMs", String.format(Locale.ROOT, "%.6f", postAttentionFfnResidual2LaunchMillis()));
        System.setProperty("kai.cuda.postAttentionFfn.fenceMs", String.format(Locale.ROOT, "%.6f", postAttentionFfnFenceMillis()));
        System.setProperty("kai.cuda.postAttentionFfn.finalD2hMs", String.format(Locale.ROOT, "%.6f", postAttentionFfnFinalD2hMillis()));
        System.setProperty("kai.cuda.postAttentionFfn.validationMs", String.format(Locale.ROOT, "%.6f", postAttentionFfnValidationMillis()));
        System.setProperty("kai.cuda.postAttentionFfn.javaOverheadMs", String.format(Locale.ROOT, "%.6f", postAttentionFfnJavaOverheadMillis()));
        System.setProperty("kai.cuda.layerHandoff.handoffs", Long.toString(layerHandoffs()));
        System.setProperty("kai.cuda.layerHandoff.validations", Long.toString(layerHandoffValidations()));
        System.setProperty("kai.cuda.layerHandoff.validationFailures", Long.toString(layerHandoffValidationFailures()));
        System.setProperty("kai.cuda.layerHandoff.fallbacks", Long.toString(layerHandoffFallbacks()));
        System.setProperty("kai.cuda.layerHandoff.avoidedD2hBytes", Long.toString(layerHandoffAvoidedD2hBytes()));
        System.setProperty("kai.cuda.layerHandoff.avoidedH2dBytes", Long.toString(layerHandoffAvoidedH2dBytes()));
        System.setProperty("kai.cuda.layerHandoff.materializations", Long.toString(layerHandoffMaterializations()));
        System.setProperty("kai.cuda.layerHandoff.materializeMs", String.format(Locale.ROOT, "%.6f", layerHandoffMaterializeMillis()));
        System.setProperty("kai.cuda.layerHandoff.materializeBytes", Long.toString(layerHandoffMaterializeBytes()));
        System.setProperty("kai.cuda.layerHandoff.materializeFailures", Long.toString(layerHandoffMaterializeFailures()));
        System.setProperty("kai.cuda.layerHandoff.attentionNormLaunchMs", String.format(Locale.ROOT, "%.6f", layerHandoffAttentionNormLaunchMillis()));
        System.setProperty("kai.cuda.layerHandoff.qkvMs", String.format(Locale.ROOT, "%.6f", layerHandoffQkvMillis()));
        System.setProperty("kai.cuda.postAttentionFfn.fenceCalls", Long.toString(postAttentionFfnFenceCalls()));
        System.setProperty("kai.cuda.layerHandoff.fenceBatchSize", Integer.toString(layerHandoffFenceBatchSize()));
        System.setProperty("kai.cuda.layerHandoff.fenceBatches", Long.toString(layerHandoffFenceBatches()));
        System.setProperty("kai.cuda.layerHandoff.deferredPostFfnFences", Long.toString(layerHandoffDeferredPostFfnFences()));
        System.setProperty("kai.cuda.layerHandoff.finalD2hFences", Long.toString(layerHandoffFinalD2hFences()));
        System.setProperty("kai.cuda.activationWorkspace.creates", Long.toString(activationWorkspaceCreates()));
        System.setProperty("kai.cuda.activationWorkspace.reuses", Long.toString(activationWorkspaceReuses()));
        System.setProperty("kai.cuda.activationWorkspace.deviceBytes", Long.toString(activationWorkspaceDeviceBytes()));
        System.setProperty("kai.cuda.prefill.q4.batchN.dispatches", Long.toString(prefillQ4BatchNDispatches()));
        System.setProperty("kai.cuda.prefill.q4.batchN.tile4.dispatches", Long.toString(prefillQ4BatchNTile4Dispatches()));
        System.setProperty("kai.cuda.prefill.q4.batchN.tile8.dispatches", Long.toString(prefillQ4BatchNTile8Dispatches()));
        System.setProperty("kai.cuda.prefill.q4.batchN.vectors", Long.toString(prefillQ4BatchNVectors()));
        System.setProperty("kai.cuda.prefill.q4.batchN.fallbacks", Long.toString(prefillQ4BatchNFallbacks()));
        System.setProperty("kai.cuda.prefill.q4.batchN.avoidedWeightPasses", Long.toString(prefillQ4BatchNAvoidedWeightPasses()));
        System.setProperty("kai.cuda.prefill.q4.batchN.avoidedWeightBytes", Long.toString(prefillQ4BatchNAvoidedWeightBytes()));
        System.setProperty("kai.cuda.prefill.q4.qkvGroup.dispatches", Long.toString(PREFILL_Q4_QKV_GROUP_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.q4.qkvGroup.fallbacks", Long.toString(PREFILL_Q4_QKV_GROUP_FALLBACKS.get()));
        System.setProperty("kai.cuda.prefill.q4.qkvGroup.h2d.ms", String.format(Locale.ROOT, "%.6f", PREFILL_Q4_QKV_GROUP_H2D_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.q4.qkvGroup.kernel.ms", String.format(Locale.ROOT, "%.6f", PREFILL_Q4_QKV_GROUP_KERNEL_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.q4.qkvGroup.d2h.ms", String.format(Locale.ROOT, "%.6f", PREFILL_Q4_QKV_GROUP_D2H_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.q4.qkvGroup.total.ms", String.format(Locale.ROOT, "%.6f", PREFILL_Q4_QKV_GROUP_TOTAL_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.q4.qkvGroup.avoidedH2dBytes", Long.toString(PREFILL_Q4_QKV_GROUP_AVOIDED_H2D_BYTES.get()));
        System.setProperty("kai.cuda.prefill.q4.qkvGroup.avoidedFences", Long.toString(PREFILL_Q4_QKV_GROUP_AVOIDED_FENCES.get()));
        System.setProperty("kai.cuda.prefill.q4.qkvResident.dispatches", Long.toString(PREFILL_Q4_QKV_RESIDENT_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.q4.qkvResident.fallbacks", Long.toString(PREFILL_Q4_QKV_RESIDENT_FALLBACKS.get()));
        System.setProperty("kai.cuda.prefill.q4.qkvResident.h2d.ms", String.format(Locale.ROOT,"%.6f",PREFILL_Q4_QKV_RESIDENT_H2D_NANOS.get()/1_000_000.0));
        System.setProperty("kai.cuda.prefill.q4.qkvResident.enqueue.ms", String.format(Locale.ROOT,"%.6f",PREFILL_Q4_QKV_RESIDENT_ENQUEUE_NANOS.get()/1_000_000.0));
        System.setProperty("kai.cuda.prefill.q4.qkvResident.avoidedD2h.bytes", Long.toString(PREFILL_Q4_QKV_RESIDENT_AVOIDED_D2H_BYTES.get()));
        System.setProperty("kai.cuda.prefill.q4.qkvResident.avoidedFences", Long.toString(PREFILL_Q4_QKV_RESIDENT_AVOIDED_FENCES.get()));
        System.setProperty("kai.cuda.prefill.q4.qkvResident.q4q4q4.dispatches", Long.toString(PREFILL_QKV_RESIDENT_Q4Q4Q4_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.q4.qkvResident.q4q4q6.dispatches", Long.toString(PREFILL_QKV_RESIDENT_Q4Q4Q6_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.attnO.resident.dispatches", Long.toString(PREFILL_ATTN_O_RESIDENT_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.attnO.resident.fallbacks", Long.toString(PREFILL_ATTN_O_RESIDENT_FALLBACKS.get()));
        System.setProperty("kai.cuda.prefill.attnO.resident.certifications", Long.toString(PREFILL_ATTN_O_RESIDENT_CERTIFICATIONS.get()));
        System.setProperty("kai.cuda.prefill.attnO.resident.rejections", Long.toString(PREFILL_ATTN_O_RESIDENT_REJECTIONS.get()));
        System.setProperty("kai.cuda.prefill.attnO.resident.enqueue.ms", String.format(Locale.ROOT,"%.6f",PREFILL_ATTN_O_RESIDENT_ENQUEUE_NANOS.get()/1_000_000.0));
        System.setProperty("kai.cuda.prefill.attnO.resident.d2h.ms", String.format(Locale.ROOT,"%.6f",PREFILL_ATTN_O_RESIDENT_D2H_NANOS.get()/1_000_000.0));
        System.setProperty("kai.cuda.prefill.attnO.resident.avoidedH2d.bytes", Long.toString(PREFILL_ATTN_O_RESIDENT_AVOIDED_H2D_BYTES.get()));
        System.setProperty("kai.cuda.prefill.attnO.resident.avoidedAttentionD2h.bytes", Long.toString(PREFILL_ATTN_O_RESIDENT_AVOIDED_ATTN_D2H_BYTES.get()));
        System.setProperty("kai.cuda.prefill.layerResident.dispatches",Long.toString(PREFILL_LAYER_RESIDENT_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.layerResident.fallbacks",Long.toString(PREFILL_LAYER_RESIDENT_FALLBACKS.get()));
        System.setProperty("kai.cuda.prefill.layerResident.certifications",Long.toString(PREFILL_LAYER_RESIDENT_CERTIFICATIONS.get()));
        System.setProperty("kai.cuda.prefill.layerResident.rejections",Long.toString(PREFILL_LAYER_RESIDENT_REJECTIONS.get()));
        System.setProperty("kai.cuda.prefill.layerResident.h2d.ms",String.format(Locale.ROOT,"%.6f",PREFILL_LAYER_RESIDENT_H2D_NANOS.get()/1_000_000.0));
        System.setProperty("kai.cuda.prefill.layerResident.attnO.ms",String.format(Locale.ROOT,"%.6f",PREFILL_LAYER_RESIDENT_ATTN_O_NANOS.get()/1_000_000.0));
        System.setProperty("kai.cuda.prefill.layerResident.norm.ms",String.format(Locale.ROOT,"%.6f",PREFILL_LAYER_RESIDENT_NORM_NANOS.get()/1_000_000.0));
        System.setProperty("kai.cuda.prefill.layerResident.ffn.ms",String.format(Locale.ROOT,"%.6f",PREFILL_LAYER_RESIDENT_FFN_NANOS.get()/1_000_000.0));
        System.setProperty("kai.cuda.prefill.layerResident.d2h.ms",String.format(Locale.ROOT,"%.6f",PREFILL_LAYER_RESIDENT_D2H_NANOS.get()/1_000_000.0));
        System.setProperty("kai.cuda.prefill.layerResident.total.ms",String.format(Locale.ROOT,"%.6f",PREFILL_LAYER_RESIDENT_TOTAL_NANOS.get()/1_000_000.0));
        System.setProperty("kai.cuda.prefill.layerResident.handoffs",Long.toString(PREFILL_LAYER_HANDOFFS.get()));
        System.setProperty("kai.cuda.prefill.layerResident.avoidedD2h.bytes",Long.toString(PREFILL_LAYER_AVOIDED_D2H_BYTES.get()));
        System.setProperty("kai.cuda.prefill.layerResident.avoidedH2d.bytes",Long.toString(PREFILL_LAYER_AVOIDED_H2D_BYTES.get()));
        System.setProperty("kai.cuda.prefill.layerResident.deepstackGpuAdds",Long.toString(PREFILL_DEEPSTACK_GPU_ADDS.get()));
        System.setProperty("kai.cuda.prefill.layerResident.deepstackUpload.bytes",Long.toString(PREFILL_DEEPSTACK_UPLOAD_BYTES.get()));
        System.setProperty("kai.cuda.prefill.layerResident.materialize.attempts",Long.toString(PREFILL_LAYER_MATERIALIZE_ATTEMPTS.get()));
        System.setProperty("kai.cuda.prefill.layerResident.materialize.successes",Long.toString(PREFILL_LAYER_MATERIALIZE_SUCCESSES.get()));
        System.setProperty("kai.cuda.prefill.layerResident.materialize.failures",Long.toString(PREFILL_LAYER_MATERIALIZE_FAILURES.get()));
        System.setProperty("kai.cuda.prefill.layerResident.materialize.bytes",Long.toString(PREFILL_LAYER_MATERIALIZE_BYTES.get()));
        System.setProperty("kai.cuda.prefill.layerResident.materialize.ms",String.format(Locale.ROOT,"%.6f",PREFILL_LAYER_MATERIALIZE_NANOS.get()/1_000_000.0));
        System.setProperty("kai.cuda.prefill.layerResident.workspaceResizeBlocked",Long.toString(PREFILL_LAYER_WORKSPACE_RESIZE_BLOCKED.get()));
        System.setProperty("kai.cuda.prefill.q4.qkvResident.generic.dispatches",Long.toString(PREFILL_QKV_GENERIC_RESIDENT_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.q4.ffnGroup.dispatches", Long.toString(PREFILL_Q4_FFN_GROUP_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.q4.ffnGroup.fallbacks", Long.toString(PREFILL_Q4_FFN_GROUP_FALLBACKS.get()));
        System.setProperty("kai.cuda.prefill.q4.ffnGroup.total.ms", String.format(Locale.ROOT, "%.6f", PREFILL_Q4_FFN_GROUP_TOTAL_NANOS.get()/1e6));
        System.setProperty("kai.cuda.vision.gemm.dispatches", Long.toString(VISION_F32_GEMM_DISPATCHES.get()));
        System.setProperty("kai.cuda.vision.gemm.fallbacks", Long.toString(VISION_F32_GEMM_FALLBACKS.get()));
        System.setProperty("kai.cuda.vision.gemm.certifications", Long.toString(VISION_F32_GEMM_CERTIFICATIONS.get()));
        System.setProperty("kai.cuda.vision.gemm.certificationFailures", Long.toString(VISION_F32_GEMM_CERT_FAILURES.get()));
        System.setProperty("kai.cuda.vision.gemm.h2d.ms", String.format(Locale.ROOT, "%.6f", VISION_F32_GEMM_H2D_NANOS.get()/1e6));
        System.setProperty("kai.cuda.vision.gemm.kernel.ms", String.format(Locale.ROOT, "%.6f", VISION_F32_GEMM_KERNEL_NANOS.get()/1e6));
        System.setProperty("kai.cuda.vision.gemm.device.ms", String.format(Locale.ROOT, "%.6f", VISION_F32_GEMM_DEVICE_MICROS.get()/1000.0));
        System.setProperty("kai.cuda.vision.gemm.d2h.ms", String.format(Locale.ROOT, "%.6f", VISION_F32_GEMM_D2H_NANOS.get()/1e6));
        System.setProperty("kai.cuda.vision.gemm.total.ms", String.format(Locale.ROOT, "%.6f", VISION_F32_GEMM_TOTAL_NANOS.get()/1e6));
        System.setProperty("kai.cuda.vision.gemm.warp.dispatches", Long.toString(VISION_F32_GEMM_WARP_DISPATCHES.get()));
        System.setProperty("kai.cuda.vision.gemm.serial.dispatches", Long.toString(VISION_F32_GEMM_SERIAL_DISPATCHES.get()));
        System.setProperty("kai.cuda.vision.gemm.warp.rejections", Long.toString(VISION_F32_GEMM_WARP_REJECTIONS.get()));
        System.setProperty("kai.cuda.vision.block.dispatches", Long.toString(VISION_BLOCK_DISPATCHES.get()));
        System.setProperty("kai.cuda.vision.block.fallbacks", Long.toString(VISION_BLOCK_FALLBACKS.get()));
        System.setProperty("kai.cuda.vision.block.certifications", Long.toString(VISION_BLOCK_CERTIFICATIONS.get()));
        System.setProperty("kai.cuda.vision.block.certificationFailures", Long.toString(VISION_BLOCK_CERT_FAILURES.get()));
        System.setProperty("kai.cuda.vision.block.h2d.ms", String.format(Locale.ROOT,"%.6f",VISION_BLOCK_H2D_NANOS.get()/1e6));
        System.setProperty("kai.cuda.vision.block.gpu.ms", String.format(Locale.ROOT,"%.6f",VISION_BLOCK_GPU_NANOS.get()/1e6));
        System.setProperty("kai.cuda.vision.block.d2h.ms", String.format(Locale.ROOT,"%.6f",VISION_BLOCK_D2H_NANOS.get()/1e6));
        System.setProperty("kai.cuda.vision.block.total.ms", String.format(Locale.ROOT,"%.6f",VISION_BLOCK_TOTAL_NANOS.get()/1e6));
        System.setProperty("kai.cuda.vision.aux.layerNorm.dispatches", Long.toString(VISION_AUX_LAYERNORM_DISPATCHES.get()));
        System.setProperty("kai.cuda.vision.aux.gelu.dispatches", Long.toString(VISION_AUX_GELU_DISPATCHES.get()));
        System.setProperty("kai.cuda.vision.aux.add.dispatches", Long.toString(VISION_AUX_ADD_DISPATCHES.get()));
        System.setProperty("kai.cuda.vision.aux.fallbacks", Long.toString(VISION_AUX_FALLBACKS.get()));
        System.setProperty("kai.cuda.vision.aux.gpu.ms", String.format(Locale.ROOT,"%.6f",VISION_AUX_GPU_NANOS.get()/1e6));
        System.setProperty("kai.cuda.vision.mlp.dispatches", Long.toString(VISION_MLP_DISPATCHES.get()));
        System.setProperty("kai.cuda.vision.mlp.fallbacks", Long.toString(VISION_MLP_FALLBACKS.get()));
        System.setProperty("kai.cuda.vision.mlp.certifications", Long.toString(VISION_MLP_CERTIFICATIONS.get()));
        System.setProperty("kai.cuda.vision.mlp.certificationFailures", Long.toString(VISION_MLP_CERT_FAILURES.get()));
        System.setProperty("kai.cuda.vision.mlp.gpu.ms", String.format(Locale.ROOT,"%.6f",VISION_MLP_GPU_NANOS.get()/1e6));
        if (INSTANCE != null) INSTANCE.publishVisionF32CacheMetrics();
        System.setProperty("kai.cuda.prefill.mixedBatch.dispatches",Long.toString(PREFILL_MIXED_BATCHN_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.q2k.dispatches",Long.toString(PREFILL_MIXED_BATCHN_Q2_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.q3k.dispatches",Long.toString(PREFILL_MIXED_BATCHN_Q3_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.vectors",Long.toString(PREFILL_MIXED_BATCHN_VECTORS.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.h2d.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_BATCHN_H2D_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedBatch.kernel.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_BATCHN_KERNEL_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedBatch.d2h.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_BATCHN_D2H_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedBatch.total.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_BATCHN_TOTAL_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedBatch.fallbacks",Long.toString(PREFILL_MIXED_BATCHN_FALLBACKS.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.certifications",Long.toString(PREFILL_MIXED_BATCHN_CERTS.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.certificationFailures",Long.toString(PREFILL_MIXED_BATCHN_CERT_FAILS.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.avoidedWeightPasses",Long.toString(PREFILL_MIXED_BATCHN_AVOIDED_WEIGHT_PASSES.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.avoidedWeightBytes",Long.toString(PREFILL_MIXED_BATCHN_AVOIDED_WEIGHT_BYTES.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.reuse4.dispatches",Long.toString(PREFILL_MIXED_BATCHN_REUSE4_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.reuse8.dispatches",Long.toString(PREFILL_MIXED_BATCHN_REUSE8_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.gpuEvent.samples",Long.toString(PREFILL_MIXED_BATCHN_GPU_EVENT_SAMPLES.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.gpuEvent.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_BATCHN_GPU_EVENT_MICROS.get()/1000.0));
        System.setProperty("kai.cuda.prefill.mixedBatch.q4.certifications",Long.toString(PREFILL_MIXED_Q4_CERTS.get()));
        System.setProperty("kai.cuda.prefill.mixedBatch.q4.certificationFailures",Long.toString(PREFILL_MIXED_Q4_CERT_FAILS.get()));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.dispatches",Long.toString(PREFILL_MIXED_FFN_CHAIN_DISPATCHES.get()));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.q4Projections",Long.toString(PREFILL_MIXED_FFN_CHAIN_Q4_PROJECTIONS.get()));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.q6Projections",Long.toString(PREFILL_MIXED_FFN_CHAIN_Q6_PROJECTIONS.get()));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.fallbacks",Long.toString(PREFILL_MIXED_FFN_CHAIN_FALLBACKS.get()));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.certifications",Long.toString(PREFILL_MIXED_FFN_CHAIN_CERTS.get()));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.certificationFailures",Long.toString(PREFILL_MIXED_FFN_CHAIN_CERT_FAILS.get()));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.h2d.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_FFN_CHAIN_H2D_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.gate.launch.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_FFN_CHAIN_GATE_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.up.launch.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_FFN_CHAIN_UP_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.silu.launch.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_FFN_CHAIN_SILU_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.down.launch.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_FFN_CHAIN_DOWN_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.d2h.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_FFN_CHAIN_D2H_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.total.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_FFN_CHAIN_TOTAL_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.avoidedD2h.bytes",Long.toString(PREFILL_MIXED_FFN_CHAIN_AVOIDED_D2H_BYTES.get()));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.avoidedH2d.bytes",Long.toString(PREFILL_MIXED_FFN_CHAIN_AVOIDED_H2D_BYTES.get()));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.gpuEvent.samples",Long.toString(PREFILL_MIXED_FFN_CHAIN_GPU_EVENT_SAMPLES.get()));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.gpuEvent.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_FFN_CHAIN_GPU_EVENT_MICROS.get()/1000.0));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.profileProof.hits",Long.toString(PREFILL_MIXED_FFN_CHAIN_PROFILE_PROOF_HITS.get()));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.shortCert.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_FFN_CHAIN_SHORT_CERT_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.mixedFfnChain.fullCert.ms",String.format(Locale.ROOT,"%.6f",PREFILL_MIXED_FFN_CHAIN_FULL_CERT_NANOS.get()/1e6));
        System.setProperty("kai.cuda.prefill.deviceResidency.policy","Q2_Q3_FFN_RESIDENT_PLUS_PREFILL_GPU_GQA_PLUS_FINAL_RMSNORM_OUTPUT_ARGMAX_V6.32.0");
        System.setProperty("kai.cuda.commandBatch.oneSync", "true");
    }

    private static AtomicLong[] atomicLongArray(int length) {
        AtomicLong[] out = new AtomicLong[length];
        for (int i = 0; i < length; i++) out[i] = new AtomicLong();
        return out;
    }

    private static void clearWarpSelectorProperties() {
        List<String> clear = new ArrayList<>();
        for (String key : System.getProperties().stringPropertyNames()) {
            if (key.startsWith("kai.cuda.q4k.warp.geometry.")) clear.add(key);
        }
        for (String key : clear) System.clearProperty(key);
        System.setProperty("kai.cuda.q4k.warp.geometry.count", "0");
        System.setProperty("kai.cuda.q4k.warp.geometry.selected", "0");
        System.setProperty("kai.cuda.q4k.warp.realGeometry.certified", "false");
        System.setProperty("kai.cuda.q6k.outputWarp.selected", "false");
        System.setProperty("kai.cuda.q6k.outputWarp.numerical", "false");
        System.setProperty("kai.cuda.matvec.q4k.tall.certified", "false");
        System.setProperty("kai.cuda.q4k.gateUpPair.selected", "false");
        System.setProperty("kai.cuda.q4k.gateUpPair.mode", "DISABLED");
        System.setProperty("kai.cuda.q4k.gateUpPair.productionMode", "DISABLED");
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.selected", "PENDING");
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.authority", "PREDECODE_ISOLATED_REAL_MATRIX_V6.32.0");
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.tokensPerturbed", "0");
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.serialGateMs", "0");
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.tallGateMs", "0");
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.serialForwardMs", "0");
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.tallForwardMs", "0");
        System.setProperty("kai.cuda.decode.steady.avgMs", "0");
        System.setProperty("kai.cuda.decode.steady.p50Ms", "0");
        System.setProperty("kai.cuda.decode.steady.p95Ms", "0");
        System.setProperty("kai.cuda.decode.steady.tps", "0");
        System.setProperty("kai.cuda.q4k.tall.gateUp.selected", "false");
        System.setProperty("kai.cuda.q4k.gateUpPair.numerical", "false");
        System.setProperty("kai.cuda.q4k.gateUpPair.baselineSerialMs", "0");
        System.setProperty("kai.cuda.q4k.gateUpPair.serialPairMs", "0");
        System.setProperty("kai.cuda.q4k.gateUpPair.tallPairMs", "0");
        System.setProperty("kai.cuda.q4k.gateUpPair.selectedMs", "0");
        System.setProperty("kai.cuda.qkv.group3.certified", "false");
        System.setProperty("kai.cuda.qkv.group3.residencyCertified", "false");
        System.setProperty("kai.cuda.ffn.resident.certified", "false");
    }

    private enum Q4Role {
        ATTN_Q("attn_q"), ATTN_K("attn_k"), ATTN_V("attn_v"), ATTN_O("attn_o"),
        FFN_GATE("ffn_gate"), FFN_UP("ffn_up"), FFN_DOWN("ffn_down"), OTHER("other");
        final String metricName;
        Q4Role(String metricName) { this.metricName = metricName; }
        static Q4Role fromMetricName(String name) {
            for (Q4Role role : values()) if (role.metricName.equals(name)) return role;
            throw new IllegalArgumentException("Unknown Q4 CUDA role: " + name);
        }
    }

    private static synchronized void closeInstance() {
        // V6.32.0 attention may own a module in this exact CUDA context.
        // Unload that peer module before destroying the MatVec context.
        KAICudaAttentionGqaRuntime.closeInstance();
        if (INSTANCE != null) {
            try { INSTANCE.close(); } catch (Throwable ignored) { }
            INSTANCE = null;
        }
    }

    @Override
    public synchronized void close() {
        if (closed) return;
        closed = true;
        for (Workspace workspace : workspaces) {
            try { workspace.close(); } catch (Throwable ignored) { }
        }
        workspaces.clear();
        for (PairWorkspace workspace : pairWorkspaces) {
            try { workspace.close(); } catch (Throwable ignored) { }
        }
        pairWorkspaces.clear();
        for (QkvWorkspace workspace : qkvWorkspaces) {
            try { workspace.close(); } catch (Throwable ignored) { }
        }
        qkvWorkspaces.clear();
        for (FfnWorkspace workspace : ffnWorkspaces) {
            try { workspace.close(); } catch (Throwable ignored) { }
        }
        ffnWorkspaces.clear();
        for (PrefillBatchWorkspace workspace : prefillBatchWorkspaces) {
            try { workspace.close(); } catch (Throwable ignored) { }
        }
        prefillBatchWorkspaces.clear();
        for (PrefillQkvBatchWorkspace workspace : prefillQkvBatchWorkspaces) {
            try { workspace.close(); } catch (Throwable ignored) { }
        }
        prefillQkvBatchWorkspaces.clear();
        if (prefillLayerWorkspace != null) {
            try { prefillLayerWorkspace.close(); } catch (Throwable ignored) { }
            prefillLayerWorkspace = null;
        }
        if (prefillDeepstackPlanes != null) {
            try { prefillDeepstackPlanes.close(); } catch (Throwable ignored) { }
            prefillDeepstackPlanes = null;
        }
        currentPrefillLayerActivation = null;
        for (MixedFfnBatchWorkspace workspace : mixedFfnBatchWorkspaces) {
            try { workspace.close(); } catch (Throwable ignored) { }
        }
        mixedFfnBatchWorkspaces.clear();
        if (visionBlockWorkspace != null) {
            try { visionBlockWorkspace.close(); } catch (Throwable ignored) { }
            visionBlockWorkspace = null;
        }
        if (postAttentionPrimitives != null) {
            try { postAttentionPrimitives.close(); } catch (Throwable ignored) { }
            postAttentionPrimitives = null;
        }
        if (allQResidentBridge != null) {
            try { allQResidentBridge.close(); } catch (Throwable ignored) { }
            allQResidentBridge = null;
        }
        for (PhoenixCudaBuffer buffer : postAttentionNormWeights.values()) {
            try { buffer.close(); } catch (Throwable ignored) { }
        }
        postAttentionNormWeights.clear();
        for (PhoenixCudaBuffer buffer : visionF32Weights.values()) {
            try { buffer.close(); } catch (Throwable ignored) { }
        }
        visionF32Weights.clear();
        visionF32WeightBytes = 0L;
        publishVisionF32CacheMetrics();
        if (layerActivationA != null) { try { layerActivationA.close(); } catch (Throwable ignored) { } layerActivationA=null; }
        if (layerActivationB != null) { try { layerActivationB.close(); } catch (Throwable ignored) { } layerActivationB=null; }
        layerActivationElements=0;
        if (finalBoundaryRaw != null) { try { finalBoundaryRaw.close(); } catch (Throwable ignored) { } finalBoundaryRaw=null; }
        finalBoundaryElements=0;
        for (PhoenixCudaBuffer buffer : weights.values()) {
            try { buffer.close(); } catch (Throwable ignored) { }
        }
        weights.clear();
        weightHandles.clear();
        moeExpertCache.clear();
        moeExpertNumericalGate.clear();
        System.setProperty("kai.moe.cuda.cacheResidentBytes", "0");
        System.setProperty("kai.cuda.residentWeightHandles","0");
        RESIDENT_TENSORS.set(0L);
        RESIDENT_Q4_TENSORS.set(0L);
        RESIDENT_Q6_TENSORS.set(0L);
        VRAM_BYTES.set(0L);
        try { cuda.close(); } catch (Throwable ignored) { }
    }

    private static String safeSource(String source) {
        return source == null || source.isBlank() ? "unspecified" : source.replace(' ', '_');
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        return root.getClass().getSimpleName()
                + (root.getMessage() == null ? "" : ": " + root.getMessage());
    }


    private static final class PrefillLayerWorkspace implements AutoCloseable {
        final int batch,hidden,ffn;final PhoenixCudaBuffer input,attnO,residual,norm,gate,up,activated,down,output;final Arena hostArena;final MemorySegment hostInput,hostOutput;
        PrefillLayerWorkspace(int batch,int hidden,int ffn,PhoenixCudaBuffer input,PhoenixCudaBuffer attnO,PhoenixCudaBuffer residual,PhoenixCudaBuffer norm,PhoenixCudaBuffer gate,PhoenixCudaBuffer up,PhoenixCudaBuffer activated,PhoenixCudaBuffer down,PhoenixCudaBuffer output,Arena hostArena,MemorySegment hostInput,MemorySegment hostOutput){this.batch=batch;this.hidden=hidden;this.ffn=ffn;this.input=input;this.attnO=attnO;this.residual=residual;this.norm=norm;this.gate=gate;this.up=up;this.activated=activated;this.down=down;this.output=output;this.hostArena=hostArena;this.hostInput=hostInput;this.hostOutput=hostOutput;}
        @Override public void close(){for(PhoenixCudaBuffer b:new PhoenixCudaBuffer[]{output,down,activated,up,gate,norm,residual,attnO,input})try{b.close();}catch(Throwable ignored){}hostArena.close();}
    }

    private static final class MixedFfnBatchWorkspace implements AutoCloseable {
        final int embed,ffn,batch;
        final PhoenixCudaBuffer input,gate,up,activated,down;
        final Arena hostArena;
        final MemorySegment hostInput,hostDown;
        MixedFfnBatchWorkspace(int embed,int ffn,int batch,
                PhoenixCudaBuffer input,PhoenixCudaBuffer gate,PhoenixCudaBuffer up,
                PhoenixCudaBuffer activated,PhoenixCudaBuffer down,Arena hostArena,
                MemorySegment hostInput,MemorySegment hostDown){
            this.embed=embed;this.ffn=ffn;this.batch=batch;this.input=input;this.gate=gate;this.up=up;
            this.activated=activated;this.down=down;this.hostArena=hostArena;this.hostInput=hostInput;this.hostDown=hostDown;
        }
        @Override public void close(){
            try{down.close();}finally{
                try{activated.close();}finally{
                    try{up.close();}finally{
                        try{gate.close();}finally{
                            try{input.close();}finally{hostArena.close();}
                        }
                    }
                }
            }
        }
    }

    private static final class PrefillQkvBatchWorkspace implements AutoCloseable {
        final int qRows,kRows,vRows,cols,batch;
        final PhoenixCudaBuffer input,q,k,v;
        final Arena hostArena;
        final MemorySegment hostInput,hostQ,hostK,hostV;
        PrefillQkvBatchWorkspace(int qRows,int kRows,int vRows,int cols,int batch,
                PhoenixCudaBuffer input,PhoenixCudaBuffer q,PhoenixCudaBuffer k,PhoenixCudaBuffer v,
                Arena hostArena,MemorySegment hostInput,MemorySegment hostQ,MemorySegment hostK,MemorySegment hostV){
            this.qRows=qRows;this.kRows=kRows;this.vRows=vRows;this.cols=cols;this.batch=batch;
            this.input=input;this.q=q;this.k=k;this.v=v;this.hostArena=hostArena;
            this.hostInput=hostInput;this.hostQ=hostQ;this.hostK=hostK;this.hostV=hostV;
        }
        @Override public void close(){
            try{v.close();}finally{try{k.close();}finally{try{q.close();}finally{try{input.close();}finally{hostArena.close();}}}}
        }
    }


    private static final class VisionBlockWorkspace implements AutoCloseable {
        final int tokens,hidden,heads,ffnWidth;
        final PhoenixCudaBuffer x,n1,qkv,scores,attn,r1,n2,ff,out,freq,zeroHidden;
        final Arena hostArena; final MemorySegment hostInput,hostOutput;
        VisionBlockWorkspace(int tokens,int hidden,int heads,int ffnWidth,
                PhoenixCudaBuffer x,PhoenixCudaBuffer n1,PhoenixCudaBuffer qkv,PhoenixCudaBuffer scores,
                PhoenixCudaBuffer attn,PhoenixCudaBuffer r1,PhoenixCudaBuffer n2,PhoenixCudaBuffer ff,
                PhoenixCudaBuffer out,PhoenixCudaBuffer freq,PhoenixCudaBuffer zeroHidden,
                Arena hostArena,MemorySegment hostInput,MemorySegment hostOutput){
            this.tokens=tokens;this.hidden=hidden;this.heads=heads;this.ffnWidth=ffnWidth;
            this.x=x;this.n1=n1;this.qkv=qkv;this.scores=scores;this.attn=attn;this.r1=r1;this.n2=n2;this.ff=ff;
            this.out=out;this.freq=freq;this.zeroHidden=zeroHidden;this.hostArena=hostArena;this.hostInput=hostInput;this.hostOutput=hostOutput;
        }
        @Override public void close(){
            try{zeroHidden.close();}finally{try{freq.close();}finally{try{out.close();}finally{try{ff.close();}finally{
            try{n2.close();}finally{try{r1.close();}finally{try{attn.close();}finally{try{scores.close();}finally{
            try{qkv.close();}finally{try{n1.close();}finally{try{x.close();}finally{hostArena.close();}}}}}}}}}}}
        }
    }

    private static final class PrefillBatchWorkspace implements AutoCloseable {
        final int rows, cols, batch;
        final PhoenixCudaBuffer input, output;
        final Arena hostArena;
        final MemorySegment hostInput, hostOutput;
        PrefillBatchWorkspace(int rows, int cols, int batch, PhoenixCudaBuffer input, PhoenixCudaBuffer output,
                Arena hostArena, MemorySegment hostInput, MemorySegment hostOutput) {
            this.rows=rows; this.cols=cols; this.batch=batch; this.input=input; this.output=output;
            this.hostArena=hostArena; this.hostInput=hostInput; this.hostOutput=hostOutput;
        }
        @Override public void close() {
            try { output.close(); } finally {
                try { input.close(); } finally { hostArena.close(); }
            }
        }
    }

    private static final class PairWorkspace implements AutoCloseable {
        final int rows, cols;
        final PhoenixCudaBuffer input, outputA, outputB;
        final Arena hostArena;
        final MemorySegment hostInput, hostOutputA, hostOutputB;
        PairWorkspace(int rows, int cols, PhoenixCudaBuffer input,
                PhoenixCudaBuffer outputA, PhoenixCudaBuffer outputB, Arena hostArena,
                MemorySegment hostInput, MemorySegment hostOutputA, MemorySegment hostOutputB) {
            this.rows = rows; this.cols = cols; this.input = input;
            this.outputA = outputA; this.outputB = outputB; this.hostArena = hostArena;
            this.hostInput = hostInput; this.hostOutputA = hostOutputA; this.hostOutputB = hostOutputB;
        }
        @Override public void close() {
            try { outputB.close(); } finally {
                try { outputA.close(); } finally {
                    try { input.close(); } finally { hostArena.close(); }
                }
            }
        }
    }


    private static final class QkvWorkspace implements AutoCloseable {
        final int rowsA, rowsB, rowsC, cols;
        final PhoenixCudaBuffer input, outputA, outputB, outputC;
        final Arena hostArena;
        final MemorySegment hostInput, hostOutputA, hostOutputB, hostOutputC;
        QkvWorkspace(int rowsA, int rowsB, int rowsC, int cols,
                PhoenixCudaBuffer input, PhoenixCudaBuffer outputA, PhoenixCudaBuffer outputB, PhoenixCudaBuffer outputC,
                Arena hostArena, MemorySegment hostInput, MemorySegment hostOutputA,
                MemorySegment hostOutputB, MemorySegment hostOutputC) {
            this.rowsA=rowsA; this.rowsB=rowsB; this.rowsC=rowsC; this.cols=cols;
            this.input=input; this.outputA=outputA; this.outputB=outputB; this.outputC=outputC;
            this.hostArena=hostArena; this.hostInput=hostInput; this.hostOutputA=hostOutputA;
            this.hostOutputB=hostOutputB; this.hostOutputC=hostOutputC;
        }
        @Override public void close() {
            try { outputC.close(); } finally {
                try { outputB.close(); } finally {
                    try { outputA.close(); } finally {
                        try { input.close(); } finally { hostArena.close(); }
                    }
                }
            }
        }
    }

    private static final class FfnWorkspace implements AutoCloseable {
        final int ffnRows, hidden;
        final PhoenixCudaBuffer input, gate, up, activated, down;
        final Arena hostArena;
        final MemorySegment hostInput, hostDown;
        FfnWorkspace(int ffnRows, int hidden, PhoenixCudaBuffer input, PhoenixCudaBuffer gate,
                PhoenixCudaBuffer up, PhoenixCudaBuffer activated, PhoenixCudaBuffer down,
                Arena hostArena, MemorySegment hostInput, MemorySegment hostDown) {
            this.ffnRows=ffnRows; this.hidden=hidden; this.input=input; this.gate=gate; this.up=up;
            this.activated=activated; this.down=down; this.hostArena=hostArena;
            this.hostInput=hostInput; this.hostDown=hostDown;
        }
        @Override public void close() {
            try { down.close(); } finally {
                try { activated.close(); } finally {
                    try { up.close(); } finally {
                        try { gate.close(); } finally {
                            try { input.close(); } finally { hostArena.close(); }
                        }
                    }
                }
            }
        }
    }

    private static final class Workspace implements AutoCloseable {
        final int rows;
        final int cols;
        final PhoenixCudaBuffer input;
        final PhoenixCudaBuffer output;
        final PhoenixCudaBuffer argmaxIndex;
        final Arena hostArena;
        final MemorySegment hostInput;
        final MemorySegment hostOutput;
        final MemorySegment hostArgmax;

        Workspace(int rows, int cols, PhoenixCudaBuffer input, PhoenixCudaBuffer output,
                PhoenixCudaBuffer argmaxIndex, Arena hostArena, MemorySegment hostInput,
                MemorySegment hostOutput, MemorySegment hostArgmax) {
            this.rows = rows;
            this.cols = cols;
            this.input = input;
            this.output = output;
            this.argmaxIndex = argmaxIndex;
            this.hostArena = hostArena;
            this.hostInput = hostInput;
            this.hostOutput = hostOutput;
            this.hostArgmax = hostArgmax;
        }

        @Override public void close() {
            try { argmaxIndex.close(); } finally {
                try { output.close(); } finally {
                    try { input.close(); } finally { hostArena.close(); }
                }
            }
        }
    }
}
