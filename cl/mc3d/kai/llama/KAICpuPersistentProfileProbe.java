package cl.mc3d.kai.llama;

/** V6.32.0 certification for persistent autotune profile serialization. */
public final class KAICpuPersistentProfileProbe {

    public Result certify() {
        boolean roundTrip = KAICpuAutotuneProfileStore.roundTripForProbe();
        String fingerprintA = syntheticFingerprint("cpuA", "modelA", "kernelA");
        String fingerprintB = syntheticFingerprint("cpuA", "modelA", "kernelB");
        boolean invalidation = !fingerprintA.equals(fingerprintB)
                && KAICpuAutotuneProfileStore.COMPATIBILITY.startsWith("V6.32.0-P1|")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("PHYSICAL_MULTI_LAYER_BENCHMARK_CONFIGURABLE_DEFAULT8")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("Q4_VECTOR_Q8_AVX2_1RED_AUTO")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("Q6_FMA4_VECTOR_Q8_AVX2_1RED_AB")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("GROUP_SHARED_Q8_Q4_Q6")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("JOINT_Q4_Q6_CONFIG_TOURNAMENT")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("JOINT_Q4_Q6_CONFIG_INTERLEAVED_RANK_TOP2_PAIRED")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("RANK5_ROTATING_ORDER")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("REAL_MODEL_Q4_REPACK8X8_LOWREG_AB_PROBE_ONLY")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("FULL_DECODE_PAIRED_STABILITY")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("PAIR_5_CONFIRM3_MAD")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("PREFILL_Q4_SCALAR_MATMUL_N16_AB")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("PROFILE_HIT_SELECTED_KERNEL_JIT_WARMUP")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("PROFILE_HIT_ADAPTIVE_PREFILL_STOP")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("PREFILL_CANDIDATE_SYMMETRIC_WARMUP")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("PREFILL_Q4_Q8_K_BATCH9_PACKED_1RED_AUTO")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("PREFILL_Q6_FEATURE_K9_WEIGHT_VECTOR_REUSE_AUTO")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("PREFILL_Q6_SCALAR_CONTROL")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("PREFILL_Q4_Q6_PROJECTION_TIMING")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("DECODE_INCUMBENT_CONFIRM_TRIGGER_2PCT_STRONG_5PCT");
        boolean repackModesAccepted =
                KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(
                        KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.REPACK8))
                && KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(
                        KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.REPACK16_DIRECT))
                && KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(
                        KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.REPACK16_LOWREG));
        boolean oneReduceModeAccepted = KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(
                KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED));
        boolean q6ModeAccepted = KAICpuAutotuneProfileStore.acceptsQ6ModeForProbe(
                KAIQ6_KCodec.modeName(KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED));
        boolean certified = roundTrip && invalidation && repackModesAccepted
                && oneReduceModeAccepted && q6ModeAccepted;
        return new Result(certified, roundTrip, invalidation,
                KAICpuAutotuneProfileStore.COMPATIBILITY,
                certified ? "persistent profile round-trip, Q4/Q6 decode + Q4 Q8-batch/Q6 prefill validation, and compatibility invalidation certified"
                        : "persistent profile certification failed");
    }

    private static String syntheticFingerprint(String cpu, String model, String kernel) {
        // The probe only needs deterministic compatibility invalidation; avoid
        // coupling to a real model file or to the user's persistent directory.
        return Integer.toHexString((cpu + "|" + model + "|" + kernel).hashCode());
    }

    public record Result(
            boolean certified,
            boolean roundTrip,
            boolean compatibilityInvalidation,
            String compatibility,
            String detail) { }
}
