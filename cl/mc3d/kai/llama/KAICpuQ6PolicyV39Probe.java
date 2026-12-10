package cl.mc3d.kai.llama;

/** V6.32.0 certification for Q6_K FMA4 vs AVX2 Q8 one-reduction selection. */
public final class KAICpuQ6PolicyV39Probe {
    public Result certify() {
        String vector = KAIQ6_KCodec.modeName(KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED);
        String fma = KAIQ6_KCodec.modeName(KAIQ6_KCodec.DecodeMode.FMA4);
        boolean roundTripVector = vector.equals(KAICpuThreadAutotuner.q6ModeNameRoundTripForProbe(vector));
        boolean roundTripFma = fma.equals(KAICpuThreadAutotuner.q6ModeNameRoundTripForProbe(fma));
        boolean profileAccept = KAICpuAutotuneProfileStore.acceptsQ6ModeForProbe(vector)
                && KAICpuAutotuneProfileStore.acceptsQ6ModeForProbe(fma);
        boolean candidateGate = !KAIQ4KVectorApiKernel.moduleResolved()
                || KAILlamaWeightMatrix.q6KVectorQ8OneReduceCandidateStatus() != null;
        boolean clearVector = vector.equals(KAICpuThreadAutotuner.q6SelectionForProbe(100.0, 70.0, 0.03));
        boolean nearTieFma = fma.equals(KAICpuThreadAutotuner.q6SelectionForProbe(100.0, 98.5, 0.03));
        boolean clearFma = fma.equals(KAICpuThreadAutotuner.q6SelectionForProbe(90.0, 100.0, 0.03));
        boolean certified = roundTripVector && roundTripFma && profileAccept && candidateGate
                && clearVector && nearTieFma && clearFma;
        return new Result(certified, vector, fma, roundTripVector, roundTripFma,
                profileAccept, clearVector, nearTieFma, clearFma,
                KAILlamaWeightMatrix.q6KVectorQ8OneReduceCandidateStatus(),
                certified ? "Q6 mode round-trip/profile/gate certified"
                        : "Q6 V6.32.0 policy mismatch");
    }

    public record Result(boolean certified, String vectorMode, String fmaMode,
                         boolean vectorRoundTrip, boolean fmaRoundTrip,
                         boolean profileAccepted, boolean clearVectorSelected,
                         boolean nearTieFmaSelected, boolean clearFmaSelected,
                         String candidateStatus, String detail) { }
}
