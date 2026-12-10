package cl.mc3d.kai.llama;

/** V6.32.0 certification for Q4 one-reduction candidate labeling/selection. */
public final class KAICpuQ4PolicyV38Probe {
    public Result certify() {
        String challenger = KAICpuThreadAutotuner.q4FastestChallengerV38ForProbe(
                1220.652, 1131.649, 1092.470, 1018.000);
        String expected = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED);
        String label = KAICpuThreadAutotuner.q4ShortModeForProbe(expected);
        boolean roundTrip = expected.equals(
                KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(expected));
        boolean profileAccept = KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(expected);
        boolean confirmNear = KAICpuThreadAutotuner.q4ConfirmationNeededForProbe(100.0, 104.0);
        boolean noConfirmClear = !KAICpuThreadAutotuner.q4ConfirmationNeededForProbe(100.0, 110.0);
        boolean certified = expected.equals(challenger)
                && "VECTOR_Q8_AVX2_1RED".equals(label)
                && roundTrip && profileAccept && confirmNear && noConfirmClear;
        return new Result(certified, challenger, label, roundTrip, profileAccept,
                confirmNear, noConfirmClear,
                certified ? "1RED fastest-challenger label/round-trip/confirmation policy certified"
                        : "V6.32.0 Q4 policy mismatch");
    }

    public record Result(boolean certified, String challenger, String label,
                         boolean roundTrip, boolean profileAccepted,
                         boolean nearGapConfirms, boolean clearGapSkips,
                         String detail) { }
}
