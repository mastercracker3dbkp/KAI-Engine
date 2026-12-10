package cl.mc3d.kai.llama;

import java.util.List;

/**
 * V6.32.0 certification that experimental repack kernels cannot contaminate
 * the production decode AUTO tournament.
 */
public final class KAICpuExperimentalIsolationV46Probe {

    public Result certify() {
        List<String> auto = KAICpuThreadAutotuner.jointAutoConfigLabelsV46ForProbe();
        boolean productionSet = auto.equals(List.of(
                "D_FMA2_FMA4",
                "A_VECTOR_F32_FMA4",
                "B_Q4_Q8_1RED_FMA4",
                "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED"));
        boolean experimentalExcluded =
                !auto.contains("E_LLAMA_Q4_KX8_Q8K_FMA4")
                && !auto.contains("R_Q4_REPACK8X8_LOWREG_Q6_Q8_1RED_SHARED");

        // Keep the V6.32.0 list as historical evidence that E was previously
        // part of AUTO, while V6.32.0 intentionally removes it.
        boolean historical = KAICpuThreadAutotuner.jointAutoConfigLabelsV45ForProbe()
                .contains("E_LLAMA_Q4_KX8_Q8K_FMA4");

        boolean probeDefaultOff = !KAICpuThreadAutotuner.llamaX8ProbeDefaultEnabled();
        String eMode = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.LLAMA_Q4_KX8);
        boolean uniqueLabel = eMode.contains("LLAMA_CPP_STYLE_X8_Q8_K")
                && !eMode.equals(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR));

        String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("HISTORICAL_V46_AUTO_DABC_RETAINED")
                && compat.contains("LLAMA_CPP_STYLE_Q4_KX8_Q8K_GEMV_PROBE_ONLY")
                && compat.contains("EXPERIMENT_REPACK_RELEASE_AFTER_PROBE");

        boolean certified = productionSet && experimentalExcluded && historical
                && probeDefaultOff && uniqueLabel && compatibility;
        String detail = "auto=" + auto
                + " experimentalExcluded=" + experimentalExcluded
                + " historicalV45E=" + historical
                + " llamaX8ProbeDefaultOff=" + probeDefaultOff
                + " llamaX8ProbeCurrent=" + KAICpuThreadAutotuner.llamaX8ProbeEnabled()
                + " eMode=" + eMode
                + " compat=" + compatibility;
        return new Result(certified, productionSet, experimentalExcluded,
                historical, probeDefaultOff, uniqueLabel, compatibility, detail);
    }

    public record Result(
            boolean certified,
            boolean productionSet,
            boolean experimentalExcluded,
            boolean historicalV45E,
            boolean probeDefaultOff,
            boolean uniqueLabel,
            boolean compatibility,
            String detail) { }
}
