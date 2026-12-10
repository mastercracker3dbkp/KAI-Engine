package cl.mc3d.kai.llama;

import com.sun.management.HotSpotDiagnosticMXBean;
import com.sun.management.VMOption;
import java.lang.management.ManagementFactory;
import java.util.Locale;

/**
 * V6.32.0 public-API diagnostic for the HotSpot AVX2/JIT gate.
 *
 * This does not claim instruction-by-instruction disassembly. It reports the
 * VM's effective UseAVX/UseFMA/MaxVectorSize options through the supported
 * HotSpotDiagnosticMXBean plus Phoenix's certified Vector API width. Therefore
 * HOTSPOT_AVX2_ENABLED means the running VM is configured to generate 256-bit
 * AVX2-class code; physical instruction confirmation still requires external
 * JIT assembly/perf inspection.
 */
public final class KAIHotSpotAvx2Probe {

    public Result certify() {
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        boolean x86 = arch.contains("amd64") || arch.contains("x86_64") || arch.equals("x86");
        int vectorBits = KAILlamaWeightMatrix.q4KVectorApiBits();
        int vectorLanes = KAILlamaWeightMatrix.q4KVectorApiLanes();
        boolean vectorResolved = KAILlamaWeightMatrix.incubatorVectorModuleResolved();

        String useAvxRaw = option("UseAVX");
        String useFmaRaw = option("UseFMA");
        String maxVectorRaw = option("MaxVectorSize");
        int useAvx = parseInt(useAvxRaw, -1);
        int maxVectorSize = parseInt(maxVectorRaw, -1);
        boolean useFma = parseBoolean(useFmaRaw);

        boolean avx2Enabled = x86 && vectorResolved && vectorBits >= 256
                && useAvx >= 2 && (maxVectorSize < 0 || maxVectorSize >= 32);
        String status;
        if (!x86) {
            status = "NON_X86_ARCH";
        } else if (!vectorResolved) {
            status = "VECTOR_MODULE_UNRESOLVED";
        } else if (useAvx < 0) {
            status = "HOTSPOT_USEAVX_UNAVAILABLE";
        } else if (useAvx < 2) {
            status = "HOTSPOT_AVX2_DISABLED";
        } else if (vectorBits < 256) {
            status = "VECTOR_WIDTH_BELOW_256";
        } else if (maxVectorSize >= 0 && maxVectorSize < 32) {
            status = "HOTSPOT_MAX_VECTOR_BELOW_256";
        } else {
            status = "HOTSPOT_AVX2_ENABLED_NOT_DISASSEMBLED";
        }
        return new Result(true, x86, vectorResolved, vectorBits, vectorLanes,
                useAvx, useFma, maxVectorSize, avx2Enabled, false, status);
    }

    private static String option(String name) {
        try {
            HotSpotDiagnosticMXBean bean = ManagementFactory.getPlatformMXBean(
                    HotSpotDiagnosticMXBean.class);
            if (bean == null) return "N/A";
            VMOption option = bean.getVMOption(name);
            return option == null ? "N/A" : option.getValue();
        } catch (RuntimeException | LinkageError ex) {
            return "N/A";
        }
    }

    private static int parseInt(String raw, int fallback) {
        if (raw == null) return fallback;
        try {
            return Integer.parseInt(raw.trim());
        } catch (NumberFormatException ex) {
            return fallback;
        }
    }

    private static boolean parseBoolean(String raw) {
        return raw != null && Boolean.parseBoolean(raw.trim());
    }

    public record Result(
            boolean certified,
            boolean x86,
            boolean vectorModuleResolved,
            int vectorBits,
            int vectorLanes,
            int useAvx,
            boolean useFma,
            int maxVectorSize,
            boolean avx2Enabled,
            boolean machineCodeDisassembled,
            String status) { }
}
