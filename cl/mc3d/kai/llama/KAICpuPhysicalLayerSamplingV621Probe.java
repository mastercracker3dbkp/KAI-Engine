package cl.mc3d.kai.llama;

import java.util.Arrays;

/** V6.32.0 certification for physical multi-layer autotune sampling. */
public final class KAICpuPhysicalLayerSamplingV621Probe {

    public Result certify() {
        int requested = KAICpuThreadAutotuner.physicalBenchmarkLayersRequested();
        int[] indices = KAICpuThreadAutotuner.physicalLayerSampleIndicesForProbe(28);
        int expectedCount = Math.min(28, Math.max(1, requested));
        boolean count = indices.length == expectedCount;
        boolean bounds = indices.length > 0 && indices[0] == 0
                && indices[indices.length - 1] == 27;
        boolean ordered = true;
        for (int i = 1; i < indices.length; i++) {
            ordered &= indices[i] > indices[i - 1];
        }
        boolean defaultLayout = requested != 8
                || Arrays.equals(indices, new int[] {0, 4, 8, 12, 15, 19, 23, 27});
        int[] shortModel = KAICpuThreadAutotuner.physicalLayerSampleIndicesForProbe(4);
        boolean shortModelAll = Arrays.equals(shortModel, new int[] {0, 1, 2, 3});
        long scaled = KAICpuThreadAutotuner.scalePhysicalLayerNanosForProbe(800L, 28, 8);
        boolean scaling = scaled == 2800L;
        boolean compatibility = KAICpuAutotuneProfileStore.COMPATIBILITY.startsWith("V6.32.0-P1|")
                && KAICpuAutotuneProfileStore.COMPATIBILITY
                        .contains("PHYSICAL_MULTI_LAYER_BENCHMARK_CONFIGURABLE_DEFAULT8");
        boolean certified = count && bounds && ordered && defaultLayout
                && shortModelAll && scaling && compatibility;
        return new Result(certified, requested, indices, scaled, compatibility,
                certified
                        ? "physical multi-layer sample/scaling/profile invalidation certified"
                        : "physical multi-layer benchmark certification failed");
    }

    public record Result(
            boolean certified,
            int requestedLayers,
            int[] sampledLayers,
            long scaledNanos,
            boolean compatibility,
            String detail) {
        public String sampledLayersText() { return Arrays.toString(sampledLayers); }
    }
}
