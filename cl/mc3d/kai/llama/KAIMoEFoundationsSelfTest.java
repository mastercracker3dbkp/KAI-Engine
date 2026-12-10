package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.HashMap;
import java.util.Map;

/** Standalone model-free certification for V6.54.8-11 fundamentals. */
public final class KAIMoEFoundationsSelfTest {
    private KAIMoEFoundationsSelfTest() { }
    public static void main(String[] args) {
        Map<String, Object> metadata = Map.of(
                "llama.expert_count", 4,
                "llama.expert_used_count", 2,
                "llama.expert_feed_forward_length", 16);
        KAIMoEConfig config = KAIMoEConfig.fromMetadata("llama", metadata, 2, 8);
        assertTrue(config != null && config.mixtralLayout() && config.expertCount() == 4,
                "Mixtral metadata detection");
        assertTrue(KAIMoEConfig.fromMetadata("llama", Map.of(), 2, 8) == null,
                "dense topology must not become MoE");
        expect(IllegalArgumentException.class, () -> KAIMoEConfig.fromMetadata(
                "llama", Map.of("llama.expert_count", 4, "llama.expert_used_count", 5), 2, 8));
        expect(IllegalArgumentException.class, () -> KAIMoEConfig.fromMetadata(
                "llama", Map.of("llama.expert_count", 4), 2, 8));
        expect(IllegalArgumentException.class, () -> KAIMoEConfig.fromMetadata(
                "llama", Map.of("llama.expert_count", 4.5, "llama.expert_used_count", 2), 2, 8));
        KAIBasicTensorStore store = new KAIBasicTensorStore();
        for (int layer = 0; layer < 2; layer++) {
            String prefix = "blk." + layer + ".";
            add(store, prefix + "ffn_gate_inp.weight", KAITensorType.F32,
                    new long[]{8, 4}, layer);
            add(store, prefix + "ffn_gate_exps.weight", KAITensorType.F32,
                    new long[]{8, 16, 4}, layer);
            add(store, prefix + "ffn_up_exps.weight", KAITensorType.F32,
                    new long[]{8, 16, 4}, layer);
            add(store, prefix + "ffn_down_exps.weight", KAITensorType.F32,
                    new long[]{16, 8, 4}, layer);
        }
        config.validateTensors(store);
        KAIMoEConfig otherArch = KAIMoEConfig.fromMetadata("qwen3moe",
                Map.of("qwen3moe.expert_count", 4, "qwen3moe.expert_used_count", 2), 2, 8);
        otherArch.validateTensors(store);
        assertTrue(otherArch.qwen3Moe() && otherArch.expertWeightsScale() == 1f,
                "Qwen3-MoE plain experts recognized");
        expect(UnsupportedOperationException.class, () -> KAIMoEConfig.fromMetadata(
                "qwen3moe", Map.of("qwen3moe.expert_count", 4,
                        "qwen3moe.expert_used_count", 2,
                        "qwen3moe.expert_shared_count", 1), 2, 8));
        add(store, "blk.0.ffn_gate.weight", KAITensorType.F32, new long[]{8, 16}, 0);
        expect(UnsupportedOperationException.class, () -> config.validateTensors(store));

        // Real 3D GGUF tensor (column, row, expert), zero-copy slicing.
        int cols = 256, rows = 2, experts = 4;
        KAITensorType quant = KAITensorType.Q4_K;
        long bytesPer = quant.byteSize((long) cols * rows);
        long fullBytes = bytesPer * experts;
        KAIGGUFTensor tensor = new KAIGGUFTensor("blk.0.ffn_up_exps.weight", quant,
                new long[]{cols, rows, experts}, fullBytes, 0, 0, KAITensorLocation.MMAP);
        byte[] memory = new byte[Math.toIntExact(fullBytes)];
        memory[Math.toIntExact(bytesPer)] = (byte) 0x65;
        MemorySegment segment = MemorySegment.ofArray(memory);
        KAIExpertTensorView view = new KAIExpertTensorView(tensor, segment);
        assertTrue(view.expertCount() == 4 && view.expertBytes() == bytesPer, "quantized geometry");
        assertTrue(view.expertSegment(1).get(ValueLayout.JAVA_BYTE, 0) == 0x65,
                "expert 1 must have a separate, zero-copy view");
        memory[Math.toIntExact(bytesPer)] = (byte) 0x23;
        assertTrue(view.expertSegment(1).get(ValueLayout.JAVA_BYTE, 0) == 0x23,
                "expert slice must retain original backing storage");
        assertTrue(view.expertSegment(1).isReadOnly(), "expert slice must be read only");
        expect(IndexOutOfBoundsException.class, () -> view.expertSegment(4));
        expect(IllegalArgumentException.class, () -> new KAIExpertTensorView(tensor,
                MemorySegment.ofArray(new byte[Math.toIntExact(fullBytes - 1)])));
        KAITensor invalidAligned = new KAIGGUFTensor("bad", quant,
                new long[]{255, 2, 4}, fullBytes, 0, 0, KAITensorLocation.MMAP);
        expect(IllegalArgumentException.class, () -> new KAIExpertTensorView(invalidAligned, segment));

        KAIMoERouter.Selection selected = KAIMoERouter.select(new float[]{1, 4, 4, -200}, 2);
        assertTrue(selected.expertIds()[0] == 1 && selected.expertIds()[1] == 2, "ties sorted by id");
        assertClose(selected.weights()[0], 0.5f, 1e-6f);
        assertClose(selected.weights()[1], 0.5f, 1e-6f);
        KAIMoERouter.Selection huge = KAIMoERouter.select(
                new float[]{10_000f, 9_999f, -10_000f}, 2);
        assertClose(huge.weights()[0] + huge.weights()[1], 1f, 1e-6f);
        KAIMoERouter.Selection global = KAIMoERouter.select(
                new float[]{0, 0, 0, 0}, 2, KAIMoERouter.WeightMode.GLOBAL_SOFTMAX);
        assertClose(global.weights()[0] + global.weights()[1], 0.5f, 1e-6f);
        int[] ids = selected.expertIds(); ids[0] = 99;
        assertTrue(selected.expertIds()[0] == 1, "selection ids immutable");
        expect(IllegalArgumentException.class, () -> KAIMoERouter.select(new float[]{Float.NaN}, 1));
        expect(IllegalArgumentException.class, () -> KAIMoERouter.select(new float[]{1, 2}, 3));
        System.out.println("PASS MoE v6.54.8-11: metadata, tensor shapes, quantized slices, Top-K");
    }
    private static void add(KAIBasicTensorStore store, String name,
                            KAITensorType type, long[] dims, int layer) {
        long elements = 1;
        for (long d : dims) elements = Math.multiplyExact(elements, d);
        store.add(new KAIGGUFTensor(name, type, dims, type.byteSize(elements),
                0, layer, KAITensorLocation.MMAP));
    }
    private static void assertTrue(boolean ok, String text) {
        if (!ok) throw new AssertionError(text);
    }
    private static void assertClose(float actual, float expected, float tolerance) {
        if (Math.abs(actual - expected) > tolerance) throw new AssertionError(actual + " != " + expected);
    }
    private static void expect(Class<? extends Throwable> expected, Runnable task) {
        try { task.run(); }
        catch (Throwable thrown) {
            if (expected.isInstance(thrown)) return;
            throw new AssertionError("Expected " + expected + " got " + thrown, thrown);
        }
        throw new AssertionError("Expected " + expected.getSimpleName());
    }
}
