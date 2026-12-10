package cl.mc3d.kai.llama;

/**
 * Portable CPU-only regression of the prefill activation lifetime contract.
 * A real CUDA D2H transfer still requires an NVIDIA/GraalVM integration run.
 */
public final class KAIPrefillResidentLifetimePolicySelfTest {
    private static int checks;
    private KAIPrefillResidentLifetimePolicySelfTest() { }

    private static void check(boolean ok, String scenario) {
        checks++;
        if (!ok) throw new AssertionError("Prefill resident lifetime: " + scenario);
    }

    private static void rejects(Runnable callback, String marker, String name) {
        try {
            callback.run();
            check(false, name + " accepted invalid shape");
        } catch (IllegalArgumentException expected) {
            check(expected.getMessage().startsWith(marker), name + " error identified");
        }
    }

    private static final class FakeCudaBuffer {
        final float[] values;
        boolean closed;
        FakeCudaBuffer(float[] source) { values = source.clone(); }
        void close() { closed = true; }
        void download(float[] target) {
            if (closed) throw new IllegalStateException("INVALID_GPU_POINTER");
            System.arraycopy(values, 0, target, 0, values.length);
        }
    }

    private static void testSafeRecovery(int batch, int width, int ffn) {
        int elements = Math.multiplyExact(batch, width);
        float[] reference = new float[elements];
        for (int i = 0; i < elements; i++) {
            reference[i] = Float.intBitsToFloat(0x3f000000 | (i & 0x007fffff));
        }
        FakeCudaBuffer originalOutput = new FakeCudaBuffer(reference);
        // The FFN shape differs from hidden, as in the real transformer.
        check(ffn != width, "FFN shape differs from activation hidden");
        float[][] host = new float[batch][width];
        KAIPrefillResidentLifetimePolicy.requireOutputRows(host, batch, width);
        // A live output cannot be closed by a spurious workspace resize.
        check(KAIPrefillResidentLifetimePolicy.wouldRecycleLiveOutput(true, true),
                "active owning workspace cannot be recycled");
        float[] transfer = new float[elements];
        originalOutput.download(transfer); // no realloc, same owner
        for (int row = 0; row < batch; row++)
            System.arraycopy(transfer, row * width, host[row], 0, width);
        for (int i = 0; i < elements; i++) {
            checks++;
            if (Float.floatToRawIntBits(reference[i]) != Float.floatToRawIntBits(host[i / width][i % width]))
                throw new AssertionError("Prefill resident lifetime: bit-exact host recovery at index " + i);
        }
        originalOutput.close();
        check(originalOutput.closed, "safe resource release after D2H");
    }

    public static void main(String[] args) {
        // The last geometry reproduces the failed Planner prefill dimensions,
        // without loading model weights or allocating any GPU memory.
        int[][] shapes = {{1, 16, 48}, {2, 128, 384}, {4, 256, 1024},
                {6, 64, 192}, {2341, 4096, 12288}};
        for (int[] shape : shapes) testSafeRecovery(shape[0], shape[1], shape[2]);
        check(!KAIPrefillResidentLifetimePolicy.wouldRecycleLiveOutput(false, true),
                "invalidated activation allows resize");
        check(!KAIPrefillResidentLifetimePolicy.wouldRecycleLiveOutput(true, false),
                "unrelated workspace allows resize");
        check(!KAIPrefillResidentLifetimePolicy.wouldRecycleLiveOutput(false, false),
                "no activation allows resize");
        KAIPrefillResidentLifetimePolicy.requireOutputRows(new float[][]{{1f, 2f}}, 1, 2);
        check(true, "single output row accepted");
        rejects(() -> KAIPrefillResidentLifetimePolicy.requireOutputRows(null, 1, 4),
                "PREFILL_RECOVERY_OUTPUT_SHAPE_MISMATCH", "null output");
        rejects(() -> KAIPrefillResidentLifetimePolicy.requireOutputRows(new float[0][], 1, 4),
                "PREFILL_RECOVERY_OUTPUT_SHAPE_MISMATCH", "wrong batch");
        rejects(() -> KAIPrefillResidentLifetimePolicy.requireOutputRows(new float[][]{null}, 1, 4),
                "PREFILL_RECOVERY_OUTPUT_ROW_MISMATCH", "null row");
        rejects(() -> KAIPrefillResidentLifetimePolicy.requireOutputRows(new float[][]{new float[5]}, 1, 4),
                "PREFILL_RECOVERY_OUTPUT_ROW_MISMATCH", "wrong row width");
        rejects(() -> KAIPrefillResidentLifetimePolicy.requireOutputRows(new float[][]{new float[4]}, 0, 4),
                "PREFILL_RECOVERY_OUTPUT_SHAPE_MISMATCH", "zero batch");
        rejects(() -> KAIPrefillResidentLifetimePolicy.requireOutputRows(new float[][]{new float[0]}, 1, 0),
                "PREFILL_RECOVERY_OUTPUT_SHAPE_MISMATCH", "zero hidden");
        System.out.println("[KAI-PREFILL-RESIDENT-LIFETIME-SELFTEST] PASS checks=" + checks
                + " scope=CPU_SIMULATED_LIFETIME_AND_SHAPE notCudaCertified=true");
    }
}
