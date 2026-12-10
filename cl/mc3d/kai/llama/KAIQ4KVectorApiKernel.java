package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Optional V6.32.0 packed-native jdk.incubator.vector Q4_K decode backend.
 *
 * jdk.incubator.vector is an officially exposed JDK incubator module, not a
 * JDK-internal sun.* API. Phoenix/KAI therefore keeps the implementation in the
 * normal src/ tree. No bytecode embedding or dynamic class-definition bridge is used, and no
 * separate source tree is required.
 *
 * Phoenix/KAI runtime floor is Java 21. Java 21 uses the preview FFM API; Java 22+ uses the finalized FFM API. If the JVM is started with
 * --add-modules=jdk.incubator.vector, the direct source kernel is eligible for
 * certification/autotuning. If the module is not resolved, or certification
 * fails, the certified FMA2 incumbent remains active.
 */
final class KAIQ4KVectorApiKernel {
    static final String MODULE_NAME = "jdk.incubator.vector";
    static final String REQUIRED_VM_ARG = "--add-modules=jdk.incubator.vector";
    static final int MINIMUM_PHOENIX_HOST_JAVA = 21;

    private static final AtomicLong ROW_CALLS = new AtomicLong();
    private static final AtomicLong VECTOR_CHUNKS = new AtomicLong();
    private static final AtomicLong PACKED_LONG_LOADS = new AtomicLong();
    private static final AtomicLong HORIZONTAL_REDUCTIONS = new AtomicLong();
    private static final State STATE = State.resolve();
    private static volatile String disabledReason = "";

    private KAIQ4KVectorApiKernel() { }

    static int hostJavaFeature() {
        return Runtime.version().feature();
    }

    static boolean hostJavaSupported() {
        return hostJavaFeature() >= MINIMUM_PHOENIX_HOST_JAVA;
    }

    static boolean moduleResolved() {
        // KAI execution is supported on Java 21+. Vector API eligibility is gated
        // by the host floor and resolution of the incubator module.
        return ModuleLayer.boot().findModule(MODULE_NAME).isPresent();
    }

    static boolean available() {
        return STATE.available && disabledReason.isEmpty();
    }

    static String status() {
        if (!hostJavaSupported()) return "PHOENIX_HOST_JAVA_UNSUPPORTED:" + hostJavaFeature();
        if (!moduleResolved()) return "MODULE_UNRESOLVED";
        if (!STATE.available) return "SRC_DIRECT_LINK_FAILED:" + STATE.detail;
        if (!disabledReason.isEmpty()) return "DISABLED:" + disabledReason;
        return "READY_SRC_PACKED_NATIVE";
    }

    static void disable(String reason) {
        disabledReason = reason == null || reason.isBlank() ? "UNSPECIFIED" : reason;
    }

    static int lanes() { return STATE.lanes; }
    static int vectorBits() { return STATE.bits; }
    static long rowCalls() { return ROW_CALLS.get(); }
    static long vectorChunks() { return VECTOR_CHUNKS.get(); }
    static long packedLongLoads() { return PACKED_LONG_LOADS.get(); }
    static long horizontalReductions() { return HORIZONTAL_REDUCTIONS.get(); }

    static void resetStats() {
        ROW_CALLS.set(0L);
        VECTOR_CHUNKS.set(0L);
        PACKED_LONG_LOADS.set(0L);
        HORIZONTAL_REDUCTIONS.set(0L);
    }

    static float dotRow(ByteBuffer source, int row, int cols, float[] vector) {
        if (!available()) {
            throw new IllegalStateException("Q4_K Vector API candidate unavailable: " + status());
        }
        try {
            float result = KAIQ4KVectorDirectKernel.dotRow(source, row, cols, vector);
            ROW_CALLS.incrementAndGet();
            long chunks = Math.multiplyExact((long) cols / KAIQ4_KCodec.BLOCK_ELEMENTS,
                    Math.multiplyExact(8L, 32L / STATE.lanes));
            VECTOR_CHUNKS.addAndGet(chunks);
            long blocks = (long) cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
            PACKED_LONG_LOADS.addAndGet(Math.multiplyExact(blocks, 16L));
            HORIZONTAL_REDUCTIONS.addAndGet(2L);
            return result;
        } catch (Throwable failure) {
            disable("EXECUTION_FAILURE:" + failure.getClass().getSimpleName());
            throw new IllegalStateException("Q4_K Vector API execution failed", failure);
        }
    }

    static void dotRows(ByteBuffer source, int fromRow, int toRow, int cols,
                        float[] vector, float[] output) {
        if (!available()) {
            throw new IllegalStateException("Q4_K Vector API candidate unavailable: " + status());
        }
        if (fromRow < 0 || toRow < fromRow || output == null || output.length < toRow) {
            throw new IllegalArgumentException("invalid Q4_K Vector API row range");
        }
        try {
            KAIQ4KVectorDirectKernel.dotRows(source, fromRow, toRow, cols, vector, output);
            long rows = toRow - fromRow;
            ROW_CALLS.addAndGet(rows);
            long chunksPerRow = Math.multiplyExact((long) cols / KAIQ4_KCodec.BLOCK_ELEMENTS,
                    Math.multiplyExact(8L, 32L / STATE.lanes));
            VECTOR_CHUNKS.addAndGet(Math.multiplyExact(rows, chunksPerRow));
            long blocksPerRow = (long) cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
            long loadsPerRow = Math.multiplyExact(blocksPerRow, 16L);
            PACKED_LONG_LOADS.addAndGet(Math.multiplyExact(rows, loadsPerRow));
            HORIZONTAL_REDUCTIONS.addAndGet(Math.multiplyExact(rows, 2L));
        } catch (Throwable failure) {
            disable("EXECUTION_FAILURE:" + failure.getClass().getSimpleName());
            throw new IllegalStateException("Q4_K Vector API execution failed", failure);
        }
    }

    private static final class State {
        final boolean available;
        final int lanes;
        final int bits;
        final String detail;

        private State(boolean available, int lanes, int bits, String detail) {
            this.available = available;
            this.lanes = lanes;
            this.bits = bits;
            this.detail = detail;
        }

        static State resolve() {
            if (!hostJavaSupported()) {
                return new State(false, 0, 0, "Phoenix host Java < " + MINIMUM_PHOENIX_HOST_JAVA);
            }
            if (!moduleResolved()) {
                // Do not touch KAIQ4KVectorDirectKernel here. This preserves the
                // FMA2 fallback when the incubator module was not added at boot.
                return new State(false, 0, 0, "module unresolved");
            }
            try {
                int lanes = KAIQ4KVectorDirectKernel.LANES;
                int bits = KAIQ4KVectorDirectKernel.VECTOR_BITS;
                if (lanes <= 0 || lanes > 8 || (32 % lanes) != 0 || (bits != 128 && bits != 256)) {
                    return new State(false, lanes, bits, "unsupported packed-native lanes/bits=" + lanes + "/" + bits);
                }
                return new State(true, lanes, bits, "src packed-native kernel ready");
            } catch (Throwable failure) {
                return new State(false, 0, 0,
                        failure.getClass().getSimpleName() + ":" + String.valueOf(failure.getMessage()));
            }
        }
    }
}
