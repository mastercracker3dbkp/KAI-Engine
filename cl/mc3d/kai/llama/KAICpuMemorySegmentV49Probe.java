package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * V6.32.0 certification for end-to-end Java-25 MemorySegment GGUF transport.
 * The probe deliberately validates storage and compatibility adapters without
 * using Linker/native calls.
 */
public final class KAICpuMemorySegmentV49Probe {

    public Result certify() {
        Path tmp = null;
        try {
            byte[] bytes = new byte[64 * 1024 + 37];
            for (int i = 0; i < bytes.length; i++) {
                bytes[i] = (byte) ((i * 31 + 17) & 0xff);
            }
            tmp = Files.createTempFile("kai-v62049-memorysegment-", ".gguf.bin");
            Files.write(tmp, bytes);

            boolean mmapOk;
            String mmapKind;
            try (KAIFileWindowGGUFStorage storage = new KAIFileWindowGGUFStorage(tmp)) {
                MemorySegment s = storage.segment(123L, 4097L);
                mmapKind = storage.kind();
                mmapOk = "MMAP_MEMORYSEGMENT".equals(mmapKind)
                        && s.byteSize() == 4097L
                        && s.isReadOnly()
                        && (s.get(ValueLayout.JAVA_BYTE, 0L) == bytes[123])
                        && (s.get(ValueLayout.JAVA_BYTE, 4096L) == bytes[123 + 4096]);
                ByteBuffer compat = storage.slice(123L, 4097L).order(ByteOrder.LITTLE_ENDIAN);
                mmapOk &= compat.isReadOnly()
                        && compat.get(0) == bytes[123]
                        && compat.get(4096) == bytes[123 + 4096];
            }

            boolean ramOk;
            String ramKind;
            try (KAISegmentedRamGGUFStorage storage = new KAISegmentedRamGGUFStorage(tmp)) {
                MemorySegment s = storage.segment(321L, 8192L);
                ramKind = storage.kind();
                ramOk = "RAM_MEMORYSEGMENT_SEGMENTED".equals(ramKind)
                        && s.byteSize() == 8192L
                        && s.isReadOnly()
                        && s.get(ValueLayout.JAVA_BYTE, 0L) == bytes[321]
                        && s.get(ValueLayout.JAVA_BYTE, 8191L) == bytes[321 + 8191];
            }

            boolean parserOk;
            Path gguf = Files.createTempFile("kai-v62049-parser-", ".gguf");
            try {
                ByteBuffer header = ByteBuffer.allocate(32).order(ByteOrder.LITTLE_ENDIAN);
                header.putInt(0x46554747); // GGUF
                header.putInt(3);
                header.putLong(0L); // tensor count
                header.putLong(0L); // metadata count
                while (header.position() < 32) header.put((byte) 0);
                Files.write(gguf, header.array());
                try (KAIGGUFModelData data = new KAIBasicGGUFLoader().load(gguf, KAILlamaLoadMode.MMAP)) {
                    parserOk = data.ggufVersion() == 3
                            && data.tensorCount() == 0
                            && "MMAP_MEMORYSEGMENT".equals(data.storageKind())
                            && data.storageSegment().byteSize() == 32L;
                }
            } finally {
                try { Files.deleteIfExists(gguf); } catch (Throwable ignored) { }
            }

            ByteBuffer synthetic = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
            boolean bridgeOk;
            String bridgeKind;
            try (KAIByteBufferGGUFStorage storage = new KAIByteBufferGGUFStorage(synthetic)) {
                MemorySegment s = storage.segment(77L, 333L);
                bridgeKind = storage.kind();
                bridgeOk = "MEMORYSEGMENT_OF_BYTEBUFFER".equals(bridgeKind)
                        && s.byteSize() == 333L
                        && s.get(ValueLayout.JAVA_BYTE, 0L) == bytes[77]
                        && s.get(ValueLayout.JAVA_BYTE, 332L) == bytes[77 + 332];
            }

            String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
            boolean profileOk = compat.startsWith("V6.32.0-P1|")
                    && compat.contains("GGUF_MEMORYSEGMENT_PRIMARY")
                    && compat.contains("GGUF_SINGLE_MAP_MEMORYSEGMENT")
                    && compat.contains("GGUF_PARSER_MEMORYSEGMENT")
                    && compat.contains("MODEL_TENSOR_MEMORYSEGMENT_PRIMARY")
                    && compat.contains("PREFILL_Q4_MEMORYSEGMENT_MATMUL_N16")
                    && compat.contains("PREFILL_Q4_Q6_MEMORYSEGMENT_SCALAR")
                    && compat.contains("BYTEBUFFER_COMPAT_LEGACY_ONLY");

            boolean certified = mmapOk && ramOk && parserOk && bridgeOk && profileOk;
            return new Result(certified,
                    "mmap=" + mmapOk + ":" + mmapKind
                    + " ram=" + ramOk + ":" + ramKind
                    + " parser=" + parserOk
                    + " compatBridge=" + bridgeOk + ":" + bridgeKind
                    + " profile=" + profileOk
                    + " linker=false");
        } catch (Throwable ex) {
            return new Result(false, ex.getClass().getSimpleName() + ":" + ex.getMessage());
        } finally {
            if (tmp != null) {
                try { Files.deleteIfExists(tmp); } catch (Throwable ignored) { }
            }
        }
    }

    public record Result(boolean certified, String detail) { }
}
