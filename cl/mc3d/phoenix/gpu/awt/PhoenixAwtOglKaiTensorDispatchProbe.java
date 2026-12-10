package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.kai.llama.KAITensorType;
import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;
import cl.mc3d.phoenix.gpu.PhoenixGpuBufferUsage;

import java.awt.GraphicsConfiguration;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

/**
 * V6.32.0: certifica la traducción de una operación tensorial KAI F32 a una
 * transacción completa del protocolo Phoenix Compute V1.
 *
 * Operación de referencia:
 *
 *     C[i] = A[i] + B[i]
 *
 * para 256 elementos F32.
 *
 * El objetivo NO es afirmar que el cálculo ya se ejecuta físicamente. En un
 * una JVM stock, STORAGE y DISPATCH siguen bloqueados porque Java2D no expone
 * una primitiva general de compute reutilizable por Phoenix. Se certifica que
 * KAI puede describir el tensor, conservar F32 y producir la secuencia lógica
 * sin depender de una JVM parcheada ni de un proveedor concreto.
 */
public final class PhoenixAwtOglKaiTensorDispatchProbe {

    private static final int ELEMENTS = 256;
    private static final int LOCAL_SIZE_X = 64;
    private static final int GROUPS_X = ELEMENTS / LOCAL_SIZE_X;
    private static final long TENSOR_BYTES = ELEMENTS * 4L;

    private static final long BUFFER_A = 0x64000001L;
    private static final long BUFFER_B = 0x64000002L;
    private static final long BUFFER_C = 0x64000003L;
    private static final long PROGRAM = 0x64000100L;

    private static final String PROGRAM_NAME = "kai_f32_vector_add";

    private static final String COMPUTE_SOURCE = """
            #version 430
            layout(local_size_x = 64) in;
            layout(std430, binding = 0) readonly buffer A { float a[]; };
            layout(std430, binding = 1) readonly buffer B { float b[]; };
            layout(std430, binding = 2) writeonly buffer C { float c[]; };
            uniform int elementCount;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                if (i < uint(elementCount)) {
                    c[i] = a[i] + b[i];
                }
            }
            """;

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gateway;
    private final PhoenixAwtOglComputeCommandDecoder decoder;

    public PhoenixAwtOglKaiTensorDispatchProbe(
            GraphicsConfiguration graphicsConfiguration,
            PhoenixAwtGpuGateway gateway) {

        this.graphicsConfiguration = Objects.requireNonNull(
                graphicsConfiguration,
                "graphicsConfiguration");
        this.gateway = Objects.requireNonNull(gateway, "gateway");
        this.decoder = new PhoenixAwtOglComputeCommandDecoder();
    }

    public Result certify(
            PhoenixAwtOglCapabilitiesProbe.Result oglCapabilities,
            boolean renderQueueTransportReady,
            PhoenixAwtOglJvmCompatibilityProbe.Result jvmCompatibility,
            boolean storageContractCertified,
            boolean executionContractCertified) {

        Objects.requireNonNull(oglCapabilities, "oglCapabilities");
        Objects.requireNonNull(jvmCompatibility, "jvmCompatibility");

        if (!renderQueueTransportReady) {
            return Result.failure("RenderQueue command transport must be certified first");
        }
        if (!storageContractCertified) {
            return Result.failure("STORAGE contract must be certified first");
        }
        if (!executionContractCertified) {
            return Result.failure("compute execution contract must be certified first");
        }

        ByteBuffer aData = floatSequence(0.0f, 0.25f);
        ByteBuffer bData = floatSequence(1.0f, 0.5f);

        List<PhoenixAwtOglComputeCommand> commands = List.of(
                PhoenixAwtOglComputeCommand.createBuffer(
                        13L, TENSOR_BYTES, PhoenixGpuBufferUsage.INPUT,
                        PhoenixAwtOglComputeBufferKind.STORAGE),
                PhoenixAwtOglComputeCommand.createBuffer(
                        14L, TENSOR_BYTES, PhoenixGpuBufferUsage.INPUT,
                        PhoenixAwtOglComputeBufferKind.STORAGE),
                PhoenixAwtOglComputeCommand.createBuffer(
                        15L, TENSOR_BYTES, PhoenixGpuBufferUsage.OUTPUT,
                        PhoenixAwtOglComputeBufferKind.STORAGE),
                PhoenixAwtOglComputeCommand.uploadBuffer(16L, BUFFER_A, 0L, aData),
                PhoenixAwtOglComputeCommand.uploadBuffer(17L, BUFFER_B, 0L, bData),
                PhoenixAwtOglComputeCommand.compileProgram(18L, PROGRAM_NAME, COMPUTE_SOURCE),
                PhoenixAwtOglComputeCommand.bindStorage(19L, PROGRAM, 0, BUFFER_A),
                PhoenixAwtOglComputeCommand.bindStorage(20L, PROGRAM, 1, BUFFER_B),
                PhoenixAwtOglComputeCommand.bindStorage(21L, PROGRAM, 2, BUFFER_C),
                PhoenixAwtOglComputeCommand.setUniformInt(22L, PROGRAM, "elementCount", ELEMENTS),
                PhoenixAwtOglComputeCommand.dispatch(23L, PROGRAM, GROUPS_X, 1, 1),
                PhoenixAwtOglComputeCommand.memoryBarrier(
                        24L, PhoenixAwtOglComputeProtocol.BARRIER_STORAGE),
                PhoenixAwtOglComputeCommand.downloadBuffer(25L, BUFFER_C, 0L, TENSOR_BYTES),
                PhoenixAwtOglComputeCommand.releaseProgram(26L, PROGRAM),
                PhoenixAwtOglComputeCommand.releaseBuffer(27L, BUFFER_A),
                PhoenixAwtOglComputeCommand.releaseBuffer(28L, BUFFER_B),
                PhoenixAwtOglComputeCommand.releaseBuffer(29L, BUFFER_C));

        int totalFrameBytes = 0;
        boolean framesValid = true;
        for (PhoenixAwtOglComputeCommand command : commands) {
            ByteBuffer encoded = command.encode();
            framesValid &= command.validateEncoded(encoded);
            totalFrameBytes = Math.addExact(totalFrameBytes, command.encodedBytes());
        }

        AtomicReference<List<PhoenixAwtOglComputeCommandDecoder.Response>> responses =
                new AtomicReference<>();
        AtomicReference<String> failure = new AtomicReference<>();

        boolean entered = gateway.withSharedContext(
                graphicsConfiguration,
                () -> {
                    try {
                        List<PhoenixAwtOglComputeCommandDecoder.Response> decoded =
                                new ArrayList<>(commands.size());
                        for (PhoenixAwtOglComputeCommand command : commands) {
                            decoded.add(decoder.decode(
                                    command,
                                    oglCapabilities,
                                    renderQueueTransportReady,
                                    jvmCompatibility));
                        }
                        responses.set(List.copyOf(decoded));
                    } catch (RuntimeException ex) {
                        failure.set(ex.getClass().getSimpleName() + ": " + ex.getMessage());
                    }
                });

        List<PhoenixAwtOglComputeCommandDecoder.Response> decoded = responses.get();
        boolean decodedAll = decoded != null && decoded.size() == commands.size();
        boolean recognized = decodedAll;
        boolean contextActive = decodedAll;
        boolean qft = decodedAll;
        boolean noStockEmission = decodedAll;
        boolean storageCreatesGated = decodedAll;
        boolean executionOpsGated = decodedAll;
        String threadName = "";

        if (decodedAll) {
            for (int i = 0; i < decoded.size(); i++) {
                PhoenixAwtOglComputeCommandDecoder.Response response = decoded.get(i);
                recognized &= response.recognized();
                contextActive &= response.contextActive();
                qft &= response.queueFlusherThread();
                noStockEmission &= !response.emittedToStockNativeDecoder();

                if (threadName.isEmpty()) {
                    threadName = response.threadName();
                }

                if (i < 3) {
                    PhoenixAwtOglComputeBufferOperation op = response.bufferOperation();
                    storageCreatesGated &= op != null
                            && op.bufferKind() == PhoenixAwtOglComputeBufferKind.STORAGE
                            && op.storageBuffer()
                            && op.generalComputeRequired()
                            && !op.materializationAllowed();
                }

                int opcode = response.opcode();
                if (opcode == PhoenixAwtOglComputeProtocol.OP_COMPILE_PROGRAM
                        || opcode == PhoenixAwtOglComputeProtocol.OP_BIND_STORAGE
                        || opcode == PhoenixAwtOglComputeProtocol.OP_SET_UNIFORM
                        || opcode == PhoenixAwtOglComputeProtocol.OP_DISPATCH
                        || opcode == PhoenixAwtOglComputeProtocol.OP_MEMORY_BARRIER
                        || opcode == PhoenixAwtOglComputeProtocol.OP_RELEASE_PROGRAM) {
                    PhoenixAwtOglComputeExecutionOperation op = response.executionOperation();
                    executionOpsGated &= op != null
                            && op.generalComputeRequired()
                            && !op.executionAllowed();
                }
            }
        }

        boolean metadataExact = TENSOR_BYTES == ELEMENTS * 4L
                && GROUPS_X * LOCAL_SIZE_X == ELEMENTS
                && KAITensorType.F32.ggmlId() == 0;

        boolean commandOrder = decodedAll
                && decoded.get(0).opcode() == PhoenixAwtOglComputeProtocol.OP_CREATE_BUFFER
                && decoded.get(1).opcode() == PhoenixAwtOglComputeProtocol.OP_CREATE_BUFFER
                && decoded.get(2).opcode() == PhoenixAwtOglComputeProtocol.OP_CREATE_BUFFER
                && decoded.get(3).opcode() == PhoenixAwtOglComputeProtocol.OP_UPLOAD_BUFFER
                && decoded.get(4).opcode() == PhoenixAwtOglComputeProtocol.OP_UPLOAD_BUFFER
                && decoded.get(5).opcode() == PhoenixAwtOglComputeProtocol.OP_COMPILE_PROGRAM
                && decoded.get(6).opcode() == PhoenixAwtOglComputeProtocol.OP_BIND_STORAGE
                && decoded.get(7).opcode() == PhoenixAwtOglComputeProtocol.OP_BIND_STORAGE
                && decoded.get(8).opcode() == PhoenixAwtOglComputeProtocol.OP_BIND_STORAGE
                && decoded.get(9).opcode() == PhoenixAwtOglComputeProtocol.OP_SET_UNIFORM
                && decoded.get(10).opcode() == PhoenixAwtOglComputeProtocol.OP_DISPATCH
                && decoded.get(11).opcode() == PhoenixAwtOglComputeProtocol.OP_MEMORY_BARRIER
                && decoded.get(12).opcode() == PhoenixAwtOglComputeProtocol.OP_DOWNLOAD_BUFFER
                && decoded.get(13).opcode() == PhoenixAwtOglComputeProtocol.OP_RELEASE_PROGRAM
                && decoded.get(14).opcode() == PhoenixAwtOglComputeProtocol.OP_RELEASE_BUFFER
                && decoded.get(15).opcode() == PhoenixAwtOglComputeProtocol.OP_RELEASE_BUFFER
                && decoded.get(16).opcode() == PhoenixAwtOglComputeProtocol.OP_RELEASE_BUFFER;

        boolean certified = entered
                && failure.get() == null
                && framesValid
                && decodedAll
                && recognized
                && contextActive
                && qft
                && noStockEmission
                && storageCreatesGated
                && executionOpsGated
                && metadataExact
                && commandOrder
                && jvmCompatibility.vendorNeutral()
                && !jvmCompatibility.patchedJvmRequired();

        PhoenixAwtOglKaiTensorDispatchPlan plan = new PhoenixAwtOglKaiTensorDispatchPlan(
                "F32_VECTOR_ADD",
                KAITensorType.F32,
                ELEMENTS,
                TENSOR_BYTES,
                2,
                1,
                LOCAL_SIZE_X,
                GROUPS_X,
                1,
                1,
                commands.size(),
                totalFrameBytes,
                COMPUTE_SOURCE.getBytes(StandardCharsets.UTF_8).length);

        return new Result(
                certified,
                plan,
                framesValid,
                recognized,
                contextActive,
                qft,
                threadName,
                !noStockEmission,
                storageCreatesGated,
                executionOpsGated,
                jvmCompatibility.stockJava2dReady(),
                false,
                jvmCompatibility.patchedJvmRequired(),
                certified
                        ? "KAI F32 tensor -> Phoenix STORAGE/dispatch V1 plan certified; physical tensor execution remains unavailable through currently exposed stock Java2D primitives"
                        : failure.get() != null
                                ? failure.get()
                                : "KAI tensor dispatch plan incomplete");
    }

    private static ByteBuffer floatSequence(float start, float step) {
        ByteBuffer buffer = ByteBuffer.allocate((int) TENSOR_BYTES)
                .order(ByteOrder.nativeOrder());
        for (int i = 0; i < ELEMENTS; i++) {
            buffer.putFloat(start + step * i);
        }
        buffer.flip();
        return buffer;
    }

    public record Result(
            boolean certified,
            PhoenixAwtOglKaiTensorDispatchPlan plan,
            boolean framesValid,
            boolean recognized,
            boolean contextActive,
            boolean queueFlusherThread,
            String threadName,
            boolean emittedToStockNativeDecoder,
            boolean storageCreatesGated,
            boolean executionOpsGated,
            boolean stockJava2dReady,
            boolean stockJava2dComputeAvailable,
            boolean patchedJvmRequired,
            String detail) {

        private static Result failure(String detail) {
            return new Result(
                    false,
                    null,
                    false,
                    false,
                    false,
                    false,
                    "",
                    false,
                    false,
                    false,
                    false,
                    false,
                    false,
                    detail);
        }
    }
}
