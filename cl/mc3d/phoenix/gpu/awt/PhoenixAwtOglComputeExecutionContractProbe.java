package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;

import java.awt.GraphicsConfiguration;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

/**
 * V6.32.0: certifica el contrato completo de programa/dispatch del protocolo V1
 * sobre una JVM stock, sin afirmar ejecución compute física.
 */
public final class PhoenixAwtOglComputeExecutionContractProbe {

    private static final long PROGRAM_TOKEN = 0x63000001L;
    private static final long STORAGE_TOKEN = 0x63000002L;
    private static final String PROGRAM_NAME = "kai_vector_add_one";
    private static final String COMPUTE_SOURCE = """
            #version 430
            layout(local_size_x = 64) in;
            layout(std430, binding = 0) buffer Data { float values[]; };
            uniform int elementCount;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                if (i < uint(elementCount)) {
                    values[i] = values[i] + 1.0;
                }
            }
            """;

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gateway;
    private final PhoenixAwtOglComputeCommandDecoder decoder;

    public PhoenixAwtOglComputeExecutionContractProbe(GraphicsConfiguration graphicsConfiguration, PhoenixAwtGpuGateway gateway) {
        this.graphicsConfiguration = Objects.requireNonNull(graphicsConfiguration, "graphicsConfiguration");
        this.gateway = Objects.requireNonNull(gateway, "gateway");
        this.decoder = new PhoenixAwtOglComputeCommandDecoder();
    }

    public Result certify(
            PhoenixAwtOglCapabilitiesProbe.Result oglCapabilities,
            boolean renderQueueTransportReady,
            PhoenixAwtOglJvmCompatibilityProbe.Result jvmCompatibility,
            boolean storageContractCertified) {

        Objects.requireNonNull(oglCapabilities, "oglCapabilities");
        Objects.requireNonNull(jvmCompatibility, "jvmCompatibility");
        if (!renderQueueTransportReady) return Result.failure("RenderQueue command transport must be certified first");
        if (!storageContractCertified) return Result.failure("STORAGE buffer contract must be certified first");

        List<PhoenixAwtOglComputeCommand> commands = List.of(
                PhoenixAwtOglComputeCommand.compileProgram(7L, PROGRAM_NAME, COMPUTE_SOURCE),
                PhoenixAwtOglComputeCommand.bindStorage(8L, PROGRAM_TOKEN, 0, STORAGE_TOKEN),
                PhoenixAwtOglComputeCommand.setUniformInt(9L, PROGRAM_TOKEN, "elementCount", 1024),
                PhoenixAwtOglComputeCommand.dispatch(10L, PROGRAM_TOKEN, 16, 1, 1),
                PhoenixAwtOglComputeCommand.memoryBarrier(11L, PhoenixAwtOglComputeProtocol.BARRIER_STORAGE),
                PhoenixAwtOglComputeCommand.releaseProgram(12L, PROGRAM_TOKEN));

        boolean allFramesValid = true;
        int totalFrameBytes = 0;
        for (PhoenixAwtOglComputeCommand command : commands) {
            ByteBuffer encoded = command.encode();
            allFramesValid &= command.validateEncoded(encoded);
            totalFrameBytes = Math.addExact(totalFrameBytes, command.encodedBytes());
        }

        AtomicReference<List<PhoenixAwtOglComputeCommandDecoder.Response>> responses = new AtomicReference<>();
        AtomicReference<String> failure = new AtomicReference<>();
        boolean accepted = gateway.withSharedContext(graphicsConfiguration, () -> {
            try {
                List<PhoenixAwtOglComputeCommandDecoder.Response> decoded = new ArrayList<>(commands.size());
                for (PhoenixAwtOglComputeCommand command : commands) {
                    decoded.add(decoder.decode(command, oglCapabilities, renderQueueTransportReady, jvmCompatibility));
                }
                responses.set(List.copyOf(decoded));
            } catch (RuntimeException ex) {
                failure.set(ex.getClass().getSimpleName() + ": " + ex.getMessage());
            }
        });

        List<PhoenixAwtOglComputeCommandDecoder.Response> decoded = responses.get();
        boolean decodedAll = decoded != null && decoded.size() == commands.size();
        boolean allRecognized = decodedAll, contextActive = decodedAll, qft = decodedAll,
                noStockEmission = decodedAll, generalComputeRequired = decodedAll, executionBlocked = decodedAll;
        String threadName = "";

        if (decodedAll) {
            for (PhoenixAwtOglComputeCommandDecoder.Response response : decoded) {
                PhoenixAwtOglComputeExecutionOperation operation = response.executionOperation();
                allRecognized &= response.recognized();
                contextActive &= response.contextActive();
                qft &= response.queueFlusherThread();
                noStockEmission &= !response.emittedToStockNativeDecoder();
                generalComputeRequired &= operation != null && operation.generalComputeRequired();
                executionBlocked &= operation != null && !operation.executionAllowed();
                if (threadName.isEmpty()) threadName = response.threadName();
            }
        }

        boolean opcodeOrder = decodedAll
                && decoded.get(0).opcode() == PhoenixAwtOglComputeProtocol.OP_COMPILE_PROGRAM
                && decoded.get(1).opcode() == PhoenixAwtOglComputeProtocol.OP_BIND_STORAGE
                && decoded.get(2).opcode() == PhoenixAwtOglComputeProtocol.OP_SET_UNIFORM
                && decoded.get(3).opcode() == PhoenixAwtOglComputeProtocol.OP_DISPATCH
                && decoded.get(4).opcode() == PhoenixAwtOglComputeProtocol.OP_MEMORY_BARRIER
                && decoded.get(5).opcode() == PhoenixAwtOglComputeProtocol.OP_RELEASE_PROGRAM;

        boolean certified = accepted && failure.get() == null && allFramesValid && decodedAll
                && allRecognized && contextActive && qft && noStockEmission
                && generalComputeRequired && executionBlocked && opcodeOrder
                && jvmCompatibility.vendorNeutral() && !jvmCompatibility.patchedJvmRequired();

        return new Result(
                certified, allFramesValid, commands.size(), totalFrameBytes,
                COMPUTE_SOURCE.getBytes(java.nio.charset.StandardCharsets.UTF_8).length,
                0, 16, 1, 1, allRecognized, contextActive, qft, threadName,
                !noStockEmission, generalComputeRequired, !executionBlocked,
                false, jvmCompatibility.patchedJvmRequired(),
                certified
                        ? "Phoenix compute program/dispatch V1 contract certified; stock Java2D general compute remains unavailable"
                        : failure.get() != null ? failure.get() : "Phoenix compute execution contract incomplete");
    }

    public record Result(
            boolean certified,
            boolean framesValid,
            int commandCount,
            int totalFrameBytes,
            int sourceBytes,
            int binding,
            int groupsX,
            int groupsY,
            int groupsZ,
            boolean recognized,
            boolean contextActive,
            boolean queueFlusherThread,
            String threadName,
            boolean emittedToStockNativeDecoder,
            boolean generalComputeRequired,
            boolean executionAllowed,
            boolean stockJava2dComputeAvailable,
            boolean patchedJvmRequired,
            String detail) {
        private static Result failure(String detail) {
            return new Result(false, false, 0, 0, 0, 0, 0, 0, 0,
                    false, false, false, "", false, true, false, false, false, detail);
        }
    }
}
