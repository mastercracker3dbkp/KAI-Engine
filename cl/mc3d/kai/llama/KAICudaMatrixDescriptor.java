package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;

/**
 * V6.32.0 quant-aware CUDA descriptor used by grouped/resident pipelines.
 *
 * The descriptor is derived from the real GGUF tensor rather than from a role
 * assumption. This is important for models that mix Q4_K and Q6_K across
 * layers for attn_v/ffn_down or other projections.
 */
final class KAICudaMatrixDescriptor {
    enum Role { ATTN_Q, ATTN_K, ATTN_V, ATTN_O, FFN_GATE, FFN_UP, FFN_DOWN, OUTPUT, OTHER }

    private final KAILlamaWeightMatrix matrix;
    private final Role role;
    private final int kernelMode;

    private KAICudaMatrixDescriptor(KAILlamaWeightMatrix matrix, Role role, int kernelMode) {
        this.matrix = matrix;
        this.role = role;
        this.kernelMode = kernelMode;
    }

    static KAICudaMatrixDescriptor of(KAILlamaWeightMatrix matrix) {
        if (matrix == null) throw new NullPointerException("matrix");
        if (matrix.type() != KAITensorType.Q4_K && matrix.type() != KAITensorType.Q6_K) {
            throw new IllegalArgumentException("CUDA descriptor requires Q4_K/Q6_K tensor: " + matrix.name());
        }
        Role role = role(matrix.name());
        return new KAICudaMatrixDescriptor(matrix, role, selectKernel(matrix, role));
    }

    KAILlamaWeightMatrix matrix() { return matrix; }
    KAITensorType quantType() { return matrix.type(); }
    Role role() { return role; }
    int rows() { return matrix.rows(); }
    int cols() { return matrix.cols(); }
    int kernelMode() { return kernelMode; }
    String kernelName() { return modeName(kernelMode); }

    private static int selectKernel(KAILlamaWeightMatrix matrix, Role role) {
        if (matrix.type() == KAITensorType.Q4_K) {
            boolean tall = Boolean.getBoolean("kai.cuda.matvec.q4k.tall.certified")
                    && "TALL_PAIR".equals(System.getProperty(
                            "kai.cuda.q4k.gateUpPair.productionMode",
                            System.getProperty("kai.cuda.q4k.gateUpPair.mode", "SERIAL_PAIR")))
                    && matrix.cols() == 3584
                    && (role == Role.FFN_GATE || role == Role.FFN_UP);
            if (tall) return PhoenixCudaF32MatVec.KERNEL_Q4_TALL;
            boolean warp = Boolean.getBoolean("kai.cuda.matvec.q4k.warp.certified")
                    && Boolean.getBoolean(KAICudaQ4KWarpGeometryProbe.geometryProperty(
                            matrix.rows(), matrix.cols()));
            return warp ? PhoenixCudaF32MatVec.KERNEL_Q4_WARP
                    : PhoenixCudaF32MatVec.KERNEL_Q4_SERIAL;
        }

        boolean q6Warp = Boolean.getBoolean("kai.cuda.matvec.q6k.warp.certified")
                && ((role == Role.FFN_DOWN && matrix.cols() >= 8192)
                    || (role == Role.OUTPUT
                        && Boolean.getBoolean("kai.cuda.q6k.outputWarp.selected")));
        return q6Warp ? PhoenixCudaF32MatVec.KERNEL_Q6_WARP
                : PhoenixCudaF32MatVec.KERNEL_Q6_SERIAL;
    }

    static Role role(String name) {
        if (name == null) return Role.OTHER;
        if (name.endsWith(".attn_q.weight")) return Role.ATTN_Q;
        if (name.endsWith(".attn_k.weight")) return Role.ATTN_K;
        if (name.endsWith(".attn_v.weight")) return Role.ATTN_V;
        if (name.endsWith(".attn_output.weight")) return Role.ATTN_O;
        if (name.endsWith(".ffn_gate.weight")) return Role.FFN_GATE;
        if (name.endsWith(".ffn_up.weight")) return Role.FFN_UP;
        if (name.endsWith(".ffn_down.weight")) return Role.FFN_DOWN;
        if (name.equals("output.weight")) return Role.OUTPUT;
        return Role.OTHER;
    }

    static String modeName(int mode) {
        return switch (mode) {
            case PhoenixCudaF32MatVec.KERNEL_Q4_WARP -> "Q4_WARP";
            case PhoenixCudaF32MatVec.KERNEL_Q4_SERIAL -> "Q4_SERIAL";
            case PhoenixCudaF32MatVec.KERNEL_Q4_TALL -> "Q4_TALL";
            case PhoenixCudaF32MatVec.KERNEL_Q6_WARP -> "Q6_WARP";
            case PhoenixCudaF32MatVec.KERNEL_Q6_SERIAL -> "Q6_SERIAL";
            default -> "UNKNOWN";
        };
    }
}
