package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.awt.PhoenixAwtOglCompute;
import cl.mc3d.phoenix.gpu.awt.PhoenixAwtOglFragmentDot25;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** V6.32.0: Q4_K -> textura 32x32 con tile 5x5 -> fragment shader -> FBO -> readback. */
public final class KAIQ4KFragmentTextureProbe {

    private KAIQ4KFragmentTextureProbe() {}

    public static Result certify(PhoenixAwtOglCompute compute) {
        if (compute == null) throw new NullPointerException("compute");

        ByteBuffer packed = syntheticQ4KBlock();
        float[] weights = KAIQ4_KCodec.dequantizeRange(
                packed, 0, KAIQ4_KCodec.BLOCK_ELEMENTS, 0,
                PhoenixAwtOglFragmentDot25.ELEMENTS);
        float[] vector = new float[PhoenixAwtOglFragmentDot25.ELEMENTS];
        for (int i = 0; i < vector.length; i++) {
            vector[i] = (float) (0.85 * Math.sin((i + 1) * 0.43)
                    + 0.25 * Math.cos((i + 3) * 0.19));
        }

        PhoenixAwtOglFragmentDot25.Result gpu =
                compute.executeFragmentDot25(weights, vector);

        double cpu = 0.0;
        for (int i = 0; i < vector.length; i++) cpu += (double) weights[i] * vector[i];

        return new Result(
                gpu.certifiedPhysicalGpuPath(),
                gpu.numericallyUseful(),
                cpu,
                gpu.fragmentGpuDot(),
                gpu.absError(),
                gpu.relativeError(),
                gpu.gpuStages(),
                gpu.readbacks(),
                gpu.maxRgbDelta(),
                gpu.detail(),
                termDiagnostics(gpu));
    }

    /**
     * Un bloque Q4_K valido y determinista: d=.5, dmin=1, scales=1, mins=4.
     * Esto produce pesos signed (0.5*q - 4) y ejercita los cuatro cuadrantes.
     */
    private static ByteBuffer syntheticQ4KBlock() {
        ByteBuffer b = ByteBuffer.allocate(KAIQ4_KCodec.BLOCK_BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);
        b.putShort(0, Float.floatToFloat16(0.5f));
        b.putShort(2, Float.floatToFloat16(1.0f));
        int s = 4;
        for (int i = 0; i < 4; i++) {
            b.put(s + i, (byte) 1);      // scale sub 0..3
            b.put(s + 4 + i, (byte) 4);  // min sub 0..3
            b.put(s + 8 + i, (byte) 0x41); // scale=1, min=4 sub 4..7
        }
        int qs = 16;
        for (int group = 0; group < 4; group++) {
            for (int i = 0; i < 32; i++) {
                int lo = (i * 3 + group * 5 + 1) & 15;
                int hi = (15 - i + group * 2) & 15;
                b.put(qs + group * 32 + i, (byte) (lo | (hi << 4)));
            }
        }
        b.position(0);
        b.limit(KAIQ4_KCodec.BLOCK_BYTES);
        return b;
    }

    public record Result(
            boolean physicalGpuCertified,
            boolean numericallyUseful,
            double cpuDot,
            double fragmentGpuDot,
            double absError,
            double relativeError,
            int gpuStages,
            int readbacks,
            int maxRgbDelta,
            String detail,
            String termDiagnostics) {}

    private static String termDiagnostics(PhoenixAwtOglFragmentDot25.Result r) {
        return formatTerm(r.positivePositive())
                + " | " + formatTerm(r.negativeNegative())
                + " | " + formatTerm(r.positiveNegative())
                + " | " + formatTerm(r.negativePositive());
    }

    private static String formatTerm(PhoenixAwtOglFragmentDot25.TermResult t) {
        return t.name() + "{certified=" + t.certified()
                + ",gpuStages=" + t.gpuStages()
                + ",readbacks=" + t.readbacks()
                + ",maxDelta=" + t.maxRgbDelta()
                + ",cpu=" + t.cpuContribution()
                + ",gpu=" + t.contribution()
                + ",absErr=" + t.absError()
                + ",relErr=" + (t.relativeError() * 100.0) + "%"
                + ",detail=" + t.detail() + "}";
    }
}

