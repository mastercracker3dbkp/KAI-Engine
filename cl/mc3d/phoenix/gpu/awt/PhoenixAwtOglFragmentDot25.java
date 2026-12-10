package cl.mc3d.phoenix.gpu.awt;

import java.awt.image.BufferedImage;
import java.util.Objects;

/**
 * V6.32.0: microkernel tensorial sobre el fragment-shader stock de Java2D.
 *
 * Ejecuta un producto punto de 25 elementos usando ConvolveOp 5x5, que el
 * backend OGLBufImgOps de Java2D materializa como fragment shader OpenGL.
 * Para conservar signo sin depender de render targets float, separa peso y
 * activacion en cuadrantes (+/+), (-/-), (+/-), (-/+). Cada cuadrante usa
 * magnitudes normalizadas a 8-bit y reconstruye su escala al volver al host.
 *
 * Esta clase NO afirma general-compute ni reemplaza SSBO/GL_COMPUTE_SHADER.
 * Es un camino GPGPU real sobre TEXTURE -> fragment shader -> FBO ya disponible
 * en una JVM stock y sirve como prueba fisica / shadow-compute para KAI.
 */
public final class PhoenixAwtOglFragmentDot25 {

    public static final int ELEMENTS = 25;
    private static final int PHYSICAL_TEXTURE_SIZE = 32;
    private static final int CENTER = PHYSICAL_TEXTURE_SIZE / 2;

    private final PhoenixAwtGpuOps gpuOps;
    /*
     * V6.32.0: una imagen administrada independiente por cuadrante.
     * Reutilizar la misma TEXTURE para PP/NN/PN/NP y mutarla mediante setRGB()
     * permitia que el proxy OpenGL observara datos de la etapa anterior en
     * algunas combinaciones Java2D/driver. Cada termino conserva ahora su
     * propio proxy OGLSurfaceData.TEXTURE.
     */
    private final ManagedTermSurface ppSurface = new ManagedTermSurface("PP");
    private final ManagedTermSurface nnSurface = new ManagedTermSurface("NN");
    private final ManagedTermSurface pnSurface = new ManagedTermSurface("PN");
    private final ManagedTermSurface npSurface = new ManagedTermSurface("NP");

    PhoenixAwtOglFragmentDot25(PhoenixAwtGpuOps gpuOps) {
        this.gpuOps = Objects.requireNonNull(gpuOps, "gpuOps");
    }

    public synchronized Result execute(float[] weights, float[] vector) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(vector, "vector");
        if (weights.length != ELEMENTS || vector.length != ELEMENTS) {
            throw new IllegalArgumentException("fragment dot25 requires exactly 25 weights and 25 activations");
        }

        double cpuDot = 0.0;
        for (int i = 0; i < ELEMENTS; i++) {
            cpuDot += (double) weights[i] * vector[i];
        }

        TermResult pp = executeTerm(weights, vector, true, true, ppSurface);
        TermResult nn = executeTerm(weights, vector, false, false, nnSurface);
        TermResult pn = executeTerm(weights, vector, true, false, pnSurface);
        TermResult np = executeTerm(weights, vector, false, true, npSurface);

        double gpuDot = pp.contribution() + nn.contribution()
                - pn.contribution() - np.contribution();
        double absError = Math.abs(gpuDot - cpuDot);
        double denom = Math.max(1.0e-9, Math.abs(cpuDot));
        double relativeError = absError / denom;

        int gpuStages = pp.gpuStages() + nn.gpuStages() + pn.gpuStages() + np.gpuStages();
        int readbacks = pp.readbacks() + nn.readbacks() + pn.readbacks() + np.readbacks();
        int maxDelta = Math.max(Math.max(pp.maxRgbDelta(), nn.maxRgbDelta()),
                Math.max(pn.maxRgbDelta(), np.maxRgbDelta()));
        boolean accelerated = gpuStages > 0
                && pp.certified() && nn.certified() && pn.certified() && np.certified();

        // 8-bit fragment path: this is a usefulness indicator, not the proof
        // that the shader ran. Acceleration/parity are tracked separately.
        boolean numericallyUseful = Double.isFinite(relativeError)
                && (absError <= 1.0e-3 || relativeError <= 0.10);

        return new Result(accelerated, numericallyUseful, cpuDot, gpuDot,
                absError, relativeError, gpuStages, readbacks, maxDelta,
                pp, nn, pn, np,
                "Q4-compatible signed dot25 over Java2D ConvolveOp 5x5 fragment shader; "
                + "logicalTile=5x5 physicalTexture=32x32 TYPE_INT_RGB; persistentManagedTexturePerTerm=true; graphics2DDirtyUpdate=true; gpuOnlySingleStage=true");
    }

    private TermResult executeTerm(float[] w, float[] x,
            boolean positiveWeight, boolean positiveVector, ManagedTermSurface termSurface) {

        final String name = termSurface.name;
        ensureManagedTextureWarm(termSurface);

        float sumWeight = 0.0f;
        float maxVector = 0.0f;
        for (int i = 0; i < ELEMENTS; i++) {
            float wi = w[i];
            float xi = x[i];
            boolean wSelected = positiveWeight ? wi > 0.0f : wi < 0.0f;
            boolean xSelected = positiveVector ? xi > 0.0f : xi < 0.0f;
            if (wSelected) sumWeight += Math.abs(wi);
            if (xSelected) maxVector = Math.max(maxVector, Math.abs(xi));
        }

        if (!(sumWeight > 0.0f) || !(maxVector > 0.0f)) {
            return new TermResult(name, true, 0.0, 0.0, 0, 0, 0,
                    "term is mathematically zero");
        }

        float[] kernel = new float[ELEMENTS];
        BufferedImage source = termSurface.image;
        BufferedImage logicalTile = new BufferedImage(5, 5, BufferedImage.TYPE_INT_RGB);

        double cpuContribution = 0.0;
        for (int i = 0; i < ELEMENTS; i++) {
            float wi = w[i];
            float xi = x[i];
            boolean wSelected = positiveWeight ? wi > 0.0f : wi < 0.0f;
            boolean xSelected = positiveVector ? xi > 0.0f : xi < 0.0f;
            /*
             * V6.32.0: NO invertir el kernel. La ruta OGLBufImgOps de Java2D
             * entrega los coeficientes al shader en el orden de Kernel#getKernelData().
             * En la ruta OpenGL efectiva (TEXTURE -> BIOP -> FBO), el texel lógico
             * i se combina con el coeficiente i. La inversión 180° usada hasta
             * V6.32.0 produjo exactamente el resultado observado -2.5972536 en
             * el probe, frente a -4.9872003 CPU. Mantener el orden i preserva
             * la correspondencia peso/activación del dot product.
             */
            kernel[i] = wSelected ? Math.abs(wi) / sumWeight : 0.0f;
            int q = xSelected
                    ? Math.max(0, Math.min(255,
                            Math.round(255.0f * Math.abs(xi) / maxVector)))
                    : 0;
            int rgb = (q << 16) | (q << 8) | q;
            logicalTile.setRGB(i % 5, i / 5, rgb);
            if (wSelected && xSelected) {
                cpuContribution += Math.abs((double) wi * xi);
            }
        }

        /*
         * V6.32.0: actualizar mediante Graphics2D, no escribiendo directamente
         * sobre el raster administrado. SunGraphics2D marca SurfaceData dirty al
         * terminar drawImage(), obligando al proxy OGL TEXTURE a refrescarse.
         */
        java.awt.Graphics2D g = source.createGraphics();
        try {
            g.drawImage(logicalTile, CENTER - 2, CENTER - 2, null);
        } finally {
            g.dispose();
        }

        PhoenixAwtGpuOps.GpuOnlyExecution execution =
                gpuOps.executeSingleGpuOnly(
                        source,
                        gpuOps.weightedNeighborhood5x5(kernel));

        if (!execution.certified() || execution.output() == null) {
            return new TermResult(name, false, cpuContribution, Double.NaN, 0,
                    execution.readbacks(), -1,
                    execution.detail() + "; textureWarm=" + termSurface.warm
                    + "; warmDetail=" + termSurface.warmDetail
                    + "; cpuContribution=" + cpuContribution);
        }

        int value = execution.output().getRGB(CENTER, CENTER) & 0xff;
        double contribution = ((double) value / 255.0) * sumWeight * maxVector;

        return new TermResult(name, true, cpuContribution, contribution,
                1, execution.readbacks(), -1,
                execution.detail() + "; textureWarm=" + termSurface.warm
                + "; cpuContribution=" + cpuContribution
                + "; gpuContribution=" + contribution
                + "; gpuByte=" + value
                + "; sumWeight=" + sumWeight
                + "; maxVector=" + maxVector);
    }

    /** Precalienta la textura administrada dedicada a un cuadrante. */
    private void ensureManagedTextureWarm(ManagedTermSurface term) {
        if (term.warm) {
            return;
        }

        BufferedImage seed = new BufferedImage(
                PHYSICAL_TEXTURE_SIZE, PHYSICAL_TEXTURE_SIZE, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < PHYSICAL_TEXTURE_SIZE; y++) {
            for (int x = 0; x < PHYSICAL_TEXTURE_SIZE; x++) {
                int q = (x * 11 + y * 7 + 29) & 0xff;
                seed.setRGB(x, y, (q << 16) | (q << 8) | q);
            }
        }
        java.awt.Graphics2D init = term.image.createGraphics();
        try {
            init.drawImage(seed, 0, 0, null);
        } finally {
            init.dispose();
        }

        float[] gaussian = new float[]{
                1, 4, 6, 4, 1,
                4, 16, 24, 16, 4,
                6, 24, 36, 24, 6,
                4, 16, 24, 16, 4,
                1, 4, 6, 4, 1
        };
        for (int i = 0; i < gaussian.length; i++) {
            gaussian[i] /= 256.0f;
        }

        PhoenixAwtGpuOp warmOp = gpuOps.weightedNeighborhood5x5(gaussian);
        for (int attempt = 1; attempt <= 4; attempt++) {
            PhoenixAwtGpuOps.GpuOnlyExecution warm =
                    gpuOps.executeSingleGpuOnly(term.image, warmOp);
            term.warmDetail = "term=" + term.name + "; attempt=" + attempt + "; " + warm.detail();
            if (warm.certified()) {
                term.warm = true;
                return;
            }
        }
    }

    private static final class ManagedTermSurface {
        final String name;
        final BufferedImage image = new BufferedImage(
                PHYSICAL_TEXTURE_SIZE, PHYSICAL_TEXTURE_SIZE, BufferedImage.TYPE_INT_RGB);
        boolean warm;
        String warmDetail = "NOT_ATTEMPTED";

        ManagedTermSurface(String name) {
            this.name = name;
        }
    }

    public record TermResult(String name, boolean certified, double cpuContribution,
            double contribution, int gpuStages, int readbacks, int maxRgbDelta,
            String detail) {

        public double absError() {
            return Math.abs(contribution - cpuContribution);
        }

        public double relativeError() {
            double denom = Math.max(1.0e-9, Math.abs(cpuContribution));
            return absError() / denom;
        }
    }

    public record Result(boolean accelerated, boolean numericallyUseful,
            double cpuDot, double fragmentGpuDot, double absError,
            double relativeError, int gpuStages, int readbacks,
            int maxRgbDelta, TermResult positivePositive,
            TermResult negativeNegative, TermResult positiveNegative,
            TermResult negativePositive, String detail) {

        public boolean certifiedPhysicalGpuPath() {
            return accelerated && gpuStages > 0;
        }
    }
}
