package cl.mc3d.phoenix.gpu;

/**
 * Información del dispositivo/contexto GPU activo.
 *
 * En la arquitectura Phoenix:
 *
 * AWT / Java2D
 *      ↓
 * OGLUtilities
 *      ↓
 * contexto OpenGL current
 *      ↓
 * PhoenixGpuInfo
 *
 * Esta clase NO crea ni controla la GPU.
 * Sólo describe las capacidades detectadas.
 */
public final class PhoenixGpuInfo {

    private final String vendor;
    private final String renderer;
    private final String version;
    private final String shadingLanguageVersion;

    private final int majorVersion;
    private final int minorVersion;

    private final boolean computeSupported;
    private final boolean storageBuffersSupported;

    private final long maxStorageBufferBytes;

    private final int maxWorkGroupsX;
    private final int maxWorkGroupsY;
    private final int maxWorkGroupsZ;

    private final int maxWorkGroupSizeX;
    private final int maxWorkGroupSizeY;
    private final int maxWorkGroupSizeZ;

    private final int maxWorkGroupInvocations;


    public PhoenixGpuInfo(
            String vendor,
            String renderer,
            String version,
            String shadingLanguageVersion,
            int majorVersion,
            int minorVersion,
            boolean computeSupported,
            boolean storageBuffersSupported,
            long maxStorageBufferBytes,
            int maxWorkGroupsX,
            int maxWorkGroupsY,
            int maxWorkGroupsZ,
            int maxWorkGroupSizeX,
            int maxWorkGroupSizeY,
            int maxWorkGroupSizeZ,
            int maxWorkGroupInvocations) {

        this.vendor =
                safe(vendor);

        this.renderer =
                safe(renderer);

        this.version =
                safe(version);

        this.shadingLanguageVersion =
                safe(shadingLanguageVersion);

        this.majorVersion =
                majorVersion;

        this.minorVersion =
                minorVersion;

        this.computeSupported =
                computeSupported;

        this.storageBuffersSupported =
                storageBuffersSupported;

        this.maxStorageBufferBytes =
                maxStorageBufferBytes;

        this.maxWorkGroupsX =
                maxWorkGroupsX;

        this.maxWorkGroupsY =
                maxWorkGroupsY;

        this.maxWorkGroupsZ =
                maxWorkGroupsZ;

        this.maxWorkGroupSizeX =
                maxWorkGroupSizeX;

        this.maxWorkGroupSizeY =
                maxWorkGroupSizeY;

        this.maxWorkGroupSizeZ =
                maxWorkGroupSizeZ;

        this.maxWorkGroupInvocations =
                maxWorkGroupInvocations;
    }


    // =========================================================
    // IDENTIFICATION
    // =========================================================

    public String vendor() {
        return vendor;
    }

    public String renderer() {
        return renderer;
    }

    public String version() {
        return version;
    }

    public String shadingLanguageVersion() {
        return shadingLanguageVersion;
    }

    public int majorVersion() {
        return majorVersion;
    }

    public int minorVersion() {
        return minorVersion;
    }


    // =========================================================
    // CAPABILITIES
    // =========================================================

    public boolean computeSupported() {
        return computeSupported;
    }

    public boolean storageBuffersSupported() {
        return storageBuffersSupported;
    }

    public long maxStorageBufferBytes() {
        return maxStorageBufferBytes;
    }


    // =========================================================
    // WORK GROUP LIMITS
    // =========================================================

    public int maxWorkGroupsX() {
        return maxWorkGroupsX;
    }

    public int maxWorkGroupsY() {
        return maxWorkGroupsY;
    }

    public int maxWorkGroupsZ() {
        return maxWorkGroupsZ;
    }

    public int maxWorkGroupSizeX() {
        return maxWorkGroupSizeX;
    }

    public int maxWorkGroupSizeY() {
        return maxWorkGroupSizeY;
    }

    public int maxWorkGroupSizeZ() {
        return maxWorkGroupSizeZ;
    }

    public int maxWorkGroupInvocations() {
        return maxWorkGroupInvocations;
    }


    // =========================================================
    // HELPERS
    // =========================================================

    /**
     * OpenGL 4.3+.
     *
     * Compute shaders entraron al core en OpenGL 4.3.
     */
    public boolean isOpenGL43OrNewer() {

        return majorVersion > 4
                || (majorVersion == 4
                && minorVersion >= 3);
    }

    /**
     * Capacidad mínima que KAI necesita para
     * el backend OpenGL Compute.
     */
    public boolean isKaiComputeReady() {

        return computeSupported
                && storageBuffersSupported;
    }

    /**
     * Detección orientativa del fabricante.
     */
    public boolean isNvidia() {

        return vendor.toLowerCase()
                .contains("nvidia");
    }

    public boolean isAmd() {

        String value =
                vendor.toLowerCase();

        return value.contains("amd")
                || value.contains("ati");
    }

    public boolean isIntel() {

        return vendor.toLowerCase()
                .contains("intel");
    }


    // =========================================================
    // VALIDATION
    // =========================================================

    public void requireKaiCompute() {

        if (!computeSupported) {

            throw new IllegalStateException(
                    "GPU does not support OpenGL Compute");
        }

        if (!storageBuffersSupported) {

            throw new IllegalStateException(
                    "GPU does not support Shader Storage Buffers");
        }
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "PhoenixGpuInfo{" +
                "vendor='" + vendor + '\'' +
                ", renderer='" + renderer + '\'' +
                ", version='" + version + '\'' +
                ", gl=" +
                majorVersion +
                "." +
                minorVersion +
                ", glsl='" +
                shadingLanguageVersion +
                '\'' +
                ", compute=" +
                computeSupported +
                ", ssbo=" +
                storageBuffersSupported +
                ", maxSSBO=" +
                maxStorageBufferBytes +
                ", workGroups=[" +
                maxWorkGroupsX + ", " +
                maxWorkGroupsY + ", " +
                maxWorkGroupsZ + "]" +
                ", workGroupSize=[" +
                maxWorkGroupSizeX + ", " +
                maxWorkGroupSizeY + ", " +
                maxWorkGroupSizeZ + "]" +
                ", maxInvocations=" +
                maxWorkGroupInvocations +
                '}';
    }


    private static String safe(
            String value) {

        return value != null
                ? value
                : "";
    }
}