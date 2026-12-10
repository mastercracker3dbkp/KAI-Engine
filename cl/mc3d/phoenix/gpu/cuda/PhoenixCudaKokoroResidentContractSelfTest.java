package cl.mc3d.phoenix.gpu.cuda;

import cl.mc3d.kai.KAIVersion;
import java.lang.reflect.Method;

/** CPU-only contract test: does not require a CUDA device. */
public final class PhoenixCudaKokoroResidentContractSelfTest {
    private PhoenixCudaKokoroResidentContractSelfTest() { }

    public static void main(String[] args) throws Exception {
        require("v6.48.0".equals(KAIVersion.VERSION), "canonical version");
        Method c1 = PhoenixCudaF32MatVec.class.getMethod("kokoroConv1dF32NoSync",
                PhoenixCudaBuffer.class, PhoenixCudaBuffer.class, PhoenixCudaBuffer.class,
                PhoenixCudaBuffer.class, int.class, int.class, int.class, int.class,
                int.class, int.class, int.class, int.class, int.class, int.class);
        Method ct = PhoenixCudaF32MatVec.class.getMethod("kokoroConvTranspose1dF32NoSync",
                PhoenixCudaBuffer.class, PhoenixCudaBuffer.class, PhoenixCudaBuffer.class,
                PhoenixCudaBuffer.class, int.class, int.class, int.class, int.class,
                int.class, int.class, int.class, int.class, int.class);
        require(c1.getReturnType() == void.class, "Conv1D no-sync contract");
        require(ct.getReturnType() == void.class, "ConvTranspose no-sync contract");
        require(AutoCloseable.class.isAssignableFrom(PhoenixCudaKokoroSession.class), "session lifecycle");
        require(AutoCloseable.class.isAssignableFrom(PhoenixCudaKokoroWorkspace.class), "workspace lifecycle");
        System.out.println("PhoenixCudaKokoroResidentContractSelfTest PASS version=" + KAIVersion.VERSION
                + " noSyncConv1d=true noSyncConvTranspose1d=true residentSession=true");
    }

    private static void require(boolean ok, String label) {
        if (!ok) throw new AssertionError(label);
    }
}
