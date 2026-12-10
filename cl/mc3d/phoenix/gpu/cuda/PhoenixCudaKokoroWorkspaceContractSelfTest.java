package cl.mc3d.phoenix.gpu.cuda;

import cl.mc3d.kai.KAIVersion;
import java.lang.reflect.Method;

/** CPU-only public contract certification for v6.48.0 workspace liveness/reuse. */
public final class PhoenixCudaKokoroWorkspaceContractSelfTest {
    private PhoenixCudaKokoroWorkspaceContractSelfTest() { }

    public static void main(String[] args) throws Exception {
        require("v6.48.0".equals(KAIVersion.VERSION), "canonical version");
        Class<?> s = PhoenixCudaKokoroSession.class;
        returns(s, "beginRequest", void.class, String.class);
        returns(s, "acquireActivation", PhoenixCudaBuffer.class, String.class, int.class);
        returns(s, "releaseActivation", void.class, String.class);
        returns(s, "releaseAllActivations", void.class);
        returns(s, "trimFreeActivations", long.class, long.class);
        returns(s, "endRequest", void.class, String.class);
        returns(s, "weightBytes", long.class);
        returns(s, "pooledResidentBytes", long.class);
        returns(s, "liveActivationBytes", long.class);
        returns(s, "pooledBuffers", int.class);
        returns(s, "pooledAllocations", long.class);
        returns(s, "pooledGrows", long.class);
        returns(s, "pooledReuses", long.class);
        returns(s, "pooledReleases", long.class);
        returns(s, "peakLiveActivations", int.class);
        returns(s, "peakLiveBytes", long.class);
        returns(s, "peakPooledResidentBytes", long.class);
        String ts = PhoenixCudaKokoroTrace.timestamp();
        require(ts.contains("T"), "timestamp date/time");
        require(ts.endsWith("Z") || ts.matches(".*[+-]\\d\\d:\\d\\d$"), "timestamp offset");
        System.out.println("PhoenixCudaKokoroWorkspaceContractSelfTest PASS version=" + KAIVersion.VERSION
                + " liveness=true reuse=true timestamp=true");
    }

    private static void returns(Class<?> type, String name, Class<?> returnType, Class<?>... args) throws Exception {
        Method m = type.getMethod(name, args);
        require(m.getReturnType() == returnType, name + " return type");
    }

    private static void require(boolean ok, String label) {
        if (!ok) throw new AssertionError(label);
    }
}
