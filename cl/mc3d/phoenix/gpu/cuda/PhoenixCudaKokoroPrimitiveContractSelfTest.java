package cl.mc3d.phoenix.gpu.cuda;

import cl.mc3d.kai.KAIVersion;
import java.lang.reflect.Method;

/** CPU-only v6.46 contract test; no CUDA device is opened. */
public final class PhoenixCudaKokoroPrimitiveContractSelfTest {
    private PhoenixCudaKokoroPrimitiveContractSelfTest() { }

    public static void main(String[] args) throws Exception {
        require("v6.48.0".equals(KAIVersion.VERSION), "canonical version");
        Class<?> s = PhoenixCudaKokoroSession.class;
        method(s,"linearRowsNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class,int.class);
        method(s,"residualNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class);
        method(s,"geluInPlaceNoSync", PhoenixCudaBuffer.class,int.class);
        method(s,"layerNormRowsAffineNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class,float.class);
        method(s,"fillNoSync", PhoenixCudaBuffer.class,int.class,float.class);
        method(s,"leakyReluNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,float.class);
        method(s,"sigmoidNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class);
        method(s,"tanhNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class);
        method(s,"expNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class);
        method(s,"sinNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class);
        method(s,"snakeNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class);
        method(s,"instanceNormNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class,float.class);
        method(s,"layerNormRowsNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class,float.class);
        method(s,"channelAffineNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class,boolean.class);
        method(s,"featureAffineRowsNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class,boolean.class);
        method(s,"concatStyleRowsNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class,int.class);
        method(s,"nearest2NoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class);
        method(s,"addScaledNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,float.class);
        method(s,"lstmGatesNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class,int.class);
        method(s,"lstmStepNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class);
        method(s,"selfAttentionNoSync", PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,PhoenixCudaBuffer.class,int.class,int.class,int.class);
        method(s,"copyDeviceToDeviceNoSync", PhoenixCudaBuffer.class,int.class,PhoenixCudaBuffer.class,int.class,int.class);
        System.out.println("PhoenixCudaKokoroPrimitiveContractSelfTest PASS version="+KAIVersion.VERSION
                +" linear=true lstm=true attention=true norms=true activations=true d2d=true");
    }

    private static void method(Class<?> type,String name,Class<?>... args) throws Exception {
        Method m=type.getMethod(name,args);
        require(m.getReturnType()==void.class,name+" return type");
    }
    private static void require(boolean ok,String label){if(!ok)throw new AssertionError(label);}
}
